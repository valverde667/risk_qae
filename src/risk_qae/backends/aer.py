from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
import hashlib
import io
import time

import numpy as np
from qiskit import qpy, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
from qiskit_aer.primitives import EstimatorV2 as AerEstimatorV2

from ..config import BackendConfig
from ..types import BackendHandle


def _circuit_key(circuit) -> str:
    """Hash a QPY structural serialization; normalize only the top-level name.

    QPY retains instructions, their parameters/definitions, wire mapping,
    global phase, register names and metadata. A changed or noncanonical
    serialization causes a safe miss; unsupported circuits also miss.
    """
    qc = circuit.copy()
    qc.name = "risk_qae_cache_key"
    buf = io.BytesIO()
    qpy.dump(qc, buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def _circuit_profile(circuit) -> dict:
    if not hasattr(circuit, "num_qubits"):
        return {}
    return {"qubits": circuit.num_qubits, "clbits": circuit.num_clbits,
            "size": circuit.size(), "depth": circuit.depth(),
            "gate_counts": dict(circuit.count_ops())}


class _ProfiledJob:
    def __init__(self, job, profile):
        self._job = job
        self._profile = profile

    def result(self, *args, **kwargs):
        start = time.perf_counter()
        try:
            return self._job.result(*args, **kwargs)
        finally:
            self._profile["job_result_seconds"] += time.perf_counter() - start
            self._profile["simulation_job_seconds"] = (
                self._profile["sampler_submit_seconds"] + self._profile["job_result_seconds"])

    def __getattr__(self, name):
        return getattr(self._job, name)


class SeededAerSampler:
    """Single simulator RNG seed stream per pipeline, not reset per stage.

    Default legacy mode uses a child compiler seed per call. Opt-in cache mode
    fixes one compiler seed for the pipeline using its seed entropy; the simulator still receives a fresh child seed on every
    call. Compiler seed changes are explicit, never presented as bytewise
    equivalent to the legacy compilation policy.

    Cache lifetime is this sampler only. Backend, options, and optimization
    level are fixed for its lifetime, so no cross-backend/config reuse is
    possible. Entries are bounded by count and retained instruction count.
    """

    def __init__(self,cfg,seed=None,default_shots=1024,options=None,
                 compile_cache_size=0,compile_cache_max_gates=250000):
        self._seed_sequence=np.random.SeedSequence(seed)
        # Independent compiler stream: QPY is a conservative cache key, not
        # a canonical stable cross-process encoding (synthesized gate names
        # can vary). Never derive a reproducibility-critical seed from it.
        self._fixed_compiler_seed=int(np.random.SeedSequence(self._seed_sequence.entropy, spawn_key=(0xC0DE,)).generate_state(1)[0])
        self._target=AerSimulator()
        self._default_shots=default_shots
        self._options=deepcopy(options)
        self._level=cfg.transpile_optimization_level
        self.last_call_seeds=None
        self.last_call_profile=None
        self._sim_seeds=set()
        self._transpile_seeds=set()
        self._cache_limit=int(compile_cache_size)
        self._cache_max_gates=int(compile_cache_max_gates)
        if self._cache_limit < 0 or self._cache_max_gates < 0:
            raise ValueError("cache budgets must be nonnegative")
        self._cache=OrderedDict()
        self._cached_gates=0

    def _cached_compile(self, pub, profile, legacy_seed):
        t0=time.perf_counter()
        try:
            key=_circuit_key(pub)
        except Exception:
            key=None
        profile["key_seconds"]+=time.perf_counter()-t0
        profile.setdefault("structure_keys",[]).append(key)
        actual_seed=self._fixed_compiler_seed
        if key is not None and key in self._cache:
            compiled,weight=self._cache.pop(key)
            self._cache[key]=(compiled,weight)
            profile["cache_hits"]+=1
            return compiled.copy(),actual_seed
        profile["cache_misses"]+=1
        t0=time.perf_counter()
        compiled=transpile([pub],backend=self._target,optimization_level=self._level,
                           seed_transpiler=actual_seed)[0]
        profile["transpile_seconds"]+=time.perf_counter()-t0
        weight=len(compiled.data)
        if key is not None and weight <= self._cache_max_gates:
            while self._cache and (len(self._cache)>=self._cache_limit or
                    self._cached_gates+weight>self._cache_max_gates):
                _,(_,evicted_weight)=self._cache.popitem(last=False)
                self._cached_gates-=evicted_weight
                profile["cache_evictions"]+=1
            self._cache[key]=(compiled.copy(),weight)
            self._cached_gates+=weight
        return compiled,actual_seed

    def run(self,pubs,*,shots=None):
        while True:
            sim_seed,transpile_seed = map(int,self._seed_sequence.spawn(1)[0].generate_state(2))
            if sim_seed not in self._sim_seeds and transpile_seed not in self._transpile_seeds:
                break
        self._sim_seeds.add(sim_seed)
        self._transpile_seeds.add(transpile_seed)
        pubs=list(pubs)
        profile={"key_seconds":0.,"transpile_seconds":0.,"sampler_submit_seconds":0.,
                 "job_result_seconds":0.,"simulation_job_seconds":0.,
                 "cache_hits":0,"cache_misses":0,"cache_evictions":0,
                 "seed_policy":"pipeline_fixed" if self._cache_limit else "per_call",
                 "input_circuits":[_circuit_profile(c) for c in pubs]}
        self.last_call_profile=profile
        if self._cache_limit:
            pairs=[self._cached_compile(pub,profile,transpile_seed) for pub in pubs]
            compiled=[c for c,_ in pairs]
            actual_seeds=[s for _,s in pairs]
        else:
            t0=time.perf_counter()
            compiled=transpile(pubs,backend=self._target,optimization_level=self._level,
                               seed_transpiler=transpile_seed)
            profile["transpile_seconds"]=time.perf_counter()-t0
            actual_seeds=[transpile_seed]*len(pubs)
            profile["cache_misses"]=len(pubs)
        self.last_call_seeds={"seed_simulator":sim_seed,"seed_transpiler":
                               actual_seeds[0] if len(actual_seeds)==1 else actual_seeds}
        profile["compiled_circuits"]=[_circuit_profile(c) for c in compiled]
        profile["cache_size"]=len(self._cache)
        profile["cached_gates"]=self._cached_gates
        self.last_call_profile=profile
        t0=time.perf_counter()
        sampler=AerSamplerV2(default_shots=self._default_shots,seed=sim_seed,options=self._options)
        job=sampler.run(compiled,shots=shots)
        profile["sampler_submit_seconds"]=time.perf_counter()-t0
        return _ProfiledJob(job,profile)


def get_aer_backend(cfg: BackendConfig, **kwargs) -> BackendHandle:
    seed=kwargs.get("seed")
    cache_size=kwargs.get("compile_cache_size",getattr(cfg,"compile_cache_size",0))
    sampler=SeededAerSampler(cfg,seed,kwargs.get("default_shots",1024),kwargs.get("options"),
                            cache_size,kwargs.get("compile_cache_max_gates",250000))
    estimator=AerEstimatorV2(options=kwargs.get("options",None))
    return BackendHandle(sampler=sampler,estimator=estimator,backend=None,provider="aer",
                         metadata={"provider":"aer","pipeline_seed":seed,
                                   "seed_policy":"numpy SeedSequence child per sampler call",
                                   "transpile_seed_policy":"pipeline_fixed" if cache_size else "per_call",
                                   "compile_cache_size":cache_size})
