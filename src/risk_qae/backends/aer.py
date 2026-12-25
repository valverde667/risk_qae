from __future__ import annotations

import numpy as np
from qiskit import transpile
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2 as AerSamplerV2
from qiskit_aer.primitives import EstimatorV2 as AerEstimatorV2

from ..config import BackendConfig
from ..types import BackendHandle


class SeededAerSampler:
    """A single seed stream per pipeline, not reset for each AE stage.

    Explicit child seeds isolate sampler calls; using the same fixed seed in
    repeated fresh jobs would correlate draws. Transpile to the actual Aer
    target before invoking the primitive. The adapter intentionally supports
    the runner's circuit-only pub list (no parameterized pub tuples).
    """

    def __init__(self,cfg,seed=None,default_shots=1024,options=None):
        self._seed_sequence=np.random.SeedSequence(seed)
        self._target=AerSimulator()
        self._default_shots=default_shots
        self._options=options
        self._level=cfg.transpile_optimization_level
        self.last_call_seeds=None
        self._sim_seeds=set()
        self._transpile_seeds=set()

    def run(self,pubs,*,shots=None):
        while True:
            sim_seed,transpile_seed = map(int,self._seed_sequence.spawn(1)[0].generate_state(2))
            if sim_seed not in self._sim_seeds and transpile_seed not in self._transpile_seeds:
                break
        self._sim_seeds.add(sim_seed)
        self._transpile_seeds.add(transpile_seed)
        self.last_call_seeds={"seed_simulator":sim_seed,"seed_transpiler":transpile_seed}
        compiled=transpile(list(pubs),backend=self._target, optimization_level=self._level,
                           seed_transpiler=transpile_seed)
        sampler=AerSamplerV2(default_shots=self._default_shots,seed=sim_seed,options=self._options)
        return sampler.run(compiled,shots=shots)


def get_aer_backend(cfg: BackendConfig, **kwargs) -> BackendHandle:
    seed=kwargs.get("seed")
    sampler=SeededAerSampler(cfg,seed,kwargs.get("default_shots",1024),kwargs.get("options"))
    estimator=AerEstimatorV2(options=kwargs.get("options",None))
    return BackendHandle(sampler=sampler,estimator=estimator,backend=None,provider="aer",
                         metadata={"provider":"aer","pipeline_seed":seed,
                                   "seed_policy":"numpy SeedSequence child per sampler call"})
