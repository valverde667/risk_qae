"""One bounded oracle/circuit probe with durable phase timings.

Run as a separate process under a wall-clock timeout. This is not a risk
estimator or one of the statistical studies; k-level counts only profile cost.
"""
from __future__ import annotations
import argparse
from dataclasses import fields
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.primitives import SamplerV2
from risk_qae.config import DiscretizationConfig, ValueEncodingConfig
from risk_qae.discretization.histogram import discretize_samples
from risk_qae.metrics.classical import classical_var
from risk_qae.circuits.problems import build_mean_problem, build_cdf_problem, build_positive_excess_problem
from risk_qae.circuits.grover import build_grover_operator
from risk_qae.ae.grover_mle import _mle_theta_grid


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",required=True,type=Path);p.add_argument("--output",required=True,type=Path)
    p.add_argument("--qubits",required=True,type=int);p.add_argument("--segments",required=True,type=int)
    p.add_argument("--kind",choices=["mean","cdf","excess"],required=True)
    p.add_argument("--power",type=int,required=True);p.add_argument("--shots",type=int,default=2000)
    p.add_argument("--seed",type=int,default=7)
    p.add_argument("--implementation",choices=["legacy","optimized"],required=True)
    a=p.parse_args();a.output.parent.mkdir(parents=True,exist_ok=True)
    root=Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(["git","-C",str(root),*args],text=True).strip()
    params={"qubits":a.qubits,"segments":a.segments,"kind":a.kind,"power":a.power,"shots":a.shots,
            "seed":a.seed,"implementation":a.implementation,"git_commit":git("rev-parse","HEAD"),
            "git_dirty":bool(git("status","--porcelain")),"input_sha256":sha256(a.data.read_bytes()).hexdigest()}
    def event(stage,status,**kw):
        with a.output.open("a",encoding="utf-8") as f:
            f.write(json.dumps({**params,"stage":stage,"status":status,**kw},allow_nan=False)+"\n")
            f.flush();os.fsync(f.fileno())
    def measure(stage,fn,summary=lambda x:{}):
        event(stage,"started");t=perf_counter()
        result=fn()
        event(stage,"completed",seconds=perf_counter()-t,**summary(result))
        return result
    samples=measure("load",lambda:np.load(a.data,allow_pickle=False))
    d=measure("discretization",lambda:discretize_samples(samples,DiscretizationConfig(n_index_qubits=a.qubits)))
    q=classical_var(d,.99);k=q.var_bin_index
    kw={"method":"piecewise_prefix","n_segments":a.segments}
    supports=any(f.name=="circuit_implementation" for f in fields(ValueEncodingConfig))
    if supports:kw["circuit_implementation"]=a.implementation
    elif a.implementation!="legacy":raise ValueError("optimized implementation unavailable on baseline revision")
    ve=ValueEncodingConfig(**kw)
    def build():
        if a.kind=="mean":return build_mean_problem(d,value_encoding=ve)
        if a.kind=="excess":return build_positive_excess_problem(d,k,value_encoding=ve)
        return build_cdf_problem(d,k,**({"implementation":a.implementation} if supports else {}))
    spec=measure("oracle_construction",build,lambda x:{"logical_size":x.state_preparation.size(),"metadata":dict(x.metadata)})
    A=spec.state_preparation
    G=measure("grover_construction",lambda:build_grover_operator(A,spec.objective_qubits)) if a.power else None
    def assemble():
        qc=QuantumCircuit(A.num_qubits,1);qc.compose(A,inplace=True)
        for _ in range(a.power):qc.compose(G,inplace=True)
        qc.measure(spec.objective_qubits[0],0);return qc
    qc=measure("amplified_assembly",assemble,lambda x:{"logical_size":x.size(),"logical_depth":x.depth()})
    target=AerSimulator()
    compiled=measure("transpilation",lambda:transpile(qc,backend=target,optimization_level=1,seed_transpiler=a.seed),
                     lambda x:{"compiled_size":x.size(),"compiled_depth":x.depth(),"compiled_ops":dict(x.count_ops())})
    def sim():
        sampler=SamplerV2(default_shots=a.shots,seed=a.seed)
        return sampler.run([compiled],shots=a.shots).result()[0].data.c.get_counts()
    counts=measure("simulation",sim,lambda x:{"counts":x,"returned_shots":sum(x.values())})
    if sum(counts.values())!=a.shots:raise RuntimeError("shot mismatch")
    def post():
        theta,ci=_mle_theta_grid([(a.power,int(counts.get("1",0)),a.shots)],grid_size=2000,alpha_confidence=.05)
        phat=float(np.sin(theta)**2)
        return spec.post_processing(phat) if spec.post_processing else phat
    measure("postprocessing",post)
    event("probe","completed")

if __name__=="__main__":main()
