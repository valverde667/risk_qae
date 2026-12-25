"""Deterministic compiler cache tests: mock jobs and exact statevector checks."""
import pytest
from qiskit.circuit import QuantumCircuit, Gate
from qiskit.quantum_info import Operator, Statevector
from risk_qae.backends import aer
from risk_qae.config import BackendConfig


def circuit(theta=.2,name="test"):
    qc=QuantumCircuit(2,1,name=name)
    qc.ry(theta,0)
    qc.cx(0,1)
    qc.measure(1,0)
    return qc


def sampler(size=4,max_gates=10000):
    return aer.SeededAerSampler(BackendConfig(provider="aer"),seed=7,
                                compile_cache_size=size,compile_cache_max_gates=max_gates)


class FakeJob:
    def result(self): return "mock result"


class FakeAer:
    records=[]
    def __init__(self,**kwargs):
        self.seed=kwargs["seed"]
    def run(self,pubs,*,shots):
        self.records.append((self.seed,pubs,shots))
        return FakeJob()


def test_structural_key_accounts_for_data_and_normalizes_name():
    assert aer._circuit_key(circuit(name="other"))==aer._circuit_key(circuit())
    assert aer._circuit_key(circuit(.2))!=aer._circuit_key(circuit(.4))
    other=circuit()
    other.global_phase=.25
    assert aer._circuit_key(other)!=aer._circuit_key(circuit())
    # Equal names for differing custom gate definitions must not collide.
    a=QuantumCircuit(1,name="same");a.x(0)
    b=QuantumCircuit(1,name="same");b.h(0)
    q1=QuantumCircuit(1);q1.append(a.to_gate(),[0])
    q2=QuantumCircuit(1);q2.append(b.to_gate(),[0])
    assert aer._circuit_key(q1)!=aer._circuit_key(q2)


def test_cache_reuse_and_exact_operator(monkeypatch):
    monkeypatch.setattr(aer,"AerSamplerV2",FakeAer)
    FakeAer.records.clear()
    s=sampler()
    qc=circuit()
    assert s.run([qc],shots=5).result()=="mock result"
    first_seeds=s.last_call_seeds.copy()
    first_profile=s.last_call_profile
    assert first_profile["cache_misses"]==1 and first_profile["cache_hits"]==0
    assert s.run([circuit(name="renamed")],shots=5).result()=="mock result"
    assert s.last_call_profile["cache_hits"]==1 and s.last_call_profile["transpile_seconds"]==0
    assert s.last_call_seeds["seed_simulator"]!=first_seeds["seed_simulator"]
    assert s.last_call_seeds["seed_transpiler"]==first_seeds["seed_transpiler"]
    compiled=FakeAer.records[-1][1][0]
    assert Operator(compiled.remove_final_measurements(inplace=False)).equiv(
        Operator(qc.remove_final_measurements(inplace=False)))
    assert s.last_call_profile["compiled_circuits"][0]["size"]>0
    assert s.last_call_profile["simulation_job_seconds"]>=0


def test_lru_and_gate_bound(monkeypatch):
    monkeypatch.setattr(aer,"AerSamplerV2",FakeAer)
    s=sampler(size=1)
    s.run([circuit(.2)],shots=1)
    s.run([circuit(.4)],shots=1)
    assert s.last_call_profile["cache_evictions"]==1
    s.run([circuit(.2)],shots=1)
    assert s.last_call_profile["cache_misses"]==1
    tiny=sampler(max_gates=1)
    tiny.run([circuit()],shots=1)
    assert tiny.last_call_profile["cache_size"]==0


def test_simulator_stream_equal_across_cache_policies(monkeypatch):
    monkeypatch.setattr(aer,"AerSamplerV2",FakeAer)
    a,b=sampler(size=0),sampler(size=2)
    for theta in (.2,.2,.4):
        for s in (a,b):s.run([circuit(theta)],shots=1)
        assert a.last_call_seeds["seed_simulator"]==b.last_call_seeds["seed_simulator"]
    assert a.last_call_profile["cache_hits"]==0


def test_fixed_pipeline_compiler_seed_independent_of_serialization(monkeypatch):
    """QPY names/identities can differ for equivalent rebuilt gates."""
    monkeypatch.setattr(aer,"AerSamplerV2",FakeAer)
    a,b=sampler(size=4),sampler(size=4)
    monkeypatch.setattr(aer,"_circuit_key",lambda qc:"key-a")
    a.run([circuit()],shots=1)
    first=a.last_call_seeds.copy()
    monkeypatch.setattr(aer,"_circuit_key",lambda qc:"different-qpy-key")
    b.run([circuit()],shots=1)
    assert b.last_call_seeds==first
    b.run([circuit(.4)],shots=1)
    assert b.last_call_seeds["seed_transpiler"]==first["seed_transpiler"]
    assert b.last_call_seeds["seed_simulator"]!=first["seed_simulator"]
