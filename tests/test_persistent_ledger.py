"""Deterministic durability tests. No simulator sampling."""
import json
from pathlib import Path
import subprocess
import sys

import pytest
from qiskit.circuit import QuantumCircuit

from risk_qae.ae.accounting import resource_run, resource_stage, resource_timing, resource_call, ledger_entry
from risk_qae.ae.budgeted_ae import BudgetedAERunner
from risk_qae.ae.grover_mle import GroverMLEAERunner
from risk_qae.config import BudgetConfig
from risk_qae.types import BackendHandle, EstimationProblemSpec

IDENTITY = {"run_id": "test", "attempt_id": "test-1", "rep": 0, "seed": 7}


def events(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def calls(path):
    return [e for e in events(path) if e["event_type"] == "primitive_call"]


class Result:
    def __init__(self, counts):
        self._counts = counts
    def get_counts(self):
        return self._counts


class Job:
    def __init__(self, counts):
        self._counts = counts
    def result(self):
        return [Result(self._counts)]


class Sampler:
    def __init__(self, path, fail_on=None):
        self.path = path
        self.calls = 0
        self.fail_on = fail_on
        self.last_call_profile = {"simulation_s": 0.001}
        self.last_call_seeds = {"seed_simulator": 11, "seed_transpiler": 13}
    def run(self, circuits, *, shots):
        # Durable START exists before backend submission (not only at run end).
        last = calls(self.path)[-1]
        assert last["status"] == "started"
        assert last["requested_shots"] == shots
        assert last["actual_consumption"] == "unknown"
        self.calls += 1
        return Job({"0": shots - int(self.calls == self.fail_on)})


def spec():
    a = QuantumCircuit(1)
    return EstimationProblemSpec(state_preparation=a, objective_qubits=(0,), metadata={})


@pytest.mark.parametrize("runner", [BudgetedAERunner(), GroverMLEAERunner(powers=(0, 1))])
def test_completed_calls_are_persisted(tmp_path, runner):
    path = tmp_path / "ledger.jsonl"
    sampler = Sampler(path)
    with resource_run(path, IDENTITY):
        with resource_stage("var_cdf", alpha=.99, bin_index=17):
            resource_timing("oracle_construction", .02)
            res = runner.run(spec(), budget=BudgetConfig(total_shots=8, shots_per_call=4,
                             max_circuit_calls=2), backend=BackendHandle(sampler=sampler))
    primitive = calls(path)
    assert [e["status"] for e in primitive] == ["started","completed","started","completed"]
    assert [e["sequence"] for e in primitive] == [1,1,2,2]
    assert all(e["stage"] == "var_cdf" and e["alpha"] == .99 and e["bin_index"] == 17
               and e["attempt_id"] == IDENTITY["attempt_id"] for e in primitive)
    assert primitive[0]["call_id"] == primitive[1]["call_id"]
    assert primitive[1]["call_id"] != primitive[3]["call_id"]
    completed = primitive[1::2]
    assert sum(e["returned_shots"] for e in completed) == res.shots_used == 8
    assert all(e["zeros"] == 4 and e["ones"] == 0 and
               e["backend_profile"]["simulation_s"] == .001 for e in completed)
    assert all(e["budget_total_shots"] == 8 and e["budget_max_calls"] == 2 for e in primitive)
    assert any(e.get("phase") == "ae_postprocess" for e in events(path))


@pytest.mark.parametrize("runner", [BudgetedAERunner(), GroverMLEAERunner(powers=(0, 1))])
def test_partial_counts_leave_prior_completed_work(tmp_path, runner):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(ValueError, match="backend returned"):
        with resource_run(path, IDENTITY):
            with resource_stage("mean"):
                runner.run(spec(), budget=BudgetConfig(total_shots=8, shots_per_call=4,
                           max_circuit_calls=2), backend=BackendHandle(sampler=Sampler(path, fail_on=2)))
    primitive = calls(path)
    assert [e["status"] for e in primitive] == ["started","completed","started","failed"]
    assert primitive[1]["returned_shots"] == 4
    assert primitive[-1]["actual_consumption"] == "unknown"
    assert "returned_shots" not in primitive[-1]


def test_process_exit_keeps_inflight_unknown(tmp_path):
    path = tmp_path / "ledger.jsonl"
    root = Path(__file__).resolve().parents[1]
    code = """
import os, sys
from risk_qae.ae.accounting import resource_run, resource_stage, resource_call
with resource_run(sys.argv[1], {'attempt_id':'crash'}):
    with resource_stage('mean'):
        with resource_call(4, 50, 'grover_mle'):
            os._exit(17)
"""
    process = subprocess.run([sys.executable, "-c", code, str(path)], cwd=root)
    assert process.returncode == 17
    [start] = calls(path)
    assert start["status"] == "started" and start["actual_consumption"] == "unknown"
    assert start["requested_shots"] == 50 and start["k"] == 4
    assert "returned_shots" not in start


def test_mle_failure_after_counts_keeps_completed_call(tmp_path, monkeypatch):
    from risk_qae.ae import grover_mle
    path = tmp_path / "ledger.jsonl"
    def fail(*args, **kwargs):
        assert calls(path)[-1]["status"] == "completed"
        raise RuntimeError("postprocessing failure")
    monkeypatch.setattr(grover_mle, "_mle_theta_grid", fail)
    with pytest.raises(RuntimeError, match="postprocessing failure"):
        with resource_run(path, IDENTITY):
            GroverMLEAERunner(powers=(0,)).run(
                spec(), budget=BudgetConfig(total_shots=4,shots_per_call=4,max_circuit_calls=1),
                backend=BackendHandle(sampler=Sampler(path)))
    assert [e["status"] for e in calls(path)] == ["started", "completed"]


def test_stage_does_not_leak(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with resource_run(path, IDENTITY):
        with resource_stage("mean", alpha=.99):
            with resource_call(0,1,"manual") as call:
                call.complete({"returned_shots":1})
        with resource_call(0,1,"manual") as call:
            call.complete({"returned_shots":1})
    first, _, third, _ = calls(path)
    assert first["stage"] == "mean" and first["alpha"] == .99
    assert third["stage"] == "unspecified" and "alpha" not in third
