"""CLI provenance checks; no real simulator or external backend."""
import csv
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace as NS

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_run_one_manifest_and_resume(tmp_path, monkeypatch):
    script = load_script("run_one")
    data = tmp_path / "sample.npy"
    output = tmp_path / "results.csv"
    np.save(data, np.arange(1, 21, dtype=float))
    calls = []
    def fake(data, alphas, config):
        calls.append(config)
        mean = NS(mean=10., shots_used=1, circuits_run=1, diagnostics={})
        var = {a: NS(var=18., var_bin_index=2, bracket=(17.,18.), shots_used=1,
                     circuits_run=1, diagnostics={}) for a in alphas}
        tvar = {a: NS(tvar=19., tail_prob=1-a, tail_mean_numerator=(1-a)*19.,
                      shots_used=1, circuits_run=1, diagnostics={}) for a in alphas}
        return NS(mean=mean, var=var, tvar=tvar, total_shots_used=5, total_circuits_run=5,
                  resource_accounting={"weighted_a_calls": 7})
    monkeypatch.setattr(script, "estimate_risk_measures", fake)
    argv = ["run_one.py", "--data", str(data), "--out", str(output),
            "--total_shots", "20000", "--n_index_qubits", "6", "--n_segments", "64",
            "--run_id", "test", "--var_shots_fraction", "0.8"]
    monkeypatch.setattr(sys, "argv", argv)
    script.main()
    assert calls[0].var_search.shots_fraction_of_total == .8
    rows = list(csv.DictReader(output.open()))
    assert len(rows) == 2 and rows[0]["weighted_a_calls"] == "7"
    assert float(rows[0]["mean_raw"]) == 10.5
    manifest = Path(str(output) + ".manifest.jsonl")
    events = [json.loads(x) for x in manifest.read_text().splitlines()]
    assert [e["status"] for e in events] == ["started", "completed"]
    assert events[1]["resource_accounting"]["weighted_a_calls"] == 7
    assert len(events[1]["data_sha256"]) == 64
    monkeypatch.setattr(sys, "argv", argv + ["--resume"])
    script.main()
    assert len(calls) == 1
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit, match="already recorded"):
        script.main()


def test_bbd_design_seed_blocks(monkeypatch, capsys):
    bbd = load_script("run_bbd")
    monkeypatch.setattr(sys, "argv", ["run_bbd.py", "--data", "a.npy", "--out", "b.csv",
                                    "--run_id", "test", "--dry_run"])
    bbd.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 15
    assert "--seed 7" in lines[12] and "--seed 27" in lines[13] and "--seed 47" in lines[14]
    assert "--var_shots_fraction 0.8" in lines[0]
    assert "--n_segments 1024" in lines[11]


def test_shell_grids_syntax():
    for script in ("sweep_study1_shots.sh", "sweep_study2_segments.sh"):
        subprocess.run(["bash", "-n", str(ROOT / "scripts" / script)], check=True)
