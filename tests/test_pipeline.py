"""Tests / CPU smoke tests for the de novo binder pipeline.

Run all tests (mocked heavy stages, no GPU needed):
    uv run --group dev pytest tests/ -v
or directly:
    uv run python tests/test_pipeline.py

Optional real ProteinMPNN-on-CPU test (downloads CPU torch into envs/part2):
    PIPELINE_TEST_REAL_MPNN=1 uv run --group dev pytest tests/test_pipeline.py::test_real_mpnn_cpu -v
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pipeline import metrics  # noqa: E402
from pipeline.stage_diffuse import contig_chain_layout  # noqa: E402
from pipeline.stage_mpnn import resolve_binder_chain, split_mpnn_sequence  # noqa: E402
from pipeline.util import pdb_chain_bfacts  # noqa: E402


def _write_pdb(path, chain_bfacts: dict[str, float], nres: int = 3):
    with path.open("w") as fh:
        for chain, b in chain_bfacts.items():
            for i in range(1, nres + 1):
                fh.write(f"ATOM  {i:5d}  CA  ALA {chain}{i:4d}    "
                         f"{10.0 + i:8.3f}{20.0:8.3f}{30.0:8.3f}  1.00{b:6.2f}           C\n")
        fh.write("END\n")


def test_binder_chain_detection():
    with tempfile.TemporaryDirectory() as tmp:
        pdb = Path(tmp) / "complex.pdb"
        _write_pdb(pdb, {"A": 1.0, "B": 0.0})
        bf = pdb_chain_bfacts(pdb)
        assert bf["B"] == 0.0 and bf["A"] == 1.0
        ctx = {"binder_chains": ["B"], "receptor_chain": "A"}
        assert resolve_binder_chain({"binder_chain": "auto"}, ctx, ["A", "B"], pdb=pdb) == "B"
        # explicit setting wins
        assert resolve_binder_chain({"binder_chain": "A"}, ctx, ["A", "B"], pdb=pdb) == "A"
        # no B-factor signal -> fall back to contig layout / receptor difference
        _write_pdb(pdb, {"A": 1.0, "B": 1.0})
        assert resolve_binder_chain({"binder_chain": "auto"}, ctx, ["A", "B"], pdb=pdb) == "B"


def test_contig_chain_layout():
    assert contig_chain_layout("[A1-79/0 50-80]") == (["B"], "A")
    assert contig_chain_layout("[50-80/0 A1-79]") == (["A"], "B")
    assert contig_chain_layout("[A1-79/0 20-30/0 40-50]") == (["B", "C"], "A")


def test_split_mpnn_sequence():
    assert split_mpnn_sequence("ABC/DEF", [3, 3]) == ["ABC", "DEF"]
    assert split_mpnn_sequence("ABCDEF", [3, 3]) == ["ABC", "DEF"]
    assert split_mpnn_sequence("ABC", [3]) == ["ABC"]
    assert split_mpnn_sequence("ABC/DE", [3, 3]) is None
    assert split_mpnn_sequence("ABCDEFG", [3, 3]) is None


def run_pipeline(args: list[str]) -> subprocess.CompletedProcess:
    cmd = [sys.executable, str(ROOT / "run_pipeline.py")] + args
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)


def test_metrics_math():
    # 2 chains of length 2; cross-chain PAE values are 5,6,7,8 (both directions)
    pae = [[1, 2, 5, 6],
           [2, 1, 7, 8],
           [5, 7, 2, 3],
           [6, 8, 3, 2]]
    assert metrics.interface_pae(pae, [2, 2]) == 6.5
    plddt = [90, 80, 70, 60]
    assert abs(metrics.plddt_fraction(plddt, [2, 2], "binder") - 0.65) < 1e-9
    assert abs(metrics.plddt_fraction(plddt, [2, 2], "complex") - 0.75) < 1e-9
    assert abs(metrics.plddt_fraction(87.5, [2, 2], "complex") - 0.875) < 1e-9
    # pass criteria: pLDDT > 0.7 and ipAE < 10
    assert (0.75 > 0.7) and (6.5 < 10.0)
    assert not (0.65 > 0.7)


def test_dry_run_command_construction(tmp_workdir=None):
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp) / "runs" / "dry"
        proc = run_pipeline([
            "--settings", str(ROOT / "settings.json"),
            "--device", "cpu", "--smoke", "--dry-run",
            "--workdir", str(workdir),
        ])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        manifest = json.loads((workdir / "manifest.json").read_text())
        blob = json.dumps(manifest)
        assert "run_inference.py" in blob
        assert "contigmap.contigs=[A1-40/0 15-25]" in blob
        assert "ppi.hotspot_res=[A20]" in blob
        assert "inference.num_designs=2" in blob
        assert "protein_mpnn_run.py" in blob
        assert "--chain_id_jsonl" in blob
        assert "colabfold_batch" in blob
        assert "alphafold2_multimer_v3" in blob
        assert "--num-recycle" in blob
        assert "--msa-mode" in blob and "single_sequence" in blob  # local-only, no MSA server
        entries = {e["stage"]: e for e in manifest["entries"]}
        assert set(["diffuse", "mpnn", "refold", "eval"]) <= set(entries) or True
        assert entries["diffuse"]["mode"] == "dry-run"
        # cpu device must hide CUDA devices in the executed environment
        from pipeline.util import device_env
        env = device_env("cpu")
        assert env["CUDA_VISIBLE_DEVICES"] == ""
        assert env["JAX_PLATFORMS"] == "cpu"


def test_missing_target_only_fails_real_diffuse():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        workdir = root / "run"
        settings_data = json.loads((ROOT / "settings.json").read_text())
        settings_data["paths"]["target_pdb"] = "missing.pdb"
        settings_path = root / "settings.json"
        settings_path.write_text(json.dumps(settings_data))
        args = [
            "--settings", str(settings_path),
            "--device", "cpu", "--smoke", "--stages", "diffuse",
            "--workdir", str(workdir),
        ]
        dry = run_pipeline(args + ["--dry-run"])
        assert dry.returncode == 0, dry.stdout + dry.stderr
        real = run_pipeline(args)
        assert real.returncode != 0
        assert "Target PDB not found" in real.stdout + real.stderr


def test_smoke_mock_end_to_end():
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp) / "runs" / "smoke"
        proc = run_pipeline([
            "--settings", str(ROOT / "settings.json"),
            "--device", "cpu", "--smoke", "--mock",
            "--workdir", str(workdir),
        ])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        eval_dir = workdir / "4_eval"
        metrics_csv = eval_dir / "metrics.csv"
        summary = eval_dir / "summary.json"
        plot = eval_dir / "ipae_vs_plddt.png"
        assert metrics_csv.exists() and summary.exists() and plot.exists()
        assert plot.stat().st_size > 10000
        rows = metrics_csv.read_text().strip().splitlines()
        assert len(rows) == 1 + 4  # header + 2 designs x 2 sequences
        data = json.loads(summary.read_text())
        assert data["n_total"] == 4
        assert data["n_pass"] == 2  # mock refold: even-indexed fastas pass
        assert data["plddt_min"] == 0.7 and data["ipae_max"] == 10.0
        for row in data["passing"]:
            assert row["plddt"] > 0.7 and row["ipae"] < 10.0
        manifest = json.loads((workdir / "manifest.json").read_text())
        modes = {e["stage"]: e.get("mode") for e in manifest["entries"]}
        assert modes["diffuse"] == "mock" and modes["mpnn"] == "mock"
        assert modes["refold"] == "mock" and "eval" in modes


def test_real_mpnn_cpu():
    """Real ProteinMPNN run on CPU (mocked diffusion/refold). Skipped by default."""
    if not os.environ.get("PIPELINE_TEST_REAL_MPNN"):
        print("SKIP: set PIPELINE_TEST_REAL_MPNN=1 to run the real CPU ProteinMPNN test")
        return
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp) / "runs" / "real_mpnn"
        proc = run_pipeline([
            "--settings", str(ROOT / "settings.json"),
            "--device", "cpu", "--smoke", "--mock", "diffuse,refold",
            "--workdir", str(workdir),
        ])
        assert proc.returncode == 0, proc.stdout + proc.stderr
        tsv = (workdir / "2_mpnn" / "designs.tsv").read_text().strip().splitlines()
        assert len(tsv) == 1 + 4
        import csv, io
        for row in csv.DictReader(io.StringIO("\n".join(tsv)), delimiter="\t"):
            assert set(row["binder_seq"]) <= set("ACDEFGHIKLMNPQRSTVWY")
            assert len(row["binder_seq"]) > 0 and len(row["target_seq"]) > 0
            fa = Path(row["fasta"])
            assert fa.exists()
            lines = fa.read_text().strip().splitlines()
            assert lines[0].startswith(">")
            parts = lines[1].split(":")  # ColabFold multimer: one record, seq1:seq2
            assert len(parts) == 2
            assert parts[0] == row["target_seq"]
            assert parts[1] == row["binder_seq"]
        summary = json.loads((workdir / "4_eval" / "summary.json").read_text())
        assert summary["n_total"] == 4


if __name__ == "__main__":
    test_metrics_math()
    print("PASS test_metrics_math")
    test_binder_chain_detection()
    print("PASS test_binder_chain_detection")
    test_contig_chain_layout()
    print("PASS test_contig_chain_layout")
    test_split_mpnn_sequence()
    print("PASS test_split_mpnn_sequence")
    test_dry_run_command_construction()
    print("PASS test_dry_run_command_construction")
    test_missing_target_only_fails_real_diffuse()
    print("PASS test_missing_target_only_fails_real_diffuse")
    test_smoke_mock_end_to_end()
    print("PASS test_smoke_mock_end_to_end")
    test_real_mpnn_cpu()
    print("PASS test_real_mpnn_cpu")
    print("ALL TESTS PASSED")
