#!/usr/bin/env python3
"""Freeze the Paper 1 result (triple arm vs Kisialiou / adaptive / library arms; written 2026-11-20).

The results live on the SSD (output/ is a symlink), not in git. This script pins them:
  --write   records SHA-256 of every result file the analysis reads (found by running scripts/analyze_exp12_triple.py's loader with read_results instrumented),
            of the 13 trained triple policies (+ their run manifests) and copies the final report and the per-dataset ratio table into docs/paper1_frozen/
  --check   recomputes the hashes and compares them with docs/paper1_frozen/*.sha256 (exit code 1 on any difference or missing file)

    python scripts/freeze_paper1_results.py --write
    python scripts/freeze_paper1_results.py --check
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.metadata as md
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp12 as A  # noqa: E402
import analyze_exp12_triple as T  # noqa: E402

REPO = A.REPO
FROZEN = REPO / "docs" / "paper1_frozen"
EXTRA_FILES = ("results.csv", "restart_results.csv", "summary.json", "run_manifest.json")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    return str(Path(path).relative_to(REPO)) if Path(path).is_absolute() else str(path)


def input_files(output: Path) -> list[Path]:
    """Result files the triple analysis reads: run the loader with A.read_results recording its directories."""
    seen: list[Path] = []
    orig = A.read_results

    def recording(directory):
        seen.append(Path(directory))
        return orig(directory)

    A.read_results = recording
    try:
        T.build(output)
        for size in T.SIZES:      # restart counts (search effort, section 3 of the report) read restart_results.csv of the triple and g1 library jobs
            for s in T.TRIPLE_SEEDS[size]:
                seen += T.tri_dirs(output, size, s) + A.job_dirs(output, "arm", size, s, "g1")
    finally:
        A.read_results = orig
    files = []
    for d in sorted(set(seen)):
        for name in EXTRA_FILES:
            if (d / name).is_file():
                files.append(d / name)
    return files


def model_files(output: Path) -> list[Path]:
    files = []
    for d in sorted(output.glob("exp12t__g1__gain_time_v1__*__train")):
        for p in (d / "model" / "ppo_rl_improvement_mvp.zip", d / "run_manifest.json", d / "run_command.txt"):
            if p.is_file():
                files.append(p)
    return files


def manifest_lines(files: list[Path]) -> list[str]:
    return [f"{sha256(p)}  {rel(p)}" for p in sorted(files)]


def write(output: Path):
    FROZEN.mkdir(parents=True, exist_ok=True)
    inputs = input_files(output)
    models = model_files(output)
    (FROZEN / "inputs.sha256").write_text("\n".join(manifest_lines(inputs)) + "\n")
    (FROZEN / "models.sha256").write_text("\n".join(manifest_lines(models)) + "\n")
    src = REPO / "output" / "exp12_analysis" / "triple"
    for name in ("report_triple.md", "ratio_table_per_dataset_new_master.csv"):
        shutil.copy2(src / name, FROZEN / name)
    pk = []
    for p in ("numpy", "pandas", "torch", "stable-baselines3", "gymnasium"):
        try:
            pk.append(f"{p} {md.version(p)}")
        except Exception:
            pk.append(f"{p} -")
    (FROZEN / "environment.txt").write_text(
        "Analysis environment (Mac, conda py312): " + ", ".join(pk) + "\n"
        "Training/evaluation environment (Hetzner CCX33, Ubuntu 24.04, 4 pinned workers): scripts/server/setup_server.sh = torch 2.2.2 (CPU wheel), stable_baselines3 2.7.0, "
        "packages of scripts/server/requirements-server.txt, Rust extension built with `maturin develop --release`.\n"
        "Every trained model and every evaluation also carries its own run_manifest.json (command, git state, runtime) under output/.\n")
    print(f"wrote {len(inputs)} input hashes, {len(models)} model/manifest hashes and the frozen report into {rel(FROZEN)}")


def check():
    bad = 0
    for name in ("inputs.sha256", "models.sha256"):
        for line in (FROZEN / name).read_text().splitlines():
            digest, path = line.split("  ", 1)
            p = REPO / path
            if not p.is_file():
                print(f"MISSING {path}")
                bad += 1
            elif sha256(p) != digest:
                print(f"CHANGED {path}")
                bad += 1
    print("all frozen files match" if not bad else f"{bad} problem(s)")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--write", action="store_true")
    g.add_argument("--check", action="store_true")
    ap.add_argument("--output-dir", type=Path, default=REPO / "output")
    args = ap.parse_args()
    if args.write:
        write(args.output_dir)
    else:
        sys.exit(check())


if __name__ == "__main__":
    main()
