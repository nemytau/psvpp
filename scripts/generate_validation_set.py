#!/usr/bin/env python3
"""Validation instances for developing Experiment 12 (2026-11-11): same design and cost model as the Experiment 11 data, different instances.

Reward weights, the number of training steps and similar settings must not be tuned on the 150 test instances. This writes a data root whose
"train" split is Experiment 11's (same seeds, byte-identical) and whose "test" split is a fresh draw of the same 50-per-size design
(`generate_test_set_v2.py --seed-base 990000`), so that a development run trains on the usual instances and is judged on instances no one has
looked at. Point a run at it with

    PSVPP_GENERATED_ROOT=data/exp12_validation/generated PSVPP_PROCESSED_ROOT=data/exp12_validation/processed/alns python scripts/...

and write VALIDATION_MANIFEST.json (instance counts and SHA-256 of every split, and whether train equals Experiment 11's and test differs).

    python scripts/generate_validation_set.py [--root data/exp12_validation] [--seed-base 990000]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SIZES = ("small", "medium", "large")


def split_hash(processed: Path, size: str, split: str) -> dict:
    dirs = sorted(d for d in (processed / size / split).iterdir() if d.is_dir())
    h = hashlib.sha256()
    for f in (f for d in dirs for f in sorted(d.glob("*.csv"))):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return {"instances": len(dirs), "sha256_of_all_csv": h.hexdigest()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO / "data" / "exp12_validation")
    parser.add_argument("--seed-base", type=int, default=990_000)
    args = parser.parse_args()
    generated, processed = args.root / "generated", args.root / "processed" / "alns"
    generated.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=str(REPO), PSVPP_GENERATED_ROOT=str(generated), PSVPP_PROCESSED_ROOT=str(processed))
    for cmd in (
        [sys.executable, "scripts/generate_datasets.py", "--samples", "5", "--sizes", *SIZES, "--only-split", "train", "--output-root", str(generated)],
        [sys.executable, "scripts/generate_test_set_v2.py", "--output-root", str(generated), "--seed-base", str(args.seed_base)],
    ):
        print("running:", " ".join(cmd[1:]))
        subprocess.run(cmd, cwd=REPO, env=env, check=True, stdout=subprocess.DEVNULL)
    code = ("from rl.dataset_manager import GeneratedDatasetManager as M\n"
            "m = M()\n"
            f"for s in {SIZES!r}:\n"
            "    p = m.prepare_size(s)\n"
            "    print(s, len(p['train']), len(p['test']))\n")
    print(subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, check=True, capture_output=True, text=True).stdout.strip())

    manifest = {"seed_base": args.seed_base, "root": str(args.root), "sizes": {}}
    exp11 = REPO / "data" / "exp11" / "processed" / "alns"
    for size in SIZES:
        entry = {split: split_hash(processed, size, split) for split in ("train", "test")}
        if exp11.exists():
            ref = {split: split_hash(exp11, size, split) for split in ("train", "test")}
            entry["train_equals_exp11"] = entry["train"] == ref["train"]
            entry["test_differs_from_exp11"] = entry["test"]["sha256_of_all_csv"] != ref["test"]["sha256_of_all_csv"]
        manifest["sizes"][size] = entry
    (args.root / "VALIDATION_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    for size, entry in manifest["sizes"].items():
        print(f"{size:7s} train {entry['train']['instances']} test {entry['test']['instances']}"
              + (f"  train identical to Exp 11: {entry['train_equals_exp11']}  test differs from Exp 11's: {entry['test_differs_from_exp11']}" if "train_equals_exp11" in entry else ""))


if __name__ == "__main__":
    main()
