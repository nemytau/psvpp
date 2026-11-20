#!/usr/bin/env python3
"""Training instances that match the test design, for Experiment 12 (2026-11-12).

Experiments 8-11 trained on 65 instances per size: 13 configurations x 5 replicates, one factor varied at a time (3 base configs, 5 demand /
visit-frequency levels, 5 time-window levels). The test sets are a full factorial grid (5 time-window densities x 5 demand levels x 2 replicates,
installation counts spread over the tier's range) and reach busier instances than training ever saw (test instances above the largest training
instance in visits: small 9/50, medium 15/50, large 2/50).

This builds a data root whose
  * "train" split = Experiment 11's 65 instances per size (byte-identical, same names) + `--draws` fresh draws of the test grid
    (`generate_test_set_v2.py --seed-base <draw seed>`, 50 per size per draw, named <size>_train_g<k>_tw<TTT>_df<D>_<RR>),
  * "test" split = Experiment 11's test instances (byte-identical copy, so Experiment 11's frozen references apply: they are keyed by the
    instance name and the evaluation seed, not by the path),
and checks that no instance of the new draws equals any instance of Experiment 11's train or test split or of the validation set, that the seeds
are disjoint from the test (880000+) and the validation (990000+) seeds, and that the vessels carry the new fuel rates. Then writes
TRAIN_GRID_MANIFEST.json. The validation set (data/exp12_validation) can be given the same train split with `--validation-root`.

    python scripts/generate_train_grid.py [--root data/exp12] [--draws 770000,660000] [--validation-root data/exp12_validation]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SIZES = ("small", "medium", "large")
EXP11 = REPO / "data" / "exp11"


def instance_hash(directory: Path) -> str:
    h = hashlib.sha256()
    for name in ("installations.csv", "vessels.csv"):
        h.update((directory / name).read_bytes())
    return h.hexdigest()


def split_hash(processed: Path, size: str, split: str) -> dict:
    dirs = sorted(d for d in (processed / size / split).iterdir() if d.is_dir())
    h = hashlib.sha256()
    for f in (f for d in dirs for f in sorted(d.glob("*.csv"))):
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return {"instances": len(dirs), "sha256_of_all_csv": h.hexdigest()}


def seed_of(directory: Path) -> int:
    return int(yaml.safe_load((directory / "meta.yaml").read_text())["seed"])


def prepare(root: Path) -> None:
    code = ("from rl.dataset_manager import GeneratedDatasetManager as M\n"
            "m = M()\n"
            f"for s in {SIZES!r}:\n"
            "    p = m.prepare_size(s)\n"
            "    print(s, len(p['train']), len(p['test']))\n")
    env = dict(os.environ, PYTHONPATH=str(REPO), PSVPP_GENERATED_ROOT=str(root / "generated"), PSVPP_PROCESSED_ROOT=str(root / "processed" / "alns"))
    print(subprocess.run([sys.executable, "-c", code], cwd=REPO, env=env, check=True, capture_output=True, text=True).stdout.strip())


def build(root: Path, draws: list[int]) -> None:
    generated = root / "generated"
    for size in SIZES:
        for split in ("train", "test"):
            shutil.copytree(EXP11 / "generated" / size / split, generated / size / split)
    shutil.copy2(EXP11 / "generated" / "test_set_v2_design.csv", generated / "test_set_v2_design.csv")
    for k, seed_base in enumerate(draws, start=1):
        tmp = root / f"_draw{k}"
        cmd = [sys.executable, "scripts/generate_test_set_v2.py", "--output-root", str(tmp), "--seed-base", str(seed_base)]
        print("running:", " ".join(cmd[1:]))
        subprocess.run(cmd, cwd=REPO, env=dict(os.environ, PYTHONPATH=str(REPO)), check=True, stdout=subprocess.DEVNULL)
        shutil.copy2(tmp / "test_set_v2_design.csv", generated / f"train_grid_design_g{k}.csv")
        for size in SIZES:
            for source in sorted(d for d in (tmp / size / "test").iterdir() if d.is_dir()):
                name = source.name.replace(f"{size}_test_", f"{size}_train_g{k}_")
                target = generated / size / "train" / name
                if target.exists():
                    raise SystemExit(f"{target} already exists")
                shutil.copytree(source, target)
                meta = yaml.safe_load((target / "meta.yaml").read_text())
                meta.update(split="train", config=meta["config"].replace("_TEST_", f"_TRAINGRID{k}_"), grid_draw=k, seed_base=seed_base)
                (target / "meta.yaml").write_text(yaml.safe_dump(meta, sort_keys=False))
        shutil.rmtree(tmp)
    prepare(root)


def verify(root: Path, draws: list[int], validation_root: Path | None) -> dict:
    processed = root / "processed" / "alns"
    exp11 = EXP11 / "processed" / "alns"
    validation = validation_root / "processed" / "alns" if validation_root else None
    manifest = {"draws_seed_base": draws, "root": str(root), "sizes": {}}
    problems = []
    for size in SIZES:
        train = {d.name: d for d in (processed / size / "train").iterdir() if d.is_dir()}
        old_train = {d.name for d in (exp11 / size / "train").iterdir() if d.is_dir()}
        new_names = sorted(set(train) - old_train)
        old_hash = {instance_hash(exp11 / size / "train" / n): n for n in old_train}
        test_hash = {instance_hash(d): d.name for d in (exp11 / size / "test").iterdir() if d.is_dir()}
        val_hash = {instance_hash(d): d.name for d in (validation / size / "test").iterdir() if d.is_dir()} if validation and (validation / size / "test").exists() else {}
        new_hash = [instance_hash(train[n]) for n in new_names]
        entry = {
            "train": split_hash(processed, size, "train"),
            "test": split_hash(processed, size, "test"),
            "train_old_instances": len(old_train),
            "train_new_instances": len(new_names),
            "old_train_unchanged": all(instance_hash(train[n]) == instance_hash(exp11 / size / "train" / n) for n in old_train),
            "test_identical_to_exp11": split_hash(processed, size, "test") == split_hash(exp11, size, "test"),
            "new_equal_to_old_train": sum(h in old_hash for h in new_hash),
            "new_equal_to_test": sum(h in test_hash for h in new_hash),
            "new_equal_to_validation_test": sum(h in val_hash for h in new_hash),
            "new_duplicates_among_themselves": len(new_hash) - len(set(new_hash)),
        }
        seeds_new = {seed_of(root / "generated" / size / "train" / n) for n in new_names}
        seeds_test = {seed_of(EXP11 / "generated" / size / "test" / n) for n in test_hash.values()}
        entry["seeds_new_disjoint_from_test"] = not (seeds_new & seeds_test)
        rates = set()
        for n in new_names:
            for row in csv.DictReader(open(train[n] / "vessels.csv", newline="")):
                rates.add((row["fcs"], row["fcw"]))
        entry["new_vessel_rates_fcs_fcw"] = sorted(rates)
        visits = lambda d: sum(int(r["visit_frequency"]) for r in csv.DictReader(open(d / "installations.csv", newline="")))
        tr_max = max(visits(train[n]) for n in train)
        te = [visits(d) for d in (processed / size / "test").iterdir() if d.is_dir()]
        entry["train_visits_max"] = tr_max
        entry["test_instances_above_train_max_visits"] = sum(v > tr_max for v in te)
        for key in ("new_equal_to_old_train", "new_equal_to_test", "new_equal_to_validation_test", "new_duplicates_among_themselves"):
            if entry[key]:
                problems.append(f"{size}: {key} = {entry[key]}")
        for key in ("old_train_unchanged", "test_identical_to_exp11", "seeds_new_disjoint_from_test"):
            if not entry[key]:
                problems.append(f"{size}: {key} is False")
        if entry["new_vessel_rates_fcs_fcw"] != [("0.575", "0.22")]:
            problems.append(f"{size}: vessel rates {entry['new_vessel_rates_fcs_fcw']}")
        manifest["sizes"][size] = entry
    manifest["problems"] = problems
    (root / "TRAIN_GRID_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def extend_validation(root: Path, validation_root: Path) -> None:
    """Give the validation root the same train split (Experiment 11's 65 + the new draws); its test split (a fresh draw) is untouched."""
    for size in SIZES:
        for kind in ("generated", "processed/alns"):
            source_train = (root / kind / size / "train")
            target_train = validation_root / kind / size / "train"
            for directory in sorted(d for d in source_train.iterdir() if d.is_dir()):
                target = target_train / directory.name
                if target.exists():
                    if instance_hash(target) != instance_hash(directory):
                        raise SystemExit(f"{target} exists and differs")
                    continue
                shutil.copytree(directory, target)
    (validation_root / "TRAIN_GRID_NOTE.txt").write_text(
        f"The train split of this root was extended on the same day with the instances of {root} (Experiment 11's 65 + the new draws of the test grid); "
        "VALIDATION_MANIFEST.json describes the original train split (equal to Experiment 11's) and its test split, which is unchanged.\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=REPO / "data" / "exp12")
    parser.add_argument("--draws", default="770000,660000", help="seed bases of the fresh draws of the test grid (50 instances per size each)")
    parser.add_argument("--validation-root", type=Path, default=REPO / "data" / "exp12_validation")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--extend-validation", action="store_true", help="also give --validation-root the same train split (after verifying)")
    args = parser.parse_args()
    draws = [int(x) for x in args.draws.split(",") if x]
    if not args.verify_only:
        if args.root.exists() and any(args.root.iterdir()):
            raise SystemExit(f"{args.root} exists and is not empty")
        args.root.mkdir(parents=True, exist_ok=True)
        build(args.root, draws)
    manifest = verify(args.root, draws, args.validation_root if args.validation_root.exists() else None)
    for size, e in manifest["sizes"].items():
        print(f"{size:7s} train {e['train']['instances']} (old {e['train_old_instances']} + new {e['train_new_instances']}), test {e['test']['instances']} "
              f"identical to Exp 11: {e['test_identical_to_exp11']}; max visits train {e['train_visits_max']}, test instances above it: {e['test_instances_above_train_max_visits']}/50")
    print("PROBLEMS:" if manifest["problems"] else "no problems found", *manifest["problems"], sep="\n  " if manifest["problems"] else " ")
    if manifest["problems"]:
        sys.exit(1)
    if args.extend_validation:
        extend_validation(args.root, args.validation_root)
        for size in SIZES:
            print(f"validation root {size}: train {len(list((args.validation_root / 'processed' / 'alns' / size / 'train').iterdir()))}, "
                  f"test {len(list((args.validation_root / 'processed' / 'alns' / size / 'test').iterdir()))}")


if __name__ == "__main__":
    main()
