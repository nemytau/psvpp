#!/usr/bin/env python3
"""Datasets of the final experiment: the Experiment 12 instances with the heterogeneous fleet of py_alns/fleet.py.

Installations, demands, visit frequencies, time windows and the base are copied unchanged (same files), so the
only difference to Experiment 12 is the fleet. Each instance's fleet is 50 % larger than the one it had.

    python scripts/generate_exp13_datasets.py [--source data/exp12] [--target data/exp13]
"""

from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from py_alns.fleet import CLASSES, VESSEL_COLUMNS, vessel_rows  # noqa: E402

SIZES = ("small", "medium", "large")
SPLITS = ("train", "test")


def git_state() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "status_porcelain": run("status", "--porcelain").splitlines()}


def write_instance(source: Path, target: Path) -> int:
    with (source / "vessels.csv").open() as handle:
        previous = list(csv.DictReader(handle))
    target.mkdir(parents=True, exist_ok=True)
    for name in ("installations.csv", "base.csv", "meta.yaml"):
        if (source / name).exists():
            shutil.copyfile(source / name, target / name)
    rows = vessel_rows(len(previous))
    with (target / "vessels.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=VESSEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, default=REPO / "data" / "exp12")
    parser.add_argument("--target", type=Path, default=REPO / "data" / "exp13")
    args = parser.parse_args()
    manifest = {"created_at": datetime.datetime.now().isoformat(), "source": str(args.source), "fleet_classes": CLASSES,
                "git": git_state(), "sizes": {}}
    digest = hashlib.sha256()
    for layer in ("processed/alns", "generated"):
        for size in SIZES:
            for split in SPLITS:
                source_root = args.source / layer / size / split
                if not source_root.exists():
                    continue
                fleets = set()
                instances = sorted(p for p in source_root.iterdir() if (p / "vessels.csv").exists())
                for instance in instances:
                    target = args.target / layer / size / split / instance.name
                    fleets.add(write_instance(instance, target))
                    if layer == "processed/alns":
                        for name in ("installations.csv", "base.csv", "vessels.csv"):
                            digest.update((target / name).read_bytes())
                if layer == "processed/alns":
                    manifest["sizes"].setdefault(size, {})[split] = {"instances": len(instances), "fleet_sizes": sorted(fleets)}
                    print(f"{size:6s} {split:5s}: {len(instances)} instances, fleet sizes {sorted(fleets)}")
    design = args.source / "generated" / "test_set_v2_design.csv"
    if design.exists():   # the queue reads it; the design (factors per instance) is unchanged
        shutil.copyfile(design, args.target / "generated" / "test_set_v2_design.csv")
    manifest["processed_sha256"] = digest.hexdigest()
    (args.target / "DATA_MANIFEST.json").write_text(json.dumps(manifest, indent=2))
    print("written:", args.target)


if __name__ == "__main__":
    main()
