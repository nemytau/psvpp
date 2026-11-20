#!/usr/bin/env python3
"""Which improvement sequences do the learned Experiment 12 policies play? (written 2026-11-13)

Reads the operator logs of the evaluation shards (logs/exp12__<arm>__...__sh*, logs/exp12x__...): every decision of the policy (one destroy row, 0-6 improvement rows) of the
logged restarts (20 per instance on small and medium; fewer on large). The sequence of a decision is the list of improvement operators of that iteration.

    python scripts/analyze_exp12_sequences.py [--arm v2] [--sizes small,medium,large] [--out output/exp12_analysis]

Tables: mix of sequences per size and seed; mix by phase of the restart (iterations 1-100, 101-200, 201-300); mix by time-window level and demand level of the instance;
persistence (probability that a decision repeats the previous one, against what independent draws from the same mix would give: the state feeds the previous improvement
and the last reward back in); CPU time per sequence. Unit of every share: the logged decisions of the policy (descriptive, not a performance comparison).
"""
from __future__ import annotations

import argparse
import collections
import glob
import re
from pathlib import Path

import statistics
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp12 as A  # noqa: E402  (result loading and the denominator of the main report)

REPO = Path(__file__).resolve().parents[1]
ABB = {"voyage_number_reduction_v1": "vnr", "fleet_and_cost_reduction_kisialiou_v1": "fcr", "deep_relocation_v10": "reloc", "deep_swap_v10": "swap"}
PREFIX = {"v2": "alns_score_time_v2", "g1": "gain_time_v1"}
SEEDS = {"v2": {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)}, "g1": {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)}}
NAME = re.compile(r"_test_tw(\d{3})_df(\d)_(\d{2})$")
COLS = ["restart_id", "iteration", "operator_type", "operator_name", "elapsed_ms"]


def decisions_of(path: Path) -> pd.DataFrame:
    """One row per decision: restart, iteration, sequence (e.g. 'vnr>fcr', 'none'), elapsed_ms of the step."""
    df = pd.read_csv(path, usecols=COLS, low_memory=False)
    df = df[df["iteration"] > 0]
    dest = df[df["operator_type"] == "destroy"][["restart_id", "iteration", "elapsed_ms"]].reset_index(drop=True)
    imp = df[df["operator_type"] == "improvement"][["restart_id", "iteration", "operator_name"]].copy()
    imp["op"] = imp["operator_name"].map(ABB).fillna(imp["operator_name"])
    seq = imp.groupby(["restart_id", "iteration"], sort=False)["op"].agg(">".join).rename("seq").reset_index()
    out = dest.merge(seq, on=["restart_id", "iteration"], how="left")
    out["seq"] = out["seq"].fillna("none")
    return out


def load_job(size: str, arm: str, seed: int) -> pd.DataFrame | None:
    frames = []
    pats = [f"exp12__{arm}__{PREFIX[arm]}__{size}__s{seed}__sh*", f"exp12x__{arm}__{PREFIX[arm]}__{size}__s{seed}__sh*"]
    for pat in pats:
        for d in sorted(glob.glob(str(REPO / "logs" / pat))):
            for f in sorted(glob.glob(d + "/operator_usage_rl_improvement_mvp__*.csv")):
                m = re.search(r"__(" + size + r"_test_[a-z0-9_]+)__seed", f)
                name = m.group(1)
                t = decisions_of(Path(f))
                t["dataset"] = name
                frames.append(t)
    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    out["seed"] = seed
    return out


def seed_ratios(size: str, arm: str):
    """Per seed: (mean ratio to the denominator of analyze_exp12.py, datasets at the minimum fleet), same denominator as the main report."""
    out = REPO / "output"
    runs, ref = {}, None
    for seed in A.SEEDS[arm][size]:
        parts = A.merged(A.job_dirs(out, "arm", size, seed, arm))
        if parts is None:
            continue
        ref = ref or parts
        runs[f"s{seed}"] = parts["rl_improvement_mvp"]
    ctl = A.merged(A.job_dirs(out, "control", size, 42, None))
    allm = {"K": ref["kisialiou"], "A": ref["baseline"], **runs}
    if ctl is not None:
        allm["C"] = ctl["rl_improvement_mvp"]
    names = sorted(set.intersection(*[set(v) for v in allm.values()]))
    best = {n: min(allm[m][n]["cost"] for m in allm) for n in names}
    bf = {n: min(allm[m][n]["fleet"] for m in allm) for n in names}
    return {m: (statistics.mean(allm[m][n]["cost"] / best[n] for n in names), sum(allm[m][n]["fleet"] == bf[n] for n in names), len(names)) for m in runs}


def pct(x):
    return f"{x:.3f}"


def md(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", default="v2")
    ap.add_argument("--sizes", default="small,medium,large")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    report = [f"# Sequences played by the {args.arm} policies (sampled actions), from the operator logs of the evaluation runs", ""]
    for size in args.sizes.split(","):
        jobs = {}
        for seed in SEEDS[args.arm][size]:
            t = load_job(size, args.arm, seed)
            if t is not None:
                jobs[seed] = t
        if not jobs:
            continue
        allt = pd.concat(jobs.values(), ignore_index=True)
        nrest = allt.groupby(["seed", "dataset"])["restart_id"].nunique()
        report.append(f"\n## {size}: {len(jobs)} seeds, {allt['dataset'].nunique()} instances, restarts logged per instance {nrest.min()}-{nrest.max()}, {len(allt):,} decisions\n")
        order = allt["seq"].value_counts().index.tolist()
        top = order[:9]
        # 1. mix per seed
        rows = []
        for seed, t in jobs.items():
            vc = t["seq"].value_counts(normalize=True)
            rows.append([f"s{seed}"] + [pct(vc.get(s, 0.0)) for s in top] + [pct(vc.drop(top, errors="ignore").sum())])
        vc = allt["seq"].value_counts(normalize=True)
        rows.append(["all"] + [pct(vc.get(s, 0.0)) for s in top] + [pct(vc.drop(top, errors="ignore").sum())])
        report.append("### Share of decisions per sequence, by seed\n")
        report.append(md(["seed"] + top + ["others"], rows))
        # 2. phase of the restart
        allt["phase"] = pd.cut(allt["iteration"], [0, 100, 200, 300], labels=["1-100", "101-200", "201-300"])
        rows = []
        for ph, g in allt.groupby("phase", observed=True):
            vc = g["seq"].value_counts(normalize=True)
            rows.append([ph] + [pct(vc.get(s, 0.0)) for s in top])
        report.append("\n### Share per phase of the restart (all seeds)\n")
        report.append(md(["iterations"] + top, rows))
        # 3. instance features
        allt["tw"] = allt["dataset"].map(lambda n: NAME.search(n).group(1) if NAME.search(n) else "?")
        allt["df"] = allt["dataset"].map(lambda n: "df" + NAME.search(n).group(2) if NAME.search(n) else "?")
        for key, label in (("tw", "time-window level (tw000 = none ... tw100 = every installation)"), ("df", "demand level (df1 = small and frequent ... df5 = large and rare)")):
            rows = []
            for lv, g in allt.groupby(key):
                vc = g["seq"].value_counts(normalize=True)
                rows.append([lv] + [pct(vc.get(s, 0.0)) for s in top])
            report.append(f"\n### Share by {label} (all seeds)\n")
            report.append(md([key] + top, rows))
        # 4. persistence
        pers = []
        for (seed, ds), g in allt.groupby(["seed", "dataset"]):
            same = []
            for _, r in g.groupby("restart_id"):
                s = r.sort_values("iteration")["seq"].to_numpy()
                same.append((s[1:] == s[:-1]).mean())
            p = g["seq"].value_counts(normalize=True).to_numpy()
            pers.append((np.mean(same), float((p ** 2).sum())))
        pers = np.array(pers)
        report.append(f"\n### Persistence: probability that a decision repeats the previous one: observed {pers[:,0].mean():.3f}; independent draws from the same mix would give {pers[:,1].mean():.3f} "
                      f"(mean over seed x instance).\n")
        # 4b. seed profile: how each seed plays and how it performs (same denominator as the main report)
        sr = seed_ratios(size, args.arm)
        rows = []
        for seed, t in jobs.items():
            free = (t["elapsed_ms"] < 0.05).mean()
            heavy = t["seq"].str.contains("reloc|swap")
            mean_ms = t["elapsed_ms"].mean()
            r = sr.get(f"s{seed}")
            rows.append([f"s{seed}", pct(r[0]) if r else "", f"{r[1]}/{r[2]}" if r else "", pct(free), pct(heavy.mean()), f"{mean_ms:.2f}"])
        report.append("\n### Seed profile: play versus performance (descriptive; 3 to 5 seeds cannot establish a relation)\n")
        report.append(md(["seed", "mean ratio (main report's denominator)", "min fleet", "share of free decisions (step < 0.05 ms)", "share of decisions with reloc or swap", "mean step time (ms)"], rows))
        # 5. CPU per sequence
        g = allt.groupby("seq").agg(n=("seq", "size"), ms=("elapsed_ms", "mean"), tot=("elapsed_ms", "sum"))
        g["share_dec"] = g["n"] / g["n"].sum()
        g["share_time"] = g["tot"] / g["tot"].sum()
        g = g.sort_values("n", ascending=False).head(9)
        report.append("\n### Step time per sequence (elapsed_ms of the policy step, sampled decisions of all seeds)\n")
        report.append(md(["sequence", "share of decisions", "mean ms", "share of step time"], [[s, pct(r.share_dec), f"{r.ms:.2f}", pct(r.share_time)] for s, r in g.iterrows()]))
    text = "\n".join(report)
    (args.out / "report_sequences.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
