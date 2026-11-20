#!/usr/bin/env python3
"""Analyses of the 2026-11-13 server chain (written 2026-11-16): master table, pilot (10-restart budget), Exp 11 sampled re-evaluation, controlled action-space comparison.

Unit of analysis = the DATASET (final best cost of the whole consecutive search; restarts are parts of one search).
Ratio tables (1.0000 = best) use ONE denominator everywhere: the cheapest final cost on that dataset of ANY run of ANY method of the 5-restart protocol that this script loads
(Kisialiou and adaptive with evaluation seeds 42/43/44, the fixed fcr>reloc control, Exp 12 library arms v2 and g1 with every seed, the op_triple_v2 runs under the Exp 12 package,
Experiment 11's models evaluated with greedy and with sampled actions, Experiment 11's two fixed controls). Paired comparisons name their own pair (geometric mean of cost A / cost B per dataset).
The pilot uses a doubled budget (10 restarts) and therefore has its own denominator, named in its tables.

    python scripts/analyze_exp12_chain.py [--which master,pilot,exp11s,triple] [--out output/exp12_analysis/chain]
"""
from __future__ import annotations

import argparse
import collections
import glob
import math
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp12 as A  # noqa: E402

REPO = A.REPO
EPS = A.EPS
SIZES = ("small", "medium", "large")
TRIPLE_SEEDS = (42, 43, 44)
BASE_SEEDS = (43, 44)
NAN = float("nan")


# ----------------------------------------------------------------------------- loading
def rl(parts):
    return parts["rl_improvement_mvp"]


def load_runs(output: Path, size: str):
    """label -> dataset -> rec for every run of the 5-restart protocol; plus a dict of group memberships for seed-means."""
    runs: dict[str, dict] = {}
    groups: dict[str, list[str]] = {}
    ref = None
    for arm in ("v2", "g1"):
        for seed in A.SEEDS[arm][size]:
            parts = A.merged(A.job_dirs(output, "arm", size, seed, arm))
            if parts is None:
                continue
            runs[f"{arm} s{seed}"] = rl(parts)
            groups.setdefault(f"{arm} library", []).append(f"{arm} s{seed}")
            ref = ref or parts
    ctl = A.merged(A.job_dirs(output, "control", size, 42, None))
    if ref is None:
        return {}, {}
    runs = {"Kisialiou": ref["kisialiou"], "Adaptive (no chain)": ref["baseline"], **runs}
    groups["Kisialiou"] = ["Kisialiou"]
    groups["Adaptive (no chain)"] = ["Adaptive (no chain)"]
    for sd in BASE_SEEDS:
        parts = A.read_results(output / f"exp12r{sd}__reference__{size}")
        if parts is not None:
            runs[f"Kisialiou s{sd}"] = parts["kisialiou"]
            runs[f"Adaptive s{sd}"] = parts["baseline"]
            groups["Kisialiou"].append(f"Kisialiou s{sd}")
            groups["Adaptive (no chain)"].append(f"Adaptive s{sd}")
    if ctl is not None:
        runs["fixed fcr>reloc"] = rl(ctl)
    if size != "large":
        for seed in TRIPLE_SEEDS:
            parts = A.read_results(output / f"exp12t__g1__gain_time_v1__{size}__s{seed}")
            if parts is None:
                continue
            for mode, key in (("kisialiou", "Kisialiou"), ("baseline", "Adaptive (no chain)")):
                for n, rec in parts[mode].items():
                    if n in runs[key] and abs(runs[key][n]["cost"] - rec["cost"]) > EPS:
                        raise SystemExit(f"triple s{seed}: {mode} reference of {n} differs from the frozen one")
            runs[f"g1 triple s{seed}"] = rl(parts)
            groups.setdefault("g1 triple (op_triple_v2)", []).append(f"g1 triple s{seed}")
    # Experiment 11 models: greedy (original run) and sampled (re-evaluation, queue exp11s)
    for label, (axis, reward, seeds_by_size) in A.EXP11_ARMS.items():
        short = "E11 main" if axis == "main" else "E11 ASt"
        for sd in seeds_by_size[size]:
            for kind, prefix in (("greedy", "exp11"), ("sampled", "exp11s")):
                parts = A.read_results(output / f"{prefix}__{axis}__{reward}__{size}__s{sd}")
                if parts is None:
                    continue
                for mode, key in (("kisialiou", "Kisialiou"), ("baseline", "Adaptive (no chain)")):
                    for n, rec in parts[mode].items():
                        if n in runs[key] and abs(runs[key][n]["cost"] - rec["cost"]) > EPS:
                            raise SystemExit(f"{prefix} {axis} s{sd}: {mode} reference of {n} differs from the frozen one")
                runs[f"{short} {kind} s{sd}"] = rl(parts)
                groups.setdefault(f"{short} {kind}", []).append(f"{short} {kind} s{sd}")
    for label, key in (("E11 FCR control", "fixed_rnd_ff_fcr"), ("E11 VNR control", "fixed_rnd_ff_vnr")):
        parts = A.read_results(output / f"exp11__control__{key}__{size}__s42")
        if parts is not None:
            runs[label] = rl(parts)
    return runs, groups


def common_names(runs, labels=None):
    labels = labels or list(runs)
    return sorted(set.intersection(*[set(runs[m]) for m in labels]))


def seed_mean(runs, labels, names):
    return {n: {"cost": statistics.mean(runs[m][n]["cost"] for m in labels), "fleet": NAN, "initial": runs[labels[0]][n]["initial"]} for n in names}


# ----------------------------------------------------------------------------- statistics helpers
def paired_row(a_label, a, b_label, b, names, rng):
    d = [a[n] / b[n] for n in names]
    logs = [math.log(x) for x in d]
    lo, hi = A.bootstrap_gmean_ci(logs, rng)
    wins = sum(x < 1 - 1e-9 for x in d)
    losses = sum(x > 1 + 1e-9 for x in d)
    return [a_label, b_label, A.fmt(math.exp(statistics.mean(logs))), f"{A.fmt(lo)}..{A.fmt(hi)}", f"{wins}/{len(d)-wins-losses}/{losses}",
            A.fmt_p(A.wilcoxon_p([-x for x in logs])), A.fmt_p(A.sign_test_p(wins, losses))]


PAIR_HEADER = ["A", "B", "geometric mean cost A/B", "95% bootstrap CI (resampling datasets)", "A cheaper / equal / dearer (datasets)", "Wilcoxon p", "sign test p"]


def costs(rows, names):
    return {n: rows[n]["cost"] for n in names}


# ----------------------------------------------------------------------------- global denominator and the master table
def global_best(output: Path):
    out = {}
    for size in SIZES:
        runs, groups = load_runs(output, size)
        names = sorted(set(runs["Kisialiou"]))
        out[size] = (runs, groups, {n: min(r[n]["cost"] for r in runs.values() if n in r) for n in names},
                     {n: min(r[n]["fleet"] for r in runs.values() if n in r) for n in names})
    return out


def master(output: Path, out_dir: Path, report: list, G):
    report.append("\n# Master table: every method of the 5-restart protocol against one denominator\n")
    report.append("Denominator: on every dataset, the cheapest final cost of ANY run listed below (all seeds of every method, one run = one seed). 1.0000 = best. Unit: the dataset. "
                  "Rows 'mean of n seeds' use the mean cost of the seeds per dataset. Large = 50 test instances for the Experiment 12 and baseline runs, the 10 original ones for the Experiment 11 models and the op_triple_v2 runs "
                  "are not run on large.\n")
    order = ["Kisialiou", "Adaptive (no chain)", "fixed fcr>reloc", "v2 library", "g1 library", "g1 triple (op_triple_v2)", "E11 main greedy", "E11 main sampled", "E11 ASt greedy", "E11 ASt sampled"]
    table = {}
    for size in SIZES:
        runs, groups, best, bestfleet = G[size]
        for label in order:
            if label in groups:
                names = [n for n in sorted(set.intersection(*[set(runs[m]) for m in groups[label]]))]
                rows = seed_mean(runs, groups[label], names)
                title = f"{label} (mean of {len(groups[label])} seeds)" if len(groups[label]) > 1 else label
            elif label in runs:
                names, rows, title = sorted(runs[label]), runs[label], label
            else:
                continue
            r = [rows[n]["cost"] / best[n] for n in names]
            table.setdefault(title, {})[size] = (statistics.mean(r), len(names))
    # overall average = mean over all datasets the method covers (small + medium + large)
    lines = []
    for title, d in table.items():
        cells = []
        tot, cnt = 0.0, 0
        for size in SIZES:
            if size in d:
                cells.append(f"{A.fmt(d[size][0])} ({d[size][1]})")
                tot += d[size][0] * d[size][1]
                cnt += d[size][1]
            else:
                cells.append("")
        lines.append([title] + cells + [f"{A.fmt(tot / cnt)} ({cnt})" if len(d) == 3 else ""])
    report.append(A.md_table(["method", "small: mean ratio (datasets)", "medium", "large", "overall (only methods that cover all three sizes)"], lines))
    # Kisialiou-paper-style table: rows = datasets, columns = methods (seed-mean cost / the dataset's cheapest cost of any run), size-group averages and the overall average
    import csv
    cols = [c for c in order if any(c in G[size][1] or c in G[size][0] for size in SIZES)]
    path = out_dir / "master_table_per_dataset.csv"
    allrows = []
    with path.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["dataset"] + [c + (" (mean of seeds)" if any(len(G[size][1].get(c, [])) > 1 for size in SIZES) else "") for c in cols])
        for size in SIZES:
            runs, groups, best, bestfleet = G[size]
            rows = []
            for n in sorted(best):
                row = []
                for c in cols:
                    mem = groups.get(c) or ([c] if c in runs else [])
                    mem = [m for m in mem if n in runs[m]]
                    row.append(statistics.mean(runs[m][n]["cost"] for m in mem) / best[n] if mem and len(mem) == len(groups.get(c, mem)) else float("nan"))
                rows.append(row)
                w.writerow([n] + ["" if x != x else A.fmt(x) for x in row])
            allrows += rows
            w.writerow([f"AVERAGE {size} ({len(rows)} datasets; a column with blanks averages only the datasets it covers)"] + [("" if not [x for x in col if x == x] else A.fmt(statistics.mean([x for x in col if x == x]))) for col in zip(*rows)])
        w.writerow([f"OVERALL AVERAGE ({len(allrows)} datasets)"] + [("" if not [x for x in col if x == x] or any(x != x for x in col) else A.fmt(statistics.mean(col))) for col in zip(*allrows)])
    report.append(f"\nPer-dataset table in the Kisialiou-paper style (rows = datasets, columns = methods, size-group average rows, overall average over the methods that cover all 150 datasets): `{path.relative_to(REPO)}`\n")
    # per-run rows for the CSV
    path = out_dir / "master_table_per_run.csv"
    with path.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["size", "run", "datasets", "mean ratio", "median", "worst", "min fleet datasets"])
        for size in SIZES:
            runs, groups, best, bestfleet = G[size]
            for label, rows in runs.items():
                names = sorted(rows)
                r = [rows[n]["cost"] / best[n] for n in names]
                mf = sum(rows[n]["fleet"] == bestfleet[n] for n in names)
                w.writerow([size, label, len(names), A.fmt(statistics.mean(r)), A.fmt(statistics.median(r)), A.fmt(max(r)), mf])
    report.append(f"\nPer-run rows (every seed): `{path.relative_to(REPO)}`\n")


# ----------------------------------------------------------------------------- pilot: 10-restart budget
def pilot(output: Path, out_dir: Path, report: list, rng):
    size = "small"
    report.append("\n# Pilot: Kisialiou's reference with 10 restarts instead of 5 (small, 50 test instances; the CPU budget of every method follows the reference)\n")
    b10 = A.read_results(output / "exp12b10__reference__small")
    ctl10 = A.read_results(output / "exp12b10__control__fixed_lib_fcr_reloc__small__s42")
    runs10 = {"Kisialiou": b10["kisialiou"], "Adaptive (no chain)": b10["baseline"]}
    runs5 = {}
    ref5 = None
    for arm in ("v2", "g1"):
        for seed in (42, 43, 44):
            p10 = A.read_results(output / f"exp12b10__{arm}__{A.ARM_PREFIX[arm]}__small__s{seed}")
            p5 = A.merged(A.job_dirs(output, "arm", size, seed, arm))
            runs10[f"{arm} s{seed}"] = rl(p10)
            runs5[f"{arm} s{seed}"] = rl(p5)
            ref5 = ref5 or p5
    runs10["fixed fcr>reloc"] = rl(ctl10)
    runs5 = {"Kisialiou": ref5["kisialiou"], "Adaptive (no chain)": ref5["baseline"], **runs5}
    runs5["fixed fcr>reloc"] = rl(A.merged(A.job_dirs(output, "control", size, 42, None)))
    names = sorted(set.intersection(*[set(v) for v in list(runs10.values()) + list(runs5.values())]))
    # 1. does a 10-restart reference reproduce the frozen 5-restart one in its first 5 restarts?
    r10 = pd.read_csv(output / "exp12b10__reference__small" / "restart_results.csv", low_memory=False)
    r5 = pd.read_csv(output / "exp11__reference__small" / "restart_results.csv", low_memory=False)
    same = tot = 0
    improved = 0
    for mode in ("kisialiou", "baseline"):
        for n in names:
            a = r10[(r10["mode"] == mode) & (r10["dataset"] == n)].sort_values("restart_id")["best_cost"].to_numpy()
            b = r5[(r5["mode"] == mode) & (r5["dataset"] == n)].sort_values("restart_id")["best_cost"].to_numpy()
            k = min(5, len(b)) if mode == "kisialiou" else max(len(b) - 1, 1)   # adaptive: the last restart of a CPU-budget run is cut short, so compare all complete restarts
            tot += 1
            same += int(len(a) >= k and np.allclose(a[:k], b[:k], rtol=0, atol=1e-6))
    for n in names:
        improved += runs10["Kisialiou"][n]["cost"] < runs5["Kisialiou"][n]["cost"] - EPS
    report.append("## Reference check\n")
    report.append(f"Per-restart best costs of the first restarts of the 10-restart run equal those of the frozen 5-restart run on {same} of {tot} (dataset, method) pairs "
                  f"(Kisialiou: its first 5 restarts; adaptive: all restarts of the frozen run except its last, which a CPU budget cuts short). "
                  f"Kisialiou's final cost is never worse than the frozen one: {all(runs10['Kisialiou'][n]['cost'] <= runs5['Kisialiou'][n]['cost'] + EPS for n in names)}; "
                  f"restarts 6-10 improved it on {improved}/{len(names)} datasets. Budget: mean search CPU seconds of the 10-restart Kisialiou / the frozen one = "
                  f"{statistics.mean(runs10['Kisialiou'][n]['cpu'] / runs5['Kisialiou'][n]['cpu'] for n in names):.3f}.\n")

    def block(title, runs, extra_note=""):
        best = {n: min(r[n]["cost"] for r in runs.values()) for n in names}
        bestfleet = {n: min(r[n]["fleet"] for r in runs.values()) for n in names}
        report.append(f"\n## {title}\n")
        report.append(f"Denominator: cheapest final cost on the dataset of any of the {len(runs)} runs in this table ({', '.join(runs)}). 1.0000 = best. Unit: the dataset. {extra_note}\n")
        rows = []
        for label, d in runs.items():
            r = [d[n]["cost"] / best[n] for n in names]
            wk = sum(d[n]["cost"] < runs["Kisialiou"][n]["cost"] - EPS for n in names)
            tk = sum(abs(d[n]["cost"] - runs["Kisialiou"][n]["cost"]) <= EPS for n in names)
            rows.append([label, A.fmt(statistics.mean(r)), A.fmt(statistics.median(r)), A.fmt(max(r)), f"{wk}/{tk}/{len(names)-wk-tk}", f"{sum(d[n]['fleet'] == bestfleet[n] for n in names)}/{len(names)}"])
        for arm in ("v2", "g1"):
            mem = [f"{arm} s{s}" for s in (42, 43, 44)]
            sm = {n: statistics.mean(runs[m][n]["cost"] for m in mem) for n in names}
            r = [sm[n] / best[n] for n in names]
            wk = sum(sm[n] < runs["Kisialiou"][n]["cost"] - EPS for n in names)
            tk = sum(abs(sm[n] - runs["Kisialiou"][n]["cost"]) <= EPS for n in names)
            rows.append([f"{arm} mean of 3 seeds", A.fmt(statistics.mean(r)), A.fmt(statistics.median(r)), A.fmt(max(r)), f"{wk}/{tk}/{len(names)-wk-tk}", ""])
        report.append(A.md_table(["method", "mean ratio", "median", "worst", "W/T/L vs Kisialiou (same budget)", "min fleet"], rows))
        pr = []
        ks = {n: runs["Kisialiou"][n]["cost"] for n in names}
        for arm in ("v2", "g1"):
            mem = [f"{arm} s{s}" for s in (42, 43, 44)]
            sm = {n: statistics.mean(runs[m][n]["cost"] for m in mem) for n in names}
            pr.append(paired_row(f"{arm} mean of 3 seeds", sm, "Kisialiou", ks, names, rng))
            pr.append(paired_row(f"{arm} mean of 3 seeds", sm, "Adaptive (no chain)", costs(runs["Adaptive (no chain)"], names), names, rng))
        pr.append(paired_row("fixed fcr>reloc", costs(runs["fixed fcr>reloc"], names), "Kisialiou", ks, names, rng))
        pr.append(paired_row("Adaptive (no chain)", costs(runs["Adaptive (no chain)"], names), "Kisialiou", ks, names, rng))
        sm = {a: {n: statistics.mean(runs[f"{a} s{s}"][n]["cost"] for s in (42, 43, 44)) for n in names} for a in ("v2", "g1")}
        pr.append(paired_row("g1 mean of 3 seeds", sm["g1"], "v2 mean of 3 seeds", sm["v2"], names, rng))
        report.append("\n" + A.md_table(PAIR_HEADER, pr) + "\n")

    block("Budget 5 restarts (the frozen main protocol), same 50 datasets and only seeds 42-44 of each arm", runs5, "Kisialiou and adaptive: the single frozen run (evaluation seed 42).")
    block("Budget 10 restarts (pilot), same datasets and seeds", runs10, "Kisialiou and adaptive: one run (evaluation seed 42).")

    # 3. what more budget buys, per method
    report.append("\n## What the doubled budget buys: cost at 10 restarts / cost at 5 restarts, per dataset (seed-mean for the learned arms)\n")
    rows = []
    for label in ("Kisialiou", "Adaptive (no chain)", "fixed fcr>reloc"):
        rows.append(paired_row(f"{label} at 10", costs(runs10[label], names), f"{label} at 5", costs(runs5[label], names), names, rng))
    for arm in ("v2", "g1"):
        a10 = {n: statistics.mean(runs10[f"{arm} s{s}"][n]["cost"] for s in (42, 43, 44)) for n in names}
        a5 = {n: statistics.mean(runs5[f"{arm} s{s}"][n]["cost"] for s in (42, 43, 44)) for n in names}
        rows.append(paired_row(f"{arm} mean of 3 seeds at 10", a10, f"{arm} mean of 3 seeds at 5", a5, names, rng))
    report.append(A.md_table(PAIR_HEADER, rows) + "\n")
    # search effort
    eff = []
    for label, dirs10, dirs5 in (("v2", [output / f"exp12b10__v2__alns_score_time_v2__small__s{s}" for s in (42, 43, 44)], [output / f"exp12__v2__alns_score_time_v2__small__s{s}" for s in (42, 43, 44)]),
                                 ("g1", [output / f"exp12b10__g1__gain_time_v1__small__s{s}" for s in (42, 43, 44)], [output / f"exp12__g1__gain_time_v1__small__s{s}" for s in (42, 43, 44)])):
        c10 = [A.restart_counts([d])["rl_improvement_mvp"] for d in dirs10]
        c5 = [A.restart_counts([d])["rl_improvement_mvp"] for d in dirs5]
        eff.append([label, f"{statistics.mean(statistics.mean(c[n] for n in names) for c in c5):.1f}", f"{statistics.mean(statistics.mean(c[n] for n in names) for c in c10):.1f}"])
    report.append("Restarts completed per dataset (mean over datasets and seeds), budget 5 -> budget 10: " + "; ".join(f"{l}: {a} -> {b}" for l, a, b in eff) + ".\n")


# ----------------------------------------------------------------------------- Exp 11 sampled re-evaluation
def exp11_actions(arm_axis: str, reward: str, size: str, seed: int, kind: str):
    """Action mix of one Experiment 11 model (op_triple_v2): share of the most frequent triple, number of triples with >= 1 % of the decisions, entropy (bits); logged restarts only."""
    prefix = "exp11" if kind == "greedy" else "exp11s"
    counts = collections.Counter()
    for f in glob.glob(str(REPO / "logs" / f"{prefix}__{arm_axis}__{reward}__{size}__s{seed}__sh*" / "operator_usage_rl_improvement_mvp__*.csv")):
        df = pd.read_csv(f, usecols=["operator_type", "destroy_idx", "repair_idx", "improvement_idx"], low_memory=False)
        d = df[df["operator_type"] == "destroy"]
        counts.update(zip(d["destroy_idx"].astype(int), d["repair_idx"].astype(int), d["improvement_idx"].astype(int)))
    tot = sum(counts.values())
    if not tot:
        return None
    p = np.array([c / tot for c in counts.values()])
    return {"decisions": tot, "modal": max(counts.values()) / tot, "n1pct": int((p >= 0.01).sum()), "entropy": float(-(p * np.log2(p)).sum()), "counts": counts}


def exp11s(output: Path, out_dir: Path, report: list, rng, G):
    report.append("\n# Experiment 11 models re-evaluated with SAMPLED actions (queue exp11s) against their original GREEDY evaluation\n")
    report.append("Same trained models (op_triple_v2 action space, 200k steps on the old 65 training instances, rewards delta_cost_v9 = 'E11 main' and alns_score_time_v1 = 'E11 ASt'), same frozen Kisialiou and adaptive references; "
                  "only the evaluation differs. Denominator of the ratio tables: the master denominator (cheapest final cost of any run of any method, see the master table). "
                  "Large = the 10 original large instances.\n")
    for size in SIZES:
        runs, groups, best, bestfleet = G[size]
        names = common_names(runs, [m for g in ("E11 main greedy", "E11 main sampled", "E11 ASt greedy", "E11 ASt sampled") for m in groups.get(g, [])] + ["Kisialiou"])
        if not names:
            continue
        report.append(f"\n## {size} ({len(names)} datasets)\n")
        rows = []
        ks = costs(runs["Kisialiou"], names)

        def summarize(label, rows_):
            r = [rows_[n]["cost"] / best[n] for n in names]
            wk = sum(rows_[n]["cost"] < ks[n] - EPS for n in names)
            tk = sum(abs(rows_[n]["cost"] - ks[n]) <= EPS for n in names)
            fl = rows_[names[0]]["fleet"]
            mf = "" if fl != fl else f"{sum(rows_[n]['fleet'] == bestfleet[n] for n in names)}/{len(names)}"
            return [label, A.fmt(statistics.mean(r)), A.fmt(statistics.median(r)), A.fmt(max(r)), f"{wk}/{tk}/{len(names)-wk-tk}", mf]
        for label in ("Kisialiou", "Adaptive (no chain)", "E11 FCR control", "E11 VNR control"):
            if label in runs:
                rows.append(summarize(label, runs[label]))
        for g in ("E11 main greedy", "E11 main sampled", "E11 ASt greedy", "E11 ASt sampled"):
            if g in groups:
                for m in groups[g]:
                    rows.append(summarize(m, runs[m]))
                rows.append(summarize(f"{g} (mean of {len(groups[g])} seeds)", seed_mean(runs, groups[g], names)))
        # reference points from Experiment 12, same datasets
        for g in ("v2 library", "g1 library"):
            if g in groups:
                rows.append(summarize(f"{g} (mean of {len(groups[g])} seeds), Experiment 12", seed_mean(runs, groups[g], names)))
        report.append(A.md_table(["method / run", "mean ratio", "median", "worst", "W/T/L vs Kisialiou (frozen s42)", "min fleet"], rows) + "\n")
        pr = []
        for tag in ("main", "ASt"):
            gg, gs = groups.get(f"E11 {tag} greedy"), groups.get(f"E11 {tag} sampled")
            if not gg or not gs:
                continue
            both = [sd for sd in A.EXP11_ARMS[next(k for k in A.EXP11_ARMS if k.startswith(f"Exp 11 {tag}"))][2][size] if f"E11 {tag} greedy s{sd}" in runs and f"E11 {tag} sampled s{sd}" in runs]
            gl = [f"E11 {tag} greedy s{sd}" for sd in both]
            sl = [f"E11 {tag} sampled s{sd}" for sd in both]
            gm = {n: statistics.mean(runs[m][n]["cost"] for m in gl) for n in names}
            sm = {n: statistics.mean(runs[m][n]["cost"] for m in sl) for n in names}
            pr.append(paired_row(f"E11 {tag} sampled (mean of {len(sl)} seeds)", sm, f"E11 {tag} greedy (same models)", gm, names, rng))
            pr.append(paired_row(f"E11 {tag} sampled (mean of {len(sl)} seeds)", sm, "Kisialiou (frozen s42)", ks, names, rng))
            pr.append(paired_row(f"E11 {tag} greedy (mean of {len(gl)} seeds)", gm, "Kisialiou (frozen s42)", ks, names, rng))
            pr.append(paired_row(f"E11 {tag} sampled (mean of {len(sl)} seeds)", sm, "Adaptive (no chain)", costs(runs["Adaptive (no chain)"], names), names, rng))
            for ctl in ("E11 FCR control", "E11 VNR control"):
                if ctl in runs:
                    pr.append(paired_row(f"E11 {tag} sampled (mean of {len(sl)} seeds)", sm, ctl, costs(runs[ctl], names), names, rng))
            for lib in ("g1 library", "v2 library"):
                if lib in groups:
                    lm = {n: statistics.mean(runs[m][n]["cost"] for m in groups[lib]) for n in names}
                    pr.append(paired_row(f"{lib} (Exp 12, sampled, mean of {len(groups[lib])} seeds)", lm, f"E11 {tag} sampled (mean of {len(sl)} seeds)", sm, names, rng))
        report.append(A.md_table(PAIR_HEADER, pr) + "\n")
        # action mix (small and medium only: the logged restarts of 50 instances)
        if size != "large":
            mix = []
            for tag, axis, reward in (("main", "main", "delta_cost_v9"), ("ASt", "alt", "alns_score_time_v1")):
                for sd in A.EXP11_ARMS["Exp 11 main (delta_cost_v9, op_triple_v2, greedy)" if tag == "main" else "Exp 11 ASt (alns_score_time_v1, op_triple_v2, greedy)"][2][size]:
                    cells = [f"E11 {tag} s{sd}"]
                    for kind in ("greedy", "sampled"):
                        m = exp11_actions(axis, reward, size, sd, kind)
                        cells += ["", "", ""] if m is None else [f"{m['modal']:.2f}", str(m["n1pct"]), f"{m['entropy']:.2f}"]
                    mix.append(cells)
            report.append("Action mix of the same models (op_triple_v2 has 48 triples; decisions of the logged restarts of every instance): share of the most frequent triple / number of triples with at least 1% of the decisions / entropy in bits (max 5.58)\n")
            report.append(A.md_table(["model", "greedy: top share", "n >= 1%", "entropy", "sampled: top share", "n >= 1%", "entropy"], mix) + "\n")


# ----------------------------------------------------------------------------- controlled action-space comparison
def triple_ops(size: str, seed: int):
    """Operator mix of an op_triple_v2 policy under the Exp 12 package: share of decisions per destroy / repair / improvement operator (logged restarts)."""
    cnt = {"destroy": collections.Counter(), "repair": collections.Counter(), "improvement": collections.Counter()}
    combos = collections.Counter()
    decisions = 0
    for f in glob.glob(str(REPO / "logs" / f"exp12t__g1__gain_time_v1__{size}__s{seed}__sh*" / "operator_usage_rl_improvement_mvp__*.csv")):
        df = pd.read_csv(f, usecols=["iteration", "restart_id", "operator_type", "operator_name"], low_memory=False)
        df = df[df["operator_type"].isin(["destroy", "repair", "improvement"])]
        d = df[df["operator_type"] == "destroy"][["restart_id", "iteration", "operator_name"]].rename(columns={"operator_name": "d"})
        r = df[df["operator_type"] == "repair"][["restart_id", "iteration", "operator_name"]].rename(columns={"operator_name": "r"})
        i = df[df["operator_type"] == "improvement"].groupby(["restart_id", "iteration"])["operator_name"].apply(lambda s: ">".join(s)).reset_index().rename(columns={"operator_name": "i"})
        m = d.merge(r, on=["restart_id", "iteration"], how="left").merge(i, on=["restart_id", "iteration"], how="left")
        m["i"] = m["i"].fillna("none")
        decisions += len(m)
        cnt["destroy"].update(m["d"])
        cnt["repair"].update(m["r"].fillna("?"))
        cnt["improvement"].update(m["i"])
        combos.update(zip(m["d"], m["r"].fillna("?"), m["i"]))
    return decisions, cnt, combos


def triple(output: Path, out_dir: Path, report: list, rng, G):
    report.append("\n# Controlled action-space comparison: op_triple_v2 (48 destroy x repair x improvement triples) against the improvement library (11 sequences), g1 reward\n")
    report.append("Both under the Experiment 12 package: g1 reward (gain_time_v1), 1M PPO steps, the matched 165-instance training set per size, sampled evaluation, same frozen references. "
                  "The library arm keeps destroy + repair fixed to random + first-fit; the triple arm chooses destroy, repair and one improvement operator. Seeds 42-44 of both (matched). "
                  "Denominator: the master denominator (cheapest final cost of any run of any method on the dataset; see the master table). Small and medium only (no large run of the triple).\n")
    for size in ("small", "medium"):
        runs, groups, best, bestfleet = G[size]
        lib3 = [f"g1 s{s}" for s in TRIPLE_SEEDS]
        tri = groups["g1 triple (op_triple_v2)"]
        names = common_names(runs, lib3 + tri + ["Kisialiou"] + groups["Kisialiou"] + groups["Adaptive (no chain)"])
        report.append(f"\n## {size} ({len(names)} datasets)\n")
        kmean = {n: statistics.mean(runs[m][n]["cost"] for m in groups["Kisialiou"]) for n in names}
        amean = {n: statistics.mean(runs[m][n]["cost"] for m in groups["Adaptive (no chain)"]) for n in names}
        rows = []

        def summarize(label, rows_):
            r = [rows_[n]["cost"] / best[n] for n in names]
            fl = rows_[names[0]]["fleet"]
            mf = "" if fl != fl else f"{sum(rows_[n]['fleet'] == bestfleet[n] for n in names)}/{len(names)}"
            wk = sum(rows_[n]["cost"] < kmean[n] - EPS for n in names)
            tk = sum(abs(rows_[n]["cost"] - kmean[n]) <= EPS for n in names)
            return [label, A.fmt(statistics.mean(r)), A.fmt(statistics.median(r)), A.fmt(max(r)), f"{wk}/{tk}/{len(names)-wk-tk}", mf]
        for m in groups["Kisialiou"]:
            rows.append(summarize(m, runs[m]))
        rows.append(summarize("Kisialiou (mean of 3 seeds)", seed_mean(runs, groups["Kisialiou"], names)))
        rows.append(summarize("Adaptive (no chain) (mean of 3 seeds)", seed_mean(runs, groups["Adaptive (no chain)"], names)))
        for m in lib3:
            rows.append(summarize(m + " (library)", runs[m]))
        rows.append(summarize("g1 library (mean of seeds 42-44)", seed_mean(runs, lib3, names)))
        for m in tri:
            rows.append(summarize(m, runs[m]))
        rows.append(summarize("g1 triple (mean of 3 seeds)", seed_mean(runs, tri, names)))
        report.append(A.md_table(["method / run", "mean ratio", "median", "worst", "W/T/L vs Kisialiou (mean of 3 seeds)", "min fleet"], rows) + "\n")
        lm = {n: statistics.mean(runs[m][n]["cost"] for m in lib3) for n in names}
        tm = {n: statistics.mean(runs[m][n]["cost"] for m in tri) for n in names}
        pr = [paired_row("g1 triple (mean of 3 seeds)", tm, "g1 library (mean of 3 seeds)", lm, names, rng),
              paired_row("g1 triple (mean of 3 seeds)", tm, "Kisialiou (mean of 3 seeds)", kmean, names, rng),
              paired_row("g1 library (mean of 3 seeds)", lm, "Kisialiou (mean of 3 seeds)", kmean, names, rng),
              paired_row("g1 triple (mean of 3 seeds)", tm, "Adaptive (no chain) (mean of 3 seeds)", amean, names, rng),
              paired_row("g1 library (mean of 3 seeds)", lm, "Adaptive (no chain) (mean of 3 seeds)", amean, names, rng)]
        for s in TRIPLE_SEEDS:
            pr.append(paired_row(f"g1 triple s{s}", costs(runs[f"g1 triple s{s}"], names), f"g1 library s{s}", costs(runs[f"g1 s{s}"], names), names, rng))
        report.append(A.md_table(PAIR_HEADER, pr) + "\n")
        # fleet size versus polish: the average is decided by datasets on which one arm saves a vessel
        fp = []
        for label, ma, mb in (("triple vs library (same seed)", [f"g1 triple s{s}" for s in TRIPLE_SEEDS], lib3),):
            fewer = more = equal = wins = ties = losses = 0
            logs = []
            for a_, b_ in zip(ma, mb):
                for n in names:
                    fa, fb = runs[a_][n]["fleet"], runs[b_][n]["fleet"]
                    if fa < fb:
                        fewer += 1
                    elif fa > fb:
                        more += 1
                    else:
                        equal += 1
                        c = runs[a_][n]["cost"] / runs[b_][n]["cost"]
                        logs.append(math.log(c))
                        wins += c < 1 - 1e-9
                        losses += c > 1 + 1e-9
            ties = len(logs) - wins - losses
            fp.append([label, f"{fewer}/{equal}/{more}", A.fmt(math.exp(statistics.mean(logs))), f"{wins}/{ties}/{losses}"])
        for label, group in (("g1 triple", tri), ("g1 library", lib3)):
            fewer = more = equal = wins = losses = 0
            logs = []
            for a_ in group:
                for k_ in groups["Kisialiou"]:
                    for n in names:
                        fa, fb = runs[a_][n]["fleet"], runs[k_][n]["fleet"]
                        if fa < fb:
                            fewer += 1
                        elif fa > fb:
                            more += 1
                        else:
                            equal += 1
                            c = runs[a_][n]["cost"] / runs[k_][n]["cost"]
                            logs.append(math.log(c))
                            wins += c < 1 - 1e-9
                            losses += c > 1 + 1e-9
            fp.append([f"{label} vs Kisialiou (every pair of one run each: 3 x 3 runs)", f"{fewer}/{equal}/{more}", A.fmt(math.exp(statistics.mean(logs))), f"{wins}/{len(logs)-wins-losses}/{losses}"])
        report.append("Fleet size versus polish at equal fleet (runs x datasets):\n")
        report.append(A.md_table(["comparison", "A has fewer / equal / more vessels than B", "geometric mean cost A/B at equal fleet", "A cheaper / equal / dearer at equal fleet"], fp) + "\n")
        # search effort and operator mix
        eff = []
        for label, dirs in (("g1 library", [A.job_dirs(output, "arm", size, s, "g1") for s in TRIPLE_SEEDS]), ("g1 triple", [[output / f"exp12t__g1__gain_time_v1__{size}__s{s}"] for s in TRIPLE_SEEDS])):
            per = [A.restart_counts(d)["rl_improvement_mvp"] for d in dirs]
            eff.append(f"{label}: {statistics.mean(statistics.mean(c[n] for n in names) for c in per):.1f}")
        report.append("Restarts of 300 iterations completed per dataset inside the same CPU budget (mean over datasets and seeds): " + "; ".join(eff) + " (Kisialiou: 5).\n")
        mixrows = []
        agg = {"destroy": collections.Counter(), "repair": collections.Counter(), "improvement": collections.Counter()}
        tot_dec = 0
        combos_all = collections.Counter()
        for s in TRIPLE_SEEDS:
            dec, cnt, combos = triple_ops(size, s)
            tot_dec += dec
            combos_all.update(combos)
            for k in agg:
                agg[k].update(cnt[k])
            top = lambda c: max(c.items(), key=lambda kv: kv[1])
            mixrows.append([f"s{s}", dec, f"{top(cnt['destroy'])[0]} {top(cnt['destroy'])[1] / dec:.2f}", f"{top(cnt['repair'])[0]} {top(cnt['repair'])[1] / dec:.2f}", f"{top(cnt['improvement'])[0]} {top(cnt['improvement'])[1] / dec:.2f}",
                            f"{max(combos.values()) / dec:.2f}"])
        report.append("Operator mix of the op_triple_v2 policies (logged restarts, sampled decisions): most frequent destroy / repair / improvement operator with its share, and the share of the most frequent triple:\n")
        report.append(A.md_table(["seed", "decisions", "destroy", "repair", "improvement", "top triple"], mixrows) + "\n")
        for k in ("destroy", "repair", "improvement"):
            report.append(f"- all seeds, {k}: " + ", ".join(f"{name} {c / tot_dec:.3f}" for name, c in agg[k].most_common(6)))
        report.append("")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=REPO / "output")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis" / "chain")
    ap.add_argument("--which", default="master,pilot,exp11s,triple")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261116)
    which = args.which.split(",")
    report = ["# Experiment 12 chain analyses (2026-11-16)", ""]
    G = global_best(args.output_dir) if any(w in which for w in ("master", "exp11s", "triple")) else None
    if "master" in which:
        master(args.output_dir, args.out, report, G)
    if "pilot" in which:
        pilot(args.output_dir, args.out, report, rng)
    if "exp11s" in which:
        exp11s(args.output_dir, args.out, report, rng, G)
    if "triple" in which:
        triple(args.output_dir, args.out, report, rng, G)
    text = "\n".join(report)
    (args.out / "report_chain.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
