#!/usr/bin/env python3
"""Experiment 12 analysis (written 2026-11-13): per-dataset comparison of the learned improvement-sequence policies with the baselines.

Unit of analysis = the DATASET (the final best cost of the whole consecutive search on that instance; restarts are parts of one search).
ONE denominator in every ratio table: the cheapest final cost of ANY run of ANY method listed for that size on that dataset
(Kisialiou, adaptive baseline, the fixed fcr>reloc control, every seed of every learned arm); 1.0000 = best. Ratios are printed as ratios, not percent.

    python scripts/analyze_exp12.py [--output-dir output] [--out output/exp12_analysis] [--arms v2,g1]

Reads the merged results.csv of every job (output/exp12__<arm>__...__<size>__s<seed>, output/exp12x__... for the other 40 large instances).
Writes <out>/report.md, <out>/ratio_table_<size>.csv (Kisialiou-paper style: rows = datasets, columns = methods, size-group and overall average rows)
and <out>/paired_<size>.csv. No scipy needed: Wilcoxon signed-rank (exact, ties handled by rank doubling), sign test and bootstrap are implemented here.
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
ARM_PREFIX = {"v2": "alns_score_time_v2", "g1": "gain_time_v1", "r1": "alns_score_time_v1"}
SEEDS = {"v2": {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)},
         "g1": {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)}}   # g1 extended 2026-11-14 to 5/5/3 seeds like v2
EXPECTED_N = {"small": 50, "medium": 50, "large": 50}
CONTROL = "fixed_lib_fcr_reloc"
EXP11_ARMS = {"Exp 11 main (delta_cost_v9, op_triple_v2, greedy)": ("main", "delta_cost_v9", {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)}),
              "Exp 11 ASt (alns_score_time_v1, op_triple_v2, greedy)": ("alt", "alns_score_time_v1", {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42,)})}
EXP11_CONTROLS = {"Exp 11 FCR control": "fixed_rnd_ff_fcr", "Exp 11 VNR control": "fixed_rnd_ff_vnr"}
TAUS = (1.0005, 1.005, 1.02, 1.1, 1.2)
EPS = 1e-6
ARM_COLOR = {"v2": "#2a6fbb", "g1": "#1b9e77"}      # one colour per learned arm
GLOBAL_BEST = None      # size -> dataset -> cheapest final cost of ANY run of the whole chain (set by main(); see scripts/analyze_exp12_chain.py)
GLOBAL_FLEET = None


# ----------------------------------------------------------------------------- loading
def read_results(directory: Path):
    """mode -> dataset -> dict of floats, or None if the job has no merged results."""
    path = directory / "results.csv"
    if not path.exists():
        return None
    out = collections.defaultdict(dict)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            rec = {"cost": float(row["best_cost"]), "fleet": int(float(row["best_num_vessels_used"])), "initial": float(row["initial_cost"]),
                   "cpu": float(row["search_cpu_seconds"]) if row.get("search_cpu_seconds") not in (None, "") else float("nan"),
                   "wall": float(row["wall_runtime_seconds"]) if row.get("wall_runtime_seconds") not in (None, "") else float("nan"),
                   "target": float(row["runtime_target_seconds"]) if row.get("runtime_target_seconds") not in (None, "") else float("nan"),
                   "ttb": float(row["time_to_best_search_seconds"]) if row.get("time_to_best_search_seconds") not in (None, "") else float("nan"),
                   "dcost_us": float(row["decision_cost_us"]) if row.get("decision_cost_us") not in (None, "") else 0.0}
            out[row["mode"]][row["dataset"]] = rec
    return out


def merged(dirs):
    """Union of the instances of several jobs (large: the 10 instances of the main run + the 40 of the extra run)."""
    parts = [read_results(d) for d in dirs]
    if any(p is None for p in parts):
        return None
    out = collections.defaultdict(dict)
    for p in parts:
        for mode, rows in p.items():
            for dataset, rec in rows.items():
                if dataset in out[mode] and abs(out[mode][dataset]["cost"] - rec["cost"]) > EPS:
                    raise SystemExit(f"{dataset}: two jobs disagree on the {mode} cost")
                out[mode][dataset] = rec
    return out


def restart_counts(dirs):
    """mode -> dataset -> number of restarts the search completed inside its CPU budget (search effort, a footnote, not performance evidence)."""
    out = collections.defaultdict(dict)
    for d in dirs:
        path = d / "restart_results.csv"
        if not path.exists():
            return None
        df = pd.read_csv(path, usecols=["dataset", "mode"], low_memory=False)
        for (mode, dataset), n in df.groupby(["mode", "dataset"]).size().items():
            out[mode][dataset] = int(n)
    return out


def job_dirs(output: Path, kind: str, size: str, seed: int, arm: str | None):
    name = f"{arm}__{ARM_PREFIX[arm]}__{size}__s{seed}" if arm else f"control__{CONTROL}__{size}__s{seed}"
    dirs = [output / f"exp12__{name}"]
    if size == "large":
        dirs.append(output / f"exp12x__{name}")
    return dirs


# ----------------------------------------------------------------------------- statistics (no scipy)
def sign_test_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilcoxon_p(diffs) -> float:
    """Two-sided exact Wilcoxon signed-rank p-value of paired differences (zeros dropped, tied |d| get average ranks; exact by dynamic programming over doubled ranks)."""
    d = np.array([x for x in diffs if abs(x) > 0.0])
    n = len(d)
    if n == 0:
        return 1.0
    order = np.argsort(np.abs(d), kind="mergesort")
    absd = np.abs(d)[order]
    ranks2 = np.zeros(n, dtype=np.int64)          # doubled ranks: integers even with ties
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(absd[j + 1] - absd[i]) <= 1e-12 * max(1.0, absd[i]):
            j += 1
        ranks2[i:j + 1] = (i + 1) + (j + 1)        # 2 * mean(rank i+1 .. j+1)
        i = j + 1
    w_plus2 = int(ranks2[d[order] > 0].sum())
    total2 = int(ranks2.sum())
    counts = [0] * (total2 + 1)
    counts[0] = 1
    for r in ranks2:
        r = int(r)
        for s in range(total2, r - 1, -1):
            counts[s] += counts[s - r]
    all_ = 2 ** n
    lo = sum(counts[: min(w_plus2, total2 - w_plus2) + 1])
    return min(1.0, 2.0 * lo / all_)


def bootstrap_gmean_ci(log_ratios, rng, n_boot=10000):
    x = np.asarray(log_ratios, dtype=float)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return math.exp(lo), math.exp(hi)


# ----------------------------------------------------------------------------- tables
def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def fmt_p(p):
    return "<0.0001" if p < 0.0001 else f"{p:.4f}"


def md_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def analyse_size(size, output: Path, arms, out_dir: Path, report: list, rng, baseline_seeds=(42,)):
    methods: dict[str, dict] = {}            # label -> dataset -> rec   (one entry per RUN)
    ref = None

    def take_reference(parts, label):
        nonlocal ref
        if ref is None:
            ref = {"Kisialiou": dict(parts["kisialiou"]), "Adaptive (no chain)": dict(parts["baseline"])}
        else:
            for key, mode in (("Kisialiou", "kisialiou"), ("Adaptive (no chain)", "baseline")):
                for dataset, rec in parts[mode].items():
                    if dataset in ref[key] and abs(ref[key][dataset]["cost"] - rec["cost"]) > EPS:
                        raise SystemExit(f"{label}: the {mode} reference of {dataset} differs between jobs")
                    ref[key].setdefault(dataset, rec)

    ctl = merged(job_dirs(output, "control", size, 42, None))
    used_arms = []
    arm_seeds = {}
    for arm in arms:
        got = []
        for seed in SEEDS[arm][size]:
            parts = merged(job_dirs(output, "arm", size, seed, arm))
            if parts is None:
                continue
            got.append((seed, parts))
        if got:
            used_arms.append(arm)
            arm_seeds[arm] = [s for s, _ in got]
            for seed, parts in got:
                take_reference(parts, f"{arm} s{seed}")
                methods[f"{arm} s{seed}"] = parts["rl_improvement_mvp"]
    if ctl is not None:
        take_reference(ctl, "control")
        methods["fixed fcr>reloc"] = ctl["rl_improvement_mvp"]
    if ref is None:
        report.append(f"\n## {size}: no results found\n")
        return None
    # extra evaluation seeds of the two baselines (queues exp12r43 / exp12r44: Kisialiou and adaptive only, all 50 instances of the size; seed 42 = the frozen reference)
    base_seeds = [42]
    for sd in baseline_seeds:
        if sd == 42:
            continue
        parts = read_results(output / f"exp12r{sd}__reference__{size}")
        if parts is None:
            continue
        ref[f"Kisialiou s{sd}"] = dict(parts["kisialiou"])
        ref[f"Adaptive s{sd}"] = dict(parts["baseline"])
        base_seeds.append(sd)
    # the instance set = datasets every listed job covers (large: the union of both runs when every job has it)
    common = set(ref["Kisialiou"])
    for rows in list(methods.values()) + list(ref.values()):
        common &= set(rows)
    names = sorted(common)
    allm = {**ref, **methods}                 # primitive runs
    best = {n: min(allm[m][n]["cost"] for m in allm) for n in names}
    bestfleet = {n: min(allm[m][n]["fleet"] for m in allm) for n in names}
    if GLOBAL_BEST and size in GLOBAL_BEST:      # one denominator for every ratio table of the chain analysis (master table of analyze_exp12_chain.py)
        best = {n: GLOBAL_BEST[size][n] for n in names}
        bestfleet = {n: GLOBAL_FLEET[size][n] for n in names}
    runs = list(allm)
    # derived: mean over seeds per arm (and per baseline when it has several evaluation seeds)
    derived = {}
    kkey = akey = None
    if len(base_seeds) > 1:
        kmem = ["Kisialiou"] + [f"Kisialiou s{sd}" for sd in base_seeds[1:]]
        amem = ["Adaptive (no chain)"] + [f"Adaptive s{sd}" for sd in base_seeds[1:]]
        kkey, akey = f"Kisialiou mean of {len(kmem)} seeds", f"Adaptive mean of {len(amem)} seeds"
        for key, mem in ((kkey, kmem), (akey, amem)):
            derived[key] = {n: {"cost": statistics.mean(allm[m][n]["cost"] for m in mem), "fleet": float("nan"), "initial": allm["Kisialiou"][n]["initial"]} for n in names}
    for arm in used_arms:
        seeds = arm_seeds[arm]
        derived[f"{arm} mean of {len(seeds)} seeds"] = {n: {"cost": statistics.mean(methods[f"{arm} s{s}"][n]["cost"] for s in seeds),
                                                          "fleet": float("nan"), "initial": allm["Kisialiou"][n]["initial"]} for n in names}
    title = {"small": "small (50 test instances)", "medium": "medium (50 test instances)", "large": f"large ({len(names)} test instances)"}[size]
    report.append(f"\n## {title}\n")
    if GLOBAL_BEST and size in GLOBAL_BEST:
        report.append("Denominator (the master denominator of scripts/analyze_exp12_chain.py): cheapest final cost on that dataset of ANY run of ANY method of the 5-restart protocol (Kisialiou and adaptive with evaluation seeds 42/43/44, "
                      "fixed fcr>reloc, v2 and g1 library arms with every seed, g1 with the op_triple_v2 action space, Experiment 11's models with greedy and sampled evaluation and its two fixed controls). 1.0000 = best. Unit: the dataset. "
                      f"The runs listed in this report's tables: " + ", ".join(runs) + ".\n")
    else:
        report.append(f"Denominator: cheapest final cost on that dataset of any of the {len(allm)} runs: " + ", ".join(runs) + ". 1.0000 = best. Unit: the dataset.\n")

    def stats_row(label, rows, with_fleet=True):
        r = [rows[n]["cost"] / best[n] for n in names]
        wk = sum(rows[n]["cost"] < allm["Kisialiou"][n]["cost"] - EPS for n in names)
        tk = sum(abs(rows[n]["cost"] - allm["Kisialiou"][n]["cost"]) <= EPS for n in names)
        wa = sum(rows[n]["cost"] < allm["Adaptive (no chain)"][n]["cost"] - EPS for n in names)
        ta = sum(abs(rows[n]["cost"] - allm["Adaptive (no chain)"][n]["cost"]) <= EPS for n in names)
        fin = statistics.mean(rows[n]["cost"] / rows[n]["initial"] for n in names)
        mf = sum(rows[n]["fleet"] == bestfleet[n] for n in names) if with_fleet else None
        return [label, fmt(statistics.mean(r)), fmt(statistics.median(r)), fmt(max(r)), sum(rows[n]["cost"] <= best[n] + EPS for n in names) if with_fleet else "",
                f"{wk}/{tk}/{len(names)-wk-tk}", f"{wa}/{ta}/{len(names)-wa-ta}", f"{mf}/{len(names)}" if with_fleet else "", fmt(fin)]
    header = ["method", "mean ratio", "median", "worst", "best on", "W/T/L vs Kisialiou", "W/T/L vs adaptive", "min fleet", "cost / initial cost"]
    rows_out = [stats_row(m, allm[m]) for m in allm]
    for label, rows in derived.items():
        rows_out.append(stats_row(label, rows, with_fleet=False))
    report.append(md_table(header, rows_out))
    report.append("\nW/T/L = on how many datasets the method's final cost is strictly cheaper / equal / dearer than that reference (per-run rows: one run; seed-mean rows: the mean cost over the seeds). "
                  "'min fleet' = datasets on which the run uses as few vessels as the best run of any method. 'cost / initial cost' = mean over datasets of final cost / the dataset's own constructive-start cost (an anchor independent of any competitor).\n")

    # seeds: variation between the runs of one arm
    for arm in used_arms:
        seeds = arm_seeds[arm]
        if len(seeds) < 2:
            continue
        per_seed = {s: statistics.mean(methods[f"{arm} s{s}"][n]["cost"] / best[n] for n in names) for s in seeds}
        vals = list(per_seed.values())
        spread = [max(methods[f"{arm} s{s}"][n]["cost"] for s in seeds) / min(methods[f"{arm} s{s}"][n]["cost"] for s in seeds) for n in names]
        report.append(f"\nSeeds of {arm} ({size}): mean ratio per seed " + ", ".join(f"s{s} {fmt(v)}" for s, v in per_seed.items())
                      + f"; mean {fmt(statistics.mean(vals))}, SD between seeds {fmt(statistics.stdev(vals))}, range {fmt(min(vals))}..{fmt(max(vals))}. "
                      f"Per dataset the dearest seed costs {fmt(statistics.mean(spread))} times the cheapest on average (max {fmt(max(spread))}).")

    # baselines with several evaluation seeds: the same seed-variation statement as for the learned arms
    if kkey:
        for label, mem in (("Kisialiou", ["Kisialiou"] + [f"Kisialiou s{sd}" for sd in base_seeds[1:]]), ("Adaptive (no chain)", ["Adaptive (no chain)"] + [f"Adaptive s{sd}" for sd in base_seeds[1:]])):
            per_run = {m: statistics.mean(allm[m][n]["cost"] / best[n] for n in names) for m in mem}
            spread = [max(allm[m][n]["cost"] for m in mem) / min(allm[m][n]["cost"] for m in mem) for n in names]
            report.append(f"\nEvaluation seeds of {label} ({size}): mean ratio per run " + ", ".join(f"{m} {fmt(v)}" for m, v in per_run.items())
                          + f"; SD between runs {fmt(statistics.stdev(per_run.values()))}. Per dataset the dearest run costs {fmt(statistics.mean(spread))} times the cheapest on average (max {fmt(max(spread))}).")

    # paired comparisons (dataset = unit; arms use the seed-mean cost per dataset)
    rec = []
    def paired(a_label, a_cost, b_label, b_cost):
        d = [a_cost[n] / b_cost[n] for n in names]
        wins = sum(x < 1 - 1e-9 for x in d)
        losses = sum(x > 1 + 1e-9 for x in d)
        ties = len(d) - wins - losses
        logs = [math.log(x) for x in d]
        g = math.exp(statistics.mean(logs))
        lo, hi = bootstrap_gmean_ci(logs, rng)
        pw = wilcoxon_p([math.log(b_cost[n] / a_cost[n]) for n in names])   # scale-free: the instances differ in cost by a factor of 20
        ps = sign_test_p(wins, losses)
        return [a_label, b_label, fmt(g), f"{fmt(lo)}..{fmt(hi)}", f"{wins}/{ties}/{losses}", fmt_p(pw), fmt_p(ps)]
    cost_of = lambda rows: {n: rows[n]["cost"] for n in names}
    pair_rows = []
    for arm in used_arms:
        key = f"{arm} mean of {len(arm_seeds[arm])} seeds"
        for other in ("Kisialiou", "Adaptive (no chain)", "fixed fcr>reloc"):
            if other in allm:
                pair_rows.append(paired(key, cost_of(derived[key]), other, cost_of(allm[other])))
        for s in arm_seeds[arm]:
            pair_rows.append(paired(f"{arm} s{s}", cost_of(allm[f"{arm} s{s}"]), "Kisialiou", cost_of(allm["Kisialiou"])))
    if len(used_arms) > 1:
        a, b = used_arms[0], used_arms[1]
        pair_rows.append(paired(f"{a} mean", cost_of(derived[f"{a} mean of {len(arm_seeds[a])} seeds"]), f"{b} mean",
                                cost_of(derived[f"{b} mean of {len(arm_seeds[b])} seeds"])))
    report.append("\n### Paired comparisons per dataset (A vs B)\n")
    report.append(md_table(["A", "B", "geometric mean cost A/B", "95% bootstrap CI (resampling datasets)", "A cheaper / equal / dearer (datasets)", "Wilcoxon p", "sign test p"], pair_rows))
    report.append("\nA/B below 1.0000 favours A. p-values are two-sided, exact, Wilcoxon on the per-dataset log cost ratios (ties dropped) and sign test on the same pairs; no correction for the number of comparisons. "
                  "Seeds are NOT independent samples of the datasets: the seed-mean cost per dataset is the unit, the datasets are the replication.\n")

    if kkey:
        pair_rows = []
        for arm in used_arms:
            key = f"{arm} mean of {len(arm_seeds[arm])} seeds"
            pair_rows.append(paired(key, cost_of(derived[key]), kkey, cost_of(derived[kkey])))
            pair_rows.append(paired(key, cost_of(derived[key]), akey, cost_of(derived[akey])))
            if "fixed fcr>reloc" in allm:
                pair_rows.append(paired(key, cost_of(derived[key]), "fixed fcr>reloc (1 run)", cost_of(allm["fixed fcr>reloc"])))
        if "fixed fcr>reloc" in allm:
            pair_rows.append(paired("fixed fcr>reloc (1 run)", cost_of(allm["fixed fcr>reloc"]), kkey, cost_of(derived[kkey])))
        pair_rows.append(paired(kkey, cost_of(derived[kkey]), akey, cost_of(derived[akey])))
        pair_rows.append(paired("Kisialiou (frozen seed-42 run)", cost_of(allm["Kisialiou"]), kkey, cost_of(derived[kkey])))
        report.append(f"\n### Seed-mean against seed-mean: the baselines also have {len(base_seeds)} evaluation seeds ({', '.join(map(str, base_seeds))}); every side uses its mean cost per dataset\n")
        report.append(md_table(["A", "B", "geometric mean cost A/B", "95% bootstrap CI (resampling datasets)", "A cheaper / equal / dearer (datasets)", "Wilcoxon p", "sign test p"], pair_rows))
        report.append("\nThe last row shows how far the single frozen Kisialiou run (the reference of every earlier table) is from the mean of its three runs.\n")

    # share of datasets within a factor tau of the best (performance profile)
    prof_rows = []
    for m in list(allm) + list(derived):
        rows = allm[m] if m in allm else derived[m]
        prof_rows.append([m] + [f"{sum(rows[n]['cost'] / best[n] <= tau + 1e-12 for n in names) / len(names):.2f}" for tau in TAUS])
    report.append("\n### Share of datasets on which the method is within a factor tau of the best (tau = ratio to the denominator)\n")
    report.append(md_table(["method"] + [f"<= {tau}" for tau in TAUS], prof_rows))
    report.append("\nThe first column (tau 1.0005) counts the datasets where the method is essentially the best; the last columns show how often a run misses by a fleet size (ratios of 1.1 and more).\n")

    # when inside the budget the final best was found
    ttb_rows = []
    for m in allm:
        fr = [allm[m][n]["ttb"] / allm[m][n]["cpu"] for n in names if allm[m][n]["cpu"] > 0 and allm[m][n]["ttb"] == allm[m][n]["ttb"]]
        if fr:
            ttb_rows.append([m, fmt(statistics.mean(fr), 3), fmt(statistics.median(fr), 3), f"{sum(x > 0.9 for x in fr) / len(fr):.2f}"])
    if ttb_rows:
        report.append("\n### When the final best was found: time to best / search CPU budget, per dataset (a run still improving at the end would show values near 1)\n")
        report.append(md_table(["method", "mean", "median", "share of datasets with the best found in the last 10% of the budget"], ttb_rows))
        report.append("")

    # search effort: restarts completed inside the CPU budget
    eff = {}
    first_arm_dirs = None
    for label in allm:
        if label in ref:
            continue
        if label == "fixed fcr>reloc":
            dirs = job_dirs(output, "control", size, 42, None)
        else:
            arm, seed = label.split(" s")
            dirs = job_dirs(output, "arm", size, int(seed), arm)
        rc = restart_counts(dirs)
        if rc is None:
            continue
        eff[label] = rc["rl_improvement_mvp"]
        if first_arm_dirs is None:
            eff["Kisialiou"] = rc["kisialiou"]
            eff["Adaptive (no chain)"] = rc["baseline"]
            first_arm_dirs = dirs
    if eff:
        report.append("\n### Search effort: restarts of 300 iterations completed per dataset inside the same CPU budget (mean over datasets; a footnote about effort, not evidence about performance)\n")
        report.append(md_table(["method", "mean restarts per dataset", "min", "max"],
                               [[m, f"{statistics.mean(eff[m][n] for n in names if n in eff[m]):.1f}", min(eff[m][n] for n in names if n in eff[m]), max(eff[m][n] for n in names if n in eff[m])]
                                for m in eff]))
        report.append("")

    # fleet versus polish: pairs of runs
    report.append("\n### Fleet size versus polish at equal fleet (every learned run against Kisialiou, pooled over seeds)\n")
    fp_rows = []
    for arm in used_arms:
        fewer = equal = more = 0
        logs_eq = []
        wins_eq = losses_eq = 0
        for s in arm_seeds[arm]:
            for n in names:
                a, k = methods[f"{arm} s{s}"][n], allm["Kisialiou"][n]
                if a["fleet"] < k["fleet"]:
                    fewer += 1
                elif a["fleet"] > k["fleet"]:
                    more += 1
                else:
                    equal += 1
                    logs_eq.append(math.log(a["cost"] / k["cost"]))
                    wins_eq += a["cost"] < k["cost"] - EPS
                    losses_eq += a["cost"] > k["cost"] + EPS
        fp_rows.append([arm, f"{fewer}/{equal}/{more}", fmt(math.exp(statistics.mean(logs_eq))) if logs_eq else "", f"{wins_eq}/{len(logs_eq)-wins_eq-losses_eq}/{losses_eq}"])
    report.append(md_table(["arm", "fewer / equal / more vessels than Kisialiou (runs x datasets)", "geometric mean cost ratio at equal fleet", "cheaper / equal / dearer at equal fleet"], fp_rows))

    # hardest datasets
    hard = sorted(names, key=lambda n: -statistics.mean(allm[m][n]["cost"] / best[n] for m in allm))[:8]
    report.append("\n### The eight hardest datasets (largest mean ratio over all runs): fleet of each method / ratio\n")
    cols = ["Kisialiou", "Adaptive (no chain)"] + [m for m in allm if m not in ref]
    rows_h = []
    for n in hard:
        rows_h.append([n] + [f"{allm[m][n]['fleet']} / {fmt(allm[m][n]['cost'] / best[n])}" for m in cols])
    report.append(md_table(["dataset"] + cols, rows_h))
    report.append("\nThese few datasets decide the means: a run that misses the minimum fleet there pays a ratio of 1.1 to 1.9 on one dataset out of fifty.\n")

    # budget fairness
    fair = []
    for m in allm:
        if m in ref:
            continue
        r = [allm[m][n]["cpu"] / allm["Kisialiou"][n]["cpu"] for n in names if allm["Kisialiou"][n]["cpu"] > 0]
        fair.append([m, fmt(statistics.mean(r), 3), fmt(min(r), 3), fmt(max(r), 3)])
    report.append("\n### Budget check: search CPU seconds of each learned run / those of the Kisialiou reference, per dataset\n")
    report.append(md_table(["run", "mean", "min", "max"], fair[:6] + ([["...", "", "", ""]] if len(fair) > 6 else [])))
    allcpu = [float(x[1]) for x in fair]
    report.append(f"\nAll {len(fair)} learned runs: mean ratio between {min(allcpu):.3f} and {max(allcpu):.3f}.\n")

    # Kisialiou-paper style per-instance table
    path = out_dir / f"ratio_table_{size}.csv"
    cols_t = ["Kisialiou", "Adaptive (no chain)"] + (["fixed fcr>reloc"] if "fixed fcr>reloc" in allm else []) + list(derived)
    with path.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["dataset"] + cols_t + [m for m in allm if m not in ref and m != "fixed fcr>reloc"])
        sink = lambda m, n: (derived[m][n]["cost"] if m in derived else allm[m][n]["cost"]) / best[n]
        extra = [m for m in allm if m not in ref and m != "fixed fcr>reloc"]
        for n in names:
            w.writerow([n] + [fmt(sink(m, n)) for m in cols_t] + [fmt(allm[m][n]["cost"] / best[n]) for m in extra])
        w.writerow(["AVERAGE " + size] + [fmt(statistics.mean(sink(m, n) for n in names)) for m in cols_t] + [fmt(statistics.mean(allm[m][n]["cost"] / best[n] for n in names)) for m in extra])
    report.append(f"\nPer-instance ratio table (Kisialiou-paper style, same denominator): `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")
    strata_table(size, names, allm, derived, used_arms, arm_seeds, report, rng)
    return {"size": size, "names": names, "allm": allm, "derived": derived, "best": best, "bestfleet": bestfleet, "arm_seeds": arm_seeds, "used_arms": used_arms}



NAME_RE = __import__("re").compile(r"_test_tw(\d{3})_df(\d)_(\d{2})$")


def _gm(logs):
    return math.exp(statistics.mean(logs)) if logs else float("nan")


def strata_table(size, names, allm, derived, used_arms, arm_seeds, report, rng):
    """Where does the learned arm win or lose: paired geometric mean cost ratio (seed-mean arm / Kisialiou) per time-window level and per demand level."""
    for arm in used_arms:
        key = f"{arm} mean of {len(arm_seeds[arm])} seeds"
        for facet, idx, title in (("tw", 1, "time-window density (tw000 = none ... tw100 = every installation)"), ("df", 2, "demand level (df1 = small and frequent ... df5 = large and rare)")):
            groups = collections.defaultdict(list)
            for n in names:
                m = NAME_RE.search(n)
                if m:
                    groups[m.group(idx)].append(n)
            rows = []
            for lv in sorted(groups):
                g = groups[lv]
                vs_k = [math.log(derived[key][n]["cost"] / allm["Kisialiou"][n]["cost"]) for n in g]
                vs_a = [math.log(derived[key][n]["cost"] / allm["Adaptive (no chain)"][n]["cost"]) for n in g]
                wins = sum(x < -1e-9 for x in vs_k)
                loss = sum(x > 1e-9 for x in vs_k)
                rows.append([("tw" if facet == "tw" else "df") + lv, len(g), fmt(_gm(vs_k and [math.exp(x) for x in vs_k]) if False else math.exp(statistics.mean(vs_k))),
                             f"{wins}/{len(g)-wins-loss}/{loss}", fmt(math.exp(statistics.mean(vs_a)))])
            report.append(f"\n### {size}: {key} against Kisialiou by {title}\n")
            report.append(md_table([facet, "datasets", "geometric mean cost ratio vs Kisialiou", "cheaper / equal / dearer", "geometric mean cost ratio vs adaptive"], rows))
    report.append("")


def compare_exp11(size, ctx, output, report, rng):
    """Experiment 12's arms against Experiment 11's on the SAME instances, references and cost model (Experiment 11's references are the frozen ones Experiment 12 reuses)."""
    if ctx is None:
        return
    names = list(ctx["names"])
    allm = ctx["allm"]
    arms = {}
    for label, (axis, reward, seeds_by_size) in EXP11_ARMS.items():
        got = []
        for sd in seeds_by_size[size]:
            parts = read_results(output / f"exp11__{axis}__{reward}__{size}__s{sd}")
            if parts is not None:
                got.append((sd, parts))
        if got:
            arms[label] = got
    ctl = {}
    for label, key in EXP11_CONTROLS.items():
        parts = read_results(output / f"exp11__control__{key}__{size}__s42")
        if parts is not None:
            ctl[label] = parts
    if not arms and not ctl:
        return
    cost11 = {}
    ref_ok = True
    for label, got in arms.items():
        for sd, parts in got:
            for mode, key in (("kisialiou", "Kisialiou"), ("baseline", "Adaptive (no chain)")):
                for n, rec in parts[mode].items():
                    if n in allm[key] and abs(allm[key][n]["cost"] - rec["cost"]) > EPS:
                        ref_ok = False
        cost11[label] = {n: statistics.mean(parts["rl_improvement_mvp"][n]["cost"] for _, parts in got) for n in names if all(n in parts["rl_improvement_mvp"] for _, parts in got)}
    for label, parts in ctl.items():
        cost11[label] = {n: parts["rl_improvement_mvp"][n]["cost"] for n in names if n in parts["rl_improvement_mvp"]}
    common = [n for n in names if all(n in c for c in cost11.values())]
    report.append(f"\n### {size}: Experiment 12 against Experiment 11 on the same {len(common)} instances (same frozen Kisialiou and adaptive references: identical = {ref_ok})\n")
    report.append("Experiment 11 arms: action space op_triple_v2 (destroy x repair x improvement triples), trained 200k steps on the old 65 instances, evaluated with GREEDY actions; Experiment 12 arms: improvement library (11 sequences), "
                  "random destroy + first-fit fixed, trained 1M steps on 165 instances, evaluated with SAMPLED actions. The comparison is of the whole packages, not of the action space alone. Seed-mean cost per dataset on both sides.\n")
    rows = []
    def pair(a_label, a, b_label, b):
        d = [math.log(a[n] / b[n]) for n in common]
        wins = sum(x < -1e-9 for x in d)
        losses = sum(x > 1e-9 for x in d)
        lo, hi = bootstrap_gmean_ci(d, rng)
        return [a_label, b_label, fmt(math.exp(statistics.mean(d))), f"{fmt(lo)}..{fmt(hi)}", f"{wins}/{len(d)-wins-losses}/{losses}", fmt_p(wilcoxon_p(d)), fmt_p(sign_test_p(wins, losses))]
    kis = {n: allm["Kisialiou"][n]["cost"] for n in common}
    ada = {n: allm["Adaptive (no chain)"][n]["cost"] for n in common}
    for label, c in cost11.items():
        rows.append(pair(label, c, "Kisialiou", kis))
    for key in ctx["derived"]:
        c12 = {n: ctx["derived"][key][n]["cost"] for n in common}
        rows.append(pair(key + " (Exp 12, sampled)", c12, "Kisialiou", kis))
        for label, c in cost11.items():
            rows.append(pair(key + " (Exp 12, sampled)", c12, label, c))
    report.append(md_table(["A", "B", "geometric mean cost A/B", "95% bootstrap CI", "A cheaper / equal / dearer", "Wilcoxon p (log ratios)", "sign test p"], rows))
    report.append("")


def all_table(results, out_dir: Path, report: list):
    """Kisialiou-paper-style table over all sizes: rows = datasets, columns = methods (cost / the dataset's denominator), a size-group average row after every size and an overall average row."""
    cols = ["Kisialiou", "Adaptive (no chain)", "fixed fcr>reloc"]
    arms = []
    for r in results.values():
        if r:
            for a in r["used_arms"]:
                if a not in arms:
                    arms.append(a)
            for k in r["derived"]:                    # seed-means of the baselines (when they have several evaluation seeds)
                if k.startswith(("Kisialiou mean", "Adaptive mean")) and k not in cols:
                    cols.append(k)
    cost_of_col = lambda r, c, n: (r["allm"][c][n]["cost"] if c in r["allm"] else r["derived"][c][n]["cost"] if c in r["derived"] else float("nan"))
    path = out_dir / "ratio_table_all_sizes.csv"
    allrows = []
    with path.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["dataset"] + cols + [f"{a} (mean of seeds)" for a in arms])
        for size in ("small", "medium", "large"):
            r = results.get(size)
            if not r:
                continue
            rows = []
            for n in r["names"]:
                row = [cost_of_col(r, c, n) / r["best"][n] for c in cols]
                for a in arms:
                    key = f"{a} mean of {len(r['arm_seeds'][a])} seeds" if a in r["arm_seeds"] else None
                    row.append(r["derived"][key][n]["cost"] / r["best"][n] if key else float("nan"))
                rows.append(row)
                w.writerow([n] + [fmt(x) for x in row])
            allrows += rows
            w.writerow([f"AVERAGE {size} ({len(rows)} datasets)"] + [fmt(statistics.mean(c)) for c in zip(*rows)])
        w.writerow([f"OVERALL AVERAGE ({len(allrows)} datasets)"] + [fmt(statistics.mean(c)) for c in zip(*allrows)])
    avg = [["size (datasets)"] + cols + [f"{a} mean of seeds" for a in arms]]
    for size in ("small", "medium", "large"):
        r = results.get(size)
        if not r:
            continue
        row = []
        for c in cols:
            row.append(fmt(statistics.mean(cost_of_col(r, c, n) / r["best"][n] for n in r["names"])) if (c in r["allm"] or c in r["derived"]) else "")
        for a in arms:
            key = f"{a} mean of {len(r['arm_seeds'][a])} seeds" if a in r["arm_seeds"] else None
            row.append(fmt(statistics.mean(r["derived"][key][n]["cost"] / r["best"][n] for n in r["names"])) if key else "")
        avg.append([f"{size} ({len(r['names'])})"] + row)
    report.append("\n## Kisialiou-paper-style table: average rows (every dataset: cost / the cheapest cost of any run on it)\n")
    report.append(md_table(avg[0], avg[1:]))
    report.append(f"\nFull table with every dataset row, size-group averages and the overall average: `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")


def plots(results, out_dir: Path, report: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = [s for s in ("small", "medium", "large") if results.get(s)]
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.2 * len(sizes), 4.2), sharey=True)
    axes = np.atleast_1d(axes)
    style = {"Kisialiou": ("#1f1f1f", "-"), "Adaptive (no chain)": ("#9a9a9a", "--"), "fixed fcr>reloc": ("#c8782b", ":")}
    for ax, size in zip(axes, sizes):
        r = results[size]
        taus = np.logspace(0, math.log10(1.5), 400)
        curves = {c: [r["allm"][c][n]["cost"] / r["best"][n] for n in r["names"]] for c in style if c in r["allm"]}
        colour_of = {}
        for a in r["used_arms"]:
            curves[f"{a} mean of {len(r['arm_seeds'][a])} seeds"] = [r["derived"][f"{a} mean of {len(r['arm_seeds'][a])} seeds"][n]["cost"] / r["best"][n] for n in r["names"]]
            colour_of[f"{a} mean of {len(r['arm_seeds'][a])} seeds"] = ARM_COLOR.get(a, "#2a6fbb")
            for sd in r["arm_seeds"][a]:
                curves[f"{a} s{sd}"] = [r["allm"][f"{a} s{sd}"][n]["cost"] / r["best"][n] for n in r["names"]]
                colour_of[f"{a} s{sd}"] = ARM_COLOR.get(a, "#2a6fbb")
        for kind, mem in (("Kisialiou", "Kisialiou mean of"), ("Adaptive (no chain)", "Adaptive mean of")):     # baselines with several evaluation seeds
            for key in r["derived"]:
                if key.startswith(mem):
                    curves[key] = [r["derived"][key][n]["cost"] / r["best"][n] for n in r["names"]]
                    colour_of[key] = style[kind][0]
        has_base_mean = any(k.startswith(("Kisialiou mean of", "Adaptive mean of")) for k in curves)
        for label, vals in curves.items():
            v = np.asarray(vals)
            y = [(v <= t + 1e-12).mean() for t in taus]
            nice = re.sub(r" mean of \d+ seeds", " (mean of seeds)", label)
            if label in style:
                if has_base_mean and label in ("Kisialiou", "Adaptive (no chain)"):
                    ax.plot(taus, y, color=style[label][0], ls=style[label][1], lw=0.9, alpha=0.4)        # the single frozen run: thin, its seed-mean is the thick line
                else:
                    ax.plot(taus, y, color=style[label][0], ls=style[label][1], lw=2, label=label)
            elif "mean of" in label:
                ax.plot(taus, y, color=colour_of.get(label, "#2a6fbb"), lw=2.4, label=nice, ls="-" if label.startswith(("v2", "g1", "Kisialiou")) else "--")
            else:
                ax.plot(taus, y, color=colour_of.get(label, "#2a6fbb"), lw=0.8, alpha=0.35)
        ax.set_xscale("log")
        ticks = [1.0, 1.05, 1.1, 1.2, 1.5]
        ax.set_xticks(ticks)
        ax.set_xticklabels([f"{t:.2f}" for t in ticks])
        ax.minorticks_off()
        ax.set_xlabel("ratio to the cheapest run on the dataset (log scale)")
        ax.set_title(f"{size} ({len(r['names'])} datasets)")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("share of datasets within that ratio")
    axes[-1].legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    path = out_dir / "performance_profiles.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    report.append(f"\nPerformance profiles (share of datasets within a ratio of the best, thin lines = single seeds): `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=REPO / "output")
    parser.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis")
    parser.add_argument("--arms", default="v2", help="comma list of learned arms to include (v2, g1); an arm with no finished job is skipped")
    parser.add_argument("--sizes", default="small,medium,large")
    parser.add_argument("--baseline-seeds", default="42,43,44", help="evaluation seeds of Kisialiou and the adaptive baseline (42 = the frozen reference; 43, 44 = queues exp12r43 / exp12r44); use 42 for the single-run view")
    parser.add_argument("--plots", action="store_true", help="also write performance-profile figures (matplotlib)")
    parser.add_argument("--global-denominator", action=argparse.BooleanOptionalAction, default=True,
                        help="use the master denominator (cheapest final cost of any run of the whole chain, scripts/analyze_exp12_chain.py) in every ratio table; --no-global-denominator = only the runs listed in this report")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261113)
    global GLOBAL_BEST, GLOBAL_FLEET
    if args.global_denominator:
        import analyze_exp12_chain as C
        G = C.global_best(args.output_dir)
        GLOBAL_BEST = {size: G[size][2] for size in G}
        GLOBAL_FLEET = {size: G[size][3] for size in G}
    report: list[str] = ["# Experiment 12 analysis", "", "Learned arms: " + args.arms + " (sampled actions). Baselines: Kisialiou original ALNS (with its own improvement chain) and the adaptive ALNS without any improvement operator "
                         f"(evaluation seeds {args.baseline_seeds}).",
                         "All numbers: final cost of the whole search per dataset, ratio to the cheapest run on that dataset (1.0000 = best)."]
    results = {}
    for size in args.sizes.split(","):
        results[size] = analyse_size(size, args.output_dir, [a for a in args.arms.split(",") if a], args.out, report, rng,
                                     baseline_seeds=tuple(int(s) for s in args.baseline_seeds.split(",")))
        compare_exp11(size, results[size], args.output_dir, report, rng)
    all_table(results, args.out, report)
    if args.plots:
        plots(results, args.out, report)
    text = "\n".join(report)
    (args.out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
