#!/usr/bin/env python3
"""Completion-time analysis of Experiment 12 (written 2026-11-13): anytime performance and time to reach the incumbent's quality.

The plan of Paper 1 (docs/PAPER1_ACTION_SPACE_PLAN.md) states the claim primarily as COMPLETION TIME under a matched budget. Every search of this project is a consecutive series of
300-iteration restarts inside one CPU budget (the budget of a dataset is the search CPU time of the Kisialiou reference run); the dataset's result is the best cost over all restarts.
The compact trajectory logs (rl/trajectory_log.py) hold best-so-far cost and cumulative CPU time for every restart, so the anytime curve best(t) of the whole search is rebuilt here:
t = CPU time of the finished restarts + CPU time inside the current restart (the constructive start included), best = cheapest cost seen so far.

Tables per size (unit = the dataset, ratios in the 1.0000 format, same denominator as scripts/analyze_exp12.py: the cheapest final cost of any run of any method on that dataset):
  1. mean ratio of best(t) at 10 / 25 / 50 / 75 / 100 % of the dataset's budget (100 % reproduces the main report),
  2. time to reach the Kisialiou reference's FINAL cost (and +0.5 %, +1 %): share of datasets reached inside the budget, median fraction of the budget used, and per-dataset comparison
     of the time with Kisialiou's own time to its final cost.
  3. (added 2026-11-16) time to reach a cost within tau x the best found, tau = 1.10 / 1.05 / 1.02 / 1.01 / 1.005 (target = tau x the master denominator of the dataset): every (seed, dataset)
     search is one run; mean time over the runs (a run that does not reach the target inside the budget counts as the whole budget), median time over the runs with the share of runs that
     reach it, and the per-dataset comparison with Kisialiou and with the adaptive baseline (per dataset the mean over the seeds of the capped time; sign test); the same on a wall-clock
     stress-test clock (each run's time axis stretched by its own wall / CPU factor relative to Kisialiou's, because the trajectory logs hold only the CPU clock); figures time_to_target.png
     and time_to_target_wallclock.png (share of datasets whose search has reached the target by a given fraction of the budget).

    python scripts/analyze_exp12_time.py [--arms v2] [--sizes small,medium,large] [--out output/exp12_analysis]
"""
from __future__ import annotations

import argparse
import collections
import glob
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO))
import analyze_exp12 as A  # noqa: E402
from rl.trajectory_log import read_trajectories  # noqa: E402

FRACTIONS = (0.10, 0.25, 0.50, 0.75, 1.00)
ARM_COLOR = {"v2": "#2a6fbb", "g1": "#1b9e77"}      # one colour per learned arm (blue, green); baselines stay black / grey, the control orange
SLACKS = (0.0, 0.005, 0.01)


def curve(path: str, charge_s: float = 0.0):
    """(times, bests) of ONE consecutive search made of all its restarts, concatenated: the restarts start from fresh constructive solutions and run one after the other,
    so the clock continues from restart to restart (t = CPU time of the finished restarts + CPU time inside the current one, the constructive start included) and
    best(t) is the running minimum over everything seen so far. charge_s = the CPU time charged per policy decision (iteration) of a learned run, so that the clock is the one the budget uses."""
    recs = sorted(read_trajectories(Path(path)), key=lambda r: (r.get("restart") if r.get("restart") is not None else 0))
    t_all, b_all = [], []
    offset, best, iters = 0.0, math.inf, 0
    for r in recs:
        cpu = r["cpu"]
        for c, b in zip(cpu, r["best"]):
            iters += 1
            best = min(best, b)
            t_all.append(offset + c + charge_s * iters)
            b_all.append(best)
        offset += cpu[-1] if cpu else 0.0
    return np.asarray(t_all), np.asarray(b_all)


def best_at(c, t):
    """Best cost found by CPU time t (inf before the first iteration of the first restart is finished)."""
    times, bests = c
    i = np.searchsorted(times, t, side="right") - 1
    return bests[i] if i >= 0 else math.inf


def first_time_at_most(c, target):
    times, bests = c
    idx = np.nonzero(bests <= target)[0]
    return times[idx[0]] if len(idx) else math.inf


TAUS = (1.10, 1.05, 1.02, 1.01, 1.005)      # targets of section 3: cost <= tau x the master denominator of the dataset
TAU_PLOT = (1.05, 1.02, 1.01)               # targets drawn in time_to_target*.png
TT_PLOT = {}


def gap_times(c, best, budget, stretch=1.0):
    """For every tau of TAUS: the time (fraction of the dataset's budget, on a clock stretched by `stretch`) at which the running minimum is first <= tau x best; inf if that is not inside the budget."""
    times, bests = c
    neg = -bests                                    # best-so-far never increases, so -best-so-far is sorted ascending
    out = []
    for tau in TAUS:
        i = int(np.searchsorted(neg, -tau * best, side="left"))
        t = float(times[i]) / budget * stretch if i < len(bests) else math.inf
        out.append(t if t <= 1.0 + 1e-6 else math.inf)
    return out


def pct(x):
    if not math.isfinite(x):
        return "-"
    return f"{x * 100:.1f}%" if x < 0.1 else f"{x * 100:.0f}%"


def fmt_p(p):
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def index_dir(patterns):
    out = {}
    for pat in patterns:
        for f in glob.glob(str(REPO / "logs" / pat)):
            name = Path(f).name
            out[name] = f
    return out


PLOT_DATA = {}


def analyse(size, arm_list, out_dir, report, base_seeds=(42,)):
    out = REPO / "output"
    # results (final costs, budgets, denominator) exactly as in analyze_exp12.py
    runs, ref = {}, None
    arm_seeds = {}
    for arm in arm_list:
        got = []
        for seed in A.SEEDS[arm][size]:
            parts = A.merged(A.job_dirs(out, "arm", size, seed, arm))
            if parts is None:
                continue
            ref = ref or parts
            runs[f"{arm} s{seed}"] = parts["rl_improvement_mvp"]
            got.append(seed)
        arm_seeds[arm] = got
    ctl = A.merged(A.job_dirs(out, "control", size, 42, None))
    if ref is None:
        return
    allm = {"Kisialiou": ref["kisialiou"], "Adaptive (no chain)": ref["baseline"], **runs}
    if ctl is not None:
        allm["fixed fcr>reloc"] = ctl["rl_improvement_mvp"]
    extra_base = []                      # extra evaluation seeds of the two baselines (queues exp12r43 / exp12r44), added 2026-11-16
    for sd in base_seeds:
        if sd == 42:
            continue
        parts = A.read_results(out / f"exp12r{sd}__reference__{size}")
        if parts is None:
            continue
        allm[f"Kisialiou s{sd}"] = parts["kisialiou"]
        allm[f"Adaptive s{sd}"] = parts["baseline"]
        extra_base.append(sd)
    names = sorted(set.intersection(*[set(v) for v in allm.values()]))
    best_final = {n: min(allm[m][n]["cost"] for m in allm) for n in names}
    if A.GLOBAL_BEST and size in A.GLOBAL_BEST:      # the master denominator (see analyze_exp12_chain.py)
        best_final = {n: A.GLOBAL_BEST[size][n] for n in names}
    budget = {n: allm["Kisialiou"][n]["cpu"] for n in names}

    # trajectory files
    ref_dirs = [f"exp11__reference__{size}__c*/trajectory_*", f"exp12x__reference__{size}__c*/trajectory_*"]
    refidx = index_dir(ref_dirs)
    def ref_path(mode, n):
        for name, f in refidx.items():
            if name.startswith(f"trajectory_{mode}__{size}__{n}"):
                return f
        return None
    def base_seed_path(label, n):
        mode = "kisialiou" if label.startswith("Kisialiou") else "baseline"
        sd = int(label.rsplit(" s", 1)[1])
        g = glob.glob(str(REPO / "logs" / f"exp12r{sd}__reference__{size}__c*" / f"trajectory_{mode}__{size}__{n}__seed{sd}.jsonl.gz"))
        return g[0] if g else None
    def run_path(label, n):
        if label == "fixed fcr>reloc":
            pats = [f"exp12__control__fixed_lib_fcr_reloc__{size}__s42__sh*/trajectory_rl_improvement_mvp__{size}__{n}__seed42.jsonl.gz",
                    f"exp12x__control__fixed_lib_fcr_reloc__{size}__s42__sh*/trajectory_rl_improvement_mvp__{size}__{n}__seed42.jsonl.gz"]
        else:
            arm, s = label.split(" s")
            ap = A.ARM_PREFIX[arm]
            pats = [f"exp12__{arm}__{ap}__{size}__s{s}__sh*/trajectory_rl_improvement_mvp__{size}__{n}__seed42.jsonl.gz",
                    f"exp12x__{arm}__{ap}__{size}__s{s}__sh*/trajectory_rl_improvement_mvp__{size}__{n}__seed42.jsonl.gz"]
        for pat in pats:
            g = glob.glob(str(REPO / "logs" / pat))
            if g:
                return g[0]
        return None

    curves = collections.defaultdict(dict)
    missing = collections.Counter()
    for n in names:
        for label in allm:
            is_base = label in ("Kisialiou", "Adaptive (no chain)") or label.startswith(("Kisialiou s", "Adaptive s"))
            if label == "Kisialiou":
                p = ref_path("kisialiou", n)
            elif label == "Adaptive (no chain)":
                p = ref_path("baseline", n)
            elif is_base:
                p = base_seed_path(label, n)
            else:
                p = run_path(label, n)
            if p is None:
                missing[label] += 1
                continue
            curves[label][n] = curve(p, 0.0 if is_base else allm[label][n].get("dcost_us", 0.0) * 1e-6)
    labels = [m for m in allm if len(curves[m]) == len(names)]
    if len(labels) < len(allm):
        report.append(f"\n{size}: trajectories missing for {dict(missing)}; those methods are left out.\n")
    # sanity: the curve ends where results.csv says
    bad = 0
    for m in labels:
        for n in names:
            if abs(curves[m][n][1][-1] - allm[m][n]["cost"]) > 1.0:
                bad += 1
    report.append(f"\n## {size} ({len(names)} datasets): anytime performance and time to the Kisialiou final cost\n")
    report.append(f"Check: the last point of the {len(labels) * len(names)} rebuilt curves equals the final cost of results.csv in {len(labels) * len(names) - bad} cases ({bad} differ by more than 1 cost unit).\n")
    arms_seed_labels = {arm: [f"{arm} s{s}" for s in seeds] for arm, seeds in arm_seeds.items() if seeds}

    base_groups = {}
    if extra_base:
        base_groups = {"Kisialiou": ["Kisialiou"] + [f"Kisialiou s{sd}" for sd in extra_base], "Adaptive (no chain)": ["Adaptive (no chain)"] + [f"Adaptive s{sd}" for sd in extra_base]}
    # convergence curves on a grid of budget fractions (kept for the figure)
    first = max(curves[m][n][0][0] / budget[n] for m in labels for n in names)
    grid = np.geomspace(min(first * 1.0001, 0.5), 1.0, 160)
    ratios = {}
    for m in labels:
        ratios[m] = np.vstack([np.array([best_at(curves[m][n], q * budget[n] * (1 + 1e-9)) for q in grid]) / best_final[n] for n in names])
    PLOT_DATA[size] = {"grid": grid, "ratios": ratios, "arms": arms_seed_labels, "base_groups": {k: v for k, v in base_groups.items() if all(l in labels for l in v)}, "n": len(names), "first": first,
                       "mean_budget_s": statistics.mean(budget[n] for n in names)}
    report.append(f"Convergence curves start at {first:.3f} of the budget: from there on the first iteration of the first restart is finished for every run of every dataset "
                  f"(mean budget {statistics.mean(budget[n] for n in names):.1f} CPU seconds per dataset).\n")

    # 1. anytime ratios
    rows = []
    for label in labels:
        row = [label]
        for q in FRACTIONS:
            row.append(f"{statistics.mean(best_at(curves[label][n], q * budget[n] * (1 + 1e-9)) / best_final[n] for n in names):.4f}")
        rows.append(row)
    for arm, lbls in {**base_groups, **arms_seed_labels}.items():
        if len(lbls) > 1 and all(l in labels for l in lbls):
            row = [f"{arm} mean of {len(lbls)} seeds"]
            for q in FRACTIONS:
                row.append(f"{statistics.mean(statistics.mean(best_at(curves[l][n], q * budget[n] * (1 + 1e-9)) for l in lbls) / best_final[n] for n in names):.4f}")
            rows.append(row)
    report.append("### Mean ratio of the best cost found by a fraction of the dataset's CPU budget (denominator: the master denominator = the cheapest FINAL cost of any run of any method of the whole chain on that dataset; 1.0000 = best)\n")
    report.append(A.md_table(["method"] + [f"{int(q * 100)}% of budget" for q in FRACTIONS], rows))

    # 2. time to target
    report.append("\n### Time to reach the Kisialiou reference's final cost (target) and slightly dearer targets\n")
    report.append("Per method: share of datasets on which the target is reached inside the budget; median over the datasets that reach it of (time / budget); "
                  "on how many datasets the method needs less / equal / more time than Kisialiou needs for its own final cost (not reaching the target counts as more).\n")
    for slack in SLACKS:
        rows = []
        tk = {n: first_time_at_most(curves["Kisialiou"][n], best_at(curves["Kisialiou"][n], math.inf) * (1 + slack) + 1.0) / budget[n] for n in names}
        for label in labels:
            fr = {}
            for n in names:
                target = allm["Kisialiou"][n]["cost"] * (1 + slack) + 1.0
                fr[n] = first_time_at_most(curves[label][n], target) / budget[n]
            reached = [n for n in names if fr[n] < math.inf and fr[n] <= 1.0 + 1e-6]
            faster = sum(fr[n] < tk[n] - 1e-9 for n in names)
            slower = sum(fr[n] > tk[n] + 1e-9 for n in names)
            rows.append([label, f"{len(reached)}/{len(names)}", f"{statistics.median([fr[n] for n in reached]):.3f}" if reached else "",
                         f"{faster}/{len(names) - faster - slower}/{slower}"])
        report.append(f"\nTarget = Kisialiou's final cost + {slack * 100:.1f} %:\n")
        report.append(A.md_table(["method", "datasets reaching it", "median time / budget (reaching)", "less / equal / more time than Kisialiou"], rows))
    report.append("")

    # 3. time to reach a cost within tau x the best found (added 2026-11-16): the CPU clock of the budgets, then a wall-clock stress test
    groups = {}
    if "Kisialiou" in labels:
        groups["Kisialiou"] = [l for l in base_groups.get("Kisialiou", ["Kisialiou"]) if l in labels]
    if "Adaptive (no chain)" in labels:
        groups["Adaptive (no chain)"] = [l for l in base_groups.get("Adaptive (no chain)", ["Adaptive (no chain)"]) if l in labels]
    if "fixed fcr>reloc" in labels:
        groups["fixed fcr>reloc"] = ["fixed fcr>reloc"]
    for arm, lbls in arms_seed_labels.items():
        if [l for l in lbls if l in labels]:
            groups[arm] = [l for l in lbls if l in labels]
    kis = groups["Kisialiou"]

    def wall_per_cpu(l, n):
        w, c = allm[l][n]["wall"], allm[l][n]["cpu"]
        return w / c if (w == w and c > 0) else 1.0
    wk = {n: statistics.mean(wall_per_cpu(l, n) for l in kis) for n in names}
    stretch = {l: {n: (1.0 if l in kis else wall_per_cpu(l, n) / wk[n]) for n in names} for l in labels}
    TT = {l: np.array([gap_times(curves[l][n], best_final[n], budget[n]) for n in names]) for l in labels}                        # datasets x taus, CPU clock
    TTW = {l: np.array([gap_times(curves[l][n], best_final[n], budget[n], stretch[l][n]) for n in names]) for l in labels}       # datasets x taus, wall-clock stress test
    # POOL: every run (seed x dataset) is one row; RM: per dataset the mean over the seeds of the time capped at the whole budget (a run that does not reach the target counts as 100%)
    POOL = {g: np.vstack([TT[l] for l in lbls]) for g, lbls in groups.items()}
    POOLW = {g: np.vstack([TTW[l] for l in lbls]) for g, lbls in groups.items()}
    RM = {g: np.mean(np.stack([np.minimum(TT[l], 1.0) for l in lbls]), axis=0) for g, lbls in groups.items()}
    RMW = {g: np.mean(np.stack([np.minimum(TTW[l], 1.0) for l in lbls]), axis=0) for g, lbls in groups.items()}
    nm = len(names)

    def gname(g):
        k = len(groups[g])
        return f"{g} ({k} seed{'s' if k > 1 else ''})"

    def tt_rows(P):
        rows_mean, rows_med = [], []
        for g, X in P.items():
            fin = np.isfinite(X)
            rm, med = np.minimum(X, 1.0).mean(axis=0), np.median(X, axis=0)
            rows_mean.append([gname(g)] + [pct(rm[j]) for j in range(len(TAUS))])
            rows_med.append([gname(g)] + [f"{pct(med[j])} ({fin[:, j].mean() * 100:.0f}%)" for j in range(len(TAUS))])
        return rows_mean, rows_med

    def paired_rows(R, ref):
        rows = []
        for g, X in R.items():
            if g == ref:
                continue
            cells = []
            for j in range(len(TAUS)):
                faster, slower = int(np.sum(X[:, j] < R[ref][:, j] - 1e-9)), int(np.sum(X[:, j] > R[ref][:, j] + 1e-9))
                cells.append(f"{faster}/{nm - faster - slower}/{slower} (p {fmt_p(A.sign_test_p(faster, slower))})")
            rows.append([g] + cells)
        return rows

    tau_head = [f"cost <= {tau:.4f} x best" for tau in TAUS]
    report.append(f"\n### {size}: time to reach a cost within tau x the best found (target = tau x the master denominator; CPU clock of the budgets)\n")
    report.append("Time = fraction of the dataset's CPU budget (the Kisialiou reference's search CPU time; learned runs are charged 5.7 us per decision). 1.0500 = within 5% of the cheapest cost any run of any method reached on the dataset. "
                  f"Unit: the whole search of one dataset; every (seed, dataset) pair is one run ({nm} datasets x the number of seeds in brackets). A target that is not reached inside the budget counts as the whole budget (100%) in the mean.\n")
    rows_mean, rows_med = tt_rows(POOL)
    report.append("Mean time to target over all runs, % of the budget:\n")
    report.append(A.md_table(["method"] + tau_head, rows_mean))
    report.append("\nMedian time to target over all runs, % of the budget, and in brackets the share of the runs that reach the target inside the budget ('-' = fewer than half of the runs reach it):\n")
    report.append(A.md_table(["method"] + tau_head, rows_med))
    for ref in ("Kisialiou", "Adaptive (no chain)", "fixed fcr>reloc"):
        if ref in RM:
            report.append(f"\nPer dataset against {ref}: on each dataset the time of a method is the mean over its seeds of the time capped at the whole budget; faster / equal / slower datasets, in brackets the exact two-sided sign test on the faster and slower datasets:\n")
            report.append(A.md_table([f"method vs {ref}"] + tau_head, paired_rows(RM, ref)))

    report.append(f"\n### {size}: wall-clock stress test of the time to target\n")
    report.append("The trajectory logs hold only the CPU clock of the budgets. The wall time of a run is longer than its search CPU time (per-iteration and per-restart Python work of the evaluation loop, the trace logs themselves), "
                  "and the excess is larger for the learned runs and for the adaptive baseline than for Kisialiou. Stress test: the time axis of every run is stretched by its own wall / search-CPU factor on that dataset divided by "
                  "the mean factor of Kisialiou's runs on the same dataset (a uniform stretch is assumed; Kisialiou's clock is unchanged, the budget is then Kisialiou's wall time). It is an upper bound for the penalty of a production "
                  "implementation, because part of the excess is logging. Total wall time / total search CPU time over the datasets, mean over the seeds:\n")
    def fit_ab(l):                                  # wall = a + b x search CPU, least squares over the datasets of one run
        b, a = np.polyfit(np.array([allm[l][n]["cpu"] for n in names]), np.array([allm[l][n]["wall"] for n in names]), 1)
        return a, b
    rows = []
    for g, lbls in groups.items():
        ab = [fit_ab(l) for l in lbls]
        rows.append([gname(g), f"{statistics.mean(sum(allm[l][n]['wall'] for n in names) / sum(allm[l][n]['cpu'] for n in names) for l in lbls):.2f}",
                     f"{statistics.mean(v[1] for v in ab):.3f}", f"{statistics.mean(v[0] for v in ab):.1f}"])
    report.append(A.md_table(["method", "total wall / total search CPU", "slope b of wall on search CPU", "fixed part a of wall (s per run)"], rows))
    report.append(f"\nWall time = a + b x search CPU (least squares over the {nm} datasets, mean over the seeds). The proportional part b is close to 1; most of the excess is the fixed part a, which grows with the number of restarts a run completes "
                  f"(the learned runs complete about 4-180 times as many restarts as Kisialiou's 5) and which a deployed implementation without trace logging would largely not pay. Mean budget of the {nm} datasets: {statistics.mean(budget[n] for n in names):.1f} CPU s.\n")
    rows = []
    for g, lbls in groups.items():
        rows.append([gname(g)] + [f"{statistics.mean(statistics.mean(best_at(curves[l][n], q * budget[n] * (1 + 1e-9) / stretch[l][n]) for l in lbls) / best_final[n] for n in names):.4f}" for q in FRACTIONS])
    report.append("\nMean ratio to the best (master denominator; 1.0000 = best) found by a fraction of Kisialiou's wall-clock budget:\n")
    report.append(A.md_table(["method"] + [f"{int(q * 100)}% of budget" for q in FRACTIONS], rows))
    rows_mean, rows_med = tt_rows(POOLW)
    report.append("\nMean time to target on the stress-test clock (same definition as above; fraction of Kisialiou's wall-clock budget, a target not reached inside it counts as 100%):\n")
    report.append(A.md_table(["method"] + tau_head, rows_mean))
    report.append("\nMedian time to target on the stress-test clock, in brackets the share of the runs that reach the target inside Kisialiou's wall-clock budget:\n")
    report.append(A.md_table(["method"] + tau_head, rows_med))
    report.append("\nPer dataset against Kisialiou, stress-test clock (faster / equal / slower datasets, sign test):\n")
    report.append(A.md_table(["method vs Kisialiou"] + tau_head, paired_rows(RMW, "Kisialiou")))
    report.append("")

    ix = [TAUS.index(t) for t in TAU_PLOT]
    TT_PLOT[size] = {"n": nm,
                     "cpu": {g: [TT[l][:, ix] for l in lbls] for g, lbls in groups.items()},
                     "wall": {g: [TTW[l][:, ix] for l in lbls] for g, lbls in groups.items()}}


def plot_time_to_target(out_dir: Path, report: list, clock: str):
    """Share of datasets on which the search has reached cost <= tau x best by a given fraction of the budget; thick line = mean over the seeds, thin lines = the individual seeds."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = [s for s in ("small", "medium", "large") if s in TT_PLOT]
    if not sizes:
        return
    style = {"Kisialiou": ("#1f1f1f", "-", 2.6), "Adaptive (no chain)": ("#8a8a8a", "--", 2.2), "fixed fcr>reloc": ("#c8782b", ":", 2.4)}
    q = np.geomspace(0.003, 1.0, 300)
    fig, axes = plt.subplots(len(TAU_PLOT), len(sizes), figsize=(5.4 * len(sizes), 3.5 * len(TAU_PLOT) + 0.6), sharex=True, sharey=True)
    axes = np.asarray(axes).reshape(len(TAU_PLOT), len(sizes))
    for j, size in enumerate(sizes):
        d = TT_PLOT[size][clock]
        for i, tau in enumerate(TAU_PLOT):
            ax = axes[i, j]
            for g, seeds in d.items():
                col, ls, lw = style.get(g, (ARM_COLOR.get(g, "#2a6fbb"), "-", 2.6))
                k = len(seeds)
                shares = np.stack([(a[:, i][:, None] <= q[None, :]).mean(axis=0) for a in seeds])        # seeds x grid: share of the datasets whose search has reached the target by that time
                if k > 1:
                    for s in shares:
                        ax.plot(q, s, color=col, ls="-", lw=0.7, alpha=0.3)
                ax.plot(q, shares.mean(axis=0), color=col, ls=ls, lw=lw, label=(f"{g} (mean over seeds)" if k > 1 else g) if (i == 0 and j == 0) else None)
            ax.set_xscale("log")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.25)
            if i == 0:
                ax.set_title(f"{size} ({TT_PLOT[size]['n']} datasets)")
            if j == 0:
                ax.set_ylabel(f"share of datasets with\ncost <= {tau:.4f} x best")
            if i == len(TAU_PLOT) - 1:
                ax.set_xlabel("fraction of the dataset's CPU budget (log scale)" if clock == "cpu" else "fraction of Kisialiou's wall-clock budget (stress test, log scale)")
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="lower center", ncol=len(lbls), fontsize=9, frameon=False)
    what = "CPU clock of the budgets" if clock == "cpu" else "wall-clock stress test (time axes stretched by the measured wall / CPU factor)"
    fig.suptitle(f"Time to target, {what}:\nshare of datasets on which the search has reached cost <= tau x the best found "
                 "(thick = mean over seeds: Kisialiou and adaptive 3, v2 and g1 5 / 5 / 3 on small / medium / large; thin = single seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0.045, 1, 0.95))
    path = out_dir / ("time_to_target.png" if clock == "cpu" else "time_to_target_wallclock.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    report.append(f"\nTime-to-target figure ({clock} clock): `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")


def plot_convergence(out_dir: Path, report: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sizes = [s for s in ("small", "medium", "large") if s in PLOT_DATA]
    if not sizes:
        return
    fig, axes = plt.subplots(3, len(sizes), figsize=(5.4 * len(sizes), 10.2), sharex="col")
    axes = np.asarray(axes).reshape(3, len(sizes))
    style = {"Kisialiou": ("#1f1f1f", "-", 2.0), "Adaptive (no chain)": ("#8a8a8a", "--", 1.8), "fixed fcr>reloc": ("#c8782b", ":", 2.0)}
    for j, size in enumerate(sizes):
        d = PLOT_DATA[size]
        grid, R = d["grid"], d["ratios"]
        series = {}
        for label, arr in R.items():
            if label in style:
                series[label] = (arr, style[label])
        for gname, lbls in d.get("base_groups", {}).items():
            stack = np.stack([R[l] for l in lbls])
            series[f"{gname} (mean of {len(lbls)} seeds)"] = (stack.mean(axis=0), (style[gname][0], "-" if gname == "Kisialiou" else "--", 2.6))
            for l in lbls[1:]:
                series[l] = (R[l], (style[gname][0], "-", 0.7))
        for arm, lbls in d["arms"].items():
            lbls = [l for l in lbls if l in R]
            if not lbls:
                continue
            stack = np.stack([R[l] for l in lbls])             # seeds x datasets x grid
            col = ARM_COLOR.get(arm, "#2a6fbb")
            series[f"{arm} (mean of {len(lbls)} seeds)"] = (stack.mean(axis=0), (col, "-", 2.6))
            for l in lbls:
                series[l] = (R[l], (col, "-", 0.7))
        for label, (arr, (color, ls, lw)) in series.items():
            single = (label not in style or label in d.get("base_groups", {})) and "mean of" not in label      # the single frozen baseline run is a thin line once its seed-mean is drawn
            alpha = 0.35 if single else 1.0
            lab = None if single else re.sub(r" \(mean of \d+ seeds\)", " (mean over seeds)", label)
            axes[0, j].plot(grid, arr.mean(axis=0), color=color, ls=ls, lw=lw, alpha=alpha, label=lab)
            axes[1, j].plot(grid, np.maximum(np.median(arr, axis=0) - 1.0, 1e-5), color=color, ls=ls, lw=lw, alpha=alpha, label=lab)
            axes[2, j].plot(grid, (arr <= 1.01 + 1e-12).mean(axis=0), color=color, ls=ls, lw=lw, alpha=alpha, label=lab)
        axes[0, j].set_title(f"{size} ({d['n']} datasets, mean budget {d['mean_budget_s']:.0f} CPU s)")
        axes[0, j].set_ylim(1.0, min(1.35, max(1.05, float(np.max([a.mean(axis=0)[min(5, len(grid) - 1)] for a, _ in series.values()])) * 1.02)))
        axes[1, j].set_yscale("log")
        axes[1, j].set_ylim(1e-5, 0.5)
        axes[2, j].set_ylim(0, 1.02)
        axes[2, j].set_xscale("log")
        axes[2, j].set_xlabel("fraction of the dataset's CPU budget (restarts concatenated, log scale)")
        for i in range(3):
            axes[i, j].grid(alpha=0.25)
            axes[i, j].set_xscale("log")
    axes[0, 0].set_ylabel("mean over datasets of\nbest-so-far cost / best found")
    axes[1, 0].set_ylabel("median over datasets of\n(best-so-far cost / best found - 1)")
    axes[2, 0].set_ylabel("share of datasets within 1%\nof the best found")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Convergence of one consecutive search (all restarts concatenated): how fast each method comes close to the cheapest cost found on the dataset\n"
                 "(thick = mean over seeds: Kisialiou and adaptive 3, v2 and g1 5 / 5 / 3 on small / medium / large; thin = single seeds)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    path = out_dir / "convergence_curves.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    report.append(f"\nConvergence curves (mean gap, median gap, share within 1%): `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", default="v2")
    ap.add_argument("--sizes", default="small,medium,large")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis")
    ap.add_argument("--baseline-seeds", default="42,43,44")
    ap.add_argument("--no-global-denominator", action="store_true")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.no_global_denominator:
        import analyze_exp12_chain as C
        G = C.global_best(REPO / "output")
        A.GLOBAL_BEST = {size: G[size][2] for size in G}
        A.GLOBAL_FLEET = {size: G[size][3] for size in G}
    report = ["# Experiment 12: completion time (anytime performance, time to the incumbent's quality)", ""]
    for size in args.sizes.split(","):
        analyse(size, [a for a in args.arms.split(",") if a], args.out, report, tuple(int(x) for x in args.baseline_seeds.split(",")))
    plot_convergence(args.out, report)
    plot_time_to_target(args.out, report, "cpu")
    plot_time_to_target(args.out, report, "wall")
    text = "\n".join(report)
    (args.out / "report_time.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
