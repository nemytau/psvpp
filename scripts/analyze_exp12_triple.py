#!/usr/bin/env python3
"""The triple arm (op_triple_v2, g1 reward, 1M steps) on all three sizes against the previous best (written 2026-11-20).

Runs analysed (queues exp12t / exp12tx of 2026-11-16/17 plus the small/medium seeds 42-44 of the 2026-11-13 chain):
  small / medium: seeds 42-46 (42-44 trained and evaluated on the first server, 45-46 on the second, same machine type); large: seeds 42-44, 50 instances (10 in exp12t, 40 in exp12tx).

Unit of analysis = the DATASET (final best cost of the whole consecutive search; restarts are parts of one search, never a unit).
ONE denominator in every ratio table: the NEW master denominator = on every dataset the cheapest final cost of ANY run of ANY method loaded by scripts/analyze_exp12_chain.py
(Kisialiou and adaptive with 3 seeds, fcr>reloc, v2 and g1 library arms with every seed, Exp 11 models greedy and sampled, Exp 11 controls) PLUS every run of the triple arm above.
1.0000 = best. Ratios are printed as ratios, not percent. The only other denominator is the explicitly named "previous master" in the continuity check at the end of section 1.
Paired comparisons are explicit pairs (geometric mean of cost A / cost B per dataset, bootstrap CI resampling datasets, exact Wilcoxon on the log ratios, sign test).

    python scripts/analyze_exp12_triple.py [--out output/exp12_analysis/triple] [--no-mix]
"""
from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import csv
import glob
import math
import re
import statistics
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp12 as A  # noqa: E402
import analyze_exp12_chain as C  # noqa: E402

REPO = A.REPO
EPS = A.EPS
SIZES = C.SIZES
TRI = "g1 triple (op_triple_v2)"
TRIPLE_SEEDS = {"small": (42, 43, 44, 45, 46), "medium": (42, 43, 44, 45, 46), "large": (42, 43, 44)}
FIRST_SERVER = (42, 43, 44)      # small / medium seeds of the 2026-11-13 chain
SECOND_SERVER = (45, 46)         # small / medium seeds of the 2026-11-16 chain
DOC_PREV_MASTER = {"Kisialiou": (1.0256, 1.0671, 1.0318), "g1 library": (1.0132, 1.0487, 1.0398), "v2 library": (1.0228, 1.0492, 1.0366),
                   "Adaptive (no chain)": (1.0246, 1.0793, 1.0931)}   # docs/EXP12_CHAIN_ANALYSIS.md section 2, for the continuity check
NAN = float("nan")


# ----------------------------------------------------------------------------- loading
def tri_dirs(output: Path, size: str, seed: int):
    dirs = [output / f"exp12t__g1__gain_time_v1__{size}__s{seed}"]
    if size == "large":
        dirs.append(output / f"exp12tx__g1__gain_time_v1__{size}__s{seed}")
    return dirs


def build(output: Path):
    """size -> dict(runs, groups, best, bestfleet, best_prev) with the triple arm loaded uniformly for every seed."""
    G = {}
    for size in SIZES:
        runs, groups = C.load_runs(output, size)
        names = sorted(runs["Kisialiou"])
        best_prev = {n: min(r[n]["cost"] for r in runs.values() if n in r) for n in names}      # the previous master denominator (before the new runs are added)
        for s in C.TRIPLE_SEEDS:                                                                  # drop the old small/medium triple runs: reloaded below for every seed
            runs.pop(f"g1 triple s{s}", None)
        groups.pop(TRI, None)
        for seed in TRIPLE_SEEDS[size]:
            parts = A.merged(tri_dirs(output, size, seed))
            if parts is None:
                raise SystemExit(f"triple {size} s{seed}: results.csv missing")
            for mode, key in (("kisialiou", "Kisialiou"), ("baseline", "Adaptive (no chain)")):
                for n, rec in parts[mode].items():
                    if abs(runs[key][n]["cost"] - rec["cost"]) > EPS:
                        raise SystemExit(f"triple {size} s{seed}: {mode} reference of {n} differs from the frozen one")
            rows = C.rl(parts)
            if len(rows) != len(names) or set(rows) != set(names):
                raise SystemExit(f"triple {size} s{seed}: {len(rows)} datasets, expected {len(names)}")
            runs[f"g1 triple s{seed}"] = rows
            groups.setdefault(TRI, []).append(f"g1 triple s{seed}")
        best = {n: min(r[n]["cost"] for r in runs.values() if n in r) for n in names}
        bestfleet = {n: min(r[n]["fleet"] for r in runs.values() if n in r) for n in names}
        G[size] = dict(runs=runs, groups=groups, best=best, bestfleet=bestfleet, best_prev=best_prev, names=names)
    return G


def mean_cost(runs, labels, names):
    return {n: statistics.mean(runs[m][n]["cost"] for m in labels) for n in names}


def sd(xs):
    return statistics.stdev(xs) if len(xs) > 1 else NAN


def f4(x):
    return "" if x != x else A.fmt(x)


# ----------------------------------------------------------------------------- 1. master table
def method_rows(g, size):
    runs, groups = g["runs"], g["groups"]
    tri = groups[TRI]
    rows = [("Kisialiou original", groups["Kisialiou"]), ("Adaptive (first-fit in the pool)", groups["Adaptive (no chain)"]), ("fixed fcr>reloc (1 run)", ["fixed fcr>reloc"]),
            ("v2 library", groups["v2 library"]), ("g1 library", groups["g1 library"])]
    if size != "large":
        rows.append(("triple, seeds 42-44 (first server; the previous run)", [m for m in tri if int(m.split("s")[-1]) in FIRST_SERVER]))
        rows.append(("triple, seeds 45-46 (second server)", [m for m in tri if int(m.split("s")[-1]) in SECOND_SERVER]))
    rows.append(("**triple, all seeds (new)**", tri))
    return rows


def stats_row(label, members, g, names, kmean, den, bestfleet):
    runs = g["runs"]
    sm = mean_cost(runs, members, names)
    r = [sm[n] / den[n] for n in names]
    mf = statistics.mean(sum(runs[m][n]["fleet"] == bestfleet[n] for n in names) for m in members)
    w = sum(sm[n] < kmean[n] - EPS for n in names)
    t = sum(abs(sm[n] - kmean[n]) <= EPS for n in names)
    return [label, len(members), f4(statistics.mean(r)), f4(statistics.median(r)), f4(max(r)), f"{mf:.1f}", f"{w}/{t}/{len(names) - w - t}"], statistics.mean(r)


def section_master(G, out_dir: Path, rep: list):
    rep.append("\n## 1. Master table: mean ratio to the best (new master denominator, 1.0000 = best)\n")
    rep.append("Rows with several seeds use the mean cost of the seeds on each dataset. 'min-fleet datasets' = on how many of the 50 datasets the run uses as few vessels as the best run of any method "
               "(mean over the seeds of the row). W/T/L = datasets on which the row is cheaper / equal / dearer than the 3-seed mean of Kisialiou.\n")
    summary = {}
    for size in SIZES:
        g = G[size]
        names = g["names"]
        kmean = mean_cost(g["runs"], g["groups"]["Kisialiou"], names)
        rep.append(f"\n### {size} ({len(names)} datasets)\n")
        table, vals = [], {}
        for label, members in method_rows(g, size):
            row, val = stats_row(label, members, g, names, kmean, g["best"], g["bestfleet"])
            table.append(row)
            vals[label.strip("*")] = val
        rep.append(A.md_table(["method", "seeds", "mean ratio", "median", "worst", "min-fleet datasets", "W/T/L vs Kisialiou (3-seed mean)"], table) + "\n")
        summary[size] = vals
        # every single triple run
        per = []
        for m in g["groups"][TRI]:
            row, _ = stats_row(m, [m], g, names, kmean, g["best"], g["bestfleet"])
            per.append(row)
        rep.append("Every triple run separately:\n")
        rep.append(A.md_table(["run", "seeds", "mean ratio", "median", "worst", "min-fleet datasets", "W/T/L vs Kisialiou (3-seed mean)"], per) + "\n")
    # previous best against now, one denominator
    rep.append("\n### Previous best against the new triple runs (new master denominator)\n")
    lines = []
    for size in SIZES:
        v = summary[size]
        cands = {k: v[k] for k in ("v2 library", "g1 library", "triple, seeds 42-44 (first server; the previous run)") if k in v}
        prev_label = min(cands, key=cands.get)
        new = v["triple, all seeds (new)"]
        k = v["Kisialiou original"]
        lines.append([size, prev_label, f4(cands[prev_label]), f4(new), f"{new - cands[prev_label]:+.4f}", f4(k), f"{new - k:+.4f}"])
    rep.append(A.md_table(["size", "previous best learned arm (lowest mean ratio)", "its mean ratio", "triple, all seeds", "difference", "Kisialiou 3 seeds", "triple minus Kisialiou"], lines) + "\n")
    # overall over the three sizes for the methods that cover everything
    allm = {}
    for label in ("Kisialiou original", "Adaptive (first-fit in the pool)", "v2 library", "g1 library", "triple, all seeds (new)"):
        allm[label] = statistics.mean(summary[s][label] for s in SIZES)
    rep.append("Overall mean ratio over the three sizes (150 datasets, equal weight per size): " + "; ".join(f"{k} {A.fmt(v)}" for k, v in allm.items()) + ".\n")
    # continuity check against the 2026-11-16 report, previous master denominator
    rep.append("\n### Continuity check: the previous master denominator reproduces the 2026-11-16 report\n")
    lines = []
    for key, label in (("Kisialiou", "Kisialiou"), ("Adaptive (no chain)", "Adaptive (no chain)"), ("g1 library", "g1 library"), ("v2 library", "v2 library")):
        got = []
        for size in SIZES:
            g = G[size]
            sm = mean_cost(g["runs"], g["groups"][key], g["names"])
            got.append(statistics.mean(sm[n] / g["best_prev"][n] for n in g["names"]))
        doc = DOC_PREV_MASTER[key]
        lines.append([label, " / ".join(A.fmt(x) for x in got), " / ".join(A.fmt(x) for x in doc), "yes" if all(abs(a - b) < 0.00006 for a, b in zip(got, doc)) else "NO"])
    rep.append(A.md_table(["method", "recomputed, previous master (small / medium / large)", "docs/EXP12_CHAIN_ANALYSIS.md section 2", "equal to 4 decimals"], lines) + "\n")
    shift = []
    for size in SIZES:
        g = G[size]
        sm = mean_cost(g["runs"], g["groups"]["Kisialiou"], g["names"])
        shift.append(statistics.mean(sm[n] / g["best"][n] for n in g["names"]) - statistics.mean(sm[n] / g["best_prev"][n] for n in g["names"]))
    rep.append("Adding the new triple runs lowers the denominator on some datasets, so every ratio in this report is higher than the same ratio in the 2026-11-16 report: for Kisialiou by "
               + " / ".join(f"{x:+.4f}" for x in shift) + " (small / medium / large); compare rows within one table, never across the two reports.\n")
    return summary


# ----------------------------------------------------------------------------- 2. paired comparisons
def section_paired(G, rep: list, rng):
    rep.append("\n## 2. Paired comparisons per dataset (seed-mean against seed-mean)\n")
    rep.append("Geometric mean of cost A / cost B over the 50 datasets (below 1.0000 = A cheaper), 95% bootstrap interval resampling datasets, A cheaper / equal / dearer on that many datasets, exact Wilcoxon and sign test.\n")
    for size in SIZES:
        g = G[size]
        runs, groups, names = g["runs"], g["groups"], g["names"]
        tm = mean_cost(runs, groups[TRI], names)
        km = mean_cost(runs, groups["Kisialiou"], names)
        am = mean_cost(runs, groups["Adaptive (no chain)"], names)
        g1m = mean_cost(runs, groups["g1 library"], names)
        v2m = mean_cost(runs, groups["v2 library"], names)
        fm = {n: runs["fixed fcr>reloc"][n]["cost"] for n in names}
        k = len(groups["Kisialiou"])
        nt = len(groups[TRI])
        pr = [C.paired_row(f"triple ({nt} seeds)", tm, f"Kisialiou ({k} seeds)", km, names, rng),
              C.paired_row(f"triple ({nt} seeds)", tm, f"g1 library ({len(groups['g1 library'])} seeds)", g1m, names, rng),
              C.paired_row(f"triple ({nt} seeds)", tm, f"v2 library ({len(groups['v2 library'])} seeds)", v2m, names, rng),
              C.paired_row(f"triple ({nt} seeds)", tm, f"Adaptive ({k} seeds)", am, names, rng),
              C.paired_row(f"triple ({nt} seeds)", tm, "fixed fcr>reloc (1 run)", fm, names, rng),
              C.paired_row(f"g1 library ({len(groups['g1 library'])} seeds)", g1m, f"Kisialiou ({k} seeds)", km, names, rng)]
        if size != "large":
            t1 = mean_cost(runs, [m for m in groups[TRI] if int(m.split("s")[-1]) in FIRST_SERVER], names)
            t2 = mean_cost(runs, [m for m in groups[TRI] if int(m.split("s")[-1]) in SECOND_SERVER], names)
            pr.append(C.paired_row("triple seeds 45-46 (second server)", t2, "triple seeds 42-44 (first server)", t1, names, rng))
        rep.append(f"\n### {size}\n")
        rep.append(A.md_table(C.PAIR_HEADER, pr) + "\n")
        per = [C.paired_row(f"{m}", C.costs(runs[m], names), f"Kisialiou ({k} seeds)", km, names, rng) for m in groups[TRI]]
        rep.append("Each triple seed against the Kisialiou 3-seed mean:\n")
        rep.append(A.md_table(C.PAIR_HEADER, per) + "\n")


# ----------------------------------------------------------------------------- 3. fleet size versus polish, search effort
def fleet_pairs(runs, a_labels, b_labels, names, matched=False):
    pairs = list(zip(a_labels, b_labels)) if matched else [(a, b) for a in a_labels for b in b_labels]
    fewer = more = equal = wins = losses = 0
    logs = []
    for a, b in pairs:
        for n in names:
            fa, fb = runs[a][n]["fleet"], runs[b][n]["fleet"]
            if fa < fb:
                fewer += 1
            elif fa > fb:
                more += 1
            else:
                equal += 1
                c = runs[a][n]["cost"] / runs[b][n]["cost"]
                logs.append(math.log(c))
                wins += c < 1 - 1e-9
                losses += c > 1 + 1e-9
    return [f"{fewer}/{equal}/{more}", A.fmt(math.exp(statistics.mean(logs))) if logs else "", f"{wins}/{len(logs) - wins - losses}/{losses}"]


def section_fleet(G, output: Path, rep: list):
    rep.append("\n## 3. Fleet size versus polish, and search effort\n")
    rep.append("The mean ratio is decided by the datasets on which a run saves a vessel. Pairs = run x dataset. 'At equal fleet' compares the costs only where both runs use the same number of vessels.\n")
    for size in SIZES:
        g = G[size]
        runs, groups, names = g["runs"], g["groups"], g["names"]
        tri, lib, kis = groups[TRI], groups["g1 library"], groups["Kisialiou"]
        lib_m = [f"g1 s{int(m.split('s')[-1])}" for m in tri if f"g1 s{int(m.split('s')[-1])}" in runs]
        tri_m = [f"g1 triple s{int(m.split('s')[-1])}" for m in lib_m]
        rows = [["triple vs g1 library, same seed (matched)"] + fleet_pairs(runs, tri_m, lib_m, names, matched=True),
                [f"triple vs Kisialiou (every pair: {len(tri)} x {len(kis)} runs)"] + fleet_pairs(runs, tri, kis, names),
                [f"g1 library vs Kisialiou (every pair: {len(lib)} x {len(kis)} runs)"] + fleet_pairs(runs, lib, kis, names)]
        rep.append(f"\n### {size}\n")
        rep.append(A.md_table(["comparison", "A has fewer / equal / more vessels than B", "geometric mean cost A/B at equal fleet", "A cheaper / equal / dearer at equal fleet"], rows) + "\n")
        eff = []
        for label, dirs_by_seed in (("triple", [tri_dirs(output, size, s) for s in TRIPLE_SEEDS[size]]), ("g1 library", [A.job_dirs(output, "arm", size, s, "g1") for s in TRIPLE_SEEDS[size]])):
            per = []
            for d in dirs_by_seed:
                c = A.restart_counts(d)
                if c is not None:
                    per.append(statistics.mean(c["rl_improvement_mvp"][n] for n in names))
            eff.append(f"{label} {statistics.mean(per):.1f}" if per else f"{label} n/a")
        rep.append("Restarts of 300 iterations completed per dataset inside the same CPU budget (mean over datasets and seeds): " + "; ".join(eff) + "; Kisialiou 5 by definition.\n")


# ----------------------------------------------------------------------------- 4. seeds and servers
def section_seeds(G, rep: list):
    rep.append("\n## 4. Seed spread and the two servers\n")
    rows = []
    for size in SIZES:
        g = G[size]
        runs, groups, names = g["runs"], g["groups"], g["names"]
        for label, members in (("triple", groups[TRI]), ("g1 library", groups["g1 library"]), ("v2 library", groups["v2 library"]), ("Kisialiou", groups["Kisialiou"]), ("Adaptive", groups["Adaptive (no chain)"])):
            r = [statistics.mean(runs[m][n]["cost"] / g["best"][n] for n in names) for m in members]
            rows.append([size, label, len(members), " / ".join(A.fmt(x) for x in r), A.fmt(sd(r)) if len(r) > 1 else ""])
    rep.append(A.md_table(["size", "arm", "seeds", "mean ratio of each seed (new master denominator)", "SD between seeds"], rows) + "\n")
    rep.append("Triple seeds 42-44 were trained and evaluated on the first server, 45-46 on the second (same CCX33 type; the second was 1-3% faster on the speed probe, about 0.02% in cost). "
               "The paired row 'seeds 45-46 against seeds 42-44' in section 2 is the check that the two servers agree.\n")


# ----------------------------------------------------------------------------- 5. where the triple wins: demand factor and time-window level
def section_groups(G, rep: list):
    rep.append("\n## 5. By demand factor and time-window level (descriptive only: 3-17 datasets per cell)\n")
    rep.append("Geometric mean of the triple (all seeds, seed-mean) over Kisialiou (3-seed mean) and over the g1 library, per group of datasets; W/T/L = triple cheaper / equal / dearer than Kisialiou.\n")
    pat = re.compile(r"_tw(\d+)_df(\d)_")
    for size in SIZES:
        g = G[size]
        runs, groups, names = g["runs"], g["groups"], g["names"]
        tm = mean_cost(runs, groups[TRI], names)
        km = mean_cost(runs, groups["Kisialiou"], names)
        lm = mean_cost(runs, groups["g1 library"], names)
        rows = []
        for kind, idx in (("demand factor df", 2), ("time window tw", 1)):
            keys = sorted({pat.search(n).group(idx) for n in names})
            for key in keys:
                sub = [n for n in names if pat.search(n).group(idx) == key]
                a = [tm[n] / km[n] for n in sub]
                b = [lm[n] / km[n] for n in sub]
                c = [tm[n] / lm[n] for n in sub]
                w = sum(x < 1 - 1e-9 for x in a)
                l = sum(x > 1 + 1e-9 for x in a)
                rows.append([f"{kind} {key}", len(sub), A.fmt(math.exp(statistics.mean(map(math.log, a)))), f"{w}/{len(sub) - w - l}/{l}",
                             A.fmt(math.exp(statistics.mean(map(math.log, b)))), A.fmt(math.exp(statistics.mean(map(math.log, c))))])
        rep.append(f"\n### {size}\n")
        rep.append(A.md_table(["group", "datasets", "triple / Kisialiou (geometric mean)", "triple W/T/L vs Kisialiou", "g1 library / Kisialiou", "triple / g1 library"], rows) + "\n")


# ----------------------------------------------------------------------------- 6. operator mix
def read_ops(path: str):
    df = pd.read_csv(path, usecols=["iteration", "restart_id", "operator_type", "operator_name"], low_memory=False)
    df = df[df["operator_type"].isin(["destroy", "repair", "improvement"])]
    d = df[df["operator_type"] == "destroy"][["restart_id", "iteration", "operator_name"]].rename(columns={"operator_name": "d"})
    r = df[df["operator_type"] == "repair"][["restart_id", "iteration", "operator_name"]].rename(columns={"operator_name": "r"})
    imp = df[df["operator_type"] == "improvement"]
    if imp.duplicated(["restart_id", "iteration"]).any():
        i = imp.groupby(["restart_id", "iteration"])["operator_name"].agg(">".join).reset_index().rename(columns={"operator_name": "i"})
    else:
        i = imp[["restart_id", "iteration", "operator_name"]].rename(columns={"operator_name": "i"})
    m = d.merge(r, on=["restart_id", "iteration"], how="left").merge(i, on=["restart_id", "iteration"], how="left")
    m["i"] = m["i"].fillna("none")
    m["r"] = m["r"].fillna("?")
    return collections.Counter(zip(m["d"], m["r"], m["i"]))


def section_mix(output: Path, rep: list, workers: int):
    rep.append("\n## 6. What the triple policies play (logged restarts, sampled decisions)\n")
    rep.append("Share of decisions per destroy / repair / improvement operator and per triple (48 possible). 'effective triples' = 1 / sum of squared shares (48 = uniform, 1 = one triple).\n")
    jobs = {}
    for size in SIZES:
        for seed in TRIPLE_SEEDS[size]:
            files = []
            for pre in ("exp12t", "exp12tx") if size == "large" else ("exp12t",):
                files += glob.glob(str(REPO / "logs" / f"{pre}__g1__gain_time_v1__{size}__s{seed}__sh*" / "operator_usage_rl_improvement_mvp__*.csv"))
            jobs[(size, seed)] = sorted(files)
    allfiles = [(k, f) for k, fs in jobs.items() for f in fs]
    combos = {k: collections.Counter() for k in jobs}
    with cf.ProcessPoolExecutor(max_workers=workers) as ex:
        for (k, _), c in zip(allfiles, ex.map(read_ops, [f for _, f in allfiles], chunksize=4)):
            combos[k].update(c)
    for size in SIZES:
        rows = []
        agg = collections.Counter()
        for seed in TRIPLE_SEEDS[size]:
            c = combos[(size, seed)]
            tot = sum(c.values())
            if not tot:
                rows.append([f"s{seed}", 0, "", "", "", "", ""])
                continue
            agg.update(c)
            dest, rep_, imp = collections.Counter(), collections.Counter(), collections.Counter()
            for (d, r, i), v in c.items():
                dest[d] += v
                rep_[r] += v
                imp[i] += v
            top = lambda x: max(x.items(), key=lambda kv: kv[1])
            p = np.array(list(c.values()), dtype=float) / tot
            rows.append([f"s{seed}", tot, f"{top(dest)[0]} {top(dest)[1] / tot:.2f}", f"{top(rep_)[0]} {top(rep_)[1] / tot:.2f}", f"{top(imp)[0]} {top(imp)[1] / tot:.2f}",
                         f"{max(c.values()) / tot:.2f}", f"{1.0 / float((p ** 2).sum()):.1f}"])
        rep.append(f"\n### {size}\n")
        rep.append(A.md_table(["seed", "decisions", "top destroy", "top repair", "top improvement", "top triple share", "effective triples"], rows) + "\n")
        tot = sum(agg.values())
        if tot:
            for kind, pos in (("destroy", 0), ("repair", 1), ("improvement", 2)):
                cc = collections.Counter()
                for key, v in agg.items():
                    cc[key[pos]] += v
                rep.append(f"- all seeds, {kind}: " + ", ".join(f"{k} {v / tot:.3f}" for k, v in cc.most_common(6)))
            rep.append("")


# ----------------------------------------------------------------------------- per-dataset CSV
def write_csv(G, out_dir: Path):
    cols = [("Kisialiou (3-seed mean)", lambda g: g["groups"]["Kisialiou"]), ("Adaptive (3-seed mean)", lambda g: g["groups"]["Adaptive (no chain)"]),
            ("g1 library (mean of seeds)", lambda g: g["groups"]["g1 library"]), ("v2 library (mean of seeds)", lambda g: g["groups"]["v2 library"]),
            ("triple (mean of seeds)", lambda g: g["groups"][TRI])]
    path = out_dir / "ratio_table_per_dataset_new_master.csv"
    allrows = []
    with path.open("w", newline="") as h:
        w = csv.writer(h)
        w.writerow(["dataset"] + [c for c, _ in cols])
        for size in SIZES:
            g = G[size]
            rows = []
            for n in g["names"]:
                row = [statistics.mean(g["runs"][m][n]["cost"] for m in f(g)) / g["best"][n] for _, f in cols]
                rows.append(row)
                w.writerow([n] + [A.fmt(x) for x in row])
            allrows += rows
            w.writerow([f"AVERAGE {size} ({len(rows)} datasets)"] + [A.fmt(statistics.mean(c)) for c in zip(*rows)])
        w.writerow([f"OVERALL AVERAGE ({len(allrows)} datasets)"] + [A.fmt(statistics.mean(c)) for c in zip(*allrows)])
    return path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--output-dir", type=Path, default=REPO / "output")
    ap.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis" / "triple")
    ap.add_argument("--no-mix", action="store_true", help="skip the operator-mix section (reads about 2.6 GB of logs)")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261120)
    G = build(args.output_dir)
    rep = ["# The triple arm (op_triple_v2, g1 reward) against the previous best (written 2026-11-20)", "",
           "Seeds: small / medium 42-46 (42-44 first server, 45-46 second server), large 42-44 on 50 instances. Baselines: Kisialiou and adaptive, 3 evaluation seeds each. "
           "Unit = the dataset; one denominator (the new master denominator, section 1); all references of the new jobs were checked to be identical to the frozen ones."]
    section_master(G, args.out, rep)
    section_paired(G, rep, rng)
    section_fleet(G, args.output_dir, rep)
    section_seeds(G, rep)
    section_groups(G, rep)
    if not args.no_mix:
        section_mix(args.output_dir, rep, args.workers)
    path = write_csv(G, args.out)
    shown = path.relative_to(REPO) if path.is_relative_to(REPO) else path     # an --out folder outside the repo is allowed (used to verify the frozen copy)
    rep.append(f"\nPer-dataset table (rows = datasets, columns = methods, size-group and overall average rows): `{shown}`\n")
    text = "\n".join(rep)
    (args.out / "report_triple.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
