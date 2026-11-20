#!/usr/bin/env python3
"""Tax-sweep analysis on the VALIDATION set, with the decision rule that was fixed on 2026-11-13 before any result existed.

PRE-DECLARED RULE (docs/EXP12_CHAIN_ANALYSIS.md repeats it; never applied to the test set):
  * candidate 'g2' = the arm with the lowest mean over (small seed-mean, medium) of the geometric-mean cost ratio against Kisialiou,
    among the arms whose minimum-fleet count is not below g1's;
  * if no arm beats g1 by more than the seed spread (g1 seed 42 against seed 43 on small), g1 stays;
  * g2 would then run on the test set with the same protocol and be reported next to v2 and g1 whatever the outcome.

Unit of analysis = the dataset (final best cost of the whole consecutive search; restarts are parts of one search). Two denominators, each named where used:
  (D1) the decision metric uses Kisialiou's final cost on the same dataset (as pre-declared);
  (D2) the Kisialiou-paper-style tables (1.0000 = best) use the cheapest final cost of ANY run listed for that size on that dataset.

    python scripts/analyze_exp12_sweep.py [--output-dir output] [--out output/exp12_analysis/sweep]
"""
from __future__ import annotations

import argparse
import csv
import math
import statistics
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp12 as A  # noqa: E402  (read_results, wilcoxon_p, sign_test_p, bootstrap_gmean_ci, restart_counts, fmt, md_table)

REPO = A.REPO
# key, reward name in the folder, tax per ms, late bonus
ARMS = [("g1", "gain_time_v1", "3e-3", "0"),
        ("tx1e3", "gain_time_tax1e-3_late0_v2", "1e-3", "0"),
        ("tx3e4", "gain_time_tax3e-4_late0_v2", "3e-4", "0"),
        ("tx1e4", "gain_time_tax1e-4_late0_v2", "1e-4", "0"),
        ("tx3e5", "gain_time_tax3e-5_late0_v2", "3e-5", "0"),
        ("tx0", "gain_time_tax0_late0_v2", "0", "0"),
        ("lb3e3", "gain_time_tax3e-3_late10_v2", "3e-3", "10"),
        ("lb3e4", "gain_time_tax3e-4_late10_v2", "3e-4", "10")]
SIZES = {"small": ("exp12val_sweepS", (42, 43)), "medium": ("exp12val_sweepM", (42,))}
DESC = {k: (f"tax {tax}/ms" + (f" + late bonus {lb}" if lb != "0" else "")) for k, _, tax, lb in ARMS}


def gm(values):
    return math.exp(statistics.mean(math.log(v) for v in values))


def load(output: Path, size: str):
    prefix, seeds = SIZES[size]
    runs = {}      # label -> dataset -> rec
    ref = None
    arm_runs = {}  # key -> {seed: dataset -> rec}
    for key, reward, _, _ in ARMS:
        for seed in seeds:
            d = output / f"{prefix}__{key}__{reward}__{size}__s{seed}"
            parts = A.read_results(d)
            if parts is None:
                continue
            arm_runs.setdefault(key, {})[seed] = parts["rl_improvement_mvp"]
            runs[f"{key} s{seed}"] = parts["rl_improvement_mvp"]
            cur = {"Kisialiou": parts["kisialiou"], "Adaptive (no chain)": parts["baseline"]}
            if ref is None:
                ref = {k: dict(v) for k, v in cur.items()}
            else:
                for k, rows in cur.items():
                    for n, rec in rows.items():
                        if abs(ref[k][n]["cost"] - rec["cost"]) > A.EPS:
                            raise SystemExit(f"{size}: the {k} reference of {n} differs between jobs ({d.name})")
    refdir = output / f"{prefix}__reference__{size}"
    parts = A.read_results(refdir)
    if parts is not None and ref is not None:      # the stand-alone reference job must agree with the copies inside the arm jobs
        for k, mode in (("Kisialiou", "kisialiou"), ("Adaptive (no chain)", "baseline")):
            for n, rec in parts[mode].items():
                if n in ref[k] and abs(ref[k][n]["cost"] - rec["cost"]) > A.EPS:
                    raise SystemExit(f"{size}: reference job disagrees with the arm jobs on {n} ({k})")
    return ref, runs, arm_runs


def analyse(size: str, output: Path, report: list, out_dir: Path, rng):
    ref, runs, arm_runs = load(output, size)
    names = sorted(set(ref["Kisialiou"]).intersection(*[set(r) for r in runs.values()]))
    allm = {**ref, **runs}
    best = {n: min(allm[m][n]["cost"] for m in allm) for n in names}
    bestfleet = {n: min(allm[m][n]["fleet"] for m in allm) for n in names}
    kis = {n: allm["Kisialiou"][n]["cost"] for n in names}
    seeds_of = {k: sorted(v) for k, v in arm_runs.items()}
    seedmean = {k: {n: statistics.mean(arm_runs[k][s][n]["cost"] for s in seeds_of[k]) for n in names} for k in arm_runs}
    report.append(f"\n## {size} validation ({len(names)} instances; arms with a finished run: {', '.join(arm_runs)})\n")
    report.append("Denominator D1 (decision metric, as pre-declared): Kisialiou's final cost on the same dataset. Ratio below 1.0000 = cheaper than Kisialiou. Unit: the dataset.\n")

    stats = {}
    rows = []
    for key, _, tax, lb in ARMS:
        if key not in arm_runs:
            continue
        per_seed_gm = {s: gm(arm_runs[key][s][n]["cost"] / kis[n] for n in names) for s in seeds_of[key]}
        gm_seedmean = gm(seedmean[key][n] / kis[n] for n in names)
        mf = {s: sum(arm_runs[key][s][n]["fleet"] == bestfleet[n] for n in names) for s in seeds_of[key]}
        wins = {s: sum(arm_runs[key][s][n]["cost"] < kis[n] - A.EPS for n in names) for s in seeds_of[key]}
        loss = {s: sum(arm_runs[key][s][n]["cost"] > kis[n] + A.EPS for n in names) for s in seeds_of[key]}
        stats[key] = {"per_seed_gm": per_seed_gm, "gm_seedmean": gm_seedmean, "mean_of_seed_gm": statistics.mean(per_seed_gm.values()),
                      "minfleet": mf, "minfleet_mean": statistics.mean(mf.values())}
        rows.append([f"{key} ({DESC[key]})", ", ".join(f"s{s} {A.fmt(v)}" for s, v in per_seed_gm.items()), A.fmt(gm_seedmean), A.fmt(stats[key]["mean_of_seed_gm"]),
                     ", ".join(f"s{s} {mf[s]}" for s in seeds_of[key]), ", ".join(f"s{s} {wins[s]}/{len(names)-wins[s]-loss[s]}/{loss[s]}" for s in seeds_of[key])])
    rows.append(["Adaptive (no chain), for reference", "", A.fmt(gm(allm["Adaptive (no chain)"][n]["cost"] / kis[n] for n in names)), "",
                 str(sum(allm["Adaptive (no chain)"][n]["fleet"] == bestfleet[n] for n in names)), ""])
    rows.append(["Kisialiou", "", "1.0000", "", str(sum(allm["Kisialiou"][n]["fleet"] == bestfleet[n] for n in names)), ""])
    report.append(A.md_table(["arm", "geometric mean cost / Kisialiou, per seed", "of the seed-mean cost per dataset", "mean of the per-seed values",
                              "datasets with the minimum fleet (per seed)", "W/T/L vs Kisialiou (per seed)"], rows))
    report.append("\n'minimum fleet' = the run uses as few vessels as the best run of any method on that dataset (best over every run listed for this size). "
                  "Seed-mean rows use the mean cost of the seeds per dataset.\n")

    # paired against g1 and Kisialiou (seed-mean cost per dataset)
    pair_rows = []
    cost_of = lambda d: {n: d[n] for n in names}
    def paired(a_label, a_cost, b_label, b_cost):
        d = [a_cost[n] / b_cost[n] for n in names]
        logs = [math.log(x) for x in d]
        lo, hi = A.bootstrap_gmean_ci(logs, rng)
        wins = sum(x < 1 - 1e-9 for x in d)
        losses = sum(x > 1 + 1e-9 for x in d)
        return [a_label, b_label, A.fmt(math.exp(statistics.mean(logs))), f"{A.fmt(lo)}..{A.fmt(hi)}", f"{wins}/{len(d)-wins-losses}/{losses}",
                A.fmt_p(A.wilcoxon_p([-x for x in logs])), A.fmt_p(A.sign_test_p(wins, losses))]
    for key in arm_runs:
        pair_rows.append(paired(f"{key} seed-mean", seedmean[key], "Kisialiou", kis))
    for key in arm_runs:
        if key != "g1":
            pair_rows.append(paired(f"{key} seed-mean", seedmean[key], "g1 seed-mean", seedmean["g1"]))
    report.append("\n### Paired per dataset (A vs B, seed-mean cost per dataset)\n")
    report.append(A.md_table(["A", "B", "geometric mean cost A/B", "95% bootstrap CI (datasets)", "A cheaper / equal / dearer", "Wilcoxon p", "sign test p"], pair_rows))
    report.append("\nWith 50 datasets the bootstrap interval of a geometric mean is typically about +-0.01 on small and +-0.015 on medium: differences of that size are noise.\n")

    # search effort
    eff_rows = []
    for key, reward, _, _ in ARMS:
        if key not in arm_runs:
            continue
        counts = []
        for s in seeds_of[key]:
            rc = A.restart_counts([output / f"{SIZES[size][0]}__{key}__{reward}__{size}__s{s}"])
            if rc is not None:
                counts.append(statistics.mean(rc["rl_improvement_mvp"][n] for n in names if n in rc["rl_improvement_mvp"]))
        if counts:
            eff_rows.append([key, f"{statistics.mean(counts):.1f}", ", ".join(f"{c:.1f}" for c in counts)])
    if eff_rows:
        report.append("\n### Search effort: restarts of 300 iterations completed per dataset inside the same CPU budget (a footnote about effort, not evidence about performance)\n")
        report.append(A.md_table(["arm", "mean restarts per dataset", "per seed"], eff_rows))
        report.append("")

    # Kisialiou-paper-style table, denominator D2
    path = out_dir / f"ratio_table_sweep_{size}.csv"
    cols = ["Kisialiou", "Adaptive (no chain)"] + [f"{k} (seed-mean)" for k in arm_runs]
    with path.open("w", newline="") as handle:
        w = csv.writer(handle)
        w.writerow(["dataset"] + cols)
        table = {n: [allm["Kisialiou"][n]["cost"] / best[n], allm["Adaptive (no chain)"][n]["cost"] / best[n]] + [seedmean[k][n] / best[n] for k in arm_runs] for n in names}
        for n in names:
            w.writerow([n] + [A.fmt(x) for x in table[n]])
        w.writerow([f"AVERAGE {size} ({len(names)} datasets)"] + [A.fmt(statistics.mean(c)) for c in zip(*table.values())])
    avg = [statistics.mean(c) for c in zip(*table.values())]
    report.append("\n### Kisialiou-paper-style average row (denominator D2: the cheapest final cost of any run of any listed method on the dataset; 1.0000 = best; arms = seed-mean cost)\n")
    report.append(A.md_table(cols, [[A.fmt(x) for x in avg]]))
    report.append(f"\nPer-instance table: `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")
    return {"names": names, "stats": stats, "seeds": seeds_of, "arm_runs": arm_runs, "seedmean": seedmean, "kis": kis, "bestfleet": bestfleet, "avg_best": dict(zip(cols, avg))}


def decide(res, report: list):
    small, medium = res["small"], res["medium"]
    keys = [k for k, *_ in ARMS if k in small["stats"] and k in medium["stats"]]
    spread = abs(small["stats"]["g1"]["per_seed_gm"][42] - small["stats"]["g1"]["per_seed_gm"][43])
    report.append("\n## Decision rule applied literally\n")
    report.append("Pre-declared on 2026-11-13: g2 = the arm with the lowest mean over (small seed-mean, medium) of the geometric-mean cost ratio against Kisialiou, among the arms whose "
                  "minimum-fleet count is not below g1's; if no arm beats g1 by more than the seed spread (g1 seed 42 against seed 43 on small) g1 stays.\n")
    report.append(f"Seed spread of g1 on small (|gm(s42) - gm(s43)| of the cost ratio against Kisialiou): **{A.fmt(spread)}**. "
                  "Arms without a medium run (tx1e3 and lb3e3 were small-only by design) cannot be scored by the rule; their small result is in the table above.\n")
    rows = []
    for k in keys:
        sc = statistics.mean([small["stats"][k]["gm_seedmean"], medium["stats"][k]["gm_seedmean"]])
        mf_small = small["stats"][k]["minfleet_mean"]
        mf_med = medium["stats"][k]["minfleet"][42]
        rows.append((k, sc, small["stats"][k]["gm_seedmean"], medium["stats"][k]["gm_seedmean"], mf_small, mf_med))
    g1row = next(r for r in rows if r[0] == "g1")
    out_rows = []
    verdict = {}
    for k, sc, s, m, mfs, mfm in rows:
        gain = g1row[1] - sc
        elig_strict = mfs >= g1row[4] - 1e-9 and mfm >= g1row[5]
        elig_total = (mfs + mfm) >= (g1row[4] + g1row[5]) - 1e-9
        verdict[k] = (sc, gain, elig_strict, elig_total)
        out_rows.append([f"{k} ({DESC[k]})", A.fmt(s), A.fmt(m), A.fmt(sc), A.fmt(gain), f"{mfs:.1f} / {mfm}", "yes" if elig_strict else "no", "yes" if elig_total else "no",
                         "yes" if gain > spread else "no"])
    report.append(A.md_table(["arm", "small seed-mean gm vs Kisialiou", "medium gm vs Kisialiou", "score = mean of the two", "score gain over g1 (positive = better)",
                              "min-fleet datasets small (seed mean) / medium", "min-fleet not below g1 (each size)", "min-fleet not below g1 (sum of sizes)", "gain > seed spread"], out_rows))
    elig = {k: v for k, v in verdict.items() if v[2]}
    best_k = min(elig, key=lambda k: verdict[k][0]) if elig else None
    lines = []
    if best_k is None or best_k == "g1":
        lines.append("Lowest score among eligible arms: g1 itself.")
        decision = "g1 stays"
    else:
        sc, gain, _, _ = verdict[best_k]
        decision = f"candidate {best_k} (gain {A.fmt(gain)} against a seed spread of {A.fmt(spread)})" if gain > spread else "g1 stays"
        lines.append(f"Lowest score among arms that satisfy the fleet condition (strict reading): {best_k} with {A.fmt(sc)} (g1: {A.fmt(g1row[1])}), gain {A.fmt(gain)} against a seed spread of {A.fmt(spread)}.")
    elig_t = {k: v for k, v in verdict.items() if v[3]}
    best_t = min(elig_t, key=lambda k: verdict[k][0]) if elig_t else None
    lines.append(f"Under the looser fleet reading (sum over both sizes) the lowest-score eligible arm is {best_t}.")
    report.append("\n" + " ".join(lines))
    report.append(f"\n**Outcome of the rule: {decision}.**\n")
    return decision, verdict, spread


def plot(res, out_dir: Path, report: list):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    taus = {"0": 1e-5}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0), sharey=False)
    for ax, size in zip(axes, ("small", "medium")):
        st = res[size]["stats"]
        for key, _, tax, lb in ARMS:
            if key not in st:
                continue
            x = taus.get(tax, float(tax))
            marker = "s" if lb != "0" else "o"
            color = "#c8782b" if lb != "0" else "#2a6fbb"
            for s, v in st[key]["per_seed_gm"].items():
                ax.plot(x, v, marker, color=color, alpha=0.35, ms=6)
            ax.plot(x, st[key]["gm_seedmean"], marker, color=color, ms=9, mfc="none" if len(st[key]["per_seed_gm"]) == 1 else color)
            ax.annotate(key, (x, st[key]["gm_seedmean"]), textcoords="offset points", xytext=(5, 5), fontsize=8)
        ax.axhline(1.0, color="#1f1f1f", lw=1)
        ax.set_xscale("log")
        ax.set_xlabel("time tax per ms (the point at 1e-5 is tax 0)")
        ax.set_ylabel("geometric mean cost / Kisialiou cost per dataset")
        ax.set_title(f"{size} validation")
        ax.grid(alpha=0.25)
    fig.suptitle("blue circles = tax only, orange squares = with late bonus 10; light = single seed, large = seed mean", fontsize=9)
    fig.tight_layout()
    path = out_dir / "sweep_tax_vs_cost.png"
    fig.savefig(path, dpi=160)
    plt.close(fig)
    report.append(f"\nFigure (geometric mean cost ratio vs tax; light points = single seeds, large point = seed mean): `{path.relative_to(REPO) if path.is_relative_to(REPO) else path}`\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=REPO / "output")
    parser.add_argument("--out", type=Path, default=REPO / "output" / "exp12_analysis" / "sweep")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261116)
    report = ["# Tax sweep (validation set) and the pre-declared decision rule", ""]
    res = {size: analyse(size, args.output_dir, report, args.out, rng) for size in ("small", "medium")}
    decide(res, report)
    plot(res, args.out, report)
    text = "\n".join(report)
    (args.out / "report.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
