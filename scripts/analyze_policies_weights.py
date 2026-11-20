#!/usr/bin/env python3
"""Overview: operator weights in the two baselines and the policies the learned Experiment 12 arms play (written 2026-11-16).

    python scripts/analyze_policies_weights.py collect-baselines [--sizes small,medium,large] [--workers 3]
    python scripts/analyze_policies_weights.py collect-learned   [--arms g1,v2] [--sizes small,medium,large]
    python scripts/analyze_policies_weights.py report            [--out output/exp12_analysis/policies_weights]

Baselines (collect-baselines). The operator-usage logs of the frozen references (logs/exp11__reference__*, exp12x__reference__*, exp12r43__reference__*, exp12r44__reference__*: seeds 42 / 43 / 44,
50 test instances per size) hold, for Kisialiou's original ALNS (its first 5 restarts = all of them) and for the adaptive ALNS (its first 20 restarts), the destroy and the repair operator the
roulette wheel picked at every iteration and the weight of that operator read AFTER the iteration's weight update. The weight VECTORS (3 destroy x 4 repair operators of adaptive_weighted_v2) are
rebuilt by replaying the engine's update rule on the logged outcomes; the replay is checked against every logged weight (match rate in the report).

Engine rules replayed (rust_alns/src/alns/context.rs, engine.rs, acceptance.rs; interval from rl/rl_alns_environment.py):
  * every restart is a new engine: weights start at 1.0 for every operator;
  * score of the picked destroy and the picked repair operator: 25 for a new best, 15 for a candidate better than the current solution, 20 for any other accepted candidate (simulated annealing,
    cost-neutral candidates are accepted with probability 1); from iteration floor(0.85 x 300) = 255 on (aggressive phase) only a new best is rewarded;
  * the count of an operator is increased ONLY when it is rewarded (reward_operator); every 50 iterations (Kisialiou et al. Table 1, delta = 50 for restarts below 500 iterations)
    w <- 0.4 w + 0.6 x score / max(count, 1); scores and counts are reset; no weight floor.
  Time axis: "block" b = iterations 50 b + 1 .. 50 b + 50; the weights are constant inside a block, so a block is one weight vector (block 1 is uniform by construction).

Learned arms (collect-learned): the sequence (e.g. fcr>reloc, none) played at every logged decision of the g1 and v2 evaluation runs (logs/exp12__*, exp12x__*), counted per restart and phase.

Unit of every share: the logged decisions (descriptive; no performance comparison is made here). Dependence of the selection on the instance is measured per dataset: mean total-variation distance of a
dataset's selection mix from the pooled mix, against the same distance when whole restarts are shuffled across the datasets of the same size and seed (permutation null).
"""
from __future__ import annotations

import argparse
import glob
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

SIGMA = (25.0, 15.0, 20.0)
GAMMA = 0.6
SEG = 50
AGGR_FROM = 255
NBLK = 6
DEST = ("random", "shaw", "worst")
REP = ("first-fit", "greedy", "regret-2", "regret-3")
OPS = DEST + REP
DEST_PREFIX = ("random_visit", "shaw_removal", "worst_visit")
REP_MAP = {"first_fit_insertion_v1": 0, "deep_greedy_rank_1": 1, "k_regret_2": 2, "k_regret_3": 3}
KINDS = {"kisialiou": "Kisialiou", "baseline": "Adaptive"}
SEED_PREFIXES = {42: ("exp11", "exp12x"), 43: ("exp12r43",), 44: ("exp12r44",)}
NAME = re.compile(r"_test_tw(\d{3})_df(\d)_(\d{2})$")
DEFAULT_OUT = REPO / "output" / "exp12_analysis" / "policies_weights"


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- baselines

def dest_idx(name: str) -> int:
    for i, k in enumerate(DEST_PREFIX):
        if name.startswith(k):
            return i
    raise ValueError(f"unknown destroy operator {name}")


def baseline_files(size: str, seed: int, kind: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for prefix in SEED_PREFIXES[seed]:
        for f in sorted(glob.glob(f"{REPO}/logs/{prefix}__reference__{size}__c*/operator_usage_{kind}__{size}__*__seed{seed}.csv")):
            m = re.search(rf"__({size}_test_[a-z0-9_]+)__seed{seed}\.csv$", f)
            out[m.group(1)] = f
    return out


def iteration_table(path: str) -> pd.DataFrame:
    """One row per (restart, iteration): picked operators, the logged weights, outcome flags, current cost before and candidate cost (cost after the last step of the iteration)."""
    df = pd.read_csv(path, usecols=["restart_id", "iteration", "operator_type", "operator_name", "operator_weight", "accepted", "is_new_best", "cost_before", "cost_after"], low_memory=False)
    df = df[df["iteration"] > 0]
    d = df[df.operator_type == "destroy"].set_index(["restart_id", "iteration"])
    r = df[df.operator_type == "repair"].set_index(["restart_id", "iteration"])
    last = df.groupby(["restart_id", "iteration"], sort=False)["cost_after"].last()
    truth = lambda s: s.astype(bool) if s.dtype != object else s.map(lambda v: str(v).lower() == "true")
    out = pd.DataFrame({"d_name": d.operator_name, "d_w": d.operator_weight, "r_name": r.operator_name, "r_w": r.operator_weight,
                        "acc": truth(d.accepted), "nb": truth(d.is_new_best), "cur": d.cost_before, "cand": last.reindex(d.index)})
    return out.reset_index()


def replay_file(path: str) -> dict:
    tab = iteration_table(path)
    rids = sorted(tab.restart_id.unique())
    nr = len(rids)
    W = np.full((nr, NBLK, 7), np.nan)
    N = np.zeros((nr, NBLK, 7))
    R = np.zeros((nr, NBLK, 7, 4))  # outcome classes: 0 new best, 1 better than current, 2 accepted and worse, 3 accepted and cost-neutral (classes 2 and 3 both score 20)
    nit = np.zeros((nr, NBLK))
    ok = bad = 0
    worst = 0.0
    for ri, (rid, g) in enumerate(tab.groupby("restart_id", sort=True)):
        a_idx = g.d_name.map(dest_idx).to_numpy()
        b_idx = g.r_name.map(REP_MAP).to_numpy()
        wd, wr = np.ones(3), np.ones(4)
        sd, sr, cd, cr = np.zeros(3), np.zeros(4), np.zeros(3), np.zeros(4)
        last_b = -1
        for t, a, b_, acc, nb, cand, cur, dw, rw in zip(g.iteration.to_numpy(), a_idx, b_idx, g.acc.to_numpy(), g.nb.to_numpy(), g.cand.to_numpy(), g.cur.to_numpy(), g.d_w.to_numpy(), g.r_w.to_numpy()):
            blk = (t - 1) // SEG
            if blk != last_b:
                if blk < NBLK:
                    W[ri, blk, :3] = wd
                    W[ri, blk, 3:] = wr
                last_b = blk
            if blk < NBLK:
                N[ri, blk, a] += 1
                N[ri, blk, 3 + b_] += 1
                nit[ri, blk] += 1
            if nb:
                k = 0
            elif t - 1 >= AGGR_FROM:
                k = -1
            elif cand < cur - 1e-6:
                k = 1 if acc else -1  # clearly cheaper but not accepted: an infeasible candidate (candidate_valid = false), discarded without reward
            elif cand < cur:
                k = 1  # cheaper by float noise only: the engine compares strictly, so it counts as better than the current solution (the log still says accepted = False)
            elif cand <= cur + 1e-6:  # the same solution (cost-neutral up to float noise): accepted with probability exp(0) = 1
                k = 3
            elif acc:
                k = 2
            else:
                k = -1
            if k >= 0:
                score = SIGMA[min(k, 2)]
                sd[a] += score; cd[a] += 1
                sr[b_] += score; cr[b_] += 1
                if blk < NBLK:
                    R[ri, blk, a, k] += 1
                    R[ri, blk, 3 + b_, k] += 1
            if t % SEG == 0:
                wd = (1 - GAMMA) * wd + GAMMA * sd / np.maximum(cd, 1)
                wr = (1 - GAMMA) * wr + GAMMA * sr / np.maximum(cr, 1)
                sd[:] = 0; sr[:] = 0; cd[:] = 0; cr[:] = 0
            for pred, got in ((wd[a], dw), (wr[b_], rw)):
                if abs(pred - got) <= 1e-6 * max(1.0, abs(got)):
                    ok += 1
                else:
                    bad += 1
                    worst = max(worst, abs(pred - got) / max(abs(got), 1e-12))
    return {"W": W, "N": N, "R": R, "nit": nit, "ok": ok, "bad": bad, "worst": worst, "rid": np.array(rids)}


def to_frame(meta: dict, res: dict) -> pd.DataFrame:
    nr, nb, no = res["N"].shape
    i = np.indices((nr, nb, no))
    df = pd.DataFrame({"restart": res["rid"][i[0].ravel()], "block": i[1].ravel(), "op": i[2].ravel(), "w": res["W"].ravel(), "n": res["N"].ravel(),
                       "r0": res["R"][..., 0].ravel(), "r1": res["R"][..., 1].ravel(), "r2": res["R"][..., 2].ravel(), "r3": res["R"][..., 3].ravel(),
                       "nit": res["nit"][i[0].ravel(), i[1].ravel()]})
    df = df[df["nit"] > 0].copy()
    for k, v in meta.items():
        df[k] = v
    return df


def _work(args):
    meta, path = args
    res = replay_file(path)
    return meta, res["ok"], res["bad"], res["worst"], to_frame(meta, res)


def collect_baselines(sizes: list[str], out: Path, workers: int) -> None:
    jobs = []
    for size in sizes:
        for seed in SEED_PREFIXES:
            for kind in KINDS:
                for ds, path in baseline_files(size, seed, kind).items():
                    jobs.append(({"size": size, "seed": seed, "kind": kind, "dataset": ds}, path))
    print(f"{len(jobs)} log files", flush=True)
    frames, match = [], {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for n, (meta, ok, bad, worst, fr) in enumerate(ex.map(_work, jobs, chunksize=4), 1):
            frames.append(fr)
            key = (meta["size"], meta["kind"])
            m = match.setdefault(key, [0, 0, 0, 0.0])
            m[0] += ok; m[1] += bad; m[2] += int(bad > 0); m[3] = max(m[3], worst)
            if n % 100 == 0:
                print(f"  {n}/{len(jobs)}", flush=True)
    df = pd.concat(frames, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "baseline_blocks.csv.gz", index=False)
    pd.DataFrame([{"size": k[0], "kind": k[1], "logged_weights_matched": v[0], "mismatched": v[1], "files_with_a_mismatch": v[2], "max_relative_error_of_mismatches": v[3]} for k, v in sorted(match.items())]).to_csv(out / "baseline_replay_match.csv", index=False)
    print(df.shape, "rows written;", {k: v for k, v in match.items()})


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- learned

SEQ_ABB = {"voyage_number_reduction_v1": "vnr", "fleet_and_cost_reduction_kisialiou_v1": "fcr", "deep_relocation_v10": "reloc", "deep_swap_v10": "swap"}


def collect_learned(arms: list[str], sizes: list[str], out: Path) -> None:
    import analyze_exp12_sequences as S  # noqa: E402

    rows = []
    for arm in arms:
        for size in sizes:
            for seed in S.SEEDS[arm][size]:
                t = S.load_job(size, arm, seed)
                if t is None:
                    continue
                t = t.copy()
                t["phase"] = np.minimum((t["iteration"] - 1) // 100, 2).astype(int)
                g = t.groupby(["dataset", "restart_id", "phase", "seq"], observed=True).size().rename("n").reset_index()
                g.insert(0, "seed", seed)
                g.insert(0, "size", size)
                g.insert(0, "arm", arm)
                rows.append(g)
                print(arm, size, seed, len(t), "decisions", flush=True)
    df = pd.concat(rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "learned_restart_phase_counts.csv.gz", index=False)
    print(df.shape, "rows written")


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- report

SIZES = ("small", "medium", "large")
STARVED = 0.02  # an operator whose selection probability is below 2% counts as switched off
NPERM = 200
INK, INK2, SURF, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e6e5e1"
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]  # reference palette, light mode, fixed slot order (validated with the dataviz validator)
MARKERS = ["o", "s", "^", "D"]


def md(header, rows):
    return "\n".join(["| " + " | ".join(str(h) for h in header) + " |", "|" + "|".join("---" for _ in header) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def f3(x):
    return f"{x:.3f}"


def load_baseline_frame(out: Path) -> pd.DataFrame:
    df = pd.read_csv(out / "baseline_blocks.csv.gz")
    df["pool"] = np.where(df.op < 3, "destroy", "repair")
    df["opn"] = df.op.map(dict(enumerate(OPS)))
    df["p"] = df.w / df.groupby(["size", "kind", "seed", "dataset", "restart", "block", "pool"]).w.transform("sum")
    parts = df.dataset.map(lambda n: NAME.search(n).groups())
    df["tw"] = parts.map(lambda g: g[0])
    df["df"] = parts.map(lambda g: "df" + g[1])
    return df


def tv_dependence(X: np.ndarray, ds: np.ndarray, rng: np.random.Generator, nperm: int = NPERM):
    """X: restarts x options (selection shares), ds: dataset of every restart. Returns (D observed, D under shuffled restarts, share of shuffles with D >= observed).
    D = mean over datasets of the total-variation distance between the dataset's mean mix and the pooled mean mix."""
    uds, inv = np.unique(ds, return_inverse=True)
    onehot = np.zeros((len(uds), len(X)))
    onehot[inv, np.arange(len(X))] = 1.0
    onehot /= onehot.sum(1, keepdims=True)

    def D(Xp):
        pooled = Xp.mean(0)
        per = onehot @ Xp
        return 0.5 * np.abs(per - pooled).sum(1).mean()

    obs = D(X)
    null = np.array([D(X[rng.permutation(len(X))]) for _ in range(nperm)])
    return obs, null.mean(), float((null >= obs).mean())


def mix_stats(q: np.ndarray):
    q = q / q.sum()
    return float(q.max()), float(1.0 / (q ** 2).sum())


def baseline_sections(df: pd.DataFrame, out: Path, rng) -> tuple[list[str], dict]:
    R: list[str] = []
    keep: dict = {}
    late = df[df.block >= 1]  # iterations 51-300: after the first weight update (block 1 is uniform by construction)
    # ---- 1. probabilities
    rows = []
    for size in SIZES:
        for kind in ("kisialiou", "baseline"):
            pm = late[(late["size"] == size) & (late.kind == kind)].groupby("opn").p.mean()
            rows.append([size, KINDS[kind]] + [f3(pm[o]) for o in OPS])
    R += ["### Mean selection probability (= normalised weight) per operator, iterations 51-300", "",
          "Mean over 50 instances x 3 seeds x logged restarts (20 adaptive, 5 Kisialiou) x the 5 weight vectors of iterations 51-300; each row of the destroy columns and of the repair columns sums to 1. "
          "Uniform would be 0.333 (destroy) and 0.250 (repair).", "",
          md(["size", "method"] + [f"destroy: {o}" for o in DEST] + [f"repair: {o}" for o in REP], rows), ""]
    # ---- 2. weights themselves and switched-off share
    R += ["### The weights themselves: mean weight / share of (restart, block) pairs in which the operator is switched off (selection probability < 2%), iterations 51-300", ""]
    rows = []
    for o in OPS:
        r = [o]
        for size in SIZES:
            for kind in ("kisialiou", "baseline"):
                x = late[(late["size"] == size) & (late.kind == kind) & (late.opn == o)]
                r.append(f"{x.w.mean():.1f} / {100 * (x.p < STARVED).mean():.0f}%")
        rows.append(r)
    R += [md(["operator"] + [f"{s} {KINDS[k]}" for s in SIZES for k in ("kisialiou", "baseline")], rows), "",
          "Weights live between 0 and 25 (a convex combination of 1 and the scores 25 / 15 / 20); a never-rewarded operator loses 60% of its weight every 50 iterations (1 -> 0.4 -> 0.16 -> 0.064 -> 0.0256 -> 0.01024, "
          "the smallest value in the logs).", ""]
    # ---- 3. trajectory and concentration
    key = ["size", "kind", "seed", "dataset", "restart", "block", "pool"]
    agg = df.assign(p2=df.p ** 2).groupby(key).agg(simpson=("p2", "sum"), top=("p", "max")).reset_index()
    agg["neff"] = 1.0 / agg.simpson
    t = agg.groupby(["size", "kind", "pool", "block"]).agg(neff=("neff", "mean"), top=("top", "mean"))
    rows = []
    for size in SIZES:
        for kind in ("kisialiou", "baseline"):
            r = [size, KINDS[kind]]
            for pool in ("destroy", "repair"):
                a, b = t.loc[(size, kind, pool, 1)], t.loc[(size, kind, pool, 5)]
                r += [f"{a.neff:.2f} -> {b.neff:.2f}", f"{a.top:.2f} -> {b.top:.2f}"]
            rows.append(r)
    R += ["### Concentration over the restart: block 2 (iterations 51-100) -> block 6 (251-300)", "",
          "Effective number of operators 1 / sum p^2 (uniform: 3 destroy, 4 repair) and the largest single probability, mean over restarts.", "",
          md(["size", "method", "destroy N_eff", "destroy top p", "repair N_eff", "repair top p"], rows), ""]
    keep["trajectory"] = df.groupby(["size", "kind", "pool", "opn", "block"]).p.mean()
    # ---- 4. what earns the weights
    e = df[df.block <= 4]  # iterations 1-250, before the aggressive phase (from iteration 256 only new bests are rewarded)
    R += ["### What earns the weights: outcome of the iterations an operator took part in (iterations 1-250, share of its selections)", ""]
    rows = []
    for kind in ("kisialiou", "baseline"):
        for o in OPS:
            x = e[(e.kind == kind) & (e.opn == o)]
            n = x.n.sum()
            nb, im, wo, ne = x.r0.sum() / n, x.r1.sum() / n, x.r2.sum() / n, x.r3.sum() / n
            rows.append([KINDS[kind], o, f3(nb), f3(im), f3(wo), f3(ne), f3(1 - nb - im - wo - ne)])
    R += [md(["method", "operator", "new best (score 25)", "better than current (15)", "accepted, worse (20)", "accepted, same cost (20)", "rejected (0)"], rows), "",
          "All three sizes pooled. 'Same cost' = the candidate costs the same as the current solution to 1e-6 (the destroyed visits were put back); simulated annealing accepts it with probability 1 and the engine pays the accepted-move score 20 for it.", ""]
    rows = []
    for kind in ("kisialiou", "baseline"):
        for size in SIZES:
            x = e[(e.kind == kind) & (e["size"] == size) & (e.pool == "destroy")]
            r0, r1, r2, r3 = x.r0.sum(), x.r1.sum(), x.r2.sum(), x.r3.sum()
            rows.append([KINDS[kind], size, f3((r0 + r1) / (r0 + r1 + r2 + r3)), f3(r3 / (r0 + r1 + r2 + r3)), f3(20 * (r2 + r3) / (25 * r0 + 15 * r1 + 20 * (r2 + r3)))])
    R += [md(["method", "size", "share of rewarded events that are a new best or an improvement", "share of rewarded events that are same-cost candidates", "share of the score mass paid as 'accepted' (20)"], rows), ""]
    keep["outcomes"] = rows
    # ---- 5. dependence on the instance
    late_c = late.groupby(["size", "kind", "seed", "dataset", "restart", "pool", "opn"]).n.sum().reset_index()
    sub = df[df.block >= 2].groupby(["size", "kind", "seed", "dataset", "restart", "pool", "opn"]).n.sum().reset_index()  # iterations 101-300
    rows, dep = [], {}
    for (size, kind, pool), g in sub.groupby(["size", "kind", "pool"]):
        res = []
        for seed, gs in g.groupby("seed"):
            w = gs.pivot_table(index=["dataset", "restart"], columns="opn", values="n").fillna(0.0)
            X = w.to_numpy() / w.to_numpy().sum(1, keepdims=True)
            res.append(tv_dependence(X, w.index.get_level_values(0).to_numpy(), rng))
        res = np.array(res)
        dep[(size, kind, pool)] = (res[:, 0].mean(), res[:, 1].mean(), res[:, 2].max())
    for size in SIZES:
        for kind in ("kisialiou", "baseline"):
            r = [size, KINDS[kind]]
            for pool in ("destroy", "repair"):
                o, nl, pm = dep[(size, kind, pool)]
                r += [f3(o), f3(nl), f"{o / nl:.2f}", f"{pm:.3f}"]
            rows.append(r)
    R += ["### Does the selection depend on the instance? (iterations 101-300)", "",
          "D = mean over the 50 datasets of the total-variation distance between the dataset's mean selection mix and the pooled mix; null = the same with whole restarts shuffled across the datasets of the same size and seed "
          f"({NPERM} shuffles, mean of the 3 seeds); ratio 1.0 = no dependence on the instance; p = largest permutation p over the 3 seeds (share of shuffles with D at least as large as observed).", "",
          md(["size", "method", "destroy D", "destroy null", "destroy ratio", "destroy p", "repair D", "repair null", "repair ratio", "repair p"], rows), ""]
    keep["dependence"] = dep
    keep["df_range"] = {}
    for (size, kind, pool), x in df[df.block >= 2].groupby(["size", "kind", "pool"]):
        top = x.groupby("opn").n.sum().idxmax()
        for col in ("df", "tw"):
            t = x.groupby([col, "opn"]).n.sum().unstack(fill_value=0)
            sh = t[top] / t.sum(1)
            keep["df_range"][(size, kind, pool, col)] = (top, float(sh.max() - sh.min()))
    # demand level
    b6 = df[df.block == 5]
    R += ["### By demand level (df1 = small demand, frequent visits ... df5 = large demand, rare visits): selection probability in block 6 (iterations 251-300), 3 sizes pooled", ""]
    rows = []
    for kind in ("kisialiou", "baseline"):
        for o in ("random", "shaw", "worst", "first-fit", "greedy", "regret-2", "regret-3"):
            x = b6[(b6.kind == kind) & (b6.opn == o)].groupby("df").p.mean()
            rows.append([KINDS[kind], o] + [f3(x[f"df{i}"]) for i in range(1, 6)])
    R += [md(["method", "operator", "df1", "df2", "df3", "df4", "df5"], rows), ""]
    keep["by_df"] = rows
    rows = []
    for kind in ("kisialiou", "baseline"):
        x = e[(e.kind == kind) & (e.pool == "destroy")].groupby("df").apply(lambda g: pd.Series({"same": g.r3.sum() / g.n.sum(), "nb": g.r0.sum() / g.n.sum()}), include_groups=False)
        rows.append([KINDS[kind], "same-cost candidates (share of iterations)"] + [f3(x.loc[f"df{i}", "same"]) for i in range(1, 6)])
        rows.append([KINDS[kind], "new bests (share of iterations)"] + [f3(x.loc[f"df{i}", "nb"]) for i in range(1, 6)])
    R += [md(["method", "iterations 1-250", "df1", "df2", "df3", "df4", "df5"], rows), ""]
    keep["by_df_outcomes"] = rows
    rows = []
    for kind in ("kisialiou", "baseline"):
        for o in ("random", "first-fit"):
            x = b6[(b6.kind == kind) & (b6.opn == o)].groupby("tw").p.mean()
            rows.append([KINDS[kind], o] + [f3(x[k]) for k in ("000", "025", "050", "075", "100")])
    R += ["Same by time-window level (tw000 = no time windows ... tw100 = every installation):", "", md(["method", "operator", "tw000", "tw025", "tw050", "tw075", "tw100"], rows), ""]
    # ---- 6. switched-off operators do not come back
    x = df[["size", "kind", "seed", "dataset", "restart", "block", "opn", "p"]].copy()
    x["off"] = x.p < STARVED
    nxt = x.assign(block=x.block - 1)[["size", "kind", "seed", "dataset", "restart", "block", "opn", "off"]]
    m = x.merge(nxt, on=["size", "kind", "seed", "dataset", "restart", "block", "opn"], suffixes=("", "_next"))
    m = m[m.block >= 1]
    r = m.groupby(["size", "kind", "off"]).off_next.mean().unstack("off")
    rows = []
    for size in SIZES:
        for kind in ("kisialiou", "baseline"):
            rows.append([size, KINDS[kind], f3(r.loc[(size, kind), False]), f3(r.loc[(size, kind), True])])
    zero = df[df.block <= 4].assign(zero=lambda d: (d.r0 + d.r1 + d.r2 + d.r3) == 0).groupby(["size", "kind"]).zero.mean()
    rows = [row + [f3(zero.loc[(row[0], "kisialiou" if row[1] == "Kisialiou" else "baseline")])] for row in rows]
    R += ["### Switching off is (almost) permanent", "",
          "Probability that an operator is switched off (selection probability < 2%) in the next block, given that it is not / is switched off now (blocks 2-6, same restart), and the share of (operator, block) pairs "
          "without any reward (weight x 0.4).", "",
          md(["size", "method", "P(off next), on now", "P(off next), off now", "share of operator-blocks without a reward"], rows), ""]
    # ---- 7. seeds
    s = late.groupby(["size", "kind", "seed", "pool", "opn"]).p.mean().unstack("seed")
    sd = s.std(axis=1)
    R += [f"Seed spread: the standard deviation of an operator's mean probability over the three seeds (42 / 43 / 44) is at most {sd.max():.3f} (median {sd.median():.3f}) for every operator, size and method.", ""]
    return R, keep


def learned_sections(out: Path, rng) -> tuple[list[str], pd.DataFrame, pd.DataFrame]:
    lc = pd.read_csv(out / "learned_restart_phase_counts.csv.gz")
    lc["df"] = lc.dataset.map(lambda n: "df" + NAME.search(n).group(2))
    lc["tw"] = lc.dataset.map(lambda n: NAME.search(n).group(1))
    R: list[str] = []
    rows, stats = [], []
    for (arm, size, seed), g in lc.groupby(["arm", "size", "seed"]):
        tot = g.groupby("seq").n.sum().sort_values(ascending=False)
        q = tot / tot.sum()
        ph = g.groupby(["phase", "seq"]).n.sum().unstack(fill_value=0)
        ph = ph.div(ph.sum(1), axis=0)
        tv_phase = float(0.5 * np.abs(ph.loc[0] - ph.loc[2]).sum())
        lg = g[g.phase >= 1]  # iterations 101-300
        late = lg.groupby(["dataset", "restart_id", "seq"]).n.sum().unstack(fill_value=0)
        Pl = late.div(late.sum(1), axis=0)
        obs, null, pm = tv_dependence(Pl.to_numpy(), Pl.index.get_level_values(0).to_numpy(), rng)
        top1, neff = mix_stats(tot.to_numpy().astype(float))
        pooled_late = late.sum()
        top1_late, neff_late = mix_stats(pooled_late.to_numpy().astype(float))
        top_seq = pooled_late.idxmax()

        def share_range(col):
            t = lg.groupby([col, "seq"]).n.sum().unstack(fill_value=0)
            sh = t[top_seq] / t.sum(1)
            return float(sh.max() - sh.min())

        df_range, tw_range = share_range("df"), share_range("tw")
        heavy_n = g[g.seq.str.contains("reloc|swap")].n.sum() / g.n.sum()
        rows.append([arm, size, f"s{seed}", f"{q.index[0]} {q.iloc[0]:.2f}", f"{q.index[1]} {q.iloc[1]:.2f}", f"{q.index[2]} {q.iloc[2]:.2f}", f"{neff:.2f}", f"{heavy_n:.3f}", f"{tv_phase:.3f}",
                     f"{df_range:.3f}", f"{tw_range:.3f}", f"{obs:.3f} / {null:.3f}"])
        stats.append(dict(arm=arm, size=size, seed=seed, top1=q.iloc[0], top1_name=q.index[0], neff=neff, heavy_share=heavy_n, tv_phase=tv_phase, D=obs, D_null=null, ratio=obs / null, perm_p=pm,
                          top1_late=top1_late, neff_late=neff_late, top_seq_late=top_seq, df_range=df_range, tw_range=tw_range))
    st = pd.DataFrame(stats)
    R += ["### Learned arms: what each seed plays (all logged decisions, iterations 1-300)", "",
          "Sequence = the improvement operators applied in one iteration (destroy and repair are fixed to random removal + first-fit); share of the seed's logged decisions (about 6,000 per instance = 20 restarts x 300). "
          "N_eff = 1 / sum q^2 of the seed's pooled mix (11 sequences available); heavy = share of decisions whose sequence contains reloc or swap; phase TV = total-variation distance between the mixes of iterations 1-100 and 201-300; "
          "df / tw range = largest minus smallest share of the seed's most played sequence (iterations 101-300) over the five demand / time-window levels; D / null as defined above (iterations 101-300).", "",
          md(["arm", "size", "seed", "top sequence", "2nd", "3rd", "N_eff", "heavy", "phase TV", "df range", "tw range", "D / null"], rows), ""]
    return R, st, lc


def triple_sections(out: Path, rng):
    """op_triple_v2 arm: destroy, repair and improvement choices (small and medium, 3 seeds): the learned counterpart of the baselines' destroy / repair weights."""
    path = out / "triple_restart_phase_counts.csv.gz"
    if not path.exists():
        return [], [], pd.DataFrame()
    tc = pd.read_csv(path)
    tc["df"] = tc.dataset.map(lambda n: "df" + NAME.search(n).group(2))
    tc["tw"] = tc.dataset.map(lambda n: NAME.search(n).group(1))
    IMP = ["vnr", "fcr", "reloc", "swap"]
    rows, stats = [], []
    for (size, seed), g in sorted(tc.groupby(["size", "seed"]), key=lambda kv: (SIZES.index(kv[0][0]), kv[0][1])):
        lg = g[g.phase >= 1]  # iterations 101-300, the window used for the baselines' table
        n = lg.n.sum()
        dsh = lg.groupby("destroy").n.sum().reindex(DEST).fillna(0) / n
        rsh = lg.groupby("repair").n.sum().reindex(REP).fillna(0) / n
        ish = lg.groupby("improvement").n.sum().reindex(IMP).fillna(0) / n
        trip = lg.groupby(["destroy", "repair", "improvement"]).n.sum().sort_values(ascending=False) / n
        rows.append([size, f"s{seed}"] + [f3(dsh[o]) for o in DEST] + [f3(rsh[o]) for o in REP] + [f3(ish[o]) for o in IMP] + [" / ".join(trip.index[0]) + f" {trip.iloc[0]:.2f}", f"{1.0 / (trip ** 2).sum():.1f}"])
        for pool, col, ops in (("destroy", "destroy", DEST), ("repair", "repair", REP)):
            ph = g.groupby(["phase", col]).n.sum().unstack(fill_value=0).reindex(columns=ops, fill_value=0)
            ph = ph.div(ph.sum(1), axis=0)
            tv_phase = float(0.5 * np.abs(ph.loc[0] - ph.loc[2]).sum())
            late = lg.groupby(["dataset", "restart_id", col]).n.sum().unstack(fill_value=0).reindex(columns=ops, fill_value=0)
            Pm = late.div(late.sum(1), axis=0)
            obs, null, _ = tv_dependence(Pm.to_numpy(), Pm.index.get_level_values(0).to_numpy(), rng)
            pooled = late.sum()
            top1, neff = mix_stats(pooled.to_numpy().astype(float))
            top_op = pooled.idxmax()
            rg = {}
            for key in ("df", "tw"):
                t = lg.groupby([key, col]).n.sum().unstack(fill_value=0).reindex(columns=ops, fill_value=0)
                sh = t[top_op] / t.sum(1)
                rg[key] = float(sh.max() - sh.min())
            stats.append(dict(size=size, seed=seed, pool=pool, top_op=top_op, top1=top1, neff=neff, tv_phase=tv_phase, df_range=rg["df"], tw_range=rg["tw"], ratio=obs / null))
    pooled_rows = []
    for size in ("small", "medium"):
        g = tc[(tc["size"] == size) & (tc.phase >= 1)]
        n = g.n.sum()
        pooled_rows.append([size, "all"] + [f3(g.groupby("destroy").n.sum().reindex(DEST).fillna(0)[o] / n) for o in DEST] + [f3(g.groupby("repair").n.sum().reindex(REP).fillna(0)[o] / n) for o in REP]
                            + [f3(g.groupby("improvement").n.sum().reindex(IMP).fillna(0)[o] / n) for o in IMP] + ["", ""])
    R = ["### The controlled `op_triple_v2` arm (g1 reward, 1M steps, sampled evaluation; small and medium, seeds 42-44): what it plays, iterations 101-300", "",
         "The only learned arm that also chooses the destroy and the repair operator from the baselines' pool (3 x 4 x 4 improvement operators = 48 triples). Share of the seed's logged decisions; "
         "N_eff of the 48-triple mix.", "",
         md(["size", "seed"] + [f"destroy: {o}" for o in DEST] + [f"repair: {o}" for o in REP] + [f"improvement: {o}" for o in IMP] + ["top triple", "N_eff (triples)"], rows + pooled_rows), ""]
    return R, stats, tc


def baseline_choice_rows(df: pd.DataFrame) -> list:
    """Destroy / repair shares of iterations 101-300 for the baselines, in the layout of the triple arm's table."""
    rows = []
    for size in ("small", "medium"):
        for kind in ("kisialiou", "baseline"):
            x = df[(df["size"] == size) & (df.kind == kind) & (df.block >= 2)]
            n = x[x.pool == "destroy"].n.sum()
            sh = x.groupby("opn").n.sum() / n
            rows.append([size, KINDS[kind]] + [f3(sh[o]) for o in DEST] + [f3(sh[o]) for o in REP])
    return rows


def sameness_table(keep: dict, st: pd.DataFrame, df: pd.DataFrame, tstats: list) -> list[str]:
    """Baselines and learned arms on one footing: pooled mix of iterations 101-300, instance ratio, change between iterations 1-100 and 201-300."""
    rows = []
    e = df
    for size in SIZES:
        for kind in ("kisialiou", "baseline"):
            for pool, ops in (("destroy", DEST), ("repair", REP)):
                x = e[(e["size"] == size) & (e.kind == kind) & (e.pool == pool)]
                cnt = x[x.block >= 2].groupby("opn").n.sum().reindex(ops)
                top, neff = mix_stats(cnt.to_numpy())
                a = x[x.block <= 1].groupby("opn").n.sum().reindex(ops)
                b = x[x.block >= 4].groupby("opn").n.sum().reindex(ops)
                tv = 0.5 * np.abs(a / a.sum() - b / b.sum()).sum()
                o, nl, _ = keep["dependence"][(size, kind, pool)]
                rows.append([size, f"{KINDS[kind]} {pool}", f"{cnt.idxmax()} {top:.2f}", f"{neff:.2f}", f"{tv:.3f}", f"{keep['df_range'][(size, kind, pool, 'df')][1]:.2f}", f"{keep['df_range'][(size, kind, pool, 'tw')][1]:.2f}", f"{o / nl:.2f}"])
        for arm in ("g1", "v2"):
            x = st[(st.arm == arm) & (st["size"] == size)]
            rows.append([size, f"RL {arm} (mean of {len(x)} seeds)", f"{x.top1_late.mean():.2f} (range {x.top1_late.min():.2f}-{x.top1_late.max():.2f})", f"{x.neff_late.mean():.2f}", f"{x.tv_phase.mean():.3f}",
                         f"{x.df_range.mean():.2f}", f"{x.tw_range.mean():.2f}", f"{x.ratio.mean():.2f}"])
        for pool in ("destroy", "repair"):
            x = pd.DataFrame([t for t in tstats if t["size"] == size and t["pool"] == pool])
            if len(x):
                rows.append([size, f"RL op_triple_v2 {pool} (mean of {len(x)} seeds)", f"{x.top1.mean():.2f} (range {x.top1.min():.2f}-{x.top1.max():.2f})", f"{x.neff.mean():.2f}", f"{x.tv_phase.mean():.3f}",
                             f"{x.df_range.mean():.2f}", f"{x.tw_range.mean():.2f}", f"{x.ratio.mean():.2f}"])
    return ["### Baselines and learned arms on one footing", "",
            "Pooled mix of iterations 101-300 (largest share and effective number of options 1 / sum q^2), total-variation distance between the mixes of iterations 1-100 and 201-300, df / tw range = largest minus smallest "
            "share of the policy's most played option over the five demand / time-window levels (iterations 101-300), instance ratio D / null of iterations 101-300. "
            "Options: 3 destroy or 4 repair operators for the baselines (the baselines' first 50 iterations are uniform by construction), 11 improvement sequences for the learned arms. For the learned arms 'top' is the seed's own "
            "most played sequence, which differs between seeds.", "",
            md(["size", "policy", "largest share", "N_eff", "phase TV", "df range", "tw range", "instance ratio"], rows), ""]


# ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- figures

def _style(ax):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=8, length=3)


def plot_blocks(keep: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    traj = keep["trajectory"]
    rows = [("baseline", "destroy"), ("baseline", "repair"), ("kisialiou", "destroy"), ("kisialiou", "repair")]
    fig, axes = plt.subplots(4, 3, figsize=(11.2, 10.0), sharex=True, sharey=True, facecolor=SURF)
    for r, (kind, pool) in enumerate(rows):
        ops = DEST if pool == "destroy" else REP
        for c, size in enumerate(SIZES):
            ax = axes[r, c]
            _style(ax)
            for i, o in enumerate(ops):
                y = traj.loc[(size, kind, pool, o)].to_numpy()
                ax.plot(np.arange(NBLK), y, color=CAT[i], lw=1.8, marker=MARKERS[i], ms=4, label=o, clip_on=False)
            ax.axhline(1 / len(ops), color=INK2, lw=0.8, ls=(0, (1, 3)))
            ax.set_ylim(0, 0.8)
            ax.set_xlim(-0.2, NBLK - 0.8)
            ax.set_xticks(range(NBLK))
            ax.set_xticklabels([str(b + 1) for b in range(NBLK)])
            if r == 0:
                ax.set_title(f"{size}", color=INK, fontsize=11, loc="left")
            if c == 0:
                ax.set_ylabel(f"{KINDS[kind]}: {pool}\nselection probability", color=INK2, fontsize=9)
                ax.legend(loc="upper left", frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.8, borderaxespad=0.2, labelspacing=0.3)
            if r == 3:
                ax.set_xlabel("weight block (50 iterations)", color=INK2, fontsize=9)
    fig.suptitle("Operator weights in the baselines over one restart (mean over 50 instances x 3 seeds x logged restarts)\n"
                 "dotted line = uniform; block 1 = iterations 1-50 (weights 1.0), block 6 = iterations 251-300 (last 45 are the aggressive phase)", color=INK, fontsize=11, x=0.02, ha="left", y=0.998)
    fig.tight_layout(rect=(0, 0, 1, 0.972))
    fig.savefig(out / "baseline_weights_by_block.png", dpi=160, facecolor=SURF)
    plt.close(fig)


def plot_learned(lc: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = ["none", "vnr", "fcr", "vnr>fcr", "fcr>vnr", "vnr>reloc", "fcr>reloc", "reloc"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 5.6), sharex=True, facecolor=SURF)
    for ax, size in zip(axes, SIZES):
        _style(ax)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=GRID, lw=0.8)
        labels, y = [], 0
        for arm in ("g1", "v2"):
            g = lc[(lc.arm == arm) & (lc["size"] == size)]
            for seed in sorted(g.seed.unique()):
                tot = g[g.seed == seed].groupby("seq").n.sum()
                q = tot / tot.sum()
                left = 0.0
                for i, s in enumerate(order):
                    w = float(q.get(s, 0.0))
                    ax.barh(y, w, left=left, height=0.62, color=CAT[i], edgecolor=SURF, linewidth=1.5)
                    if w >= 0.30:
                        ax.text(left + w / 2, y, f"{s}\n{w:.2f}", ha="center", va="center", fontsize=6.8, color="#ffffff" if i in (0, 1, 5, 6) else INK)
                    left += w
                ax.barh(y, 1 - left, left=left, height=0.62, color="#b9b8b2", edgecolor=SURF, linewidth=1.5)
                labels.append(f"{arm} s{seed}")
                y += 1
            y += 0.6
        pos, k = [], 0
        for arm in ("g1", "v2"):
            n = lc[(lc.arm == arm) & (lc["size"] == size)].seed.nunique()
            pos += [k + j for j in range(n)]
            k += n + 0.6
        ax.set_yticks(pos)
        ax.set_yticklabels(labels, fontsize=8, color=INK2)
        ax.set_ylim(10.2, -0.6)  # the same extent in every panel, so the bars have the same thickness (large has 3 seeds per arm instead of 5)
        ax.set_xlim(0, 1)
        ax.set_title(size, color=INK, fontsize=11, loc="left")
        ax.set_xlabel("share of the seed's decisions", color=INK2, fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT[i]) for i in range(len(order))] + [plt.Rectangle((0, 0), 1, 1, color="#b9b8b2")]
    fig.legend(handles, order + ["other (swap, reloc>swap, 6-step chain)"], loc="lower center", ncol=9, frameon=False, fontsize=8, labelcolor=INK2, handlelength=1.2, columnspacing=1.2)
    fig.suptitle("Sequences played by the learned policies: one stacked bar per training seed (all logged decisions, iterations 1-300)", color=INK, fontsize=11, x=0.02, ha="left", y=0.998)
    fig.tight_layout(rect=(0, 0.06, 1, 0.965))
    fig.savefig(out / "learned_sequence_mix.png", dpi=160, facecolor=SURF)
    plt.close(fig)


def make_report(out: Path) -> None:
    rng = np.random.default_rng(20261116)
    df = load_baseline_frame(out)
    match = pd.read_csv(out / "baseline_replay_match.csv")
    base, keep = baseline_sections(df, out, rng)
    learn, st, lc = learned_sections(out, rng)
    trip, tstats, _ = triple_sections(out, rng)
    if trip:
        hdr = ["size", "policy"] + [f"destroy: {o}" for o in DEST] + [f"repair: {o}" for o in REP]
        trip += ["Baselines in the same layout (destroy and repair shares of iterations 101-300, 3 seeds pooled):", "", md(hdr, baseline_choice_rows(df)), ""]
    same = sameness_table(keep, st, df, tstats)
    plot_blocks(keep, out)
    plot_learned(lc, out)
    st.to_csv(out / "learned_policy_stats.csv", index=False)
    head = ["# Learned policies and operator weights in the baselines", "",
            "Generated by `scripts/analyze_policies_weights.py` (descriptive: shares of logged decisions, no performance comparison).", "",
            "## 1. Baselines: how the weights work and what they look like", "",
            "Both baselines (Kisialiou's original ALNS and the adaptive ALNS) pick a destroy operator (random / Shaw / worst removal, Kisialiou-calibrated) and a repair operator (first-fit, deep greedy, 2-regret, 3-regret; "
            "`adaptive_weighted_v2` pool) by roulette wheel over weights. Kisialiou additionally runs its fixed 6-step improvement chain after every repair; the adaptive ALNS has no improvement operators. "
            "Parameters (Kisialiou et al. 2018 Table 1, `rust_alns/src/alns/engine.rs`, `rl/rl_alns_environment.py`): weights start at 1 in every restart; score 25 for a new best, 15 for an improvement of the current solution, 20 for any other "
            "accepted candidate; every 50 iterations w <- 0.4 w + 0.6 x score / count; no weight floor. In the code the count of an operator is incremented only when the operator is rewarded "
            "(`reward_operator`, context.rs), so the update uses the mean score per REWARDED use, not per use. "
            "The replay below reproduces the logged weights exactly (to 1e-6) in " + f"{100 * match.logged_weights_matched.sum() / (match.logged_weights_matched.sum() + match.mismatched.sum()):.2f}% of {int(match.logged_weights_matched.sum() + match.mismatched.sum()):,} logged weights "
            f"({int(match.mismatched.sum()):,} mismatches in {int(match.files_with_a_mismatch.sum())} of 900 files, the largest relative deviation {100 * match.max_relative_error_of_mismatches.max():.0f}%; "
            "the cause of the remaining mismatches was not traced, and in the affected restarts the replayed vector can be off until the restart ends).", "",
            ]
    text = "\n".join(head + base + ["", "## 2. Learned arms (Exp 12 library, sampled evaluation)", ""] + learn + trip + same)
    (out / "report.md").write_text(text)
    print(text)


def collect_triple(sizes: list[str], out: Path) -> None:
    """The controlled op_triple_v2 arm (g1 reward, 1M steps, sampled evaluation; small and medium, seeds 42-44): destroy, repair and improvement operator played at every logged decision."""
    rows = []
    for size in sizes:
        for seed in (42, 43, 44):
            files = []
            for d in sorted(glob.glob(f"{REPO}/logs/exp12t__g1__gain_time_v1__{size}__s{seed}__sh*")):
                files += sorted(glob.glob(d + "/operator_usage_rl_improvement_mvp__*.csv"))
            for f in files:
                m = re.search(rf"__({size}_test_[a-z0-9_]+)__seed", f)
                df = pd.read_csv(f, usecols=["restart_id", "iteration", "operator_type", "operator_name"], low_memory=False)
                df = df[df["iteration"] > 0]
                parts = {}
                for t in ("destroy", "repair", "improvement"):
                    x = df[df.operator_type == t].sort_values(["restart_id", "iteration"]).reset_index(drop=True)
                    parts[t] = x
                assert (parts["destroy"][["restart_id", "iteration"]].to_numpy() == parts["repair"][["restart_id", "iteration"]].to_numpy()).all()
                assert (parts["destroy"][["restart_id", "iteration"]].to_numpy() == parts["improvement"][["restart_id", "iteration"]].to_numpy()).all()
                t = pd.DataFrame({"restart_id": parts["destroy"].restart_id, "iteration": parts["destroy"].iteration,
                                  "destroy": parts["destroy"].operator_name.map(lambda v: DEST[dest_idx(v)]),
                                  "repair": parts["repair"].operator_name.map(lambda v: REP[REP_MAP[v]]),
                                  "improvement": parts["improvement"].operator_name.map(lambda v: SEQ_ABB[v])})
                t["phase"] = np.minimum((t["iteration"] - 1) // 100, 2)
                g = t.groupby(["restart_id", "phase", "destroy", "repair", "improvement"]).size().rename("n").reset_index()
                g.insert(0, "dataset", m.group(1))
                g.insert(0, "seed", seed)
                g.insert(0, "size", size)
                rows.append(g)
            print("triple", size, seed, len(files), "files", flush=True)
    df = pd.concat(rows, ignore_index=True)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "triple_restart_phase_counts.csv.gz", index=False)
    print(df.shape, "rows written")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["collect-baselines", "collect-learned", "collect-triple", "report"])
    ap.add_argument("--sizes", default="small,medium,large")
    ap.add_argument("--arms", default="g1,v2")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = ap.parse_args()
    sizes = args.sizes.split(",")
    if args.cmd == "collect-baselines":
        collect_baselines(sizes, args.out, args.workers)
    elif args.cmd == "collect-learned":
        collect_learned(args.arms.split(","), sizes, args.out)
    elif args.cmd == "collect-triple":
        collect_triple([z for z in sizes if z != "large"], args.out)
    else:
        make_report(args.out)


if __name__ == "__main__":
    main()
