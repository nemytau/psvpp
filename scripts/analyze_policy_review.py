#!/usr/bin/env python3
"""What the 13 frozen triple policies play: by instance size, training seed and position in the search (written 2026-11-27).

Read-only: policy files, evaluation logs and result files; no engine, no training. About 2 minutes.
Writes tables.md and two figures; the terms used are in DEFINITIONS below.

    python scripts/analyze_policy_review.py [--out docs/paper1_policy_review] [--workers 5]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import gzip
import itertools
import json
import math
import statistics
import sys
from pathlib import Path

import gymnasium as gym
import matplotlib
import numpy as np
import pandas as pd
import torch
from gymnasium import spaces
from stable_baselines3 import PPO

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_exp12_triple as T  # noqa: E402
import analyze_state_dependence as S  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SIZES = ("small", "medium", "large")
SEEDS = S.SEEDS
POLICIES = [(z, s) for z in SIZES for s in SEEDS[z]]
# action index = d * 16 + r * 4 + i (rl/modules/actions.py, op_triple_v2)
DESTROY_LOG = ["shaw_removal", "random_visit_removal", "worst_visit_removal"]
REPAIR_LOG = ["deep_greedy", "k_regret_2", "k_regret_3", "first_fit"]
IMPROVE_LOG = ["voyage_number_reduction", "fleet_and_cost", "deep_relocation", "deep_swap"]
D, R, I = ["SR", "RVR", "WR"], ["DGI", "2-RI", "3-RI", "FFI"], ["VNR", "FCR", "DR", "DS"]
OPS = D + R + I
BINS = [(1, 1), (2, 3), (4, 10), (11, 30), (31, 100), (101, 200), (201, 300)]
MIN_DECISIONS = 30       # a dataset enters a before / after comparison only with this many decisions in both states
DROP_MAX = 0.65          # largest cost drop searched for switch points: above every drop met in the logged restarts (asserted)
DEFINITIONS = [
    "**decision**: one iteration = one of 48 triples (destroy x repair x improvement), sampled from the policy.",
    "**whole search**: every decision of every restart (`restart_results.csv`, `action_hist`).",
    "**logged restarts**: the first 20 restarts of every search, the only ones with the action of each iteration (operator-usage logs).",
    "**share**: computed per dataset, then averaged over the 50 datasets of the size (a dataset counts once, whatever its number of restarts).",
    "**TV**: total-variation distance between two mixes over the 48 triples (0 = identical, 1 = nothing in common).",
    "**eff. triples**: 1 / sum of squared triple shares (1 = a single triple, 48 = uniform).",
    "**saved**: the current schedule uses fewer vessels than the restart started with.",
    "**cost drop**: 1 - cost / cost of the restart's starting schedule.",
    "Operators: SR Shaw removal, RVR random visit removal, WR worst removal; DGI deep greedy insertion, 2-RI and 3-RI regret insertion, "
    "FFI first-fit insertion; VNR voyage number reduction, FCR fleet and cost reduction, DR deep relocation, DS deep swap.",
]


def triple(a: int) -> str:
    return f"{D[a // 16]}/{R[(a // 4) % 4]}/{I[a % 4]}"


def margins(p: np.ndarray) -> np.ndarray:
    """48-triple mix(es) -> 11 operator shares (3 destroy, 4 repair, 4 improvement)."""
    c = p.reshape(p.shape[:-1] + (3, 4, 4))
    return np.concatenate([c.sum((-2, -1)), c.sum((-3, -1)), c.sum((-3, -2))], axis=-1)


def tv(p, q) -> float:
    return float(0.5 * np.abs(p - q).sum())


def neff(p) -> float:
    return float(1.0 / (p ** 2).sum())


def mix(counts: np.ndarray, minimum: int = 1) -> np.ndarray:
    """counts[dataset, 48] -> mix with every dataset weighted equally."""
    n = counts.sum(1)
    ok = n >= minimum
    return (counts[ok] / n[ok, None]).mean(0)


def paired_mixes(a: np.ndarray, b: np.ndarray):
    ok = (a.sum(1) >= MIN_DECISIONS) & (b.sum(1) >= MIN_DECISIONS)
    return mix(a[ok]), mix(b[ok]), int(ok.sum())


# ----------------------------------------------------------------------------- extraction
def _index(names: np.ndarray, group: list) -> np.ndarray:
    out = np.full(len(names), -1, dtype=np.int64)
    for k, prefix in enumerate(group):
        out[np.char.startswith(names, prefix)] = k
    assert (out >= 0).all(), set(names[out < 0])
    return out


def one_dataset(job):
    """Counts by (iteration, saved, triple) of the logged restarts, checked against restart_results; their states; all restarts."""
    logfile, rows = job
    d = pd.read_csv(logfile, usecols=["restart_id", "iteration", "operator_type", "operator_name"], low_memory=False)
    d = d[d.operator_type.isin(["destroy", "repair", "improvement"])]
    wide = d.pivot(index=["restart_id", "iteration"], columns="operator_type", values="operator_name").sort_index()
    assert not wide.isna().any().any(), logfile
    act = (_index(wide["destroy"].to_numpy().astype(str), DESTROY_LOG) * 16 + _index(wide["repair"].to_numpy().astype(str), REPAIR_LOG) * 4
           + _index(wide["improvement"].to_numpy().astype(str), IMPROVE_LOG))
    rid = wide.index.get_level_values(0).to_numpy()
    it = wide.index.get_level_values(1).to_numpy()
    tpath = Path(logfile).with_name(Path(logfile).name.replace("operator_usage_", "trajectory_").replace(".csv", ".jsonl.gz"))
    with gzip.open(tpath, "rt") as h:
        traj = {r["restart"]: r for r in map(json.loads, h)}
    by_id = {int(r["restart_id"]): r for r in rows}
    counts = np.zeros((301, 2, 48), dtype=np.int32)
    states, state_it, state_saved, first_drop = [], [], [], []
    for restart in np.unique(rid):
        sel = rid == restart
        its, acts = it[sel], act[sel]
        row, tr = by_id[int(restart)], traj[int(restart)]
        n = len(its)
        assert (its == np.arange(1, n + 1)).all() and len(tr["vessels"]) == n, (logfile, restart)
        logged = {int(k): int(v) for k, v in enumerate(np.bincount(acts, minlength=48)) if v}
        assert logged == {int(k): v for k, v in json.loads(row["action_hist"]).items()}, ("log and results disagree", logfile, restart)
        initial = int(row["initial_num_vessels_used"])
        fleet_before = np.array([initial] + tr["vessels"][:-1])       # fleet of the schedule the decision was taken on
        np.add.at(counts, (its, (fleet_before < initial).astype(int), acts), 1)
        x = np.zeros((n, 3), dtype=np.float32)                         # current, best, initial cost seen by the decision
        x[:, 0] = [tr["initial"]] + tr["cost"][: n - 1]
        x[:, 1] = [tr["initial"]] + tr["best"][: n - 1]
        x[:, 2] = tr["initial"]
        states.append(x)
        state_it.append(its)
        state_saved.append(fleet_before < initial)
        fewer = np.flatnonzero(np.array(tr["vessels"]) < initial)
        if len(fewer):
            first_drop.append(1 - tr["cost"][fewer[0]] / tr["initial"])
    hist = np.zeros((len(rows), 48), dtype=np.int32)
    for j, r in enumerate(rows):
        for k, v in json.loads(r["action_hist"]).items():
            hist[j, int(k)] = v
    return counts, np.vstack(states), np.concatenate(state_it), hist, len(np.unique(rid)), np.concatenate(state_saved), first_drop


def extract(size: str, seed: int, pool) -> dict:
    prefixes = ("exp12t", "exp12tx") if size == "large" else ("exp12t",)
    rows, files = {}, {}
    for pre in prefixes:
        df = pd.read_csv(REPO / "output" / f"{pre}__g1__gain_time_v1__{size}__s{seed}" / "restart_results.csv", low_memory=False)
        for name, g in df[df["mode"] == "rl_improvement_mvp"].groupby("dataset"):
            g = g.sort_values("restart_id")
            assert name not in rows and list(g.restart_id) == list(range(len(g))), (size, seed, name)
            rows[name] = g.to_dict("records")
        for f in glob.glob(str(REPO / "logs" / f"{pre}__g1__gain_time_v1__{size}__s{seed}__sh*" / "operator_usage_rl_improvement_mvp__*.csv")):
            name = Path(f).name.split("__")[2]
            assert name not in files, (size, seed, name)
            files[name] = f
    names = sorted(rows)
    assert len(names) == 50 and set(names) == set(files), (size, seed, len(names), len(files))
    out = list(pool.map(one_dataset, [(files[n], rows[n]) for n in names]))
    return dict(names=names, it=np.stack([o[0] for o in out]), states=[o[1] for o in out], state_it=[o[2] for o in out],
                hist=[o[3] for o in out], logged_restarts=sum(o[4] for o in out), state_saved=np.concatenate([o[5] for o in out]),
                first_drop=np.concatenate([o[6] for o in out]))


# ----------------------------------------------------------------------------- the policy networks
def probabilities(w: dict, current, best, initial) -> np.ndarray:
    """Action probabilities with the three costs set and every other state feature zero."""
    x = np.zeros((len(current), 45), dtype=np.float32)
    x[:, 0], x[:, 1], x[:, 2] = current, best, initial
    return S.forward(w, torch.from_numpy(x))[1].numpy()


def switches(w: dict, initials) -> list:
    """Cost drops (best = current) at which the probabilities jump; identical for every starting cost, which is asserted."""
    drop = np.linspace(0.0, DROP_MAX, 6501)
    found = []
    for init in initials:
        cost = (1 - drop) * init
        p = probabilities(w, cost, cost, np.full(len(drop), init))
        jump = 0.5 * np.abs(np.diff(p, axis=0)).sum(1)
        groups = []
        for k in np.where(jump > 0.05)[0]:
            if groups and drop[k + 1] - drop[groups[-1][-1] + 1] <= 0.015:
                groups[-1].append(k)
            else:
                groups.append([k])
        out = [(float(drop[g[int(np.argmax(jump[g]))] + 1]), tv(p[g[0]], p[g[-1] + 1])) for g in groups]
        found.append([(at, size) for at, size in out if size >= 0.25])
    first = found[0]
    for other in found[1:]:
        assert len(other) == len(first) and all(abs(a[0] - b[0]) < 0.002 for a, b in zip(first, other)), found
    return first


def analyse(size: str, seed: int, E: dict, rng) -> dict:
    out = dict(size=size, seed=seed)
    it = E["it"]                                                   # [dataset, iteration, saved, triple]
    by_it = it.sum(2)
    whole = np.stack([h.sum(0) for h in E["hist"]])
    out["whole"] = mix(whole)
    out["logged_vs_whole_tv"] = tv(mix(it.sum((1, 2))), out["whole"])
    out["restarts"] = statistics.mean(len(h) for h in E["hist"])
    out["bins"] = [mix(by_it[:, lo:hi + 1].sum(1)) for lo, hi in BINS]
    early, late = mix(by_it[:, 1:11].sum(1)), mix(by_it[:, 201:301].sum(1))
    out["early"], out["late"], out["tv_early_late"] = early, late, tv(early, late)
    before, after = it[:, 1:, 0].sum(1), it[:, 1:, 1].sum(1)
    pb, pa, out["n_both"] = paired_mixes(before, after)
    out["tv_saved"] = tv(pb, pa)
    out["before"], out["after"] = mix(before, MIN_DECISIONS), mix(after, MIN_DECISIONS)
    for k, label in ((0, "same_before"), (1, "same_after")):
        a, b, n = paired_mixes(it[:, 2:31, k].sum(1), it[:, 101:301, k].sum(1))
        out[label] = (tv(a, b), n)
    saved_share = lambda lo, hi: float((it[:, lo:hi + 1, 1].sum((1, 2)) / np.maximum(it[:, lo:hi + 1].sum((1, 2, 3)), 1)).mean())
    out["saved_by_it"] = [saved_share(lo, hi) for lo, hi in BINS]
    out["saved_early"], out["saved_late"] = saved_share(1, 10), saved_share(201, 300)
    # across the search: second half against first half of the complete restarts of every dataset
    diff = []
    for h in E["hist"]:
        full = h[h.sum(1) == 300]
        half = len(full) // 2
        diff.append(margins(full[-half:].sum(0) / (300 * half)) - margins(full[:half].sum(0) / (300 * half)))
    out["drift"] = float(np.abs(np.mean(diff, 0)).max())
    # the network
    w = S.load(size, seed)
    initials = np.concatenate([x[:, 2] for x in E["states"]])
    out["switches"] = switches(w, np.quantile(initials, [0.0, 0.25, 0.5, 0.75, 1.0]))
    met = 1 - np.concatenate([x[:, 0] / x[:, 2] for x in E["states"]])
    assert met.max() < DROP_MAX, met.max()
    out["met"] = [float((met > 0.40).mean()), float(met.max())]
    out["first_drop"] = [float(v) for v in np.quantile(E["first_drop"], [0.1, 0.5, 0.9])]      # cost drop when the first vessel is saved
    first = next((at for at, _ in out["switches"] if at >= 0.01), None)                          # first switch beyond "any improvement"
    out["coincide"] = None
    if first is not None:
        states = np.vstack(E["states"])
        past = 1 - states[:, 0] / states[:, 2] >= first
        out["coincide"] = (first, float(E["state_saved"][past].mean()), float(past[E["state_saved"]].mean()))
    pred = np.zeros((50, 301, 48))
    for j, (x, its) in enumerate(zip(E["states"], E["state_it"])):
        np.add.at(pred[j], its, probabilities(w, x[:, 0], x[:, 1], x[:, 2]))
    errors = []
    for lo, hi in BINS:
        played, p = by_it[:, lo:hi + 1].sum(1), pred[:, lo:hi + 1].sum(1)
        q = p / p.sum(1, keepdims=True)
        n = played.sum(1).astype(int)
        observed = tv(mix(played), q.mean(0))
        noise = [tv(np.mean([rng.multinomial(n[j], q[j] / q[j].sum()) / n[j] for j in range(50)], axis=0), q.mean(0)) for _ in range(200)]
        errors.append((observed, float(np.percentile(noise, 99))))
    out["cost_only"] = errors
    cost = np.linspace(0.0, 0.60, 1201)
    init = float(np.median(initials))
    out["curve"] = (cost, margins(probabilities(w, (1 - cost) * init, (1 - cost) * init, np.full(len(cost), init))))
    return out


# ----------------------------------------------------------------------------- the untrained networks
def untrained(seed: int) -> dict:
    """The network exactly as PPO initialises it with this training seed (SB3 and torch versions of docs/paper1_frozen/environment.txt)."""
    class Blank(gym.Env):
        observation_space = spaces.Box(-np.inf, np.inf, (45,), np.float32)
        action_space = spaces.Discrete(48)

        def reset(self, seed=None, options=None):
            return np.zeros(45, np.float32), {}

        def step(self, action):
            return np.zeros(45, np.float32), 0.0, True, False, {}

    return PPO("MlpPolicy", Blank(), seed=seed, device="cpu").policy.state_dict()


def origins() -> str:
    """Where the unit behind every switch point had its boundary before training, and how far the layers moved."""
    layers = {"first": "mlp_extractor.policy_net.0.weight", "second": "mlp_extractor.policy_net.2.weight", "output": "action_net.weight"}
    first = layers["first"]
    rows, moved, change = [], [], {k: [] for k in layers}
    bias = 0.0
    for size, seed in POLICIES:
        w, w0 = S.load(size, seed), untrained(seed)
        for k, key in layers.items():
            change[k].append(float((w[key] - w0[key]).abs().max()))
        bias = max(bias, float(w["mlp_extractor.policy_net.0.bias"].abs().max()))
        # a saturated unit changes sign where w_current * r + w_best * r + w_initial = 0, r = current / initial cost (current = best)
        drop = {name: 1 + (v[first].numpy()[:, 2] / (v[first].numpy()[:, 0] + v[first].numpy()[:, 1])) for name, v in (("now", w), ("start", w0))}
        for at, _ in switches(w, [1e7]):
            k = int(np.argmin(np.abs(drop["now"] - at)))
            assert abs(drop["now"][k] - at) < 0.002, (size, seed, at)
            moved.append(abs(drop["now"][k] - drop["start"][k]))
            rows.append([size, seed, f"{100 * at:.1f}", f"{100 * drop['start'][k]:.1f}"])
    out = ["## 8. Switch points against the untrained network\n",
           f"Largest change of any weight in training: first layer {max(change['first']):.3f}, second layer {min(change['second']):.2f}-{max(change['second']):.2f}, "
           f"output layer {min(change['output']):.2f}-{max(change['output']):.2f} (range over the 13 policies); largest first-layer bias {bias:.0e}.",
           f"{sum(m < 0.001 for m in moved)} of the {len(moved)} switch points lie within 0.1 points of cost drop of where the same unit had its boundary before training; "
           f"the other {sum(m >= 0.001 for m in moved)} moved by {100 * min(m for m in moved if m >= 0.001):.0f}-{100 * max(moved):.0f} points.\n",
           md(["size", "seed", "switch point, % cost drop", "boundary of the same unit before training, % cost drop"], rows)]
    return "\n".join(out)


# ----------------------------------------------------------------------------- tables
def md(header, rows) -> str:
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def shares(p) -> list:
    return [f"{v:.2f}" for v in margins(p)]


def top(p) -> str:
    a = int(np.argmax(p))
    return f"{triple(a)} {p[a]:.2f}"


def tables(A: dict, G: dict, rng) -> str:
    out = ["# Frozen triple policies: tables", "", "Generated by `scripts/analyze_policy_review.py`; do not edit.", "", "\n".join(f"- {line}" for line in DEFINITIONS), ""]

    out.append("## 1. What each policy plays, whole search\n")
    rows = []
    for size in SIZES:
        for seed in SEEDS[size]:
            a = A[size, seed]
            rows.append([size, seed] + shares(a["whole"]) + [f"{neff(a['whole']):.1f}", top(a["whole"])])
        m = np.mean([A[size, s]["whole"] for s in SEEDS[size]], axis=0)
        rows.append([f"**{size}**", "**mean**"] + [f"**{v}**" for v in shares(m)] + ["", ""])
    out.append(md(["size", "seed"] + OPS + ["eff. triples", "top triple"], rows))
    worst = max(a["logged_vs_whole_tv"] for a in A.values())
    out.append(f"The logged restarts represent the whole search: TV between the two mixes is at most {worst:.3f}.\n")
    d = {k: a["whole"] for k, a in A.items()}
    within = {z: np.mean([tv(d[z, a], d[z, b]) for a, b in itertools.combinations(SEEDS[z], 2)]) for z in SIZES}
    same = [tv(d[z, a], d[z, b]) for z in SIZES for a, b in itertools.combinations(SEEDS[z], 2)]
    other = [tv(d[a], d[b]) for a, b in itertools.combinations(d, 2) if a[0] != b[0]]
    out.append(f"TV between two policies: {np.mean(same):.2f} on average for two seeds of one size (range {min(same):.2f}-{max(same):.2f}; "
               + ", ".join(f"{z} {within[z]:.2f}" for z in SIZES) + f"), {np.mean(other):.2f} for two policies of different sizes.\n")

    out.append("## 2. Position in a restart, mean over the seeds of a size (logged restarts)\n")
    for size in SIZES:
        rows = []
        for k, (lo, hi) in enumerate(BINS):
            m = np.mean([A[size, s]["bins"][k] for s in SEEDS[size]], axis=0)
            saved = np.mean([A[size, s]["saved_by_it"][k] for s in SEEDS[size]])
            rows.append([f"{lo}" if lo == hi else f"{lo}-{hi}"] + shares(m) + [f"{saved:.2f}"])
        out.append(f"### {size}\n\n" + md(["iterations"] + OPS + ["share saved"], rows))

    out.append("## 3. What changes within a restart, per policy\n")
    rows = []
    for k, a in A.items():
        sw = ", ".join(f"{100 * at:.1f}" for at, _ in a["switches"]) or "none"
        rows.append([k[0], k[1], sw, f"{a['tv_early_late']:.2f}", f"{a['tv_saved']:.2f}", f"{a['same_before'][0]:.3f} ({a['same_before'][1]})",
                     f"{a['same_after'][0]:.3f} ({a['same_after'][1]})", f"{a['saved_early']:.2f} / {a['saved_late']:.2f}"])
    out.append(md(["size", "seed", "switch points of the network, % cost drop", "TV iterations 1-10 vs 201-300", "TV before vs after saving",
                   "same fleet, before saving: TV it. 2-30 vs 101-300 (datasets)", "same fleet, after saving: the same", "share saved, it. 1-10 / 201-300"], rows))
    out.append(f"Searched from 0 to {100 * DROP_MAX:.0f} % cost drop. Largest drop met in the logged restarts: "
               + ", ".join(f"{z} {100 * max(A[z, s]['met'][1] for s in SEEDS[z]):.0f} % (above 40 % in {np.mean([A[z, s]['met'][0] for s in SEEDS[z]]):.3f} of the decisions)" for z in SIZES) + ".\n")
    out.append("Switch point = a cost drop at which the action probabilities jump by 0.25 or more in TV, found on the network with current = best; "
               "the positions agree to 0.2 points of cost drop between the smallest and the largest starting cost met in evaluation.\n")

    out.append("### Switch points against the first saved vessel\n")
    rows = []
    for k, a in A.items():
        q10, q50, q90 = (100 * v for v in a["first_drop"])
        c = a["coincide"]
        rows.append([k[0], k[1], f"{q50:.1f} ({q10:.1f}-{q90:.1f})"] + ([f"{100 * c[0]:.1f}", f"{c[1]:.3f}", f"{c[2]:.3f}"] if c else ["none", "-", "-"]))
    out.append(md(["size", "seed", "cost drop when the first vessel is saved, %: median (10-90%)", "first switch point, % (ignoring one below 1%)",
                   "share saved among decisions past it", "share past it among decisions with a saved vessel"], rows))

    out.append("## 4. Mix before and after the first saved vessel (logged restarts)\n")
    rows = []
    for k, a in A.items():
        for label, key in (("before", "before"), ("after", "after")):
            rows.append([k[0], k[1], label] + shares(a[key]) + [f"{neff(a[key]):.1f}", top(a[key])])
    out.append(md(["size", "seed", "state"] + OPS + ["eff. triples", "top triple"], rows))

    out.append("## 5. Does the iteration number matter beyond the costs?\n")
    out.append("Each network is given only the three costs of the logged states (all other features zero). TV between the predicted and the played mix, by iteration; "
               "in brackets the 99th percentile of the same TV under pure sampling noise (200 simulations).\n")
    rows = [[k[0], k[1]] + [f"{o:.3f} ({n:.3f})" for o, n in a["cost_only"]] for k, a in A.items()]
    out.append(md(["size", "seed"] + [f"{lo}" if lo == hi else f"{lo}-{hi}" for lo, hi in BINS], rows))

    out.append("## 6. Across the search\n")
    rows = [[k[0], k[1], f"{a['restarts']:.0f}", f"{a['drift']:.3f}"] for k, a in A.items()]
    out.append(md(["size", "seed", "restarts per dataset", "largest change of an operator share, second half of the search minus first half"], rows))

    out.append("## 7. Cost per policy\n")
    out.append("Geometric mean over the 50 datasets of (cost of the policy's run) / (ALNS-FI, mean of its 3 evaluation seeds); below 1 = cheaper than ALNS-FI.\n")
    rows = []
    for size in SIZES:
        g = G[size]
        ref = T.mean_cost(g["runs"], g["groups"]["Kisialiou"], g["names"])
        for seed in SEEDS[size]:
            run = g["runs"][f"g1 triple s{seed}"]
            logs = [math.log(run[n]["cost"] / ref[n]) for n in g["names"]]
            a = A[size, seed]
            rows.append([size, seed, f"{math.exp(statistics.mean(logs)):.4f}", sum(v < -1e-9 for v in logs), sum(abs(v) <= 1e-9 for v in logs),
                         sum(v > 1e-9 for v in logs), f"{a['tv_saved']:.2f}", f"{neff(a['whole']):.1f}"])
    out.append(md(["size", "seed", "cost / ALNS-FI", "cheaper", "equal", "dearer", "TV before vs after saving", "eff. triples"], rows))
    out.append("Policies without a switch against policies with one, same size (post-hoc selection, one policy without a switch per size):\n")
    rows = []
    for size, still, moving in (("medium", (44,), (42, 43, 45)), ("medium", (44,), (46,)), ("large", (44,), (42, 43))):
        g = G[size]
        cost = lambda seeds, n: statistics.mean(g["runs"][f"g1 triple s{s}"][n]["cost"] for s in seeds)
        logs = np.log([cost(still, n) / cost(moving, n) for n in g["names"]])
        boot = [math.exp(rng.choice(logs, len(logs)).mean()) for _ in range(10000)]
        rows.append([size, "s44", ", ".join(f"s{s}" for s in moving), f"{math.exp(logs.mean()):.4f}", f"{np.percentile(boot, 2.5):.4f}..{np.percentile(boot, 97.5):.4f}",
                     f"{(logs < -1e-12).sum()} / {(np.abs(logs) <= 1e-12).sum()} / {(logs > 1e-12).sum()}"])
    out.append(md(["size", "no switch", "compared with (mean cost)", "cost ratio, geometric mean", "95% CI over datasets", "cheaper / equal / dearer"], rows))
    return "\n".join(out)


# ----------------------------------------------------------------------------- figures
COLOURS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]       # reference categorical palette, slots 1-4 (validated, light surface)
INK, MUTED, SURFACE = "#0b0b0b", "#6b6a63", "#fcfcfb"
GROUPS = [("Destroy", D, slice(0, 3)), ("Repair", R, slice(3, 7)), ("Improvement", I, slice(7, 11))]


def grid(columns: int, extra: str | None, subtitle: str):
    fig, ax = plt.subplots(len(POLICIES), columns, figsize=(3.05 * columns, 14.6), sharex=True, sharey=True, facecolor=SURFACE)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.925, bottom=0.04, wspace=0.12, hspace=0.16)
    for c, (title, names, _) in enumerate(GROUPS):
        x0, x1 = ax[0, c].get_position().x0, ax[0, c].get_position().x1
        fig.text((x0 + x1) / 2, 0.957, title, ha="center", va="bottom", fontsize=11, color=INK, fontweight="bold")
        handles = [plt.Rectangle((0, 0), 1, 1, color=COLOURS[k]) for k in range(len(names))]
        fig.legend(handles, names, loc="lower center", bbox_to_anchor=((x0 + x1) / 2, 0.931), ncol=len(names), frameon=False, fontsize=8.5,
                   handlelength=1.0, handletextpad=0.4, columnspacing=0.9, labelcolor=INK)
    if extra:
        x0, x1 = ax[0, 3].get_position().x0, ax[0, 3].get_position().x1
        fig.text((x0 + x1) / 2, 0.934, extra, ha="center", va="bottom", fontsize=9.5, color=INK, fontweight="bold")
    for r, (size, seed) in enumerate(POLICIES):
        ax[r, 0].set_ylabel(f"{size}\nseed {seed}", rotation=0, ha="right", va="center", fontsize=9, color=INK, labelpad=8)
        for c in range(columns):
            a = ax[r, c]
            a.set_ylim(0, 1)
            a.set_yticks([])
            a.set_facecolor(SURFACE)
            for s in a.spines.values():
                s.set_visible(False)
            a.tick_params(axis="x", length=0, labelsize=8, colors=MUTED)
    fig.text(0.005, 0.981, subtitle, fontsize=9, color=MUTED, va="top")
    return fig, ax


def end_labels(a):
    """Keep the first and last x label inside the panel so neighbouring columns do not run together."""
    labels = a.get_xticklabels()
    labels[0].set_horizontalalignment("left")
    labels[-1].set_horizontalalignment("right")


def label_segments(a, x, stack, names):
    """Name the large segments at one horizontal position (identity is not colour alone)."""
    base = 0.0
    for k, v in enumerate(stack):
        if v >= 0.30:
            a.text(x, base + v / 2, names[k], ha="center", va="center", fontsize=7.5, color="white" if k == 0 else INK)
        base += v


def figure_iterations(A: dict, path: Path):
    edges = np.array([1, 2, 3, 4, 6, 8, 11, 16, 23, 31, 46, 66, 101, 151, 221, 301])
    fig, ax = grid(4, "decisions taken after\na vessel was saved", "Each panel spans 0-100% of the decisions.")
    for r, k in enumerate(POLICIES):
        a = A[k]
        by_it = a["raw"].sum(2)
        p = np.stack([margins(mix(by_it[:, lo:hi].sum(1))) for lo, hi in zip(edges[:-1], edges[1:])])
        saved = np.array([(a["raw"][:, lo:hi, 1].sum((1, 2)) / np.maximum(a["raw"][:, lo:hi].sum((1, 2, 3)), 1)).mean() for lo, hi in zip(edges[:-1], edges[1:])])
        rep = lambda v: np.append(v, v[-1])
        for c, (_, names, sl) in enumerate(GROUPS):
            q = p[:, sl]
            low = np.zeros(len(q))
            for j in range(q.shape[1]):
                ax[r, c].fill_between(edges, rep(low), rep(low + q[:, j]), step="post", facecolor=COLOURS[j], edgecolor=SURFACE, linewidth=0.7)
                low = low + q[:, j]
            label_segments(ax[r, c], 120, q[-3:].mean(0), names)
        ax[r, 3].fill_between(edges, 0, rep(saved), step="post", facecolor="#b9b8b0", edgecolor="none")
        ax[r, 3].text(120, 0.45, f"{saved[-1]:.0%}", ha="center", va="center", fontsize=8, color=INK)
    for c in range(4):
        ax[0, c].set_xscale("log")
        ax[-1, c].set_xlim(1, 301)
        ax[-1, c].set_xticks([1, 3, 10, 30, 100, 300], ["1", "3", "10", "30", "100", "300"])
        ax[-1, c].minorticks_off()
        ax[-1, c].set_xlabel("iteration of the restart (log scale)", fontsize=8.5, color=MUTED)
        end_labels(ax[-1, c])
    fig.text(0.005, 0.996, "Operator shares by iteration of a restart (logged restarts, mean over 50 datasets)", fontsize=12.5, color=INK, va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def figure_cost(A: dict, path: Path):
    fig, ax = grid(3, None, "Each panel spans probability 0 to 1.")
    for r, k in enumerate(POLICIES):
        drop, p = A[k]["curve"]
        for c, (_, names, sl) in enumerate(GROUPS):
            ax[r, c].stackplot(100 * drop, p[:, sl].T, colors=COLOURS[: len(names)], edgecolor=SURFACE, linewidth=0.7)
            label_segments(ax[r, c], 54, p[-100:, sl].mean(0), names)
    for c in range(3):
        ax[-1, c].set_xlim(0, 60)
        ax[-1, c].set_xticks([0, 10, 20, 30, 40, 50, 60], ["0", "10", "20", "30", "40", "50", "60%"])
        ax[-1, c].set_xlabel("cost below the restart's starting schedule", fontsize=8.5, color=MUTED)
        end_labels(ax[-1, c])
    fig.text(0.005, 0.996, "Action probabilities of each network as the cost falls (current = best; other state features zero)", fontsize=12.5, color=INK, va="top")
    fig.savefig(path, dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "paper1_policy_review")
    ap.add_argument("--workers", type=int, default=5)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(20261127)
    A, logged = {}, 0
    with cf.ProcessPoolExecutor(max_workers=args.workers) as pool:
        for size, seed in POLICIES:
            E = extract(size, seed, pool)
            A[size, seed] = analyse(size, seed, E, rng)
            A[size, seed]["raw"] = E["it"]
            logged += E["logged_restarts"]
            print(size, seed, "done", flush=True)
    G = T.build(REPO / "output")
    (args.out / "tables.md").write_text(tables(A, G, rng) + "\n" + origins() + f"\nLogged restarts checked against restart_results.csv (same action histogram): {logged}.\n")
    figure_iterations(A, args.out / "policy_by_iteration.png")
    figure_cost(A, args.out / "policy_by_cost_drop.png")
    print("written:", args.out)


if __name__ == "__main__":
    main()
