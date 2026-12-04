"""
DCSG synthetic-drift experiment -- version C
============================================

Rebuilt from version B of the original notebook (ACT-00068-002-02-file.ipynb, cells 21-34)
according to the fix list in the scientific review (ACT-00068-dcsg-article-scientific-review, s.5).

What changed against version B
------------------------------
P1-1  Task-conditioned candidate set. The planner no longer sees an arbitrary 60-skill slice
      (`set(list(nodes)[:60])`). Candidates are induced by goal regression: skills whose effects
      cover an unmet goal feature, expanded backwards through PREREQ edges of the observed graph
      (only edges whose weight is >= w_threshold are traversed) for up to k hops. No size cap.
P1-2  `flat_ucs` control: the same uniform-cost search over ALL skills, no graph at all. This is
      the right control for the efficiency claim. `flat_greedy` (version B's `flat`) is kept as a
      secondary reference only.
P1-3  Competence enters planning (dcsg_lite only): node cost = c_i / p_hat_i, where p_hat_i is the
      mean of a discounted Beta posterior. graph_static keeps the raw cost c_i.
      In addition, dcsg_lite refuses transitions along an edge whose learned weight fell below
      w_threshold (the edge is "pruned" from the planning graph), so the learned graph also shapes
      the path, not only the candidate set. The search state is therefore (x, previous skill).
P1-4  Common random numbers. Per seed there are three independent streams: task, environment,
      drift. Every method sees the same task sequence, the same per-episode execution noise and
      the same drifted skills / broken edges. >= 10 seeds; mean +/- 95 % CI across seeds.
P1-5  Planning effort (UCS node expansions per episode) and recovery time (episodes after a drift
      event until the 50-episode moving success rate returns to >= 90 % of its pre-drift level).
P2-1  Edge weights are an exponentially-weighted success rate (beta = 0.2) with one w0; an edge
      below w_threshold is pruned from planning (soft deletion; it can recover).
P3-1  Cost is also reported on the subset of tasks solved by all methods; seed-level CSV and
      vector figures are written to --out.

C-6   Compatibility context. Version B set `prev_sid` to the skill just attempted even when it
      failed, so a broken (u -> v) transition cost at most one wasted step (the retry is v -> v).
      Here `prev` is the last skill that actually changed the state, which is what "v no longer
      works after u" means; a broken transition now blocks until the planner routes around it.

Everything else (environment, task generator, drift types, skill parameters) is version B's.

Usage
-----
    python ACT-00068-dcsg-experiment-vC.py --seeds 10 --episodes 1000 --out results/ --plots
    python ACT-00068-dcsg-experiment-vC.py --quick          # 2 seeds x 300 episodes, smoke test

Requires numpy; matplotlib only for --plots. Pure Python otherwise, so it runs anywhere.
"""
from __future__ import annotations

import argparse
import collections
import csv
import heapq
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from multiprocessing import Pool
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

# ----------------------------------------------------------------------------------------------
# Environment (version B semantics, bitmask implementation for speed)
# ----------------------------------------------------------------------------------------------

@dataclass
class Skill:
    i: int
    P: int        # precondition bitmask
    E: int        # effect bitmask
    p: float      # true success probability (drifts)
    cost: float


def bits(idx) -> int:
    m = 0
    for j in idx:
        m |= 1 << int(j)
    return m


def applicable(s: Skill, x: int) -> bool:
    return (x & s.P) == s.P


def make_skills(F: int, n: int, rng: np.random.Generator, avg_pre=2, avg_eff=2,
                p_low=0.7, p_high=0.99, cost_low=1.0, cost_high=5.0) -> List[Skill]:
    skills = []
    for i in range(n):
        pre_size = max(1, int(rng.poisson(avg_pre)))
        eff_size = max(1, int(rng.poisson(avg_eff)))
        P = bits(rng.choice(F, size=min(pre_size, F), replace=False))
        E = bits(rng.choice(F, size=min(eff_size, F), replace=False))
        skills.append(Skill(i, P, E, float(rng.uniform(p_low, p_high)),
                            float(rng.uniform(cost_low, cost_high))))
    return skills


def clone_skills(src: List[Skill]) -> List[Skill]:
    return [Skill(s.i, s.P, s.E, s.p, s.cost) for s in src]


def prereq_edges(skills: List[Skill]) -> Set[Tuple[int, int]]:
    """Ground-truth PREREQ edge (a -> b) iff a's effects overlap b's preconditions."""
    edges = set()
    for a in skills:
        for b in skills:
            if a.i != b.i and (a.E & b.P):
                edges.add((a.i, b.i))
    return edges


def is_solved(x: int, goal: int) -> bool:
    return (x & goal) == goal


def sample_task(skills: List[Skill], F: int, rng: np.random.Generator,
                init_on=6, rollout_steps=6, goal_size=6) -> Tuple[int, int]:
    """Version B's generator: random initial state, random applicable rollout, goal = subset of
    the reached features. Uses the TASK stream only."""
    init_idx = rng.choice(F, size=init_on, replace=False)
    x0 = bits(init_idx)
    x = x0
    for _ in range(rollout_steps):
        app = [s for s in skills if applicable(s, x)]
        if not app:
            break
        s = app[int(rng.integers(len(app)))]
        if rng.random() < s.p:
            x |= s.E
    ones = [j for j in range(F) if (x >> j) & 1]
    take = min(goal_size, len(ones))
    goal = bits(rng.choice(ones, size=take, replace=False)) if ones else x0
    return x0, goal


# ----------------------------------------------------------------------------------------------
# Observed graph and node statistics (the DCSG state)
# ----------------------------------------------------------------------------------------------

W0 = 0.5              # single initial weight (version B had three different ones)
BETA_W = 0.2          # EMA rate for edge weights
W_THRESHOLD = 0.3     # below this an edge is pruned from planning
NODE_DISCOUNT = 0.97  # discount of the Beta posterior per observation (tracks degrade drift)


@dataclass
class EdgeStats:
    w: float = W0
    trials: int = 0
    successes: int = 0
    last_t: int = 0


@dataclass
class NodeStats:
    a: float = 1.0
    b: float = 1.0

    def mean(self) -> float:
        return self.a / (self.a + self.b)


def init_graph(skills: List[Skill]) -> Dict[Tuple[int, int], EdgeStats]:
    return {e: EdgeStats() for e in prereq_edges(skills)}


def build_pred_index(G: Dict[Tuple[int, int], EdgeStats]) -> Dict[int, List[int]]:
    pred: Dict[int, List[int]] = {}
    for (u, v) in G:
        pred.setdefault(v, []).append(u)
    return pred


def update_node_stats(ns: List[NodeStats], trace):
    for sid, y, _ in trace:
        n = ns[sid]
        n.a = NODE_DISCOUNT * n.a + (1.0 if y else 0.0)
        n.b = NODE_DISCOUNT * n.b + (0.0 if y else 1.0)


def unit_validate_edge(skills: List[Skill], u: int, v: int) -> bool:
    return bool(skills[u].E & skills[v].P)


def propose_edges_from_trace(trace) -> Set[Tuple[int, int]]:
    props = set()
    for k in range(len(trace) - 1):
        u, yu, _ = trace[k]
        v, yv, _ = trace[k + 1]
        if yu == 1 and yv == 1:
            props.add((u, v))
    return props


def promote_or_prune_edges(skills, G, proposed, trace, t_global):
    """propose -> validate -> promote/decay. Weight = EMA of transition success."""
    for (u, v) in proposed:
        if (u, v) not in G and unit_validate_edge(skills, u, v):
            G[(u, v)] = EdgeStats(w=W0, last_t=t_global)
    for k in range(len(trace) - 1):
        u, yu, _ = trace[k]
        v, yv, _ = trace[k + 1]
        if yu != 1 or (u, v) not in G:
            continue  # credit the edge only when the first skill actually succeeded
        est = G[(u, v)]
        est.trials += 1
        est.last_t = t_global
        est.successes += int(yv == 1)
        est.w = (1 - BETA_W) * est.w + BETA_W * (1.0 if yv == 1 else 0.0)


# ----------------------------------------------------------------------------------------------
# Candidate induction (P1-1) and planning (P1-2, P1-3, P1-5)
# ----------------------------------------------------------------------------------------------

def induce_candidates(skills: List[Skill], G, pred: Dict[int, List[int]],
                      x: int, goal: int, hops: int, w_threshold: float) -> Set[int]:
    """Goal regression over the observed graph.
    Level 0: skills whose effects cover an unmet goal feature.
    Level k: predecessors (u -> v in G, w >= threshold) of a level-(k-1) skill v, provided u's
             effects cover a precondition of v that is currently unmet. No size cap."""
    unmet = goal & ~x
    frontier = [s.i for s in skills if s.E & unmet]
    cand = set(frontier)
    for _ in range(hops):
        nxt = []
        for v in frontier:
            need = skills[v].P & ~x
            if not need:
                continue
            for u in pred.get(v, ()):
                if u in cand:
                    continue
                if G[(u, v)].w >= w_threshold and (skills[u].E & need):
                    cand.add(u)
                    nxt.append(u)
        if not nxt:
            break
        frontier = nxt
    return cand


def ucs_plan(skills: List[Skill], x0: int, goal: int, budget: int,
             candidates: Optional[Set[int]] = None,
             node_cost: Optional[List[float]] = None,
             forbidden: Optional[Set[Tuple[int, int]]] = None,
             prev0: int = -1) -> Tuple[List[int], int]:
    """Deterministic (optimistic) uniform-cost search. Returns (plan, expansions).
    State = (x, previous skill) so that pairwise forbidden transitions can be respected."""
    cands = skills if candidates is None else [skills[i] for i in candidates]
    cost = [s.cost for s in skills] if node_cost is None else node_cost
    forb = forbidden or ()
    pq = [(0.0, 0, x0, prev0, ())]
    best = {(x0, prev0 if forb else -1): 0.0}
    expansions = 0
    while pq:
        g, steps, x, prev, plan = heapq.heappop(pq)
        expansions += 1
        if is_solved(x, goal):
            return list(plan), expansions
        if steps >= budget:
            continue
        for s in cands:
            if (x & s.P) != s.P:
                continue
            if forb and prev >= 0 and (prev, s.i) in forb:
                continue
            x2 = x | s.E
            g2 = g + cost[s.i]
            key = (x2, s.i if forb else -1)
            if g2 < best.get(key, 1e18):
                best[key] = g2
                heapq.heappush(pq, (g2, steps + 1, x2, s.i, plan + (s.i,)))
    return [], expansions


def greedy_policy(skills: List[Skill], x: int, goal: int) -> Optional[Skill]:
    best, best_score = None, -1e9
    for s in skills:
        if not applicable(s, x):
            continue
        score = bin(s.E & goal).count("1") / (s.cost + 1e-6)
        if score > best_score:
            best, best_score = s, score
    return best


# ----------------------------------------------------------------------------------------------
# Episode execution (closed loop, version B semantics, common random numbers)
# ----------------------------------------------------------------------------------------------

def execute_episode(skills, G, pred, node_stats, x0, goal, budget, method,
                    env_rng: np.random.Generator, broken_edges: Set[Tuple[int, int]],
                    compat_fail_p: float, w_threshold: float):
    x = x0
    trace = []
    prev = -1
    expansions = 0
    cand_sizes = []
    # pre-draw the execution noise so every method sees the same dice (common random numbers)
    u_exec = env_rng.random(budget)
    u_compat = env_rng.random(budget)

    for t in range(budget):
        if is_solved(x, goal):
            break
        if method == "flat_greedy":
            s = greedy_policy(skills, x, goal)
            if s is None:
                break
            sid = s.i
        else:
            if method == "flat_ucs":
                plan, exp = ucs_plan(skills, x, goal, budget - t)
            elif method == "graph_static":
                cand = induce_candidates(skills, G, pred, x, goal, budget - t, w_threshold)
                cand_sizes.append(len(cand))
                plan, exp = ucs_plan(skills, x, goal, budget - t, candidates=cand)
            elif method == "dcsg_lite":
                cand = induce_candidates(skills, G, pred, x, goal, budget - t, w_threshold)
                cand_sizes.append(len(cand))
                ncost = [s.cost / max(0.05, node_stats[s.i].mean()) for s in skills]
                pruned = {e for e, est in G.items() if est.w < w_threshold}
                plan, exp = ucs_plan(skills, x, goal, budget - t, candidates=cand,
                                     node_cost=ncost, forbidden=pruned, prev0=prev)
            else:
                raise ValueError(method)
            expansions += exp
            if not plan:
                break
            sid = plan[0]
        s = skills[sid]
        c = s.cost
        if applicable(s, x):
            y = 1 if u_exec[t] < s.p else 0
        else:
            y = 0
        if y == 1 and prev >= 0 and (prev, sid) in broken_edges and u_compat[t] < compat_fail_p:
            y = 0
        if y == 1:
            x |= s.E
            prev = sid  # the compatibility context is the last skill that actually changed the state
        trace.append((sid, y, c))

    return {
        "solved": int(is_solved(x, goal)),
        "steps": len(trace),
        "failures": sum(1 for _, y, _ in trace if y == 0),
        "total_cost": sum(c for _, _, c in trace),
        "expansions": expansions,
        "cand_size": float(np.mean(cand_sizes)) if cand_sizes else float("nan"),
        "trace": trace,
    }


# ----------------------------------------------------------------------------------------------
# Drift (uses the DRIFT stream only; identical for every method)
# ----------------------------------------------------------------------------------------------

def drift_degrade(skills: List[Skill], rng: np.random.Generator, frac=0.1, eta=0.5):
    idx = rng.choice(len(skills), size=int(frac * len(skills)), replace=False)
    for i in idx:
        skills[i].p = max(0.01, skills[i].p * eta)
    return set(int(i) for i in idx)


def drift_invalidate(true_edges: List[Tuple[int, int]], rng: np.random.Generator, frac=0.1):
    idx = rng.choice(len(true_edges), size=max(1, int(frac * len(true_edges))), replace=False)
    return {true_edges[j] for j in idx}


# ----------------------------------------------------------------------------------------------
# One (seed, drift_type) job: all methods, common random numbers
# ----------------------------------------------------------------------------------------------

METHODS = ["flat_greedy", "flat_ucs", "graph_static", "dcsg_lite"]


def run_job(args):
    seed, drift_type, cfg = args
    F, n, episodes, budget, drift_every = (cfg["F"], cfg["n"], cfg["episodes"], cfg["budget"],
                                          cfg["drift_every"])
    base_rng = np.random.default_rng([cfg["world_seed"], 0])
    skills_base = make_skills(F, n, base_rng, avg_pre=cfg["avg_pre"], avg_eff=cfg["avg_eff"])
    true_edges = sorted(prereq_edges(skills_base))
    if seed == 0:
        sys.stderr.write(f"[world] {n} skills, {len(true_edges)} PREREQ edges, "
                         f"mean out-degree {len(true_edges)/n:.2f}\n")

    # Pre-generate the shared task sequence and drift schedule with their own streams.
    task_rng = np.random.default_rng([seed, 1])
    drift_rng = np.random.default_rng([seed, 3])
    sk_for_tasks = clone_skills(skills_base)
    tasks = []
    drift_events = {}
    for ep in range(episodes):
        if ep > 0 and ep % drift_every == 0:
            if drift_type == "degrade":
                drift_events[ep] = ("degrade", drift_degrade(sk_for_tasks, drift_rng,
                                                             cfg["drift_frac"], cfg["drift_eta"]))
            else:
                drift_events[ep] = ("invalidate", drift_invalidate(true_edges, drift_rng,
                                                                   cfg["drift_frac"]))
        tasks.append(sample_task(sk_for_tasks, F, task_rng, init_on=cfg["init_on"],
                                 rollout_steps=cfg["rollout_steps"], goal_size=cfg["goal_size"]))

    rows = []
    for m in METHODS:
        skills = clone_skills(skills_base)
        G = init_graph(skills)
        pred = build_pred_index(G)
        node_stats = [NodeStats() for _ in range(n)]
        broken: Set[Tuple[int, int]] = set()
        t0 = time.time()
        for ep in range(episodes):
            if ep in drift_events:
                kind, payload = drift_events[ep]
                if kind == "degrade":
                    for i in payload:
                        skills[i].p = max(0.01, skills[i].p * cfg["drift_eta"])
                else:
                    broken |= payload
            x0, goal = tasks[ep]
            env_rng = np.random.default_rng([seed, 2, ep])
            out = execute_episode(skills, G, pred, node_stats, x0, goal, budget, m, env_rng,
                                  broken, cfg["compat_fail_p"], W_THRESHOLD)
            if m == "dcsg_lite":
                update_node_stats(node_stats, out["trace"])
                props = propose_edges_from_trace(out["trace"])
                n_before = len(G)
                promote_or_prune_edges(skills, G, props, out["trace"], ep)
                if len(G) != n_before:
                    pred = build_pred_index(G)
            rows.append({
                "seed": seed, "drift": drift_type, "method": m, "episode": ep,
                "solved": out["solved"], "steps": out["steps"], "failures": out["failures"],
                "total_cost": round(out["total_cost"], 4), "expansions": out["expansions"],
                "cand_size": out["cand_size"],
            })
        sys.stderr.write(f"[seed {seed} {drift_type}] {m}: {time.time()-t0:.1f}s\n")
    return rows


# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------

def moving_avg(x, w=50):
    x = np.asarray(x, dtype=float)
    if len(x) < w:
        return x
    return np.convolve(x, np.ones(w) / w, mode="valid")


def recovery_time(solved: np.ndarray, drift_eps: List[int], window=50, level=0.9) -> List[float]:
    """Episodes after each drift event until the moving success rate (window) is back to
    >= level x the mean success over the `window` episodes before the event. NaN = never
    (before the next event)."""
    out = []
    n = len(solved)
    for k, d in enumerate(drift_eps):
        pre = solved[max(0, d - window):d].mean()
        end = drift_eps[k + 1] if k + 1 < len(drift_eps) else n
        rec = float("nan")
        for t in range(d + window, end + 1):
            if solved[t - window:t].mean() >= level * pre:
                rec = t - d
                break
        out.append(rec)
    return out


def ci95(a) -> float:
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) < 2:
        return float("nan")
    return 1.96 * a.std(ddof=1) / math.sqrt(len(a))


def analyse(rows, cfg, out_dir):
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["drift"], r["seed"], r["method"])].append(r)
    seeds = sorted({r["seed"] for r in rows})
    drifts = sorted({r["drift"] for r in rows})
    episodes = cfg["episodes"]
    drift_eps = list(range(cfg["drift_every"], episodes, cfg["drift_every"]))

    summary_rows = []
    series = {}
    for d in drifts:
        common = {}
        for s in seeds:
            masks = []
            for m in METHODS:
                if m == "flat_greedy":
                    continue  # the common subset is over the three UCS-based methods
                rs = sorted(by[(d, s, m)], key=lambda r: r["episode"])
                masks.append(np.array([r["solved"] for r in rs]))
            common[s] = np.all(np.stack(masks), axis=0)
        for m in METHODS:
            per_seed = collections.defaultdict(list)
            curves = []
            for s in seeds:
                rs = sorted(by[(d, s, m)], key=lambda r: r["episode"])
                solved = np.array([r["solved"] for r in rs], dtype=float)
                cost = np.array([r["total_cost"] for r in rs])
                fails = np.array([r["failures"] for r in rs], dtype=float)
                steps = np.array([r["steps"] for r in rs], dtype=float)
                exp = np.array([r["expansions"] for r in rs], dtype=float)
                cand = np.array([r["cand_size"] for r in rs], dtype=float)
                sm = solved == 1
                per_seed["success_rate"].append(solved.mean())
                per_seed["cost_per_solved"].append(cost[sm].mean() if sm.any() else np.nan)
                per_seed["cost_on_common"].append(cost[common[s]].mean() if common[s].any() else np.nan)
                per_seed["success_weighted_cost"].append(cost.mean() / max(solved.mean(), 1e-9))
                per_seed["failures_per_episode"].append(fails.mean())
                per_seed["steps_per_solved"].append(steps[sm].mean() if sm.any() else np.nan)
                per_seed["expansions_per_episode"].append(exp.mean())
                per_seed["cand_size"].append(np.nanmean(cand) if np.isfinite(cand).any() else np.nan)
                rt = recovery_time(solved, drift_eps)
                per_seed["recovery_time"].append(np.nanmean(rt) if np.isfinite(rt).any() else np.nan)
                per_seed["recovered_share"].append(np.mean(np.isfinite(rt)))
                drops = [solved[max(0, e - 50):e].mean() - solved[e:e + 50].mean() for e in drift_eps]
                per_seed["post_drift_drop"].append(np.mean(drops))
                curves.append(np.stack([moving_avg(solved), moving_avg(fails), moving_avg(cost)]))
            series[(d, m)] = np.mean(np.stack(curves), axis=0)
            row = {"drift": d, "method": m, "seeds": len(seeds),
                   "common_share": float(np.mean([common[s].mean() for s in seeds]))}
            for k, v in per_seed.items():
                v = np.array(v, dtype=float)
                row[k] = float(np.nanmean(v))
                row[k + "_ci95"] = ci95(v)
            summary_rows.append(row)

    paired = []
    for d in drifts:
        for (a, b) in [("graph_static", "flat_ucs"), ("dcsg_lite", "graph_static"),
                       ("dcsg_lite", "flat_ucs"), ("flat_ucs", "flat_greedy")]:
            for metric, key in [("success_rate", "solved"), ("expansions_per_episode", "expansions"),
                                ("failures_per_episode", "failures"), ("total_cost", "total_cost")]:
                diffs = []
                for s in seeds:
                    ra = by[(d, s, a)]
                    rb = by[(d, s, b)]
                    diffs.append(np.mean([r[key] for r in ra]) - np.mean([r[key] for r in rb]))
                diffs = np.array(diffs)
                paired.append({"drift": d, "a": a, "b": b, "metric": metric,
                               "mean_diff": float(diffs.mean()), "ci95": ci95(diffs),
                               "wins": int((diffs > 0).sum()), "n": len(diffs)})

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "vC-summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    with open(os.path.join(out_dir, "vC-paired.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader(); w.writerows(paired)
    with open(os.path.join(out_dir, "vC-config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    return summary_rows, paired, series


def print_summary(summary_rows, paired):
    cols = ["success_rate", "expansions_per_episode", "cand_size", "failures_per_episode",
            "cost_per_solved", "cost_on_common", "success_weighted_cost", "recovery_time",
            "recovered_share", "post_drift_drop"]
    for d in sorted({r["drift"] for r in summary_rows}):
        print(f"\n=== {d} drift ===")
        print("method".ljust(13) + " | " + " | ".join(c[:14].rjust(16) for c in cols))
        for r in summary_rows:
            if r["drift"] != d:
                continue
            cells = [f"{r[c]:.3f}+-{r[c + '_ci95']:.3f}".rjust(16) for c in cols]
            print(r["method"].ljust(13) + " | " + " | ".join(cells))
        first = [r for r in summary_rows if r["drift"] == d][0]
        print("share of tasks solved by all three UCS methods:", f"{first['common_share']:.3f}")
        print("paired (a - b, mean +- CI95, seeds where a > b):")
        for p in paired:
            if p["drift"] == d:
                print(f"  {p['a']:12s} - {p['b']:12s} {p['metric']:24s} "
                      f"{p['mean_diff']:+.3f} +- {p['ci95']:.3f}  ({p['wins']}/{p['n']})")


def make_plots(series, cfg, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    drift_eps = list(range(cfg["drift_every"], cfg["episodes"], cfg["drift_every"]))
    titles = ["Success rate (50-episode moving average)", "Failures per episode",
              "Total cost per episode"]
    for d in sorted({k[0] for k in series}):
        fig, axes = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
        for m in METHODS:
            y = series[(d, m)]
            for k in range(3):
                axes[k].plot(np.arange(len(y[k])) + 50, y[k], label=m, linewidth=1.2)
        for k in range(3):
            for e in drift_eps:
                axes[k].axvline(e, color="gray", alpha=0.35, linestyle="--", linewidth=0.8)
            axes[k].set_title(titles[k], fontsize=10)
            axes[k].grid(alpha=0.25)
        axes[0].legend(ncol=4, fontsize=8, loc="lower left")
        axes[2].set_xlabel("episode")
        fig.suptitle(f"{d} drift -- mean over {cfg['seeds']} seeds; dashed lines = drift events",
                     fontsize=11)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out_dir, f"vC-fig-{d}.{ext}"), dpi=160)
        plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--F", type=int, default=50)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--budget", type=int, default=8)
    ap.add_argument("--avg-pre", type=float, default=2.0, help="mean preconditions per skill")
    ap.add_argument("--avg-eff", type=float, default=2.0, help="mean effects per skill")
    ap.add_argument("--init-on", type=int, default=6, help="features set in the initial state")
    ap.add_argument("--rollout-steps", type=int, default=6)
    ap.add_argument("--goal-size", type=int, default=6)
    ap.add_argument("--drift-every", type=int, default=200)
    ap.add_argument("--compat-fail-p", type=float, default=0.9)
    ap.add_argument("--drift-frac", type=float, default=0.1,
                    help="share of skills (degrade) or true edges (invalidate) hit per event")
    ap.add_argument("--drift-eta", type=float, default=0.5, help="degrade: p <- p * eta")
    ap.add_argument("--world-seed", type=int, default=42, help="seed of the skill library")
    ap.add_argument("--drifts", default="degrade,invalidate")
    ap.add_argument("--out", default="results")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    if a.quick:
        a.seeds, a.episodes = 2, 300
    cfg = {"F": a.F, "n": a.n, "episodes": a.episodes, "budget": a.budget,
           "avg_pre": a.avg_pre, "avg_eff": a.avg_eff, "init_on": a.init_on,
           "rollout_steps": a.rollout_steps, "goal_size": a.goal_size,
           "drift_every": a.drift_every, "compat_fail_p": a.compat_fail_p,
           "drift_frac": a.drift_frac, "drift_eta": a.drift_eta,
           "world_seed": a.world_seed, "seeds": a.seeds, "methods": METHODS,
           "W0": W0, "BETA_W": BETA_W, "W_THRESHOLD": W_THRESHOLD, "NODE_DISCOUNT": NODE_DISCOUNT}
    jobs = [(s, d, cfg) for d in a.drifts.split(",") for s in range(a.seeds)]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            parts = pool.map(run_job, jobs)
    else:
        parts = [run_job(j) for j in jobs]
    rows = [r for p in parts for r in p]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "vC-episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    summary, paired, series = analyse(rows, cfg, a.out)
    print_summary(summary, paired)
    print(f"\ntotal wall time {time.time()-t0:.0f}s; outputs in {a.out}/")
    if a.plots:
        make_plots(series, cfg, a.out)


if __name__ == "__main__":
    main()
