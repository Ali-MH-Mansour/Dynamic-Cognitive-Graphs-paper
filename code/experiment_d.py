"""
DCSG synthetic-drift experiment -- version D (ablation, oracle, noisy graph, hardened benchmark)
==============================================================================================

Extends version C (experiment.py), whose environment, graph state, update protocol, candidate
induction and search are imported UNCHANGED. Version D adds what the pre-submission review asked
for (ACT-00068-dcsg-manuscript-v2-review, R1-R8):

Planners (all closed-loop, replanning after every executed skill)
  flat_greedy   one-step heuristic (reference only)
  flat_ucs      uniform-cost search over all skills, raw cost                      (version C)
  flat_comp     flat_ucs with competence-weighted cost c_i / p_hat_i, no graph      (NEW, ablation)
  graph_static  search on the candidate set of the frozen initial graph, raw cost  (version C)
  graph_learn   search on the learned graph (proposals, weights, pruned edges),
                raw cost -- graph learning without competence                     (NEW, ablation)
  dcsg_lite     learned graph + competence-weighted cost                           (version C)
  oracle        flat search that knows the true current p_i (cost c_i / p_i) and
                never takes a broken transition -- an upper bound on adaptation    (NEW)

Conditions (--condition)
  A  replication   version C's sparse benchmark (mild or severe drift) with the two ablations and
                   the oracle. With --no-fallback the four version-C planners reproduce version C.
  B  noisy graph   no drift; the initial observed graph misses a fraction --miss of the true
                   PREREQ edges, so proposals and validation have real work to do. When the
                   induced candidate set yields no plan, graph planners fall back to flat search
                   (counted); the trace of a fallback can contain the missing edges.
  C  hardened      the benchmark without the ceiling: goals drawn only from features NOT true in x0;
                   a longer rollout from a smaller initial state; budget = length of the cost-optimal
                   plan + --slack; degraded skills become unusable (p -> 0.01) and broken edges
                   always fail (q = 1); several skill libraries (--worlds).

New metrics: success on non-trivial tasks (goal not satisfied in x0); planning wall-clock time
including candidate induction; fallback rate; post-drift success over the 50 episodes after each
event; excess failures over the 100 episodes after each event (relative to the 100 before);
edges added (and how many are true), edges pruned (and how many are broken). Intervals are
Student-t 95 % intervals across independent units (world x seed).

Usage
-----
    python code/experiment_d.py --condition A --drift-frac 0.1 --drift-eta 0.5 --compat-fail-p 0.9 --out results/vD-A-mild
    python code/experiment_d.py --condition B --miss 0.3 --episodes 600 --out results/vD-B-miss30
    python code/experiment_d.py --condition C --worlds 42,7,2026 --out results/vD-C-hard --plots
    python code/experiment_d.py --condition C --quick            # smoke test

Requires numpy; matplotlib only for --plots.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import os
import sys
import time
from multiprocessing import Pool
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import experiment as C  # version C, imported unchanged  # noqa: E402

METHODS = ["flat_greedy", "flat_ucs", "flat_comp", "graph_static", "graph_learn", "dcsg_lite",
           "oracle"]
LEARNS_NODES = {"flat_comp", "dcsg_lite"}
LEARNS_EDGES = {"graph_learn", "dcsg_lite"}
USES_GRAPH = {"graph_static", "graph_learn", "dcsg_lite"}


# ----------------------------------------------------------------------------------------------
# Tasks
# ----------------------------------------------------------------------------------------------

def sample_task_hard(skills, F, rng, init_on, rollout_steps, goal_size, cap, slack):
    """Goal = random subset of the features set by the rollout that were NOT true in x0.
    Budget = length of the cost-optimal deterministic plan (raw costs, all skills) + slack.
    Resamples until a plan of at most `cap` steps exists. Uses the TASK stream only."""
    for _ in range(200):
        x0 = C.bits(rng.choice(F, size=init_on, replace=False))
        x = x0
        for _ in range(rollout_steps):
            app = [s for s in skills if C.applicable(s, x)]
            if not app:
                break
            s = app[int(rng.integers(len(app)))]
            if rng.random() < s.p:
                x |= s.E
        new = [j for j in range(F) if (x >> j) & 1 and not (x0 >> j) & 1]
        if len(new) < 2:
            continue
        goal = C.bits(rng.choice(new, size=min(goal_size, len(new)), replace=False))
        plan, _ = C.ucs_plan(skills, x0, goal, cap)
        if plan:
            return x0, goal, len(plan) + slack
    raise RuntimeError("could not sample a solvable hardened task")


# ----------------------------------------------------------------------------------------------
# Episode
# ----------------------------------------------------------------------------------------------

def run_episode(method, skills, G, pred, ns, x0, goal, budget, env_rng, broken, q, fallback):
    x = x0
    trace = []
    prev = -1
    expansions = 0
    fallbacks = 0
    plan_time = 0.0
    cand_sizes = []
    u_exec = env_rng.random(budget)     # same draws, in the same order, as version C
    u_compat = env_rng.random(budget)

    for t in range(budget):
        if C.is_solved(x, goal):
            break
        t0 = time.perf_counter()
        if method == "flat_greedy":
            s = C.greedy_policy(skills, x, goal)
            plan_time += time.perf_counter() - t0
            if s is None:
                break
            sid = s.i
        else:
            cost = None
            forb: Optional[Set[Tuple[int, int]]] = None
            cands = None
            if method in LEARNS_NODES:
                cost = [s.cost / max(0.05, ns[s.i].mean()) for s in skills]
            elif method == "oracle":
                cost = [s.cost / max(0.01, s.p) for s in skills]
                forb = set(broken)
            if method in LEARNS_EDGES:
                forb = {e for e, est in G.items() if est.w < C.W_THRESHOLD}
            if method in USES_GRAPH:
                cands = C.induce_candidates(skills, G, pred, x, goal, budget - t, C.W_THRESHOLD)
                cand_sizes.append(len(cands))
            plan, e = C.ucs_plan(skills, x, goal, budget - t, candidates=cands, node_cost=cost,
                                 forbidden=forb, prev0=prev)
            expansions += e
            if not plan and cands is not None and fallback:
                plan, e = C.ucs_plan(skills, x, goal, budget - t, candidates=None, node_cost=cost,
                                     forbidden=forb, prev0=prev)
                expansions += e
                fallbacks += int(bool(plan))  # count only fallbacks that found a plan
            plan_time += time.perf_counter() - t0
            if not plan:
                break
            sid = plan[0]
        s = skills[sid]
        y = 1 if (C.applicable(s, x) and u_exec[t] < s.p) else 0
        if y == 1 and prev >= 0 and (prev, sid) in broken and u_compat[t] < q:
            y = 0
        if y == 1:
            x |= s.E
            prev = sid
        trace.append((sid, y, s.cost))

    return {
        "solved": int(C.is_solved(x, goal)),
        "trivial": int(C.is_solved(x0, goal)),
        "budget": budget,
        "steps": len(trace),
        "failures": sum(1 for _, y, _ in trace if y == 0),
        "total_cost": round(sum(c for _, _, c in trace), 4),
        "expansions": expansions,
        "plan_ms": round(plan_time * 1000.0, 3),
        "fallbacks": fallbacks,
        "cand_size": float(np.mean(cand_sizes)) if cand_sizes else float("nan"),
        "trace": trace,
    }


# ----------------------------------------------------------------------------------------------
# One job = (world, seed, drift): every method, common random numbers
# ----------------------------------------------------------------------------------------------

def run_job(args):
    world, seed, drift, cfg = args
    cond, F, n, episodes = cfg["condition"], cfg["F"], cfg["n"], cfg["episodes"]
    base_rng = np.random.default_rng([world, 0])
    skills_base = C.make_skills(F, n, base_rng, avg_pre=cfg["avg_pre"], avg_eff=cfg["avg_eff"])
    true_edges = sorted(C.prereq_edges(skills_base))
    true_set = set(true_edges)

    # initial observed graph: complete (A, C) or missing a share of the true edges (B)
    miss_rng = np.random.default_rng([world, seed, 4])
    missing0: Set[Tuple[int, int]] = set()
    if cfg["miss"] > 0:
        k = int(round(cfg["miss"] * len(true_edges)))
        idx = miss_rng.choice(len(true_edges), size=k, replace=False)
        missing0 = {true_edges[j] for j in idx}

    task_rng = np.random.default_rng([seed, 1])
    drift_rng = np.random.default_rng([seed, 3])
    sk_tasks = C.clone_skills(skills_base)
    tasks, drift_events = [], {}
    for ep in range(episodes):
        if drift != "none" and ep > 0 and ep % cfg["drift_every"] == 0:
            if drift == "degrade":
                drift_events[ep] = ("degrade", C.drift_degrade(sk_tasks, drift_rng,
                                                               cfg["drift_frac"], cfg["drift_eta"]))
            else:
                drift_events[ep] = ("invalidate", C.drift_invalidate(true_edges, drift_rng,
                                                                     cfg["drift_frac"]))
        if cond == "C":
            tasks.append(sample_task_hard(sk_tasks, F, task_rng, cfg["init_on"],
                                          cfg["rollout_steps"], cfg["goal_size"], cfg["cap"],
                                          cfg["slack"]))
        else:
            x0, g = C.sample_task(sk_tasks, F, task_rng, init_on=cfg["init_on"],
                                  rollout_steps=cfg["rollout_steps"], goal_size=cfg["goal_size"])
            tasks.append((x0, g, cfg["budget"]))

    rows = []
    for m in METHODS:
        skills = C.clone_skills(skills_base)
        G = {e: C.EdgeStats() for e in true_edges if e not in missing0}
        pred = C.build_pred_index(G)
        ns = [C.NodeStats() for _ in range(n)]
        broken: Set[Tuple[int, int]] = set()
        for ep in range(episodes):
            if ep in drift_events:
                kind, payload = drift_events[ep]
                if kind == "degrade":
                    for i in payload:
                        skills[i].p = max(0.01, skills[i].p * cfg["drift_eta"])
                else:
                    broken |= payload
            x0, goal, budget = tasks[ep]
            env_rng = np.random.default_rng([seed, 2, ep])
            out = run_episode(m, skills, G, pred, ns, x0, goal, budget, env_rng, broken,
                              cfg["compat_fail_p"], cfg["fallback"])
            if m in LEARNS_NODES:
                C.update_node_stats(ns, out["trace"])
            if m in LEARNS_EDGES:
                n_before = len(G)
                C.promote_or_prune_edges(skills, G, C.propose_edges_from_trace(out["trace"]),
                                         out["trace"], ep)
                if len(G) != n_before:
                    pred = C.build_pred_index(G)
            if m in LEARNS_EDGES or m == "graph_static":
                pruned = [e for e, est in G.items() if est.w < C.W_THRESHOLD]
                added = [e for e in G if e in missing0 or e not in true_set]
                edge_info = {"n_pruned": len(pruned),
                             "n_pruned_broken": sum(1 for e in pruned if e in broken),
                             "n_added": len(added),
                             "n_added_true": sum(1 for e in added if e in true_set)}
            else:
                edge_info = {"n_pruned": 0, "n_pruned_broken": 0, "n_added": 0, "n_added_true": 0}
            rows.append({"world": world, "seed": seed, "drift": drift, "method": m, "episode": ep,
                         **{k: v for k, v in out.items() if k != "trace"}, **edge_info})
    sys.stderr.write(f"[world {world} seed {seed} {drift}] done\n")
    return rows


# ----------------------------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------------------------

def t975(df: int) -> float:
    """Two-sided 95 % Student-t quantile (Cornish-Fisher expansion; error < 0.003 for df >= 4)."""
    if df <= 0:
        return float("nan")
    table = {1: 12.706, 2: 4.303, 3: 3.182}
    if df in table:
        return table[df]
    z = 1.959964
    return (z + (z ** 3 + z) / (4 * df) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * df ** 2)
            + (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / (384 * df ** 3))


def ci_t(a) -> float:
    a = np.asarray(a, dtype=float)
    a = a[~np.isnan(a)]
    if len(a) < 2:
        return float("nan")
    return t975(len(a) - 1) * a.std(ddof=1) / math.sqrt(len(a))


def unit_metrics(rs, drift_eps):
    rs = sorted(rs, key=lambda r: r["episode"])
    solved = np.array([r["solved"] for r in rs], float)
    trivial = np.array([r["trivial"] for r in rs], bool)
    fails = np.array([r["failures"] for r in rs], float)
    out = {
        "success_rate": solved.mean(),
        "success_nontrivial": solved[~trivial].mean() if (~trivial).any() else np.nan,
        "trivial_share": trivial.mean(),
        "failures_per_episode": fails.mean(),
        "cost_per_episode": np.mean([r["total_cost"] for r in rs]),
        "expansions_per_episode": np.mean([r["expansions"] for r in rs]),
        "plan_ms_per_episode": np.mean([r["plan_ms"] for r in rs]),
        "fallback_rate": np.mean([r["fallbacks"] > 0 for r in rs]),
        "cand_size": np.nanmean([r["cand_size"] for r in rs]) if any(
            np.isfinite(r["cand_size"]) for r in rs) else np.nan,
        "edges_added_final": rs[-1]["n_added"],
        "edges_added_true_final": rs[-1]["n_added_true"],
        "edges_pruned_max": max(r["n_pruned"] for r in rs),
        "edges_pruned_broken_final": rs[-1]["n_pruned_broken"],
    }
    if drift_eps:
        post50 = [solved[e:e + 50].mean() for e in drift_eps]
        pre50 = [solved[max(0, e - 50):e].mean() for e in drift_eps]
        exc = [fails[e:e + 100].sum() - fails[max(0, e - 100):e].mean() * len(fails[e:e + 100])
               for e in drift_eps]
        out["post_drift_success50"] = float(np.mean(post50))
        out["post_drift_drop50"] = float(np.mean(np.array(pre50) - np.array(post50)))
        out["excess_failures100"] = float(np.mean(exc))
    # learning curve for condition B: second half vs first half
    h = len(rs) // 2
    out["fallback_rate_2nd_half"] = np.mean([r["fallbacks"] > 0 for r in rs[h:]])
    out["expansions_2nd_half"] = np.mean([r["expansions"] for r in rs[h:]])
    out["cost_2nd_half"] = np.mean([r["total_cost"] for r in rs[h:]])
    out["success_2nd_half"] = solved[h:].mean()
    return out


PAIRS = [("graph_static", "flat_ucs"), ("flat_comp", "flat_ucs"), ("graph_learn", "graph_static"),
         ("dcsg_lite", "graph_static"), ("dcsg_lite", "flat_comp"), ("dcsg_lite", "flat_ucs"),
         ("oracle", "flat_ucs"), ("dcsg_lite", "oracle"), ("flat_comp", "oracle")]


def analyse(rows, cfg, out_dir):
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["drift"], r["world"], r["seed"], r["method"])].append(r)
    drifts = sorted({r["drift"] for r in rows})
    units = sorted({(r["world"], r["seed"]) for r in rows})
    drift_eps = [] if cfg["drift_every"] >= cfg["episodes"] else list(
        range(cfg["drift_every"], cfg["episodes"], cfg["drift_every"]))
    um = {}
    for d in drifts:
        for u in units:
            for m in METHODS:
                um[(d, u, m)] = unit_metrics(by[(d, u[0], u[1], m)], drift_eps)
    summary, paired = [], []
    for d in drifts:
        for m in METHODS:
            row = {"drift": d, "method": m, "units": len(units)}
            for k in um[(d, units[0], m)]:
                v = np.array([um[(d, u, m)][k] for u in units], float)
                row[k] = float(np.nanmean(v))
                row[k + "_ci95"] = ci_t(v)
            summary.append(row)
        for a, b in PAIRS:
            for k in ["success_rate", "success_nontrivial", "failures_per_episode",
                      "cost_per_episode", "expansions_per_episode", "plan_ms_per_episode",
                      "fallback_rate", "post_drift_success50", "excess_failures100",
                      "success_2nd_half", "cost_2nd_half", "fallback_rate_2nd_half"]:
                if k not in um[(d, units[0], a)]:
                    continue
                diffs = np.array([um[(d, u, a)][k] - um[(d, u, b)][k] for u in units], float)
                paired.append({"drift": d, "a": a, "b": b, "metric": k,
                               "mean_diff": float(np.nanmean(diffs)), "ci95": ci_t(diffs),
                               "a_greater": int((diffs > 0).sum()), "a_less": int((diffs < 0).sum()),
                               "n": len(diffs)})
    with open(os.path.join(out_dir, "vD-summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    with open(os.path.join(out_dir, "vD-paired.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(paired[0].keys()))
        w.writeheader(); w.writerows(paired)
    return summary, paired, by, units, drift_eps


def print_summary(summary, paired):
    cols = ["success_rate", "success_nontrivial", "failures_per_episode", "expansions_per_episode",
            "plan_ms_per_episode", "fallback_rate", "post_drift_success50", "excess_failures100"]
    for d in sorted({r["drift"] for r in summary}):
        print(f"\n=== drift: {d} ===")
        print("method".ljust(13) + " | " + " | ".join(c[:16].rjust(18) for c in cols))
        for r in summary:
            if r["drift"] != d:
                continue
            cells = [(f"{r[c]:.3f}+-{r[c + '_ci95']:.3f}" if c in r else "-").rjust(18) for c in cols]
            print(r["method"].ljust(13) + " | " + " | ".join(cells))
        print("paired (a - b, mean +- t-CI95, units a>b / a<b):")
        for p in paired:
            if p["drift"] == d:
                print(f"  {p['a']:12s} - {p['b']:12s} {p['metric']:24s} {p['mean_diff']:+.4f} +- "
                      f"{p['ci95']:.4f}  ({p['a_greater']}/{p['a_less']} of {p['n']})")


def make_plots(by, units, drift_eps, cfg, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = ["flat_ucs", "flat_comp", "graph_static", "graph_learn", "dcsg_lite", "oracle"]
    for d in sorted({k[0] for k in by}):
        fig, axes = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
        for m in show:
            curves = []
            for (w, s) in units:
                rs = sorted(by[(d, w, s, m)], key=lambda r: r["episode"])
                curves.append(np.stack([C.moving_avg([r["solved"] for r in rs]),
                                        C.moving_avg([r["failures"] for r in rs])]))
            y = np.mean(np.stack(curves), axis=0)
            for k in range(2):
                axes[k].plot(np.arange(len(y[k])) + 50, y[k], label=m, linewidth=1.2)
        for k, title in enumerate(["Success rate (50-episode moving average)",
                                   "Failed executions per episode"]):
            for e in drift_eps:
                axes[k].axvline(e, color="gray", alpha=0.35, linestyle="--", linewidth=0.8)
            axes[k].set_title(title, fontsize=10)
            axes[k].grid(alpha=0.25)
        axes[0].legend(ncol=3, fontsize=8, loc="lower left")
        axes[1].set_xlabel("episode")
        fig.suptitle(f"condition {cfg['condition']}, {d} drift -- mean over {len(units)} "
                     f"world x seed units; dashed lines = drift events", fontsize=10)
        fig.tight_layout()
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(out_dir, f"vD-fig-{d}.{ext}"), dpi=160)
        plt.close(fig)


# ----------------------------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=["A", "B", "C"], required=True)
    ap.add_argument("--worlds", default="42", help="comma-separated world seeds (skill libraries)")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--F", type=int, default=200)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--budget", type=int, default=8, help="A, B: fixed step budget")
    ap.add_argument("--avg-pre", type=float, default=2.0)
    ap.add_argument("--avg-eff", type=float, default=2.0)
    ap.add_argument("--init-on", type=int, default=None)
    ap.add_argument("--rollout-steps", type=int, default=None)
    ap.add_argument("--goal-size", type=int, default=6)
    ap.add_argument("--cap", type=int, default=12, help="C: max length of the optimal plan")
    ap.add_argument("--slack", type=int, default=2, help="C: budget = optimal plan length + slack")
    ap.add_argument("--drifts", default=None)
    ap.add_argument("--drift-every", type=int, default=200)
    ap.add_argument("--drift-frac", type=float, default=0.1)
    ap.add_argument("--drift-eta", type=float, default=None)
    ap.add_argument("--compat-fail-p", type=float, default=None)
    ap.add_argument("--miss", type=float, default=0.0, help="B: share of true edges missing from G0")
    ap.add_argument("--no-fallback", action="store_true")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--plots", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args(argv)
    cond = a.condition
    defaults = {"A": dict(init_on=20, rollout_steps=8, drift_eta=0.5, q=0.9, drifts="degrade,invalidate"),
                "B": dict(init_on=20, rollout_steps=8, drift_eta=1.0, q=0.0, drifts="none"),
                "C": dict(init_on=10, rollout_steps=12, drift_eta=0.0, q=1.0, drifts="degrade,invalidate")}[cond]
    if a.quick:
        a.seeds, a.episodes = 2, 300
    cfg = {"condition": cond, "F": a.F, "n": a.n, "episodes": a.episodes, "budget": a.budget,
           "avg_pre": a.avg_pre, "avg_eff": a.avg_eff,
           "init_on": a.init_on if a.init_on is not None else defaults["init_on"],
           "rollout_steps": a.rollout_steps if a.rollout_steps is not None else defaults["rollout_steps"],
           "goal_size": a.goal_size, "cap": a.cap, "slack": a.slack,
           "drift_every": a.drift_every if (a.drifts or defaults["drifts"]) != "none" else a.episodes + 1,
           "drift_frac": a.drift_frac,
           "drift_eta": a.drift_eta if a.drift_eta is not None else defaults["drift_eta"],
           "compat_fail_p": a.compat_fail_p if a.compat_fail_p is not None else defaults["q"],
           "miss": a.miss, "fallback": (not a.no_fallback),
           "worlds": [int(w) for w in a.worlds.split(",")], "seeds": a.seeds, "methods": METHODS,
           "W0": C.W0, "BETA_W": C.BETA_W, "W_THRESHOLD": C.W_THRESHOLD,
           "NODE_DISCOUNT": C.NODE_DISCOUNT}
    drifts = (a.drifts or defaults["drifts"]).split(",")
    jobs = [(w, s, d, cfg) for d in drifts for w in cfg["worlds"] for s in range(a.seeds)]
    t0 = time.time()
    if a.workers > 1:
        with Pool(a.workers) as pool:
            parts = pool.map(run_job, jobs, chunksize=1)
    else:
        parts = [run_job(j) for j in jobs]
    rows = [r for p in parts for r in p]
    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "vD-episodes.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    with open(os.path.join(a.out, "vD-config.json"), "w", encoding="utf-8") as f:
        json.dump({**cfg, "drifts": drifts}, f, indent=2)
    summary, paired, by, units, drift_eps = analyse(rows, cfg, a.out)
    print_summary(summary, paired)
    print(f"\ntotal wall time {time.time()-t0:.0f}s; outputs in {a.out}/")
    if a.plots:
        make_plots(by, units, drift_eps, cfg, a.out)


if __name__ == "__main__":
    main()
