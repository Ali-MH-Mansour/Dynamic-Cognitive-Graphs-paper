# Version D results: ablation, oracle, noisy graph, hardened benchmark

Produced by `code/experiment_d.py` (design in `code/experiment_d.md`) on 2026-12-04/05, four worker processes, Python 3.14, NumPy 2.5. Intervals are two-sided 95 % Student-t intervals over independent units (seed in A and B, world × seed in C). Paired differences give the mean difference, its interval, and in brackets how many units go each way. Success is in percentage points (pt).

| Folder | Condition | Units | Wall time |
| --- | --- | --- | --- |
| `vD-A-mild/` | A, version C sparse benchmark, mild drift, no fallback | 10 seeds × 1,000 episodes | 1,227 s |
| `vD-A-severe/` | A, severe drift (δ 0.25, η 0.2, q 0.95), no fallback | 10 × 1,000 | 1,249 s |
| `vD-B-miss30/` | B, no drift, 30 % of true edges missing from Ĝ₀ (265 of 882) | 10 × 600 | 230 s |
| `vD-B-miss60/` | B, no drift, 60 % missing (529 of 882) | 10 × 600 | 220 s |
| `vD-C-hard/` | C, hardened benchmark, worlds 42, 7, 2026 | 30 × 1,000 | 8,411 s |

## 1. Replication

Run A reproduces the released version C exactly for the four shared planners. Every success rate in `sparse-mild/vC-summary.csv` and `sparse-severe/vC-summary.csv` (flat_greedy, flat_ucs, graph_static, dcsg_lite; both drift types) equals the vD value to the last printed digit, for example dcsg_lite under invalidation 0.9752 (mild) and 0.9267 (severe).

## 2. Ablation: which mechanism does the work (condition A)

Paired success differences against the matching non-learning planner:

| Drift | flat_comp − flat_ucs (node estimates only) | graph_learn − graph_static (edge learning only) | dcsg_lite − graph_static (both) |
| --- | --- | --- | --- |
| mild, degradation | +0.08 ± 0.08 (6/1) | −0.04 ± 0.05 (0/3) | +0.02 ± 0.12 (5/4) |
| mild, invalidation | +0.15 ± 0.20 (9/1) | +0.37 ± 0.24 (8/2) | +0.42 ± 0.29 (9/1) |
| severe, degradation | +0.38 ± 0.18 (9/1) | +0.01 ± 0.02 (1/0) | +0.38 ± 0.18 (9/1) |
| severe, invalidation | +0.28 ± 0.37 (7/3) | +0.68 ± 0.25 (10/0) | +0.73 ± 0.32 (9/0) |

The two mechanisms separate by drift type. Under degradation the gain comes entirely from the per-skill reliability estimate, and edge learning adds nothing. Under invalidation it comes mainly from pruning broken edges. dcsg_lite is never clearly better than the better of its two parts.

## 3. Oracle headroom (condition A)

oracle − flat_ucs success: degradation +0.14 ± 0.15 (mild), +1.00 ± 0.22 (severe); invalidation +2.76 ± 0.43 (mild), +7.85 ± 0.76 (severe). Under invalidation the benchmark therefore does have headroom, and dcsg_lite captures only about 15 % (mild) and 9 % (severe) of it. The reason is visible in the edge statistics: at the end of a run dcsg_lite has pruned 3.6 (mild) and 9.0 (severe) edges on average, all of them broken, out of several hundred broken edges.

## 4. Noisy initial graph (condition B)

| | 30 % missing | 60 % missing |
| --- | --- | --- |
| Edges added by graph_learn / dcsg_lite (mean per seed) | 20.2 / 20.3 | 39.3 / 39.1 |
| Of which true edges | all | all |
| Share of the missing edges restored | 7.6 % | 7.4 % |
| Fallback rate, graph_static → graph_learn | 0.73 % → 0.48 % | 5.88 % → 2.80 % |
| Candidate set, graph_static → graph_learn | 135.5 → 136.9 | 59.3 → 67.2 |
| Expansions, graph_static / graph_learn / flat_ucs | 204 / 164 / 248 | 92 / 92 / 248 |

The proposal step works when there is something to learn: every edge it adds is a true edge, and with 60 % missing it halves the fallback rate. It restores only the missing edges that successful traces actually use, which is why the restored share is small. Success does not depend on it in this condition: every planner except flat_greedy solves 99.8–99.9 % of episodes, because the flat fallback rescues the episodes the incomplete graph cannot plan.

## 5. Hardened benchmark (condition C)

No goal feature is true at x₀ (trivial share 0 %). Budgets are the optimal plan length plus 2; 35 % of episodes have budget 6 and 91 % have budget 5–8.

| Drift | flat_ucs | flat_comp | graph_static | graph_learn | dcsg_lite | oracle |
| --- | --- | --- | --- | --- | --- | --- |
| degradation, success | 0.911 | 0.913 | 0.911 | 0.908 | 0.912 | 0.922 |
| invalidation, success | 0.780 | 0.800 | 0.780 | 0.836 | 0.838 | 0.916 |
| invalidation, expansions per episode | 720 | 736 | 639 | 1,559 | 1,488 | 1,801 |
| invalidation, planning ms per episode | 76 | 75 | 59 | 155 | 139 | 189 |

Paired, invalidation, 30 units: dcsg_lite − graph_static +5.72 ± 0.85 pt (30/0); over the second half of each run +10.07 ± 1.41 pt (30/0); over the 50 episodes after each drift event +6.37 ± 1.13 pt (30/0); failures per episode −0.147 ± 0.023 (0/30). graph_learn alone gives +5.53 ± 0.88 (29/0); flat_comp alone gives +1.93 ± 0.43 (28/1) over flat_ucs; dcsg_lite − flat_comp is +3.79 ± 0.69 (29/1). dcsg_lite closes 42 % of the oracle gap (+5.72 of +13.53 pt). The effect holds in every world separately: +6.06 (world 7), +4.95 (42), +6.14 (2026), each 10/0 seeds, closing 45 %, 42 % and 40 % of the gap.

Degradation in C stays small even for the oracle (+1.13 ± 0.23 pt over flat_ucs): closed-loop replanning recovers from a failed unusable skill within the 2-step slack in most episodes. dcsg_lite − graph_static is +0.19 ± 0.16 (19/10).

The price is search: under invalidation dcsg_lite expands 2.3× as many states as graph_static and plans 2.4× as long, plausibly because pruning removes cheap but broken routes and the search must look further for an alternative.

## 6. What this changes in the paper's claims

1. The adaptive benefit is real and sizeable where structure actually breaks: +5.7 pt success and −13 % failures on the hardened benchmark, consistent over three skill libraries and 30/30 units.
2. It comes from edge pruning, not from node estimates: graph_learn alone reproduces 97 % of it. Node reliability estimates help only under degradation and only on the original benchmark's severe setting (+0.4 pt).
3. The original benchmark is not only ceiling-limited: under invalidation the oracle shows 2.8–7.9 pt of headroom, of which dcsg_lite captured 9–15 %. Pruning is too slow there (3.6–9 edges per run).
4. Structure learning from an incomplete graph is precise (100 % true additions) but sparse (about 7.5 % of missing edges restored) and invisible in success while a flat fallback exists.
5. Adaptation costs search: about 2.3× the expansions of the static graph planner under invalidation.
