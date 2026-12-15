# Allocation comparison: TEMPO vs greedy vs direct LLM

Tooling that answers the research question: does routing a mission to a solver chosen by
its iTax class give better allocations than asking an LLM (or a greedy rule) to allocate?
It is not a ROS package (no `package.xml`), so colcon ignores it. It needs only
`scipy`, `networkx`, `matplotlib` and the `solver_node` / `llm_planner` sources, so run it
in the `warehouse_ws` container.

```bash
cd /root/warehouse_ws/src/evaluation
python3 -m pytest tests -q                                   # referee tests (13)
python3 run_eval.py --quick --out /tmp/q --methods ours greedy_pair greedy_seq roundrobin
python3 run_eval.py --out /root/shared/ros2/tempo_eval/run1 \
    --methods all --reps 3 --llm-provider vertex             # full set incl. LLM baselines
python3 report.py --in /root/shared/ros2/tempo_eval/run1     # tables + figures
```

## Design

| Piece | File | What it does |
|---|---|---|
| Missions | `missions.py` | 80 missions: **warehouse** track (real scene graph, real robot types, ramp rule, ramp capacity 1, conveyor interference; families `nd_deliveries`, `xd_handoff`, `xd_ramp`, `xd_congestion`; 2 to 4 jobs) and **synthetic** track (flat world, 4 to 32 jobs, mixed speed/payload/skills, inactive robots, handoff hub, gate resource). Fixed seeds. |
| Referee | `scoring.py` | Scores any `{subtask: robot}` plan: feasibility (14 violation codes) and makespan. Knows nothing about how the plan was made. |
| Methods | `methods.py` | `ours` (TEMPO routing by gold label: Hungarian for ND, exact MILP for XD, 10 s limit), `greedy_pair`, `greedy_seq`, and the `reference` (exact MILP, 120 s). The competitors are the methods that work for any mission type: greedy and direct LLM allocation. Optional extras, off by default: `roundrobin` (floor) and `ours_auction` (a different XD solver inside TEMPO; compared with the MILP in `results/xd_ia_bench_long/`, not here). |
| LLM baselines | `llm_methods.py` | `llm_oneshot`, `llm_selfcheck` (isolated self-correction), `llm_feedback` (retry with referee messages, an oracle upper bound). Same facts and rules as the solvers see, in plain words. All prompts and answers go to `llm_trace.jsonl`. |
| Runner / report | `run_eval.py`, `report.py` | CSV of every trial; tables with cluster-bootstrap CIs, paired tests, figures. |

All methods get the **same validated task graph** (Stage 0 to 2 are not part of this
comparison), so only the allocation step differs.

## Metrics and where they come from

| Metric | Definition | Source in the literature |
|---|---|---|
| Success rate | plan satisfies every rule | universal (LiP-LLM, DART-LLM, COHERENT, LLaMAR, RoCo, EMOS); Li et al. 2026 call it the only common metric |
| Failure types | share of trials with each violation code (unknown robot = hallucination, skill, payload, capability, job split, reused robot, resource limit, ...) | DART-LLM dependency satisfaction; LiP-LLM "ignored robot constraints"; Li et al.: hallucination rate is missing from benchmarks |
| Makespan | time the last subtask ends | Yalcinkaya et al. 2026 (primary metric); Korsah et al. 2013 min-max objective |
| Gap % | `100 (C / C* - 1)`, feasible plans only, `C*` = exact MILP | Zhang et al. 2024 (solution quality), LLMOPT |
| SWE | mean of `success * C* / max(C, C*)`; failure scores 0 | adapted from LiP-LLM's SPL |
| Planning time | wall clock to produce the plan | LiP-LLM process time; Zhang et al. computation time |
| LLM cost | API calls, tokens in and out | Li et al.: missing in benchmarks; EMOS token usage; AgenticCache; Bertalanic and Fortuna |
| Load balance, utilization | CV of robot busy time; busy time over robots used times makespan | Li et al. (idle time); SMART-LLM robot utilization |
| Consistency | same outcome across repeated runs; makespan CV | Li et al. (variance); Bertalanic and Fortuna |
| Scaling | every metric against the number of jobs | Li et al.; Zhang et al. |

Statistics: cluster bootstrap over missions (repetitions of one mission are not independent
evidence), McNemar exact test for success, Wilcoxon signed-rank for makespan ratios.

## Limits to state when you present the results

1. **Same physics for everyone.** The referee reuses the solvers' cost model (travel time,
   payload, capability and resource rules). It does not call any allocation algorithm and
   it matches the exact solver's own makespans to 0.01 s (`test_referee_matches_the_solver`),
   but a reader should know the yardstick is shared. It is the same assumption as in
   `results/xd_ia_bench*`.
2. **Missions are checked for feasibility with the exact solver.** A mission with no valid
   plan is replaced by the next seed. So TEMPO's success rate cannot fall below 100 % on
   this set by construction; the number to look at is the baselines' failure rate and the
   quality gap, not TEMPO's success.
3. **Only IA missions.** TEMPO has real solvers for `ND[ST-SR-IA]` and `XD[ST-SR-IA]` only.
   Allocation for TA and MR missions needs the other five solvers first.
4. **For ND, TEMPO minimizes the sum of chain costs (LSAP), not the makespan.** Its
   makespan gap is therefore not exactly 0 (0.8 % on `nd_deliveries`). `sum_gap_pct` in the
   CSV measures the sum for ND missions.
5. **The gold iTax label is given to `ours`.** Classification accuracy (Stage 2) is a
   separate experiment.
6. **`llm_feedback` is an oracle.** It sees the referee's messages; a real LLM-only system
   would not. Report it as an upper bound.
7. **Greedy is constraint-aware on purpose** (skills, payload, capability, reach, one job
   per robot, resource and conflict rows). It ignores handoff waiting and interference,
   which a greedy rule cannot model. It can dead-end where a plan exists.
