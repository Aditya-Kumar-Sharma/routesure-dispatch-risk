# RouteSure — Dispatch Risk: business write-up

*Fresher data-analyst / ML-engineer report. All numbers come from the notebooks in `notebooks/` (see `reports/key_results.json`).*

## 1. Outcome → Deconstruction → Alternatives → Trade-offs → Signals

**Outcome.** Fewer broken delivery promises per operating day, with only **15 proactive interventions a day** (≈ ₹120 each). A missed promise costs ≈ ₹350. These are planning assumptions, not measured uplift.

**Deconstruction.** A promise is missed because of (a) workload / schedule, (b) location and physical parcel, (c) dispatch-time conditions, (d) customer-side failure. The controller can act on (a), (b), (d) *before* departure.

**Alternatives (non-ML).** Prioritise premium tiers; call crowded routes; rank by **smallest slack** to the promise; or an ML ranking.

**Trade-offs.** False alarm = wasted ₹120. Missed risk = ₹350 lost. Break-even: an intervention pays if P(miss) × fix-rate × 350 > 120, i.e. P > 34.3 % at a 100 % fix rate. ≈ 88 consignments leave per day, so 15 slots ≈ 17 %.

**Signals / KPIs.** precision@15 per day, misses caught per day, lift vs random and vs rules, ROC-AUC, precision/recall at the frozen threshold, results by service tier and depot, calibration by decile.

## 2. The decision and the prediction unit
The controller decides **which commitments to touch when the vehicle leaves the depot**. Chosen unit: **1 row = 1 consignment** (one commitment = one stop = one promise deadline), scored at the route's `actual_departure_at` (**T**).

| Design | Rows | Why / why not |
|---|---|---|
| A. Route | 4,200 | Controller cannot tell *which stop* to call |
| B. Parcel | 66,276 | Two parcels share one promise → double counting |
| **C. Consignment** | **46,628** | Matches the promise and the action |

**Output format the controller sees** (real rows from the holdout, busiest test day):

| dispatch_date | route_id | consignment_id | planned_stop_number | service_tier | risk_probability | rank_in_day | reason_1 | reason_2 |
|---|---|---|---|---|---|---|---|---|
| 2026-05-28 | RT004044 | CN0044897 | 6 | Priority | 0.797 | 1 | tight slack to promise | high forecast traffic |
| 2026-05-28 | RT004044 | CN0044896 | 5 | Priority | 0.777 | 2 | tight slack to promise | high forecast traffic |
| 2026-05-28 | RT004044 | CN0044900 | 9 | Standard | 0.773 | 3 | tight slack to promise | high forecast traffic |
| 2026-05-28 | RT004044 | CN0044898 | 7 | Standard | 0.762 | 4 | tight slack to promise | high forecast traffic |
| 2026-05-28 | RT004044 | CN0044895 | 4 | Same-day | 0.747 | 5 | tight slack to promise | high forecast traffic |

The top 15 per day are the intervention list; ≈ 88 consignments are scored per day. Note how the highest-risk stops can cluster on one route → escalate the route, not only the stop.

## 3. Target: what is a missed promise?
`missed_promise = 1` if the consignment is **not delivered** (failed / returned / undeliverable) **or delivered after `promise_deadline_at`**; else 0. All 46,628 outcomes are resolved (no nulls). Miss rate = **26.1 %** (about 1 in 4). By tier: Standard 19%, Same-day 29%, Priority 39%.

## 4. Prediction moment and data availability
The model predicts at the **recorded vehicle departure**. 

| Source | Rule used | Leakage risk handled |
|---|---|---|
| consignments, dispatch_runs, dispatch_stops, parcels | plan / booking / parcel facts exist before T | `actual_departure_at − planned_departure_at` is known at T |
| forecast_updates | latest revision with `forecast_issued_at ≤ T` | later revisions are ignored |
| scan_events | de-duplicated, `scan_at ≤ T`, only timing features | DELIVERED / RETURN scans are 100 % after T; 1,325 duplicate scan ids removed |
| maintenance_events | `service_completed_at ≤ T` | future jobs excluded |
| delivery_outcomes | **history only**: a past outcome counts if `case_closed_at < T` (driver 60 d, zone 60 d, depot 30 d) | using route-departure time would leak unresolved outcomes |
| delivery_attempts, route_incidents | **not used** | all post-dispatch |

## 5. Current rules (no ML)
| rule | flagged_per_day | precision | recall | lift_vs_base | x_times_daily_capacity |
|---|---|---|---|---|---|
| rule_A_premium | 45.1 | 0.331 | 0.651 | 1.27 | 3.0 |
| rule_B_crowded | 25.4 | 0.31 | 0.343 | 1.19 | 1.7 |

Rule A (premium) flags ~45 stops a day (3× capacity) at only 1.3× lift; Rule B (crowded) is barely better than random. A free rule — **smallest slack first** — is already much better (test AUC 0.724).

## 6. Features
66 documented features from 12 source tables (`docs/FEATURE_DICTIONARY.csv`): booking, stop, route, parcel, scan timing, forecast-at-T, driver, vehicle, maintenance, zone, depot and resolved-outcome history. After correlation / VIF review, 3 route-workload PCA axes and ~23 features are kept for the models.

## 7. Validation design
Chronological: **development** Mar–Dec 2025 (all fitting), **validation** Jan–Mar 2026 (model + threshold choice), **holdout** 1 Apr–16 Jun 2026 (opened once). A random split would put consignments from the same route / driver / day on both sides and overstate performance. Time-series CV over weeks was used for the tree depth.

Validation leaderboard:
| model | validation_auc | average_precision | precision_at_15_per_day | share_of_misses_in_top15 |
|---|---|---|---|---|
| Logistic_MLE | 0.736 | 0.488 | 0.483 | 0.341 |
| GBM | 0.73 | 0.483 | 0.47 | 0.332 |
| Random_Forest | 0.726 | 0.476 | 0.47 | 0.332 |
| Decision_Tree | 0.71 | 0.443 | 0.465 | 0.329 |
| rule_C_min_slack | 0.708 | 0.437 | 0.459 | 0.324 |
| rule_A_premium | 0.607 | 0.302 | 0.354 | 0.25 |
| rule_B_crowded | 0.567 | 0.299 | 0.294 | 0.208 |

## 8. Holdout results (untouched, 7,063 consignments, 77 days)
Winner by validation AUC: **Logistic_MLE** (threshold 0.25).

| Metric | Value |
|---|---|
| ROC-AUC | **0.752** (GBM 0.749, RF 0.745, tree 0.738) |
| Smallest-slack rule AUC | 0.724 |
| Precision / recall / F1 @ 0.25 | 0.439 / 0.678 / 0.533 |
| Confusion matrix TN / FP / FN / TP | 3604 / 1606 / 597 / 1256 |
| Top-decile vs bottom-decile miss rate | 67.9 % vs 6.5 % |

**With 15 slots a day** (the metric that matters):
| ranking | precision_at_15 | misses_caught_per_day | share_of_all_misses | lift_vs_random |
|---|---|---|---|---|
| Logistic_MLE | 0.552 | 8.286 | 0.344 | 2.106 |
| Decision_Tree | 0.535 | 8.026 | 0.334 | 2.039 |
| Random_Forest | 0.555 | 8.325 | 0.346 | 2.115 |
| GBM | 0.55 | 8.247 | 0.343 | 2.096 |
| rule_C_min_slack | 0.517 | 7.753 | 0.322 | 1.97 |
| rule_A_premium | 0.425 | 6.377 | 0.265 | 1.62 |
| rule_B_crowded | 0.303 | 4.546 | 0.189 | 1.155 |
| random pick (expected) | 0.262 | 3.935 | 0.164 | 1.0 |

**Rupee scenarios** (fix rate is unknown, no experiment):
| fix_rate_pct | model_net_inr_per_day | random_pick_net_inr_per_day | model_advantage_inr_per_day |
|---|---|---|---|
| 100.0 | 1100.0 | -423.0 | 1523.0 |
| 75.0 | 375.0 | -767.0 | 1142.0 |
| 50.0 | -350.0 | -1111.0 | 761.0 |
| 25.0 | -1075.0 | -1456.0 | 381.0 |

**By service tier** (frozen threshold):
| segment | rows | miss_rate | auc | precision | recall | share_of_top15_slots | share_of_all_misses |
|---|---|---|---|---|---|---|---|
| Priority | 1681 | 0.412 | 0.72 | 0.489 | 0.841 | 0.518 | 0.374 |
| Same-day | 1941 | 0.278 | 0.734 | 0.421 | 0.72 | 0.329 | 0.291 |
| Standard | 3441 | 0.18 | 0.718 | 0.381 | 0.458 | 0.153 | 0.335 |

**By depot:**
| segment | rows | miss_rate | auc | precision | recall | share_of_top15_slots | share_of_all_misses |
|---|---|---|---|---|---|---|---|
| DP01 | 842 | 0.285 | 0.728 | 0.432 | 0.742 | 0.163 | 0.13 |
| DP02 | 1002 | 0.273 | 0.738 | 0.436 | 0.624 | 0.134 | 0.148 |
| DP03 | 897 | 0.263 | 0.728 | 0.419 | 0.648 | 0.122 | 0.127 |
| DP04 | 871 | 0.284 | 0.781 | 0.486 | 0.725 | 0.119 | 0.133 |
| DP05 | 938 | 0.235 | 0.766 | 0.43 | 0.668 | 0.129 | 0.119 |
| DP06 | 791 | 0.247 | 0.784 | 0.437 | 0.728 | 0.116 | 0.105 |
| DP07 | 862 | 0.274 | 0.763 | 0.458 | 0.695 | 0.117 | 0.127 |
| DP08 | 860 | 0.238 | 0.724 | 0.407 | 0.595 | 0.1 | 0.111 |


## 9. Business conclusion
1. The model ranks risk well enough to **double the hit rate** of the 15 daily slots: 55 % of flagged consignments really miss vs 26 % for a random pick (lift 2.1×), ≈ 8.3 real misses caught per day, 34 % of all misses.
2. Honest comparison: the free **smallest-slack rule** is almost as good (precision@15 0.517 vs 0.552). The ML model adds a modest edge plus **reason codes**; start with the rule if a model cannot be run.
3. Economics only work if controllers can **fix ≥ 62 %** of flagged misses (random pick would need 131 %, i.e. never pays). At a 50 % fix rate the list loses ≈ ₹350 per day even though it beats random — intervention effectiveness is the unknown that decides the case.
4. Segments: Priority gets 52 % of the slots (37 % of misses); Standard receives 15 % of the slots but holds 34 % of misses (recall 0.46). Depots perform similarly (AUC 0.72–0.78).
5. **Recommendation:** pilot the top-15 list with reason codes for 4–6 weeks with a **random hold-out group** to measure the real fix rate; track precision@15, misses caught and ₹ per day weekly; refit monthly on a rolling window; watch drift (test months include monsoon onset).

## 10. Limitations
Synthetic data; moderate AUC (~0.75); history features add little beyond slack / tier; rows are correlated; no causal claim about calls; ₹ figures are scenarios.
