import json, pandas as pd
R='/home/claude/repo/'
k=json.load(open(R+'reports/key_results.json')); t=k['test']
def md(df, fmt=None):
    cols=list(df.columns); s='| '+' | '.join(cols)+' |\n|'+'---|'*len(cols)+'\n'
    for _,r in df.iterrows(): s+='| '+' | '.join(str(round(v,3)) if isinstance(v,float) else str(v) for v in r)+' |\n'
    return s
ctl=pd.read_csv(R+'reports/sample_controller_output_day.csv').head(5)
jo=pd.read_csv(R+'reports/journey_ordinary.csv'); jc=pd.read_csv(R+'reports/journey_complex.csv')
lb=pd.read_csv(R+'reports/validation_leaderboard.csv'); cap=pd.DataFrame(t['capacity_table']); econ=pd.DataFrame(t['economics'])
hyp=pd.DataFrame(k['hypothesis_tests']); hyp['p_value']=hyp['p_value'].map(lambda v:f'{v:.1e}')
seg=pd.read_csv(R+'reports/test_segment_service_tier.csv'); dep=pd.read_csv(R+'reports/test_segment_depot.csv')
rules=pd.DataFrame(k['rules'])
cm=t['confusion']

# ------------------------------------------------------------------ ER
open(R+'docs/ER_DIAGRAM.md','w').write(f"""# ER diagram — RouteSure (14 tables)

![ER diagram](ER_DIAGRAM.png)

*(vector version: `ER_DIAGRAM.svg`)*

**Colour legend (when can the table be used for a prediction made at vehicle departure, T?)**

| Colour | Meaning | Tables |
|---|---|---|
| Blue | Known at dispatch (plan / booking / parcel facts) | `dispatch_runs`, `dispatch_stops`, `consignments`, `parcels` |
| Grey | Master data (static) | `depots`, `zones`, `drivers`, `vehicles` |
| Amber | **Mixed — filter by event timestamp** | `forecast_updates` (revisions after T), `scan_events` (scans after T + duplicates), `maintenance_events` (jobs completed after T) |
| Red | **Future information — never a feature** (only usable later as *history* once resolved) | `delivery_attempts`, `delivery_outcomes`, `route_incidents` |

## Cardinalities and the grain
- `depots 1—* zones / drivers / vehicles / dispatch_runs`; `drivers 1—* dispatch_runs`; `vehicles 1—* dispatch_runs, maintenance_events`
- `dispatch_runs 1—* consignments` (≈ 11 per route); `dispatch_runs 1—* forecast_updates, route_incidents`
- `consignments 1—1 dispatch_stops`; `consignments 1—1 delivery_outcomes`; `consignments 1—* parcels`, `delivery_attempts`
- `parcels 1—* scan_events`; `zones 1—* consignments (recipient_zone_id)`

**Prediction grain = `consignments` (46,628 rows): one commitment = one stop = one promise deadline.** Everything below it (parcels 66k, scans 333k, attempts 48k) is aggregated *up* to it before joining; everything above it (routes, drivers, vehicles, depots) is joined *down* many-to-one.

Joining raw tables blindly (consignments × parcels × scans × attempts) creates **{k['join_explosion_rows']:,} rows** from 46,628 real commitments (7.4×).

## Same relationships as Mermaid (renders on GitHub)
```mermaid
erDiagram
    DEPOTS ||--o{{ ZONES : has
    DEPOTS ||--o{{ DRIVERS : home
    DEPOTS ||--o{{ VEHICLES : home
    DEPOTS ||--o{{ DISPATCH_RUNS : starts
    DRIVERS ||--o{{ DISPATCH_RUNS : drives
    VEHICLES ||--o{{ DISPATCH_RUNS : used_in
    VEHICLES ||--o{{ MAINTENANCE_EVENTS : serviced
    DISPATCH_RUNS ||--o{{ CONSIGNMENTS : carries
    DISPATCH_RUNS ||--o{{ DISPATCH_STOPS : plans
    DISPATCH_RUNS ||--o{{ FORECAST_UPDATES : weather
    DISPATCH_RUNS ||--o{{ ROUTE_INCIDENTS : incidents
    ZONES ||--o{{ CONSIGNMENTS : recipient_zone
    CONSIGNMENTS ||--|| DISPATCH_STOPS : stop
    CONSIGNMENTS ||--|| DELIVERY_OUTCOMES : outcome
    CONSIGNMENTS ||--o{{ PARCELS : contains
    CONSIGNMENTS ||--o{{ DELIVERY_ATTEMPTS : attempts
    PARCELS ||--o{{ SCAN_EVENTS : scanned
```

## Timeline picture
![timeline](PREDICTION_TIMELINE.png)
""")

# ------------------------------------------------------------------ JOURNEYS
def tl(df): 
    d=df.copy(); d['usable_at_dispatch']=d['usable_at_dispatch'].map({True:'YES',False:'no (future)'}); return md(d[['event_time','source_table','event','usable_at_dispatch']])
open(R+'docs/JOURNEY_TRACES.md','w').write(f"""# Two traced delivery journeys (Step 5)

`usable_at_dispatch` = the information was available at or before the departure event T. Planned values (planned arrival, promise deadline) are known at plan / booking time even though the timestamps they refer to lie in the future.

## Ordinary journey (on time, one attempt, no incident)
{tl(jo)}
## Complicated journey (failed attempt, route incident, promise missed)
{tl(jc)}
**Lesson:** in both journeys everything *after* the `VEHICLE DEPARTS` row — later scans, attempts, incidents, delivery and the outcome — is future information. The only post-departure thing we are allowed to use later is the **resolved outcome as history for other routes**, once `case_closed_at` has passed.
""")

# ------------------------------------------------------------------ HYPOTHESES
open(R+'docs/HYPOTHESIS_STUDIES.md','w').write(f"""# Three hypothesis studies (Steps 7–8)

All tests use **development / training months only** (dispatches before 2026-04-01). Rows from one route / driver are not independent, so pooled p-values are exploratory; we read **effect sizes and cohort gaps**.

| # | Theme | Business explanation | Features (point-in-time at T) |
|---|---|---|---|
| H1 | Route / workload | A crowded route that leaves late leaves less time per stop to reach the promise | `planned_stops`, `dep_delay_min`, `slack_after_delay_min` |
| H2 | Location / physical parcel | Restricted access and poor geocodes cause failed or slow handovers | `building_access_type`, `geo_quality_score`, `typical_access_score`, parcel weight |
| H3 | Dispatch-time environment | High forecast traffic / rain slows the route (only forecasts issued ≤ T) | `fc_traffic_index`, `fc_rain_mm` |

## Test results
{md(hyp)}
## What the cohorts say
- **H1 (strongest):** miss rate rises with route size and departure delay and falls steeply as slack grows (lowest-slack quintile ≈ 51 % vs ≈ 9 % for the highest). Slack is partly a tier effect (Priority has tight deadlines) — the model keeps both.
- **H2 (small–moderate):** Restricted-access buildings miss ≈ 34 % vs ≈ 24 % for easy access. Geocode quality has a very small effect (probability of superiority 0.48 vs 0.50 = no effect).
- **H3 (moderate):** the top forecast-traffic quartile misses clearly more (Cohen d = 0.34); heavy rain adds to it. Season (monsoon) is a confounder.

## Confounders and cautions
Premium tiers have tighter deadlines; restricted buildings cluster by zone and recipient type; rain and traffic move with season. **Association ≠ causation.** Route incidents were *not* used as a hypothesis feature because every incident happens after departure.

Figures: `reports/figures/hyp1_workload.png`, `hyp2_location.png`, `hyp3_environment.png`.
""")

# ------------------------------------------------------------------ BUSINESS WRITEUP
open(R+'docs/BUSINESS_WRITEUP.md','w').write(f"""# RouteSure — Dispatch Risk: business write-up

*Fresher data-analyst / ML-engineer report. All numbers come from the notebooks in `notebooks/` (see `reports/key_results.json`).*

## 1. Outcome → Deconstruction → Alternatives → Trade-offs → Signals

**Outcome.** Fewer broken delivery promises per operating day, with only **15 proactive interventions a day** (≈ ₹120 each). A missed promise costs ≈ ₹350. These are planning assumptions, not measured uplift.

**Deconstruction.** A promise is missed because of (a) workload / schedule, (b) location and physical parcel, (c) dispatch-time conditions, (d) customer-side failure. The controller can act on (a), (b), (d) *before* departure.

**Alternatives (non-ML).** Prioritise premium tiers; call crowded routes; rank by **smallest slack** to the promise; or an ML ranking.

**Trade-offs.** False alarm = wasted ₹120. Missed risk = ₹350 lost. Break-even: an intervention pays if P(miss) × fix-rate × 350 > 120, i.e. P > 34.3 % at a 100 % fix rate. ≈ {k['consignments_per_day']:.0f} consignments leave per day, so 15 slots ≈ 17 %.

**Signals / KPIs.** precision@15 per day, misses caught per day, lift vs random and vs rules, ROC-AUC, precision/recall at the frozen threshold, results by service tier and depot, calibration by decile.

## 2. The decision and the prediction unit
The controller decides **which commitments to touch when the vehicle leaves the depot**. Chosen unit: **1 row = 1 consignment** (one commitment = one stop = one promise deadline), scored at the route's `actual_departure_at` (**T**).

| Design | Rows | Why / why not |
|---|---|---|
| A. Route | 4,200 | Controller cannot tell *which stop* to call |
| B. Parcel | 66,276 | Two parcels share one promise → double counting |
| **C. Consignment** | **{k['n_consignments']:,}** | Matches the promise and the action |

**Output format the controller sees** (real rows from the holdout, busiest test day):

{md(ctl[['dispatch_date','route_id','consignment_id','planned_stop_number','service_tier','risk_probability','rank_in_day','reason_1','reason_2']])}
The top 15 per day are the intervention list; ≈ 88 consignments are scored per day. Note how the highest-risk stops can cluster on one route → escalate the route, not only the stop.

## 3. Target: what is a missed promise?
`missed_promise = 1` if the consignment is **not delivered** (failed / returned / undeliverable) **or delivered after `promise_deadline_at`**; else 0. All 46,628 outcomes are resolved (no nulls). Miss rate = **{k['miss_rate']*100:.1f} %** (about 1 in 4). By tier: {', '.join(f'{a} {b*100:.0f}%' for a,b in k['miss_by_tier'].items())}.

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
{md(rules[['rule','flagged_per_day','precision','recall','lift_vs_base','x_times_daily_capacity']])}
Rule A (premium) flags ~45 stops a day (3× capacity) at only 1.3× lift; Rule B (crowded) is barely better than random. A free rule — **smallest slack first** — is already much better (test AUC {t['rule_auc']['rule_C_min_slack']}).

## 6. Features
{k['n_features']} documented features from {k['n_sources']} source tables (`docs/FEATURE_DICTIONARY.csv`): booking, stop, route, parcel, scan timing, forecast-at-T, driver, vehicle, maintenance, zone, depot and resolved-outcome history. After correlation / VIF review, 3 route-workload PCA axes and ~23 features are kept for the models.

## 7. Validation design
Chronological: **development** Mar–Dec 2025 (all fitting), **validation** Jan–Mar 2026 (model + threshold choice), **holdout** 1 Apr–16 Jun 2026 (opened once). A random split would put consignments from the same route / driver / day on both sides and overstate performance. Time-series CV over weeks was used for the tree depth.

Validation leaderboard:
{md(lb.round(3))}
## 8. Holdout results (untouched, {t['rows']:,} consignments, {t['days']} days)
Winner by validation AUC: **{t['winner']}** (threshold {t['threshold']}).

| Metric | Value |
|---|---|
| ROC-AUC | **{t['auc']:.3f}** (GBM {t['all_models_auc']['GBM']:.3f}, RF {t['all_models_auc']['Random_Forest']:.3f}, tree {t['all_models_auc']['Decision_Tree']:.3f}) |
| Smallest-slack rule AUC | {t['rule_auc']['rule_C_min_slack']:.3f} |
| Precision / recall / F1 @ {t['threshold']} | {t['precision']:.3f} / {t['recall']:.3f} / {t['f1']:.3f} |
| Confusion matrix TN / FP / FN / TP | {cm[0]} / {cm[1]} / {cm[2]} / {cm[3]} |
| Top-decile vs bottom-decile miss rate | {t['deciles_top_bottom'][0]*100:.1f} % vs {t['deciles_top_bottom'][1]*100:.1f} % |

**With 15 slots a day** (the metric that matters):
{md(cap.round(3))}
**Rupee scenarios** (fix rate is unknown, no experiment):
{md(econ)}
**By service tier** (frozen threshold):
{md(seg.round(3))}
**By depot:**
{md(dep.round(3))}

## 9. Business conclusion
1. The model ranks risk well enough to **double the hit rate** of the 15 daily slots: {t['precision_at_15']*100:.0f} % of flagged consignments really miss vs {t['random_precision_at_15']*100:.0f} % for a random pick (lift {t['lift_at_15']:.1f}×), ≈ {t['misses_caught_per_day']:.1f} real misses caught per day, {t['share_of_misses_in_top15']*100:.0f} % of all misses.
2. Honest comparison: the free **smallest-slack rule** is almost as good (precision@15 0.517 vs {t['precision_at_15']:.3f}). The ML model adds a modest edge plus **reason codes**; start with the rule if a model cannot be run.
3. Economics only work if controllers can **fix ≥ {t['breakeven_fix_rate']*100:.0f} %** of flagged misses (random pick would need 131 %, i.e. never pays). At a 50 % fix rate the list loses ≈ ₹350 per day even though it beats random — intervention effectiveness is the unknown that decides the case.
4. Segments: Priority gets {seg.loc[seg.segment=='Priority','share_of_top15_slots'].iloc[0]*100:.0f} % of the slots (37 % of misses); Standard receives {seg.loc[seg.segment=='Standard','share_of_top15_slots'].iloc[0]*100:.0f} % of the slots but holds 34 % of misses (recall 0.46). Depots perform similarly (AUC 0.72–0.78).
5. **Recommendation:** pilot the top-15 list with reason codes for 4–6 weeks with a **random hold-out group** to measure the real fix rate; track precision@15, misses caught and ₹ per day weekly; refit monthly on a rolling window; watch drift (test months include monsoon onset).

## 10. Limitations
Synthetic data; moderate AUC (~0.75); history features add little beyond slack / tier; rows are correlated; no causal claim about calls; ₹ figures are scenarios.
""")

# ------------------------------------------------------------------ CHECKLIST
open(R+'docs/SUBMISSION_CHECKLIST.md','w').write("""# Submission checklist (maps to the 20-mark rubric)

| Requirement | Where |
|---|---|
| Business problem, alternatives, KPIs (2) | `notebooks/00_*` STEP 1, `docs/BUSINESS_WRITEUP.md` §1 |
| Source investigation, relationships, data quality (3) | `notebooks/00_*` STEP 2, `docs/ER_DIAGRAM.md`, `reports/table_inventory.csv` |
| Prediction unit, target, time availability (4) | `notebooks/00_*` STEP 3, `docs/BUSINESS_WRITEUP.md` §2–4, `docs/PREDICTION_TIMELINE.png` |
| Two journey traces + current heuristics (2) | `notebooks/00_*` STEP 5–6, `docs/JOURNEY_TRACES.md`, `reports/journey_*.csv` |
| Hypotheses, cohorts, statistics (3) | `notebooks/00_*` STEP 7–8, `docs/HYPOTHESIS_STUDIES.md`, `reports/hypothesis_tests.csv` |
| ≥ 15 leakage-safe features, documentation (3) | `notebooks/00_*` STEP 9, `docs/FEATURE_DICTIONARY.csv`, `data/processed/consignment_dispatch_training.csv` |
| Chronological validation, models, recommendation (3) | `notebooks/01_*`, `02_*`, `03_*`, `docs/BUSINESS_WRITEUP.md` §7–9 |
| ≥ 4 EDA figures | `reports/figures/eda_01 … eda_07` |
| Presentation (≤ 10 slides) | `presentation/RouteSure_Dispatch_Risk.pptx` |
""")
print('docs written')
