import sys; sys.path.insert(0,'.')
from nbtools import NB, run
nb=NB()

nb.md("""# RouteSure — From Business Problem to a Model-Ready Consignment Dataset

**A step-by-step, old-school pandas notebook (fresher data-analyst / ML-engineer style).** Plain `pandas`, `groupby`, `merge`, `crosstab`, simple loops and `matplotlib`. No pipelines, no feature-engineering frameworks, no live scoring.

**Business case:** RouteSure is an India-based last-mile operator. When a van / two-wheeler **leaves the depot**, the dispatch controller can proactively check an address, call a recipient, escalate a stop or adjust a route — but only **15 interventions per operating day** (≈ ₹120 each). A missed promise costs ≈ ₹350. We want a **risk ranking of delivery commitments, made at the departure event**, so the 15 slots go where they matter most.

**Prediction grain (decided in STEP 3 and defended there):** `1 row = 1 consignment (one delivery commitment = one planned stop)`  
**Prediction timestamp:** `dispatch_runs.actual_departure_at` of the route carrying that consignment (call it **T**).  
**Target:** `missed_promise` = 1 if the consignment was **not delivered**, **or delivered after `promise_deadline_at`**.  
**Data:** 14 synthetic CSVs, dispatch history Jan 2025 → Jun 2026.

**How to run:** put the 14 raw CSVs in `data/raw/`, open this notebook from the `notebooks/` folder (Colab: change `DATA_DIR`). Run top to bottom.  
**Outputs:** `data/processed/consignment_dispatch_training.csv`, `docs/FEATURE_DICTIONARY.csv`, `reports/figures/*.png`, `reports/key_results.json`.""")

nb.md("""## STEP 1 — Business understanding: OUTCOME → DECONSTRUCTION → ALTERNATIVES → TRADE-OFFS → SIGNALS

### 1. Outcome
Fewer broken delivery promises per day, at an intervention cost the business accepts. Success is *not* "a model with a nice AUC"; it is **more missed promises caught per ₹ spent inside a 15-slot daily budget**. Cost of a miss ≈ ₹350 (compensation, re-delivery, trust). Cost of an intervention ≈ ₹120. Value of an early warning = (probability the stop really misses) × (share of misses the action can save) × ₹350 − ₹120.

### 2. Deconstruction
A promise is missed because of one (or more) of: **(a) workload / schedule** (long route, late departure, tight slack to deadline), **(b) location / physical parcel** (restricted access, bad geocode, heavy or fragile parcel, hard zone), **(c) dispatch-time conditions** (forecast traffic / rain, driver or vehicle condition), **(d) customer-side failure** (unavailable, wrong address, unreachable). The controller can act on (a), (b) and (d) *before* it happens; (c) tells them where the day will be tough.

### 3. Alternatives (non-ML)
1. *Prioritise premium tiers* (Priority + Same-day) — current practice.
2. *Call when the route looks crowded* (many planned stops) — current practice.
3. *Smallest slack first*: rank stops by minutes between planned arrival and promise deadline (a "free" analytic rule we test against ML).
4. *ML ranking*: logistic regression (interpretable) + tree models, ranked **within each operating day**.

### 4. Trade-offs
- **False alarm** = a ₹120 intervention on a stop that would have been on time (wasted capacity).
- **Missed risk** = a stop that misses with no intervention (₹350 lost).
- Break-even: an intervention only pays if P(miss) × (fix rate) × ₹350 > ₹120. With a 100 % fix rate that is **P(miss) > 34.3 %**; with a 50 % fix rate it is 68.6 %. Fix rate is **unknown** (no experiment) — we only claim *risk ranking* quality, never causal uplift.
- Capacity: ≈ 88 consignments depart per day, only 15 can be touched (≈ 17 %). Ranking *quality at the top of each day* matters more than overall AUC.
- A model trained on the whole network may hide weak subgroups (tier, depot) → we report segment results.

### 5. Signals (KPIs we will monitor)
- Daily **precision@15** (share of the 15 flagged stops that really miss) and **misses captured@15**.
- **Lift vs. random** and vs. the two current rules.
- ROC-AUC (ranking quality), precision / recall at the frozen threshold, confusion matrix.
- Segment performance by **service tier** and **depot**; calibration by decile.
- Business view: expected ₹ saved per day = (misses caught × fix-rate × ₹350) − 15 × ₹120.""")

# ---------------- SETUP
nb.step("Imports, folders and business constants",
"Keep the notebook runnable from the project folder and keep business assumptions in one place.",
"The `data/raw` folder holding the 14 CSVs.",
"`project` path, and the break-even probability 120/350 = 0.343.",
"""from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import chi2_contingency, f_oneway, mannwhitneyu

project = Path.cwd()
if not (project/'data'/'raw').exists():
    project = project.parent
DATA_DIR = project/'data'/'raw'            # Colab: DATA_DIR = Path('/content/drive/MyDrive/.../data/raw')
FIG_DIR = project/'reports'/'figures'
for folder in [FIG_DIR, project/'data'/'processed', project/'docs', project/'artifacts']:
    folder.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi':100,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False})

CAPACITY_PER_DAY = 15      # proactive interventions per operating day (assignment assumption)
COST_INTERVENTION = 120    # INR per intervention
COST_MISS = 350            # INR operational impact of one missed promise
print('Project folder:', project)
print('Break-even miss probability (100% fix rate):', round(COST_INTERVENTION/COST_MISS,3))
print('Break-even miss probability (50% fix rate):', round(COST_INTERVENTION/(0.5*COST_MISS),3))
key_results = {}   # we collect headline numbers here for the docs / slides""")

# ---------------- STEP 2 EDA
nb.md("""## STEP 2 — Raw data EDA and data-quality checks
A consignment is **not** a parcel, a parcel is **not** a scan, and a route is **not** a stop. Inspect every source at its own grain before joining.""")

nb.step("Read all 14 tables and parse timestamps",
"Date comparisons need datetime types; we must see each source before joining.",
"14 raw CSV files.",
"A `tables` dictionary with 14 DataFrames.",
"""consignments = pd.read_csv(DATA_DIR/'consignments.csv', parse_dates=['booking_at','promise_deadline_at','contact_verified_at'])
delivery_attempts = pd.read_csv(DATA_DIR/'delivery_attempts.csv', parse_dates=['attempt_at'])
delivery_outcomes = pd.read_csv(DATA_DIR/'delivery_outcomes.csv', parse_dates=['delivered_at','case_closed_at'])
depots = pd.read_csv(DATA_DIR/'depots.csv', parse_dates=['opened_on'])
dispatch_runs = pd.read_csv(DATA_DIR/'dispatch_runs.csv', parse_dates=['plan_created_at','loading_started_at','planned_departure_at','actual_departure_at'])
dispatch_stops = pd.read_csv(DATA_DIR/'dispatch_stops.csv', parse_dates=['planned_arrival_at'])
drivers = pd.read_csv(DATA_DIR/'drivers.csv', parse_dates=['joined_on'])
forecast_updates = pd.read_csv(DATA_DIR/'forecast_updates.csv', parse_dates=['forecast_issued_at'])
maintenance_events = pd.read_csv(DATA_DIR/'maintenance_events.csv', parse_dates=['service_completed_at'])
parcels = pd.read_csv(DATA_DIR/'parcels.csv')
route_incidents = pd.read_csv(DATA_DIR/'route_incidents.csv', parse_dates=['occurred_at'])
scan_events = pd.read_csv(DATA_DIR/'scan_events.csv', parse_dates=['scan_at'])
vehicles = pd.read_csv(DATA_DIR/'vehicles.csv', parse_dates=['commissioned_on'])
zones = pd.read_csv(DATA_DIR/'zones.csv')

tables = {'consignments':consignments,'delivery_attempts':delivery_attempts,'delivery_outcomes':delivery_outcomes,'depots':depots,
          'dispatch_runs':dispatch_runs,'dispatch_stops':dispatch_stops,'drivers':drivers,'forecast_updates':forecast_updates,
          'maintenance_events':maintenance_events,'parcels':parcels,'route_incidents':route_incidents,'scan_events':scan_events,
          'vehicles':vehicles,'zones':zones}
print('Loaded', len(tables), 'tables')
display(consignments.head(3), dispatch_runs.head(3))""")

nb.step("Inventory: rows, natural key and duplicate keys",
"A repeated key will silently multiply rows in a merge.",
"The `tables` dictionary and each table's natural key.",
"One row per table with rows, key, unique keys and duplicated keys. `scan_events` should show duplicate IDs (ingestion retries).",
"""natural_key = {'consignments':'consignment_id','delivery_attempts':'attempt_id','delivery_outcomes':'consignment_id','depots':'depot_id',
               'dispatch_runs':'route_id','dispatch_stops':'stop_id','drivers':'driver_id','forecast_updates':'forecast_id',
               'maintenance_events':'maintenance_id','parcels':'parcel_id','route_incidents':'incident_id','scan_events':'scan_id',
               'vehicles':'vehicle_id','zones':'zone_id'}
inventory = []
for name, df in tables.items():
    key = natural_key[name]
    inventory.append([name, len(df), df.shape[1], key, df[key].nunique(), int(df[key].duplicated().sum())])
inventory = pd.DataFrame(inventory, columns=['table','rows','columns','natural_key','unique_keys','duplicate_keys'])
display(inventory)
inventory.to_csv(project/'reports'/'table_inventory.csv', index=False)""")

nb.step("Missing values per table",
"Some blanks are meaningful (e.g. `delivered_at` is blank when a parcel was never delivered) and some are deliberate noise.",
"All 14 tables.",
"Only columns with at least one null.",
"""missing_rows = []
for name, df in tables.items():
    for col in df.columns:
        n_missing = int(df[col].isna().sum())
        if n_missing > 0:
            missing_rows.append([name, col, n_missing, round(100*n_missing/len(df),2)])
missing_table = pd.DataFrame(missing_rows, columns=['table','column','missing_count','missing_pct'])
display(missing_table)""")

nb.step("Referential-integrity (foreign key) checks",
"Orphan keys tell us whether every child row has a parent before we trust a join.",
"Foreign keys from `RELATIONSHIPS.md`.",
"All orphan counts should be 0.",
"""fk_checks = [
    ('dispatch_runs.depot_id -> depots', dispatch_runs['depot_id'], depots['depot_id']),
    ('dispatch_runs.driver_id -> drivers', dispatch_runs['driver_id'], drivers['driver_id']),
    ('dispatch_runs.vehicle_id -> vehicles', dispatch_runs['vehicle_id'], vehicles['vehicle_id']),
    ('dispatch_stops.route_id -> dispatch_runs', dispatch_stops['route_id'], dispatch_runs['route_id']),
    ('dispatch_stops.consignment_id -> consignments', dispatch_stops['consignment_id'], consignments['consignment_id']),
    ('consignments.route_id -> dispatch_runs', consignments['route_id'], dispatch_runs['route_id']),
    ('consignments.recipient_zone_id -> zones', consignments['recipient_zone_id'], zones['zone_id']),
    ('parcels.consignment_id -> consignments', parcels['consignment_id'], consignments['consignment_id']),
    ('scan_events.parcel_id -> parcels', scan_events['parcel_id'], parcels['parcel_id']),
    ('delivery_attempts.consignment_id -> consignments', delivery_attempts['consignment_id'], consignments['consignment_id']),
    ('delivery_outcomes.consignment_id -> consignments', delivery_outcomes['consignment_id'], consignments['consignment_id']),
    ('forecast_updates.route_id -> dispatch_runs', forecast_updates['route_id'], dispatch_runs['route_id']),
    ('route_incidents.route_id -> dispatch_runs', route_incidents['route_id'], dispatch_runs['route_id']),
    ('maintenance_events.vehicle_id -> vehicles', maintenance_events['vehicle_id'], vehicles['vehicle_id']),
    ('zones.depot_id -> depots', zones['depot_id'], depots['depot_id']),
]
fk_table = pd.DataFrame([[label, int((~child.isin(parent)).sum())] for label, child, parent in fk_checks], columns=['foreign_key','orphan_rows'])
display(fk_table)
# stops and consignments both carry route_id: do they agree?
check = dispatch_stops.merge(consignments[['consignment_id','route_id']], on='consignment_id', suffixes=('_stop','_cons'))
print('stop.route_id == consignment.route_id for all rows:', (check['route_id_stop']==check['route_id_cons']).all())""")

nb.step("Duplicate scans: remove ingestion retries",
"The raw scan table has duplicated `scan_id` values (simulated retries); counting them would inflate activity.",
"`scan_events` (332,705 raw rows).",
"Rows before/after de-duplication and the scan-type mix.",
"""print('Scan rows before:', len(scan_events))
print('Duplicated scan_id rows:', int(scan_events['scan_id'].duplicated().sum()))
scan_events = scan_events.drop_duplicates('scan_id', keep='first').copy()
print('Scan rows after :', len(scan_events))
display(scan_events['scan_type'].value_counts().to_frame('rows'))""")

nb.step("Date coverage of every timestamp column",
"We need to know what period each source covers and where the chronological split can go.",
"All timestamp columns.",
"Min/max per column. Notice `maintenance_events` and `route_incidents` run into the future relative to some dispatches.",
"""cover = []
for name, df in tables.items():
    for col in df.columns:
        if str(df[col].dtype).startswith('datetime'):
            cover.append([name, col, df[col].min(), df[col].max()])
display(pd.DataFrame(cover, columns=['table','column','earliest','latest']))""")

nb.step("EDA figure 1 and 2 — volume over time, departure delay and promise slack",
"Compare plan vs reality. Delay at departure and the planned slack to the promise are known at dispatch time.",
"`dispatch_runs`, `dispatch_stops`, `consignments`.",
"Figure 1: monthly volume. Figure 2: departure delay (minutes) and slack to deadline (minutes).",
"""runs_month = dispatch_runs.groupby(dispatch_runs['actual_departure_at'].dt.to_period('M')).size()
cons_dep = consignments[['consignment_id','route_id']].merge(dispatch_runs[['route_id','actual_departure_at']], on='route_id', how='left', validate='many_to_one')
cons_month = cons_dep.groupby(cons_dep['actual_departure_at'].dt.to_period('M')).size()
fig, ax = plt.subplots(figsize=(10,3.6))
cons_month.plot(kind='bar', ax=ax, color='#2E6F9E', label='consignments')
ax.set_ylabel('Consignments'); ax.set_xlabel(''); ax.set_title('Figure 1 — Monthly consignments dispatched (and routes on the line)')
ax2 = ax.twinx(); ax2.plot(range(len(runs_month)), runs_month.values, color='#E07B39', marker='o', label='routes'); ax2.set_ylabel('Routes'); ax2.grid(False)
plt.tight_layout(); plt.savefig(FIG_DIR/'eda_01_monthly_volume.png', dpi=120); plt.show()

dep_delay = (dispatch_runs['actual_departure_at']-dispatch_runs['planned_departure_at']).dt.total_seconds()/60
slack = (consignments[['consignment_id','promise_deadline_at']].merge(dispatch_stops[['consignment_id','planned_arrival_at']], on='consignment_id')
         .eval('promise_deadline_at - planned_arrival_at').dt.total_seconds()/60)
fig, axes = plt.subplots(1,2, figsize=(11,3.6))
axes[0].hist(dep_delay, bins=40, color='#2E6F9E'); axes[0].set_title('Figure 2a — Departure delay vs plan (min)'); axes[0].set_xlabel('actual - planned departure (minutes)')
axes[1].hist(slack, bins=40, color='#E07B39'); axes[1].set_title('Figure 2b — Planned slack to promise (min)'); axes[1].set_xlabel('promise_deadline - planned_arrival (minutes)')
plt.tight_layout(); plt.savefig(FIG_DIR/'eda_02_delay_and_slack.png', dpi=120); plt.show()
print('Median departure delay (min):', round(dep_delay.median(),1), '| share departing >30 min late:', round((dep_delay>30).mean(),3))
print('Median planned slack (min):', round(slack.median(),1), '| share with slack <60 min:', round((slack<60).mean(),3))""")

nb.step("EDA figure 3 — when do scans happen relative to departure?",
"The scan table mixes pre-dispatch and post-dispatch events. Only pre-departure scans are legal features.",
"De-duplicated `scan_events` + `parcels` + route departure time.",
"`DELIVERED_SCAN` and `RETURN_SCAN` are 100 % after departure (future information).",
"""scan_view = (scan_events.merge(parcels[['parcel_id','consignment_id']], on='parcel_id', how='left', validate='many_to_one')
             .merge(cons_dep[['consignment_id','actual_departure_at']], on='consignment_id', how='left', validate='many_to_one'))
scan_view['after_departure'] = (scan_view['scan_at'] > scan_view['actual_departure_at']).astype(int)
scan_timing = scan_view.groupby('scan_type')['after_departure'].mean().sort_values()
display(scan_timing.round(3).to_frame('share_after_departure'))
scan_timing.plot(kind='barh', figsize=(7,3.2), color=['#2E6F9E' if v<0.5 else '#C0392B' for v in scan_timing.values])
plt.xlabel('Share of scans recorded after the vehicle departed'); plt.title('Figure 3 — Scan types: usable at dispatch (blue) vs future (red)')
plt.tight_layout(); plt.savefig(FIG_DIR/'eda_03_scan_timing.png', dpi=120); plt.show()""")

# ---------------- STEP 3
nb.md("""## STEP 3 — Discover the correct prediction grain and define the target
**The decision:** at departure, the controller picks *which commitments to touch*. The unit of action is therefore a **commitment at a stop**, not a route, not a parcel and not a scan. Three candidate row designs are compared below.""")

nb.step("What happens if we join raw tables blindly?",
"This is the 'join explosion' question from the assignment.",
"`consignments`, `parcels`, `scan_events`, `delivery_attempts`.",
"Row counts after each blind join vs. the 46,628 real commitments.",
"""n_cons = len(consignments)
j1 = consignments[['consignment_id']].merge(parcels[['parcel_id','consignment_id']], on='consignment_id')
j2 = j1.merge(scan_events[['scan_id','parcel_id']], on='parcel_id')
j3 = j2.merge(delivery_attempts[['attempt_id','consignment_id']], on='consignment_id')
join_table = pd.DataFrame({'step':['consignments','+ parcels','+ parcels + scans','+ parcels + scans + attempts'],
                           'rows':[n_cons, len(j1), len(j2), len(j3)]})
join_table['multiplier_vs_consignments'] = (join_table['rows']/n_cons).round(2)
display(join_table)
key_results['join_explosion_rows'] = int(len(j3))""")

nb.step("Define the target: what is a missed promise?",
"A promise is kept only if the parcel is **delivered on or before `promise_deadline_at`**. Failed, returned and undeliverable commitments are misses; late deliveries are misses.",
"`delivery_outcomes` + `consignments.promise_deadline_at`.",
"`missed_promise` rate and its two components.",
"""outcome = consignments[['consignment_id','route_id','promise_deadline_at']].merge(delivery_outcomes, on='consignment_id', how='left', validate='one_to_one')
print('Unresolved outcomes (null final_status):', int(outcome['final_status'].isna().sum()))
outcome['not_delivered'] = (outcome['final_status'] != 'DELIVERED').astype(int)
outcome['delivered_late'] = ((outcome['final_status']=='DELIVERED') & (outcome['delivered_at'] > outcome['promise_deadline_at'])).astype(int)
outcome['missed_promise'] = ((outcome['not_delivered']==1) | (outcome['delivered_late']==1)).astype(int)
outcome['hours_late'] = ((outcome['delivered_at']-outcome['promise_deadline_at']).dt.total_seconds()/3600)
display(pd.crosstab(outcome['final_status'], outcome['delivered_late'], margins=True, rownames=['final_status'], colnames=['delivered_late']))
print('Missed-promise rate:', round(outcome['missed_promise'].mean(),4), '(class balance ~ 1 in 4)')
print('  of which not delivered:', int(outcome['not_delivered'].sum()), '| delivered late:', int(outcome['delivered_late'].sum()))
key_results['n_consignments'] = int(len(outcome)); key_results['miss_rate'] = round(float(outcome['missed_promise'].mean()),4)""")

nb.step("Assemble the spine: validated joins at consignment grain",
"Every join below is many-to-one or one-to-one (checked with `validate=`), so the row count must stay at 46,628.",
"consignments, dispatch_stops, dispatch_runs, zones, depots, outcome.",
"`spine` with exactly one row per consignment and T = `actual_departure_at`.",
"""zones_r = zones.rename(columns={'depot_id':'zone_depot_id'})
depots_r = depots.rename(columns={'city':'depot_city','opened_on':'depot_opened_on'})
spine = consignments.merge(dispatch_stops.drop(columns='route_id'), on='consignment_id', how='left', validate='one_to_one')
spine = spine.merge(dispatch_runs, on='route_id', how='left', validate='many_to_one')
spine = spine.merge(zones_r, left_on='recipient_zone_id', right_on='zone_id', how='left', validate='many_to_one')
spine = spine.merge(depots_r, on='depot_id', how='left', validate='many_to_one')
spine = spine.merge(outcome[['consignment_id','final_status','delivered_at','case_closed_at','not_delivered','delivered_late','missed_promise','hours_late']],
                    on='consignment_id', how='left', validate='one_to_one')
spine['dispatch_date'] = spine['actual_departure_at'].dt.normalize()
assert len(spine) == len(consignments), 'a join multiplied rows!'
assert spine['consignment_id'].is_unique
print('Spine rows:', len(spine), '| columns:', spine.shape[1])
print('Dispatch dates:', spine['dispatch_date'].min().date(), 'to', spine['dispatch_date'].max().date(), '| operating days:', spine['dispatch_date'].nunique())
per_day = spine.groupby('dispatch_date').size()
print('Consignments per operating day: mean', round(per_day.mean(),1), '| 15 slots =', round(100*CAPACITY_PER_DAY/per_day.mean(),1), '% of a typical day')
key_results['consignments_per_day'] = round(float(per_day.mean()),1)""")

nb.step("Three candidate row designs with 4–5 sample output rows each",
"Show why consignment grain wins: route grain hides which stop to call, parcel grain double-counts one promise.",
"`spine`, `parcels`.",
"Three small tables + row counts.",
"""# Design A: one row per ROUTE (target = share of its stops that miss)
design_a = spine.groupby('route_id').agg(depot_id=('depot_id','first'), planned_stops=('planned_stops','first'), share_missed=('missed_promise','mean')).reset_index().head(5)
# Design B: one row per PARCEL (parcel inherits the promise of its consignment)
design_b = parcels[['parcel_id','consignment_id','weight_kg']].merge(spine[['consignment_id','missed_promise']], on='consignment_id').head(5)
# Design C: one row per CONSIGNMENT (one commitment = one stop)
design_c = spine[['consignment_id','route_id','planned_stop_number','service_tier','promise_deadline_at','missed_promise']].head(5)
print('Design A rows:', spine['route_id'].nunique(), '| Design B rows:', len(parcels), '| Design C rows:', len(spine))
print('Design A - route level (controller cannot tell WHICH stop to call):'); display(design_a)
print('Design B - parcel level (2 parcels of one consignment share ONE promise, double counting):'); display(design_b)
print('Design C - consignment level (CHOSEN: one promise, one stop, one action):'); display(design_c)""")

nb.md("""### Decision on the grain
**Chosen: `1 row = 1 consignment`**, scored at the route's `actual_departure_at`.

| | A. Route | B. Parcel | C. Consignment (chosen) |
|---|---|---|---|
| Rows | 4,200 | 66,276 | 46,628 |
| Matches the action "call / check THIS stop" | no | partly | **yes** |
| Matches the promise (one deadline per commitment) | no | no (duplicates) | **yes** |
| Join risk | low | high (scans multiply) | controlled (parcels & scans aggregated first) |

**Output format the controller receives each morning:** for every consignment on departing routes → `dispatch_date, route_id, consignment_id, planned_stop_number, service_tier, risk_probability, rank_within_day, top reason flags`. The top **15 per day** are the intervention list (~ 88 predictions per day, 46,628 over the whole history).""")

# ---------------- STEP 4
nb.md("""## STEP 4 — Focus on two consecutive operating weeks
We study **1 Sep – 14 Sep 2025** (Mon → Sun, two weeks, inside the future *training* period — never the later test months).""")

nb.step("Volumes, promises and outcomes inside the two-week slice",
"A small slice makes the process visible: daily volumes, promise windows, delays and incidents.",
"`spine` restricted to the two weeks.",
"A daily table and Figure 4.",
"""slice_start, slice_end = pd.Timestamp('2025-09-01'), pd.Timestamp('2025-09-14')
two_weeks = spine[(spine['dispatch_date']>=slice_start) & (spine['dispatch_date']<=slice_end)].copy()
daily = two_weeks.groupby('dispatch_date').agg(routes=('route_id','nunique'), consignments=('consignment_id','count'),
                                              missed=('missed_promise','sum'), miss_rate=('missed_promise','mean'))
display(daily.round(3))
fig, ax = plt.subplots(figsize=(10,3.6))
ax.bar(daily.index.strftime('%d %b'), daily['consignments'], color='#9DB8CE', label='consignments')
ax.bar(daily.index.strftime('%d %b'), daily['missed'], color='#C0392B', label='missed')
ax.set_title('Figure 4 — Two operating weeks (1-14 Sep 2025): volume and missed promises'); ax.legend(); plt.xticks(rotation=45)
plt.tight_layout(); plt.savefig(FIG_DIR/'eda_04_two_week_slice.png', dpi=120); plt.show()
inc_slice = route_incidents[route_incidents['route_id'].isin(two_weeks['route_id'])]
print('Routes in slice:', two_weeks['route_id'].nunique(), '| routes with a later incident:', inc_slice['route_id'].nunique())
print('Slice miss rate:', round(two_weeks['missed_promise'].mean(),3), 'vs whole history', round(spine['missed_promise'].mean(),3))""")

nb.step("How an aggregate dashboard hides subgroups",
"The overall miss rate looks like one number; service tier x depot shows very different risk pockets.",
"`two_weeks` slice and the full `spine`.",
"A depot x tier miss-rate table, Figure 5 (tier and depot), and monthly miss rate (Figure 6).",
"""print('Whole-slice miss rate:', round(two_weeks['missed_promise'].mean(),3))
display(pd.crosstab(two_weeks['depot_id'], two_weeks['service_tier'], values=two_weeks['missed_promise'], aggfunc='mean').round(2))
display(pd.crosstab(two_weeks['depot_id'], two_weeks['service_tier']))

fig, axes = plt.subplots(1,2, figsize=(11,3.6))
tier = spine.groupby('service_tier')['missed_promise'].mean().sort_values()
tier.plot(kind='barh', ax=axes[0], color='#2E6F9E'); axes[0].set_title('Figure 5a — Miss rate by service tier'); axes[0].set_xlabel('miss rate')
dep = spine.groupby('depot_id')['missed_promise'].mean().sort_values()
dep.plot(kind='barh', ax=axes[1], color='#E07B39'); axes[1].set_title('Figure 5b — Miss rate by depot'); axes[1].set_xlabel('miss rate')
plt.tight_layout(); plt.savefig(FIG_DIR/'eda_05_miss_by_tier_depot.png', dpi=120); plt.show()

monthly_miss = spine.groupby(spine['actual_departure_at'].dt.to_period('M'))['missed_promise'].mean()
fig, ax = plt.subplots(figsize=(10,3.2)); monthly_miss.plot(ax=ax, marker='o', color='#C0392B')
ax.set_title('Figure 6 — Monthly missed-promise rate (note the Jun-Sep 2025 bump)'); ax.set_ylabel('miss rate'); ax.set_xlabel('')
plt.tight_layout(); plt.savefig(FIG_DIR/'eda_06_monthly_miss_rate.png', dpi=120); plt.show()
print('Miss rate by tier:', tier.round(3).to_dict())
key_results['miss_by_tier'] = {k: round(float(v),4) for k,v in tier.items()}""")

# ---------------- STEP 5
nb.md("""## STEP 5 — Trace two delivery journeys end-to-end
One uncomplicated and one with an exception. For every event we record **when the information became available** and whether it is usable at the prediction moment **T = actual departure**.""")

nb.step("Pick one ordinary and one complicated consignment from the slice",
"A real timeline shows exactly which tables are 'known at dispatch' and which are 'after dispatch'.",
"`two_weeks`, `delivery_attempts`, `route_incidents`.",
"Two consignment IDs.",
"""attempts_per_cons = delivery_attempts.groupby('consignment_id').size().rename('n_attempts')
failed_cons = delivery_attempts[delivery_attempts['attempt_status']=='FAILED']['consignment_id'].unique()
two_weeks = two_weeks.merge(attempts_per_cons, on='consignment_id', how='left')
two_weeks['route_has_incident'] = two_weeks['route_id'].isin(route_incidents['route_id'])
two_weeks['has_failed_attempt'] = two_weeks['consignment_id'].isin(failed_cons)

ordinary_pick = two_weeks[(two_weeks['missed_promise']==0) & (two_weeks['n_attempts']==1) & (~two_weeks['route_has_incident'])].sort_values('consignment_id').iloc[0]
complex_pick = two_weeks[(two_weeks['missed_promise']==1) & (two_weeks['has_failed_attempt']) & (two_weeks['route_has_incident'])].sort_values('consignment_id').iloc[0]
print('Ordinary journey   :', ordinary_pick['consignment_id'], '| route', ordinary_pick['route_id'], '| tier', ordinary_pick['service_tier'])
print('Complicated journey:', complex_pick['consignment_id'], '| route', complex_pick['route_id'], '| tier', complex_pick['service_tier'])""")

nb.step("Build the chronological timelines",
"Each event gets `event_time` (when it happened) and `info_available_at` (when a controller could have known it).",
"One consignment ID at a time across consignments, dispatch_runs, stops, scans, forecasts, attempts, incidents and outcomes.",
"Two timelines. Rows with `usable_at_dispatch = False` must never become features.",
"""journey_tables = {}
for label, pick in [('ordinary', ordinary_pick), ('complex', complex_pick)]:
    cid, rid = pick['consignment_id'], pick['route_id']
    T = pick['actual_departure_at']
    rows = []
    rows.append([pick['plan_created_at'], pick['plan_created_at'], 'dispatch_runs', 'Route plan created'])
    rows.append([pick['booking_at'], pick['booking_at'], 'consignments', 'Booking created'])
    if pd.notna(pick['contact_verified_at']):
        rows.append([pick['contact_verified_at'], pick['contact_verified_at'], 'consignments', 'Recipient contact verified'])
    rows.append([pick['promise_deadline_at'], pick['booking_at'], 'consignments', 'PROMISE DEADLINE (value known at booking)'])
    rows.append([pick['loading_started_at'], pick['loading_started_at'], 'dispatch_runs', 'Loading started'])
    rows.append([pick['planned_departure_at'], pick['plan_created_at'], 'dispatch_runs', 'Planned departure'])
    rows.append([pick['planned_arrival_at'], pick['plan_created_at'], 'dispatch_stops', 'Planned arrival at stop (plan value)'])
    one_parcel = parcels[parcels['consignment_id']==cid]['parcel_id'].iloc[0]
    for _, s in scan_events[scan_events['parcel_id']==one_parcel].sort_values('scan_at').iterrows():
        rows.append([s['scan_at'], s['scan_at'], 'scan_events', 'Scan: ' + s['scan_type']])
    for _, f in forecast_updates[forecast_updates['route_id']==rid].iterrows():
        rows.append([f['forecast_issued_at'], f['forecast_issued_at'], 'forecast_updates', 'Forecast issued (traffic %.2f, rain %.1f mm)' % (f['forecast_traffic_index'], f['forecast_rain_mm'])])
    rows.append([T, T, 'dispatch_runs', '>>> VEHICLE DEPARTS = PREDICTION MOMENT T <<<'])
    for _, a in delivery_attempts[delivery_attempts['consignment_id']==cid].iterrows():
        rows.append([a['attempt_at'], a['attempt_at'], 'delivery_attempts', 'Attempt %d: %s %s' % (a['attempt_number'], a['attempt_status'], '' if pd.isna(a['failure_reason']) else '(' + a['failure_reason'] + ')')])
    for _, i in route_incidents[route_incidents['route_id']==rid].iterrows():
        rows.append([i['occurred_at'], i['occurred_at'], 'route_incidents', 'Incident: ' + i['incident_type'] + ' (%d min)' % i['resolution_minutes']])
    rows.append([pick['delivered_at'], pick['delivered_at'], 'delivery_outcomes', 'Delivered' if pd.notna(pick['delivered_at']) else 'Not delivered (%s)' % pick['final_status']])
    rows.append([pick['case_closed_at'], pick['case_closed_at'], 'delivery_outcomes', 'Case closed - outcome recorded'])
    tl = pd.DataFrame(rows, columns=['event_time','info_available_at','source_table','event']).dropna(subset=['event_time']).sort_values('event_time').reset_index(drop=True)
    tl['usable_at_dispatch'] = tl['info_available_at'] <= T
    journey_tables[label] = tl
    tl.to_csv(project/'reports'/('journey_' + label + '.csv'), index=False)
    print('=== %s journey: %s (final status %s, missed=%d) ===' % (label.upper(), cid, pick['final_status'], pick['missed_promise']))
    display(tl)""")

# ---------------- STEP 6
nb.md("""## STEP 6 — Recreate and quantify the current dispatcher rules
Two plausible rules from the case: **Rule A – prioritise premium services** (Priority + Same-day) and **Rule B – call when the route looks crowded** (planned stops in the top quartile). We measure coverage, false alarms and workload against the 15-per-day cap. We do **not** claim past calls caused any improvement (no experiment).""")

nb.step("Quantify Rule A (premium tier) and Rule B (crowded route)",
"How many stops do the rules flag per day, how many of them really miss (precision) and how many misses do they cover (recall)?",
"`spine` (all history; rules use only dispatch-time fields).",
"A rule comparison table. Both rules flag far more than 15 stops a day, so neither is a usable ranking by itself.",
"""crowded_cut = spine['planned_stops'].quantile(0.75)
spine['rule_A_premium'] = spine['service_tier'].isin(['Priority','Same-day']).astype(int)
spine['rule_B_crowded'] = (spine['planned_stops'] >= crowded_cut).astype(int)
n_days = spine['dispatch_date'].nunique()
base_rate = spine['missed_promise'].mean()
rows = []
for rule in ['rule_A_premium','rule_B_crowded']:
    flagged = spine[spine[rule]==1]
    precision = flagged['missed_promise'].mean()
    recall = flagged['missed_promise'].sum()/spine['missed_promise'].sum()
    rows.append([rule, len(flagged), round(len(flagged)/n_days,1), round(precision,3), round(recall,3), round(precision/base_rate,2),
                 round(len(flagged)/n_days/CAPACITY_PER_DAY,1)])
rule_table = pd.DataFrame(rows, columns=['rule','flagged_total','flagged_per_day','precision','recall','lift_vs_base','x_times_daily_capacity'])
display(rule_table)
print('Crowded-route cut-off (planned stops >=):', crowded_cut, '| base miss rate:', round(base_rate,3))
fig, ax = plt.subplots(figsize=(7.5,3.4))
x = np.arange(2); ax.bar(x-0.2, rule_table['precision'], 0.4, label='precision', color='#2E6F9E'); ax.bar(x+0.2, rule_table['recall'], 0.4, label='recall', color='#E07B39')
ax.axhline(base_rate, color='grey', ls='--', label='base miss rate'); ax.set_xticks(x); ax.set_xticklabels(['A: premium tier','B: crowded route'])
ax.set_title('Figure 7 — Current rules: precision / recall'); ax.legend(); plt.tight_layout(); plt.savefig(FIG_DIR/'eda_07_current_rules.png', dpi=120); plt.show()
key_results['rules'] = rule_table.to_dict(orient='records')""")

nb.md("""**Reading the result:** Rule A (premium tier) flags ~45 stops **per day** (3× the 15-slot budget) with precision ≈ 0.33; Rule B (crowded route) flags ~25 per day with precision ≈ 0.31. Both are only 1.2–1.3× better than a random pick (base rate 0.26), and neither ranks stops *inside* a day. That is the gap a "smallest slack first" rule or a model can fill. (We still cannot say past calls *caused* any improvement.)""")

# ---------------- STEP 7
nb.md("""## STEP 7 — Three hypotheses (business explanation first)

| # | Theme | Business explanation | Proposed features (point-in-time at T) | Expected sign | Confounders / alternative explanations |
|---|---|---|---|---|---|
| **H1** | Route / workload | A crowded route that leaves late leaves **less time per stop** to reach the promise deadline, so late stops slip past it. | `planned_stops`, `dep_delay_min`, `slack_after_delay_min` (deadline − planned arrival − departure delay) | more stops / more delay / less slack → **more misses** | Premium tiers get tighter deadlines (slack is partly a tier effect); bigger routes may sit in harder depots |
| **H2** | Delivery location / physical parcel | Restricted buildings, poorly geocoded addresses and awkward zones cause **failed or slow handovers**. | `building_access_type`, `geo_quality_score`, `zone_access_score`, parcel weight / fragile flag | restricted access / low geo quality → **more misses** | Access type correlates with recipient type and zone; poor geocode may also mean a later stop number |
| **H3** | Dispatch-time conditions | High forecast traffic and heavy rain **slow the whole route**; only the forecast **issued by T** is known. | `fc_traffic_index`, `fc_rain_mm` (latest forecast issued ≤ T) | higher traffic / rain → **more misses** | Season (monsoon months) drives rain *and* demand; later forecast revisions and incidents are **future information** and must not be used |""")

# ---------------- STEP 8
nb.md("""## STEP 8 — Convert each hypothesis into point-in-time features and test it
For every hypothesis: choose input tables → apply the **as-of-T filter** → aggregate to the consignment → compare future outcome across **cohorts** → run a statistical test and report an **effect size** next to the p-value.""")

nb.step("Hypothesis 1 features (route / workload)",
"Turn 'crowded and late' into numbers known at departure.",
"`spine` (dispatch_runs, dispatch_stops, consignments).",
"New columns `dep_delay_min`, `slack_at_plan_min`, `slack_after_delay_min`.",
"""T = spine['actual_departure_at']
spine['dep_delay_min'] = (T - spine['planned_departure_at']).dt.total_seconds()/60
spine['slack_at_plan_min'] = (spine['promise_deadline_at'] - spine['planned_arrival_at']).dt.total_seconds()/60
spine['slack_after_delay_min'] = spine['slack_at_plan_min'] - spine['dep_delay_min'].clip(lower=0)
display(spine[['consignment_id','planned_stops','dep_delay_min','slack_at_plan_min','slack_after_delay_min','missed_promise']].head(5).round(1))""")

nb.step("Hypothesis 1 cohorts, Chi-square and ANOVA",
"Cohort tables show effect size in plain business language; tests show whether it is more than noise.",
"Training-period rows only (before 2026-04-01) so the test months are never used to design features.",
"Cohort miss rates, Figure 8, Cramér's V (categorical) and Cohen's d (continuous).",
"""hyp_results = []
dev_eda = spine[spine['dispatch_date'] < '2026-04-01'].copy()
dev_eda['stops_bucket'] = pd.cut(dev_eda['planned_stops'], [0,8,11,14,40], labels=['<=8','9-11','12-14','15+'])
dev_eda['delay_bucket'] = pd.qcut(dev_eda['dep_delay_min'], 5, duplicates='drop')
dev_eda['slack_bucket'] = pd.qcut(dev_eda['slack_after_delay_min'], 5, duplicates='drop')

fig, axes = plt.subplots(1,3, figsize=(14,3.6))
for ax, (col, title) in zip(axes, [('stops_bucket','Planned stops on route'),('delay_bucket','Departure delay (min)'),('slack_bucket','Slack after delay (min)')]):
    table = dev_eda.groupby(col, observed=True).agg(n=('missed_promise','size'), miss_rate=('missed_promise','mean'))
    display(table.round(3))
    ax.bar([str(i) for i in table.index], table['miss_rate'], color='#2E6F9E'); ax.set_title(title); ax.set_ylabel('miss rate'); ax.tick_params(axis='x', rotation=30)
fig.suptitle('Figure 8 — H1 route / workload cohorts'); plt.tight_layout(); plt.savefig(FIG_DIR/'hyp1_workload.png', dpi=120); plt.show()

# categorical association: stops bucket vs missed
ct = pd.crosstab(dev_eda['stops_bucket'], dev_eda['missed_promise'])
chi2_val, p_val, dof, exp = chi2_contingency(ct)
cramers_v = np.sqrt(chi2_val/(ct.values.sum()*(min(ct.shape)-1)))
print('H1 Chi-square (stops bucket vs missed): chi2 = %.1f, p = %.2e, Cramers V = %.3f' % (chi2_val, p_val, cramers_v))
hyp_results.append({'hypothesis':'H1','test':'Chi-square stops_bucket x missed','statistic':round(chi2_val,1),'p_value':float(p_val),'effect_size':round(cramers_v,3),'effect_name':"Cramer's V"})
# continuous comparison: slack_after_delay for missed vs not missed
g1 = dev_eda.loc[dev_eda['missed_promise']==1,'slack_after_delay_min']; g0 = dev_eda.loc[dev_eda['missed_promise']==0,'slack_after_delay_min']
f_stat, p_val = f_oneway(g1, g0); pooled = np.sqrt((g1.var()+g0.var())/2); d = (g1.mean()-g0.mean())/pooled
print('H1 ANOVA (slack_after_delay by outcome): F = %.0f, p = %.2e, Cohen d = %.2f (missed mean %.0f min vs on-time mean %.0f min)' % (f_stat, p_val, d, g1.mean(), g0.mean()))
hyp_results.append({'hypothesis':'H1','test':'ANOVA slack_after_delay x missed','statistic':round(f_stat,0),'p_value':float(p_val),'effect_size':round(d,2),'effect_name':"Cohen's d"})""")

nb.md("""**H1 reading:** miss rate rises steadily with route size and departure delay and falls sharply as slack grows — the strongest signal in the data. **Caveat:** premium tiers have tighter deadlines, so slack partly re-encodes service tier; we keep both and let the model separate them. Association, not causation.""")

nb.step("Hypothesis 2 features (parcel and location)",
"Physical parcel facts are aggregated to the consignment **before** joining, otherwise a 2-parcel consignment would be duplicated.",
"`parcels` (66,276 rows) -> consignment grain; `dispatch_stops`; `zones`.",
"`parcel_agg` has exactly one row per consignment and is merged `one_to_one`.",
"""parcel_agg = parcels.groupby('consignment_id').agg(n_parcels=('parcel_id','count'), total_weight_kg=('weight_kg','sum'),
                                                   weight_missing_parcels=('weight_kg', lambda s: int(s.isna().sum())),
                                                   any_fragile=('fragile_flag','max'), total_volume_litres=('volume_litres','sum'),
                                                   total_declared_value_inr=('declared_value_inr','sum')).reset_index()
print('parcel_agg rows:', len(parcel_agg), '= consignments:', len(consignments))
spine = spine.merge(parcel_agg, on='consignment_id', how='left', validate='one_to_one')
assert len(spine) == len(consignments)
spine.loc[spine['weight_missing_parcels']==spine['n_parcels'], 'total_weight_kg'] = np.nan   # sum of all-NaN would be 0; keep it missing
display(spine[['consignment_id','n_parcels','total_weight_kg','weight_missing_parcels','any_fragile','building_access_type','geo_quality_score','typical_access_score']].head(5))""")

nb.step("Hypothesis 2 cohorts, Chi-square and Mann-Whitney",
"Access type is categorical (Chi-square); geocode quality is continuous and skewed (Mann-Whitney).",
"Training-period rows.",
"Cohort tables, Figure 9, effect sizes (Cramér's V and probability of superiority).",
"""dev_eda = spine[spine['dispatch_date'] < '2026-04-01'].copy()
dev_eda['access_filled'] = dev_eda['building_access_type'].fillna('Unknown')
dev_eda['geo_bucket'] = pd.qcut(dev_eda['geo_quality_score'], 5, duplicates='drop')
dev_eda['zone_access_bucket'] = pd.qcut(dev_eda['typical_access_score'], 4, duplicates='drop')

fig, axes = plt.subplots(1,3, figsize=(14,3.6))
for ax, (col, title) in zip(axes, [('access_filled','Building access type'),('geo_bucket','Geocode quality score'),('zone_access_bucket','Zone access score')]):
    table = dev_eda.groupby(col, observed=True).agg(n=('missed_promise','size'), miss_rate=('missed_promise','mean'))
    display(table.round(3))
    ax.bar([str(i) for i in table.index], table['miss_rate'], color='#E07B39'); ax.set_title(title); ax.set_ylabel('miss rate'); ax.tick_params(axis='x', rotation=30)
fig.suptitle('Figure 9 — H2 delivery location / parcel cohorts'); plt.tight_layout(); plt.savefig(FIG_DIR/'hyp2_location.png', dpi=120); plt.show()

ct = pd.crosstab(dev_eda['access_filled'], dev_eda['missed_promise'])
chi2_val, p_val, dof, exp = chi2_contingency(ct)
cramers_v = np.sqrt(chi2_val/(ct.values.sum()*(min(ct.shape)-1)))
print('H2 Chi-square (access type vs missed): chi2 = %.1f, p = %.2e, Cramers V = %.3f' % (chi2_val, p_val, cramers_v))
hyp_results.append({'hypothesis':'H2','test':'Chi-square access_type x missed','statistic':round(chi2_val,1),'p_value':float(p_val),'effect_size':round(cramers_v,3),'effect_name':"Cramer's V"})
g1 = dev_eda.loc[dev_eda['missed_promise']==1,'geo_quality_score']; g0 = dev_eda.loc[dev_eda['missed_promise']==0,'geo_quality_score']
u_stat, p_val = mannwhitneyu(g1, g0); prob_sup = u_stat/(len(g1)*len(g0))
print('H2 Mann-Whitney (geo quality, missed vs on-time): p = %.2e, P(missed score > on-time score) = %.3f (0.5 = no effect)' % (p_val, prob_sup))
hyp_results.append({'hypothesis':'H2','test':'Mann-Whitney geo_quality x missed','statistic':round(float(u_stat),0),'p_value':float(p_val),'effect_size':round(prob_sup,3),'effect_name':'prob. of superiority'})""")

nb.md("""**H2 reading:** *Restricted access* stands out (≈ 34 % miss vs ≈ 24 % for Easy buildings) and the lowest geocode-quality quintile misses more, but the effects are **small** compared with H1. Parcel weight and the fragile flag add only a little. Likely confounder: restricted buildings are more common for certain recipient types / zones.""")

nb.step("Hypothesis 3 features (forecast as-of departure) and the leakage trap",
"A route can have 1 or 2 forecast revisions. Only a forecast **issued at or before T** was visible to the controller.",
"`forecast_updates` (5,116 rows) joined to `dispatch_runs`.",
"As-of forecast per route; plus how often a later revision would have leaked future information.",
"""fc = forecast_updates.merge(dispatch_runs[['route_id','actual_departure_at']], on='route_id', how='left', validate='many_to_one')
fc['issued_by_departure'] = fc['forecast_issued_at'] <= fc['actual_departure_at']
print('Forecast rows issued AFTER departure (must be excluded):', int((~fc['issued_by_departure']).sum()), 'of', len(fc))

fc_ok = fc[fc['issued_by_departure']].sort_values('forecast_issued_at')
fc_asof = fc_ok.groupby('route_id').agg(fc_rain_mm=('forecast_rain_mm','last'), fc_traffic_index=('forecast_traffic_index','last'),
                                        fc_wind_kph=('forecast_wind_kph','last'), fc_visibility_km=('forecast_visibility_km','last'),
                                        fc_last_issued_at=('forecast_issued_at','last'), fc_n_revisions_before_dep=('forecast_id','count')).reset_index()
# the WRONG way: simply keep the latest forecast of each route, even if issued after departure
fc_wrong = fc.sort_values('forecast_issued_at').groupby('route_id').agg(wrong_traffic=('forecast_traffic_index','last')).reset_index()
cmp = fc_asof.merge(fc_wrong, on='route_id')
print('Routes where the naive "latest forecast" differs from the as-of-T forecast:', int((cmp['fc_traffic_index']!=cmp['wrong_traffic']).sum()), 'of', len(cmp))
spine = spine.merge(fc_asof, on='route_id', how='left', validate='many_to_one')
spine['fc_age_min'] = (spine['actual_departure_at'] - spine['fc_last_issued_at']).dt.total_seconds()/60
assert (spine['fc_last_issued_at'] <= spine['actual_departure_at']).all(), 'forecast leakage!'
print('Routes missing an as-of forecast:', int(spine['fc_traffic_index'].isna().sum()))""")

nb.step("Hypothesis 3 cohorts and tests",
"Check whether forecast traffic / rain at dispatch relates to missed promises.",
"Training-period rows.",
"Cohort tables, Figure 10, ANOVA and Chi-square with effect sizes.",
"""dev_eda = spine[spine['dispatch_date'] < '2026-04-01'].copy()
dev_eda['traffic_bucket'] = pd.qcut(dev_eda['fc_traffic_index'], 4, duplicates='drop')
dev_eda['rain_bucket'] = pd.cut(dev_eda['fc_rain_mm'], [-0.01,1,4,10,200], labels=['<=1 mm','1-4 mm','4-10 mm','>10 mm'])
fig, axes = plt.subplots(1,2, figsize=(10,3.6))
for ax, (col, title) in zip(axes, [('traffic_bucket','Forecast traffic index'),('rain_bucket','Forecast rain')]):
    table = dev_eda.groupby(col, observed=True).agg(n=('missed_promise','size'), miss_rate=('missed_promise','mean'))
    display(table.round(3))
    ax.bar([str(i) for i in table.index], table['miss_rate'], color='#5B8C5A'); ax.set_title(title); ax.set_ylabel('miss rate'); ax.tick_params(axis='x', rotation=20)
fig.suptitle('Figure 10 — H3 dispatch-time environment cohorts'); plt.tight_layout(); plt.savefig(FIG_DIR/'hyp3_environment.png', dpi=120); plt.show()

g1 = dev_eda.loc[dev_eda['missed_promise']==1,'fc_traffic_index']; g0 = dev_eda.loc[dev_eda['missed_promise']==0,'fc_traffic_index']
f_stat, p_val = f_oneway(g1, g0); d = (g1.mean()-g0.mean())/np.sqrt((g1.var()+g0.var())/2)
print('H3 ANOVA (forecast traffic by outcome): F = %.0f, p = %.2e, Cohen d = %.2f' % (f_stat, p_val, d))
hyp_results.append({'hypothesis':'H3','test':'ANOVA fc_traffic x missed','statistic':round(f_stat,0),'p_value':float(p_val),'effect_size':round(d,2),'effect_name':"Cohen's d"})
ct = pd.crosstab(dev_eda['rain_bucket'], dev_eda['missed_promise']); chi2_val, p_val, dof, exp = chi2_contingency(ct)
cramers_v = np.sqrt(chi2_val/(ct.values.sum()*(min(ct.shape)-1)))
print('H3 Chi-square (rain bucket vs missed): chi2 = %.1f, p = %.2e, Cramers V = %.3f' % (chi2_val, p_val, cramers_v))
hyp_results.append({'hypothesis':'H3','test':'Chi-square rain_bucket x missed','statistic':round(chi2_val,1),'p_value':float(p_val),'effect_size':round(cramers_v,3),'effect_name':"Cramer's V"})
hyp_table = pd.DataFrame(hyp_results); display(hyp_table)
hyp_table.to_csv(project/'reports'/'hypothesis_tests.csv', index=False)
key_results['hypothesis_tests'] = hyp_results""")

nb.md("""**What we conclude (and what we do not):** A small p-value only says the pattern is unlikely to be noise; with ~ 40,000 rows nearly everything is "significant". We therefore lean on **effect sizes and cohort gaps**: H1 (slack / delay) is large, H3 (traffic, heavy rain) is moderate, H2 (access / geocode) is small-to-moderate. Rows from the same route and driver are **not independent**, so pooled p-values are exploratory; none of this proves causation. **Route incidents were deliberately not used**: every incident in the data happens *after* departure.""")

# ---------------- STEP 9
nb.md("""## STEP 9 — Generalise to a full leakage-safe feature matrix
We add the remaining features source by source. Every feature has: **definition, availability time and missing-value treatment** (saved to `docs/FEATURE_DICTIONARY.csv`). Imputation is *not* done here — it is learned on training data only in Notebook 01.""")

nb.step("Consignment, stop and route timing features",
"Time differences between booking, verification, loading, planning and departure are strong, cheap signals.",
"`spine` (consignments, dispatch_stops, dispatch_runs).",
"New timing and position features; no future column used.",
"""T = spine['actual_departure_at']
spine['hours_booking_to_departure'] = (T - spine['booking_at']).dt.total_seconds()/3600
spine['hours_to_deadline_at_departure'] = (spine['promise_deadline_at'] - T).dt.total_seconds()/3600
spine['contact_verified'] = spine['contact_verified_at'].notna().astype(int)
spine['mins_verified_before_departure'] = (T - spine['contact_verified_at']).dt.total_seconds()/60      # NaN when never verified
spine['stop_position_ratio'] = spine['planned_stop_number'] / spine['planned_stops']
spine['planned_eta_min_from_departure'] = (spine['planned_arrival_at'] - T).dt.total_seconds()/60
spine['has_instructions'] = spine['delivery_instructions'].notna().astype(int)
spine['call_before_arrival'] = (spine['delivery_instructions']=='Call before arrival').astype(int)
spine['plan_age_hours'] = (T - spine['plan_created_at']).dt.total_seconds()/3600
spine['load_window_min'] = (T - spine['loading_started_at']).dt.total_seconds()/60
spine['dep_hour'] = T.dt.hour
spine['dep_dow'] = T.dt.dayofweek
spine['planned_min_per_stop'] = spine['planned_duration_minutes'] / spine['planned_stops']
spine['planned_km_per_stop'] = spine['planned_distance_km'] / spine['planned_stops']
assert (spine['booking_at'] <= T).all() and (spine['plan_created_at'] <= T).all() and (spine['loading_started_at'] <= T).all()
assert (spine['contact_verified_at'].dropna() <= T[spine['contact_verified_at'].notna()]).all()
print('Timing assertions passed (booking / plan / loading / verification all <= T)')
display(spine[['hours_booking_to_departure','hours_to_deadline_at_departure','mins_verified_before_departure','plan_age_hours','load_window_min','planned_min_per_stop']].describe().round(1))""")

nb.step("Driver and vehicle features, route load ratio",
"Driver experience and vehicle size / age change how fast a route runs; load ratio = how full the vehicle is.",
"`drivers`, `vehicles` merged many-to-one; `parcel_agg`.",
"Tenure, vehicle age, capacity and route-level load ratio.",
"""drivers_r = drivers.rename(columns={'home_depot_id':'driver_home_depot_id'})
vehicles_r = vehicles.rename(columns={'home_depot_id':'vehicle_home_depot_id'})
spine = spine.merge(drivers_r, on='driver_id', how='left', validate='many_to_one')
spine = spine.merge(vehicles_r, on='vehicle_id', how='left', validate='many_to_one')
assert len(spine) == len(consignments)
T = spine['actual_departure_at']
spine['driver_tenure_days'] = (T - spine['joined_on']).dt.days
spine['vehicle_age_days'] = (T - spine['commissioned_on']).dt.days
route_load = spine.groupby('route_id').agg(route_n_consignments=('consignment_id','count'), route_n_parcels=('n_parcels','sum'),
                                           route_weight_kg=('total_weight_kg','sum')).reset_index()
spine = spine.merge(route_load, on='route_id', how='left', validate='many_to_one')
spine['route_load_ratio'] = spine['route_weight_kg'] / spine['rated_capacity_kg']
display(spine[['driver_tenure_days','training_band','contract_type','vehicle_type','vehicle_age_days','rated_capacity_kg','route_n_parcels','route_weight_kg','route_load_ratio']].describe(include='all').round(2).T.head(12))""")

nb.step("Scan features: only scans recorded at or before departure",
"The scan table contains future events (delivered / returned). We keep only `scan_at <= T` and de-duplicated scans.",
"`scan_view` (de-duplicated scans + parcel + route departure).",
"Dwell / sorting / loading minutes (and two scan columns we test and then discard as constant / redundant); assertion that no scan after T is used.",
"""pre = scan_view[scan_view['scan_at'] <= scan_view['actual_departure_at']].copy()
assert (pre['scan_at'] <= pre['actual_departure_at']).all()
print('Scans kept (<= T):', len(pre), 'of', len(scan_view), '| dropped future scans:', len(scan_view)-len(pre))
first_depot = pre[pre['scan_type']=='AT_DEPOT'].groupby('consignment_id')['scan_at'].min().rename('first_depot_scan_at')
last_sorted = pre[pre['scan_type']=='SORTED'].groupby('consignment_id')['scan_at'].max().rename('last_sorted_scan_at')
last_loaded = pre[pre['scan_type']=='LOADED'].groupby('consignment_id')['scan_at'].max().rename('last_loaded_scan_at')
n_loaded = pre[pre['scan_type']=='LOADED'].groupby('consignment_id')['parcel_id'].nunique().rename('n_parcels_loaded')
n_pre = pre.groupby('consignment_id').size().rename('n_pre_dispatch_scans')
scan_feat = pd.concat([first_depot, last_sorted, last_loaded, n_loaded, n_pre], axis=1).reset_index()
spine = spine.merge(scan_feat, on='consignment_id', how='left', validate='one_to_one')
T = spine['actual_departure_at']
spine['mins_depot_scan_to_departure'] = (T - spine['first_depot_scan_at']).dt.total_seconds()/60
spine['mins_sorted_to_departure'] = (T - spine['last_sorted_scan_at']).dt.total_seconds()/60
spine['mins_loaded_to_departure'] = (T - spine['last_loaded_scan_at']).dt.total_seconds()/60
spine['all_parcels_loaded'] = (spine['n_parcels_loaded'] == spine['n_parcels']).astype(int)
display(spine[['mins_depot_scan_to_departure','mins_sorted_to_departure','mins_loaded_to_departure']].describe().round(1))
print('all_parcels_loaded takes values', sorted(spine['all_parcels_loaded'].unique()), '-> constant, so it is NOT kept as a feature')
print('n_pre_dispatch_scans is just 4 x n_parcels (corr = %.2f) -> redundant, NOT kept' % spine[['n_pre_dispatch_scans','n_parcels']].corr().iloc[0,1])""")

nb.step("Maintenance features filtered by service completion time",
"Maintenance rows can be dated AFTER the dispatch; only jobs with `service_completed_at <= T` were known.",
"`maintenance_events` joined to routes by vehicle.",
"Days since last service, services and cost in the last 90 days; count of future jobs excluded.",
"""m = dispatch_runs[['route_id','vehicle_id','actual_departure_at']].merge(maintenance_events, on='vehicle_id', how='left')   # one route -> many jobs
print('Route x job pairs:', len(m), '| jobs completed AFTER the route departed (excluded):', int((m['service_completed_at'] > m['actual_departure_at']).sum()))
m_ok = m[m['service_completed_at'] <= m['actual_departure_at']].copy()
last_service = m_ok.groupby('route_id')['service_completed_at'].max().rename('last_service_at')
m90 = m_ok[m_ok['service_completed_at'] >= m_ok['actual_departure_at'] - pd.Timedelta(days=90)]
m90_agg = m90.groupby('route_id').agg(services_last_90d=('maintenance_id','count'), maint_cost_last_90d=('workshop_cost_inr','sum'))
route_maint = dispatch_runs[['route_id','actual_departure_at']].merge(last_service, on='route_id', how='left').merge(m90_agg, on='route_id', how='left')
route_maint['days_since_last_service'] = (route_maint['actual_departure_at'] - route_maint['last_service_at']).dt.total_seconds()/86400
route_maint[['services_last_90d','maint_cost_last_90d']] = route_maint[['services_last_90d','maint_cost_last_90d']].fillna(0)   # no job in window = 0
assert (route_maint['last_service_at'].dropna() <= route_maint.loc[route_maint['last_service_at'].notna(),'actual_departure_at']).all()
spine = spine.merge(route_maint[['route_id','days_since_last_service','services_last_90d','maint_cost_last_90d']], on='route_id', how='left', validate='many_to_one')
print('Routes with no completed service before departure (NaN days_since_last_service):', int(route_maint['days_since_last_service'].isna().sum()))
display(spine[['days_since_last_service','services_last_90d','maint_cost_last_90d']].describe().round(1))""")

nb.step("Resolved-outcome history: driver, zone and depot miss rates (point-in-time)",
"Past performance helps, but an outcome only counts once it was **resolved** (`case_closed_at`) strictly before T. Using the route's departure date instead would leak unresolved outcomes.",
"`spine` outcomes (`case_closed_at`, `missed_promise`) for earlier consignments.",
"Six history features, plus a brute-force check on a random sample and a look at the leak size.",
"""spine = spine.sort_values('consignment_id').reset_index(drop=True)
hist = spine[['consignment_id','driver_id','recipient_zone_id','depot_id','case_closed_at','missed_promise']].sort_values('case_closed_at').reset_index(drop=True)
T_all = spine['actual_departure_at'].to_numpy(dtype='datetime64[ns]')
history_rules = [('driver','driver_id',60), ('zone','recipient_zone_id',60), ('depot','depot_id',30)]
for name, key, days in history_rules:
    n_out = np.zeros(len(spine)); miss_out = np.zeros(len(spine))
    for k, idx in spine.groupby(key).indices.items():
        h = hist[hist[key]==k]
        closed = h['case_closed_at'].to_numpy(dtype='datetime64[ns]')
        cum_miss = np.concatenate([[0], np.cumsum(h['missed_promise'].values)])
        T_k = T_all[idx]
        hi = np.searchsorted(closed, T_k, side='left')                                   # closed strictly before T
        lo = np.searchsorted(closed, T_k - np.timedelta64(days,'D'), side='left')         # and within the window
        n_out[idx] = hi - lo; miss_out[idx] = cum_miss[hi] - cum_miss[lo]
    spine[name + '_resolved_' + str(days) + 'd'] = n_out
    spine[name + '_miss_rate_' + str(days) + 'd'] = np.where(n_out >= 5, miss_out/np.maximum(n_out,1), np.nan)   # too few -> NaN

# brute-force verification on a random sample (slow but obviously correct)
check_idx = spine.sample(200, random_state=1).index
ok = 0
for i in check_idx:
    r = spine.loc[i]
    past = hist[(hist['driver_id']==r['driver_id']) & (hist['case_closed_at'] < r['actual_departure_at']) & (hist['case_closed_at'] >= r['actual_departure_at']-pd.Timedelta(days=60))]
    ok += int(len(past) == r['driver_resolved_60d'])
print('Brute-force check, driver_resolved_60d matches for', ok, 'of 200 sampled rows')
# how big would the leak be if we used route departure time instead of resolution time?
lag_h = (spine['case_closed_at'] - spine['actual_departure_at']).dt.total_seconds()/3600
print('Hours between a route departing and its outcome being resolved: median %.1f, 90th pct %.1f, max %.1f' % (lag_h.median(), lag_h.quantile(.9), lag_h.max()))
print('Share of outcomes still UNRESOLVED 24h after departure:', round((lag_h>24).mean(),4))
display(spine[['driver_resolved_60d','driver_miss_rate_60d','zone_resolved_60d','zone_miss_rate_60d','depot_resolved_30d','depot_miss_rate_30d']].describe().round(3))""")

nb.md("""### Feature dictionary
Every feature below is created in this notebook, with its **definition, the moment it becomes known, and how missing values are handled** (the imputation values are learned in Notebook 01 on training data only).""")

nb.step("Write the feature dictionary and check source coverage",
"The assignment demands >= 15 features from >= 5 distinct sources, each documented.",
"The list of engineered columns above.",
"`docs/FEATURE_DICTIONARY.csv` and a count of features per source table.",
"""FD = [
 # (feature, group, source tables, definition, available at, missing treatment)
 ('service_tier','Booking','consignments','Purchased delivery tier (Standard / Priority / Same-day)','Booking time','None missing'),
 ('recipient_type','Booking','consignments','Home / Office / Shop','Booking time','None missing'),
 ('hours_booking_to_departure','Booking','consignments, dispatch_runs','Hours from booking to vehicle departure','Departure T','None missing'),
 ('hours_to_deadline_at_departure','Booking','consignments, dispatch_runs','Hours left from T to promise_deadline_at','Departure T','None missing'),
 ('contact_verified','Booking','consignments','1 if recipient contact was verified before dispatch','Verification time <= T','None (flag itself)'),
 ('mins_verified_before_departure','Booking','consignments, dispatch_runs','Minutes between contact verification and T','Verification time <= T','Missing when never verified -> median + missing flag (train-fitted)'),
 ('planned_stop_number','Stop','dispatch_stops','Position of stop on the manifest','Plan creation','None missing'),
 ('stop_position_ratio','Stop','dispatch_stops, dispatch_runs','planned_stop_number / planned_stops','Plan creation','None missing'),
 ('planned_service_minutes','Stop','dispatch_stops','Allowed minutes at this stop','Plan creation','None missing'),
 ('planned_eta_min_from_departure','Stop','dispatch_stops, dispatch_runs','Minutes from T to planned arrival','Departure T','None missing'),
 ('slack_at_plan_min','Stop','dispatch_stops, consignments','Promise deadline minus planned arrival (minutes)','Plan creation','None missing'),
 ('slack_after_delay_min','Stop','dispatch_stops, consignments, dispatch_runs','Slack minus departure delay (delay only counts if positive)','Departure T','None missing'),
 ('geo_quality_score','Stop','dispatch_stops','Pre-dispatch address / geocode quality (0-100)','Before leaving depot','None missing'),
 ('building_access_type','Stop','dispatch_stops','Easy / Apartment security / Commercial reception / Restricted access','Before leaving depot','~2.5% missing -> category Unknown + missing flag'),
 ('has_instructions','Stop','dispatch_stops','1 if delivery instructions exist','Before leaving depot','None (flag itself)'),
 ('call_before_arrival','Stop','dispatch_stops','1 if instruction = Call before arrival','Before leaving depot','None (flag itself)'),
 ('planned_stops','Route','dispatch_runs','Stops on the route plan','Plan creation','None missing'),
 ('planned_distance_km','Route','dispatch_runs','Planned road distance','Plan creation','None missing'),
 ('planned_duration_minutes','Route','dispatch_runs','Planned elapsed minutes','Plan creation','None missing'),
 ('routing_strategy','Route','dispatch_runs','Optimized / Zone cluster / Fixed route','Plan creation','None missing'),
 ('dep_delay_min','Route','dispatch_runs','Actual minus planned departure (minutes)','Departure T','None missing'),
 ('plan_age_hours','Route','dispatch_runs','Hours between plan creation and T','Departure T','None missing'),
 ('load_window_min','Route','dispatch_runs','Minutes between loading start and T','Departure T','None missing'),
 ('dep_hour','Route','dispatch_runs','Hour of day of departure','Departure T','None missing'),
 ('dep_dow','Route','dispatch_runs','Day of week of departure (0=Mon)','Departure T','None missing'),
 ('planned_min_per_stop','Route','dispatch_runs','planned_duration_minutes / planned_stops','Plan creation','None missing'),
 ('planned_km_per_stop','Route','dispatch_runs','planned_distance_km / planned_stops','Plan creation','None missing'),
 ('n_parcels','Parcel','parcels','Number of physical parcels in the consignment','Before dispatch','None missing'),
 ('total_weight_kg','Parcel','parcels','Sum of measured parcel weights','Before dispatch','~1.3% missing -> train median + missing flag'),
 ('any_fragile','Parcel','parcels','1 if any parcel is fragile','Before dispatch','None missing'),
 ('total_volume_litres','Parcel','parcels','Sum of parcel volumes','Before dispatch','None missing'),
 ('total_declared_value_inr','Parcel','parcels','Sum of declared values (INR)','Before dispatch','None missing'),
 ('route_n_consignments','Route load','consignments','Consignments on the same route','Plan creation','None missing'),
 ('route_n_parcels','Route load','parcels','Parcels on the same route','Plan creation','None missing'),
 ('route_weight_kg','Route load','parcels','Total parcel weight on the route','Plan creation','Missing weights ignored in the sum'),
 ('route_load_ratio','Route load','parcels, vehicles','Route weight / vehicle rated capacity','Plan creation','None missing'),
 ('mins_depot_scan_to_departure','Scans','scan_events','Minutes from first AT_DEPOT scan to T (scans <= T only)','Scan time <= T','None missing'),
 ('mins_sorted_to_departure','Scans','scan_events','Minutes from last SORTED scan to T','Scan time <= T','None missing'),
 ('mins_loaded_to_departure','Scans','scan_events','Minutes from last LOADED scan to T','Scan time <= T','None missing'),
 ('fc_rain_mm','Forecast','forecast_updates','Forecast rain (mm), latest revision issued <= T','Issue time <= T','None missing'),
 ('fc_traffic_index','Forecast','forecast_updates','Forecast congestion 0-1, latest revision issued <= T','Issue time <= T','None missing'),
 ('fc_wind_kph','Forecast','forecast_updates','Forecast wind speed','Issue time <= T','None missing'),
 ('fc_visibility_km','Forecast','forecast_updates','Forecast visibility','Issue time <= T','None missing'),
 ('fc_age_min','Forecast','forecast_updates','Minutes between forecast issue and T','Issue time <= T','None missing'),
 ('fc_n_revisions_before_dep','Forecast','forecast_updates','Number of forecast revisions issued <= T','Issue time <= T','None missing'),
 ('driver_tenure_days','Driver','drivers','Days from joining to T','Departure T','None missing'),
 ('training_band','Driver','drivers','Basic / Intermediate / Advanced','Static','None missing'),
 ('contract_type','Driver','drivers','Full-time / Partner','Static','None missing'),
 ('vehicle_type','Vehicle','vehicles','Mini-van / Light truck / Two-wheeler','Static','None missing'),
 ('vehicle_age_days','Vehicle','vehicles','Days from commissioning to T','Departure T','None missing'),
 ('rated_capacity_kg','Vehicle','vehicles','Rated weight capacity','Static','None missing'),
 ('fuel_type','Vehicle','vehicles','Diesel / Petrol / Electric','Static','None missing'),
 ('days_since_last_service','Maintenance','maintenance_events','Days since last completed service <= T','Completion time <= T','Missing if none yet -> median + missing flag'),
 ('services_last_90d','Maintenance','maintenance_events','Jobs completed in the 90 days before T','Completion time <= T','0 when none (true zero)'),
 ('maint_cost_last_90d','Maintenance','maintenance_events','Workshop cost (INR) of those jobs','Completion time <= T','0 when none (true zero)'),
 ('zone_type','Zone','zones','Dense Urban / Industrial / Mixed Residential / Suburban','Static','None missing'),
 ('typical_access_score','Zone','zones','Long-term access convenience score','Static','None missing'),
 ('avg_road_distance_km','Zone','zones','Typical road distance depot -> zone','Static','None missing'),
 ('depot_id','Depot','depots','Starting depot (category)','Static','None missing'),
 ('dock_capacity','Depot','depots','Dock-handling capacity units','Static','None missing'),
 ('driver_resolved_60d','History','delivery_outcomes, dispatch_runs','Driver consignments RESOLVED (case closed) < T in last 60 d','Case-closed time < T','0 when none'),
 ('driver_miss_rate_60d','History','delivery_outcomes, dispatch_runs','Missed-promise share of those resolved','Case-closed time < T','NaN if < 5 resolved -> median + missing flag'),
 ('zone_resolved_60d','History','delivery_outcomes, consignments','Zone consignments resolved < T in last 60 d','Case-closed time < T','0 when none'),
 ('zone_miss_rate_60d','History','delivery_outcomes, consignments','Missed-promise share of those resolved','Case-closed time < T','NaN if < 5 resolved -> median + missing flag'),
 ('depot_resolved_30d','History','delivery_outcomes, dispatch_runs','Depot consignments resolved < T in last 30 d','Case-closed time < T','0 when none'),
 ('depot_miss_rate_30d','History','delivery_outcomes, dispatch_runs','Missed-promise share of those resolved','Case-closed time < T','NaN if < 5 resolved -> median + missing flag'),
]
feature_dictionary = pd.DataFrame(FD, columns=['feature','group','source_tables','definition','available_at','missing_value_treatment'])
feature_dictionary = feature_dictionary.rename(columns={'feature':'feature_name'})
feature_columns = feature_dictionary['feature_name'].tolist()
assert set(feature_columns) <= set(spine.columns), set(feature_columns) - set(spine.columns)
assert len(feature_columns) == len(set(feature_columns))
src_set = set()
for s in feature_dictionary['source_tables']:
    for part in s.split(','):
        src_set.add(part.strip())
print('Features:', len(feature_columns), '| distinct source tables used:', len(src_set))
print(sorted(src_set))
print('NOT used (post-dispatch evidence): delivery_attempts, route_incidents, post-departure scans, later forecast revisions, outcome fields except resolved history')
feature_dictionary['dtype'] = [('categorical' if spine[c].dtype == object or str(spine[c].dtype).startswith('str') else 'numeric') for c in feature_columns]
feature_dictionary.to_csv(project/'docs'/'FEATURE_DICTIONARY.csv', index=False)
display(feature_dictionary.groupby('group').size().to_frame('n_features'))
key_results['n_features'] = len(feature_columns); key_results['n_sources'] = len(src_set)""")

nb.step("Final model table, integrity checks and export",
"One row per consignment with a valid target, no duplicate identifiers and no future information.",
"`spine` + `feature_columns`.",
"`data/processed/consignment_dispatch_training.csv` and printed validation results.",
"""WARMUP_END = pd.Timestamp('2025-03-01')      # Jan-Feb 2025 only warm up the 30/60-day history windows
TEST_START = pd.Timestamp('2026-04-01')      # chronological holdout: dispatches from 1 Apr 2026
id_cols = ['consignment_id','route_id','dispatch_date','actual_departure_at']
target_cols = ['missed_promise','not_delivered','delivered_late']
model_data = spine[spine['dispatch_date'] >= WARMUP_END][id_cols + feature_columns + target_cols].copy()
model_data['dataset_split'] = np.where(model_data['dispatch_date'] < TEST_START, 'train', 'holdout')
model_data = model_data.sort_values(['dispatch_date','route_id','consignment_id']).reset_index(drop=True)

assert model_data['consignment_id'].is_unique, 'duplicate consignment ids'
assert model_data['missed_promise'].isin([0,1]).all()
assert len(feature_columns) >= 15 and key_results['n_sources'] >= 5
assert model_data['actual_departure_at'].notna().all()
print('Final shape:', model_data.shape)
display(model_data.groupby('dataset_split').agg(rows=('missed_promise','size'), miss_rate=('missed_promise','mean'),
        first_day=('dispatch_date','min'), last_day=('dispatch_date','max')).round(3))
print('Missing values per feature (only features with nulls):')
nulls = model_data[feature_columns].isna().sum(); display(nulls[nulls>0].to_frame('missing_count'))
model_data['dispatch_date'] = model_data['dispatch_date'].dt.strftime('%Y-%m-%d')
model_data.to_csv(project/'data'/'processed'/'consignment_dispatch_training.csv', index=False)
key_results['final_rows'] = int(len(model_data)); key_results['final_columns'] = int(model_data.shape[1])
with open(project/'reports'/'key_results.json','w') as f:
    json.dump(key_results, f, indent=2, default=str)
print('Saved data/processed/consignment_dispatch_training.csv and reports/key_results.json')""")

nb.md("""## What we accomplished — and what comes next
We started from the **business decision** (15 interventions a day at departure), chose the **consignment** as the prediction unit, defined **missed_promise**, quantified today's rules, traced two journeys, tested **three hypotheses** (workload, location/parcel, dispatch-time environment), and engineered **~65 leakage-safe features from 12 source tables** with a feature dictionary. `delivery_attempts`, `route_incidents`, post-departure scans, later forecast revisions and unresolved outcomes were deliberately excluded.

**Next notebooks**
1. `01_FEFE_Train_Only.ipynb` — chronological split, train-only imputation / caps / dummies / PCA / feature selection.
2. `02_Train_Validate_Models.ipynb` — logistic regression (MLE), decision tree, random forest, GBM and a rule baseline, validated by time.
3. `03_Untouched_Test_Scoring.ipynb` — one-time scoring of the holdout, top-15-per-day economics, segment results.

**Caution:** rows from the same route, driver and zone are correlated; pooled p-values are exploratory. History features use `case_closed_at`, never the departure date. Outreach / intervention effects are not measured here.""")

run(nb, '/home/claude/repo/notebooks/00_RouteSure_From_Business_To_Features.ipynb', '/home/claude/repo/notebooks')
