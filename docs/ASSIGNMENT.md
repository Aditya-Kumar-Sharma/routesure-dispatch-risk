# RouteSure | Dispatch Risk Challenge

**Applied data science case study — Student edition**

## 1. The business problem

RouteSure is a fictional, India-based last-mile logistics operator. Regional depots dispatch vans and two-wheelers carrying parcels to homes, shops and offices. Customers are given specific delivery commitments; a missed commitment can lead to compensation, repeat delivery effort and loss of trust.

A dispatch controller receives a live manifest when a vehicle leaves the depot. The controller has limited capacity for proactive action — such as checking an address, contacting a recipient, escalating a stop, or suggesting a route adjustment. Currently, supervisors rely on broad rules such as 'prioritize premium services' and 'call when the route looks crowded.' They have no consistent risk ranking supported by historical data.

**Management's request:** Using only facts that are known at the moment of dispatch, identify **which delivery commitments are most likely to miss their promised deadlines** so the operations team can prioritize review. Explain what one row of the prediction output should represent, and why the business could act on it.

For the exercise, assume the network can handle **15 proactive interventions per operating day**. Each intervention costs about **₹120**, and an unmet promise has an estimated average operational impact of **₹350**. These are planning assumptions, not observed causal effects.

**Your first challenge is to decide the prediction unit yourself.** The business has not provided the answer. Do not assume that the format of a source table automatically determines the correct modelling grain.

## 2. What data is provided?

The `data/` folder contains 14 connected CSVs covering dispatch planning, physical parcels, stops, vehicle/driver characteristics, weather forecasts, scan events, delivery attempts, maintenance, incidents and final outcomes. See `DATA_DICTIONARY.csv` and `RELATIONSHIPS.md` for column meanings and possible join paths. Source records are **synthetically generated**, not real customer or courier data.

Several tables contain more than one row for a logical business object. Some records are generated **after dispatch**. Certain missing values are deliberate, and a small share of scanning records are duplicated because of simulated ingestion retries.

## 3. Questions you must answer before training a model

- What is the decision the supervisor actually makes, and what would be actionable output?
- What is the appropriate **unit of prediction**, based on the operational decision and the available tables? Defend your choice with 4–5 sample output rows.
- What precisely counts as a missed promise? What do you do with unsuccessful or unresolved deliveries?
- At what exact event/time would the prediction be made?
- Which tables/columns are known at that moment, which are historical only, and which contain future information?
- What happens if you join raw parcels, route stops, forecasts and scans without checking cardinality?
- Which current heuristic could you improve **without** any ML model?

**Important:** Your proposed prediction unit, target construction and feature-availability rules must be explained and justified by the students, not copied from the data dictionary.

## 4. The 11-step investigation

### Step 1 — Frame the problem using our five headings

Use **Outcome → Deconstruction → Alternatives → Trade-offs → Signals**, in exactly that order. Define the cost of missed promises, the value of an early warning, non-ML alternatives, false alarms, missed risks and the KPIs you would monitor.

### Step 2 — Perform basic EDA

Inspect each source independently: shape, distinct keys, missing values, duplicates, date coverage and data types. Compare planned versus realized operations, service tiers, zones, departures and delivery outcomes without treating associations as causal effects.

### Step 3 — Discover the correct prediction grain

Work backward from the decision. Propose at least two plausible row designs, write a 4–5-row sample output for each, and choose one with reasoning. State how many model predictions would be generated and how the risk rankings would be consumed.

### Step 4 — Focus on a small operational slice

Choose **two consecutive operating weeks**. Study volumes, promises, outcomes, schedule delays and unusual patterns. Explain how an aggregate dashboard can conceal important subgroups. Do not use later weeks to design features for earlier dispatches.

### Step 5 — Trace two detailed delivery journeys

Select one uncomplicated delivery and one with an exception or multiple events. Reconstruct their timelines using relevant source tables and document exactly what was known at dispatch versus after dispatch.

### Step 6 — Understand and quantify the current business rules

Recreate two plausible dispatcher heuristics (for example, high-priority service or overloaded routes). Quantify their risk coverage, false alarms and operational workload. Do not claim historical outreach actions caused improvements without a valid experiment.

### Step 7 — Write three hypotheses

Each hypothesis must begin with a business explanation. Investigate at least one hypothesis each from **route/workload**, **delivery location or physical parcel**, and **dispatch-time environmental/operational conditions**. Identify potential confounders and alternative explanations.

### Step 8 — Convert hypotheses into features

For every hypothesis: identify input tables, apply a point-in-time filter, aggregate to your chosen prediction unit, bucket continuous values where useful, and compare a future outcome across cohorts. Test at least one categorical association and one continuous-variable comparison, interpreting effect size alongside p-values.

### Step 9 — Generalize to a useful feature matrix

Develop **at least 15 features using at least five distinct source tables**, including counts, ratios, time differences and categorical variables. Keep a feature dictionary that states the definition, availability time and missing-value treatment. Produce exactly one row per unit you chose, with a valid target and no duplicate identifiers.

### Step 10 — Train/test design

Choose a chronological split that matches how new dispatches would be scored. Fit imputation, bucketing and scaling decisions on training data only; apply those same learned rules to validation/test. Explain why randomly mixing records from related dispatches could overestimate performance.

### Step 11 — Fit and interpret an offline baseline

Fit an interpretable logistic regression by maximum likelihood and a simple non-ML comparator. Report ROC-AUC, a confusion matrix, precision, recall and performance by service tier or depot. Explain which errors matter under the intervention capacity constraint. This is an offline modelling exercise: **no deployment is required**.

## 5. Non-negotiable leakage and integrity rules

The model makes a prediction at the **recorded departure event**. Never use the final result or other subsequent events as predictors for that prediction. In particular, delivery attempts, final outcomes and post-departure scanning events are not valid present-day features. Weather forecasts may have revisions: only information issued by the dispatch time is available. Maintenance history must also be filtered by its service-completion time.

You may use past performance histories only if they are constructed using outcomes that had already resolved **before** the scored departure. Any transformations estimated from the training set must not be refitted on the test set.

## 6. Submission requirements

Submit one readable `.ipynb`, a final modelling table (CSV), a feature dictionary, at least four EDA figures, three hypothesis studies, a small chronology showing the two traced journeys, a justified train/test split and a concise business conclusion. Use straightforward pandas and sklearn; simple groupby, merge, crosstab and plots are entirely sufficient.

### Suggested marking rubric (20 marks)

| Component | Marks |
|---|---:|
| Business problem, alternatives and meaningful KPIs | 2 |
| Source investigation, relationships, data quality | 3 |
| Prediction unit, target definition and time availability | 4 |
| Two journey traces and current business heuristics | 2 |
| Hypotheses, cohorts and statistical interpretation | 3 |
| At least 15 leakage-safe features, documentation | 3 |
| Chronological validation, model results and recommendations | 3 |
| **Total** | **20** |

## 7. What this case deliberately does not provide

No prebuilt training table, no target label, no correct prediction grain, no instructor solutions, no fitted model or preprocessing code. You must make and justify those choices. All final results should be obtained from the supplied CSVs.
