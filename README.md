# RouteSure — Dispatch Risk Challenge

**Which delivery promises are most likely to be missed, known at the moment the vehicle leaves the depot?**
An offline, leakage-safe machine-learning case study on a synthetic last-mile logistics dataset (14 relational tables).
Built in a plain *"fresher data-analyst / ML-engineer"* style: pandas, groupby, merge, crosstab, scikit-learn, no pipelines.

## Headline result (untouched holdout: 1 Apr – 16 Jun 2026, 7,063 consignments, 77 operating days)
| | |
|---|---|
| Prediction unit | **1 row = 1 consignment** (one commitment = one stop), scored at the route's `actual_departure_at` |
| Target | `missed_promise` = not delivered **or** delivered after `promise_deadline_at` (26 % of rows) |
| Features | 66 documented features from 12 tables (about 23 kept for the models) |
| Best model | Logistic regression (MLE) — ROC-AUC **0.752** (GBM 0.749, RF 0.745, tree 0.738) |
| Free baseline | "smallest slack first" rule — AUC 0.724; current rules: premium tier 0.626, crowded route 0.538 |
| 15 slots / day | **55 %** of flagged consignments really miss (random 26 %, lift 2.1×) ≈ 8.3 misses caught per day |
| Economics | list pays only if controllers can fix ≥ **62 %** of flagged misses (₹120 per call vs ₹350 per miss) |

Read the honest version in [`docs/BUSINESS_WRITEUP.md`](docs/BUSINESS_WRITEUP.md).

## Repository layout
```
routesure-dispatch-risk/
├── README.md
├── requirements.txt          Python packages
├── Makefile                  optional: run the 4 notebooks in order
├── .gitignore
├── data/
│   ├── raw/                  14 original CSVs (input)
│   └── processed/            consignment_dispatch_training.csv  <- final modelling table (output of notebook 00)
├── notebooks/                run IN THIS ORDER
│   ├── 00_RouteSure_From_Business_To_Features.ipynb   Steps 1-9: business framing, EDA, grain, target, journeys, rules, hypotheses, features
│   ├── 01_FEFE_Train_Only.ipynb                       Step 10: chronological split, train-only imputation / caps / dummies / PCA / selection
│   ├── 02_Train_Validate_Models.ipynb                 Step 11: 4 models + rule baselines, time-aware CV, freeze winner & threshold
│   ├── 03_Untouched_Test_Scoring.ipynb                one-time holdout scoring, top-15/day economics, segments
│   └── START_HERE_original.ipynb                      starter notebook given with the case
├── docs/
│   ├── ER_DIAGRAM.md / .png / .svg      entity-relationship diagram + Mermaid version
│   ├── PREDICTION_TIMELINE.png          what is known at departure
│   ├── BUSINESS_WRITEUP.md              framing, grain, target, availability, results, conclusion
│   ├── HYPOTHESIS_STUDIES.md            H1 workload, H2 location/parcel, H3 environment
│   ├── JOURNEY_TRACES.md                two traced journeys
│   ├── FEATURE_DICTIONARY.csv           66 features: definition, availability time, missing-value rule
│   ├── SUBMISSION_CHECKLIST.md          rubric -> file map
│   └── ASSIGNMENT.md/.pdf, DATA_DICTIONARY.csv, RELATIONSHIPS.md   original case material
├── artifacts/                fitted preprocessing rules (caps, medians, levels, PCA, scaler, manifest)
├── models/                   4 pickled models
├── reports/                  metrics CSVs, key_results.json, figures/ (23 PNGs)
├── presentation/             RouteSure_Dispatch_Risk.pptx (10 slides)
└── tools/                    optional scripts used to generate the notebooks / ER diagram / docs
```

## How to run
**Local**
```bash
git clone https://github.com/<your-username>/routesure-dispatch-risk.git
cd routesure-dispatch-risk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                                            # open notebooks/ and run 00 -> 01 -> 02 -> 03
```
**Google Colab:** upload the repo (or mount Drive), open a notebook, and set `DATA_DIR` / `project` in Cell 1 to your folder.
Every notebook finds the project root automatically when opened from `notebooks/`.

Run order matters: 00 creates the table used by 01; 01 saves the artifacts used by 02; 02 saves the models used by 03.

## Key design decisions
1. **Grain = consignment**, not route or parcel (route hides which stop to call; parcels double-count one promise).
2. **Prediction moment T = recorded departure.** Delivery attempts, outcomes, route incidents, post-departure scans, later forecast revisions and future maintenance are never features.
3. **History is point-in-time:** past outcomes count only if `case_closed_at < T`.
4. **Chronological split:** development Mar–Dec 2025 → validation Jan–Mar 2026 → holdout Apr–Jun 2026; all preprocessing fitted on development only.
5. **Judged by capacity:** precision@15 per day and ₹ scenarios, not only AUC.

## Caveats
Synthetic data; correlated rows (same route / driver); no experiment on whether interventions work, so ₹ numbers are scenarios; the ML model beats the free smallest-slack rule only modestly.

## Data & credits
The 14 CSVs are synthetic and conceptually inspired by public last-mile datasets (e.g. LaDe); no real company data. Assignment text: `docs/ASSIGNMENT.md`.
