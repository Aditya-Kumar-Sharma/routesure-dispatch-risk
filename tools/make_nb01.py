import sys; sys.path.insert(0,'.')
from nbtools import NB, run
nb=NB()

nb.md("""# 01 — FEFE: Train-only data preparation and feature selection (RouteSure)

**Style:** plain pandas, simple loops, scikit-learn objects and a few lines of numpy — no `Pipeline`, no custom transformation classes.

**Rule:** we separate the **future holdout first**. We also reserve an internal **validation** window *before* any feature selection. Every median, cap, category level, PCA axis and scaler is learned on the **development period only (1 Mar – 31 Dec 2025)** and then *replayed* on later data.

**Our grain:** 1 consignment (one delivery commitment) × the route's departure event. **Target:** `missed_promise` (0/1). Features are point-in-time at departure (built in Notebook 00).

| Partition | Dispatch dates | Use |
|---|---|---|
| Warm-up | Jan–Feb 2025 | only used in Notebook 00 to build 30/60-day history features |
| **Development** | 1 Mar 2025 – 31 Dec 2025 | **fit** caps, medians, dummies, PCA, scaler, selection |
| **Validation** | 1 Jan 2026 – 31 Mar 2026 | transform only; model & threshold selection in Notebook 02 |
| **Holdout test** | 1 Apr 2026 – 16 Jun 2026 | saved raw, **not opened** until Notebook 03 |

**Why chronological, not random?** Consignments on one route (and for one driver / zone) are strongly related. A random split would put siblings from the same route on both sides and **overestimate** performance. A time split mimics reality: models score *tomorrow's* dispatches.

**No target-based tuning here** beyond feature selection on development data. Needs: `data/processed/consignment_dispatch_training.csv` and `docs/FEATURE_DICTIONARY.csv` from Notebook 00.""")

nb.md("""## A. Separate train and untouched test""")

nb.step("Imports and project folders",
"Keep the notebook runnable from the project directory.",
"The processed table from Notebook 00.",
"`project` and `artifacts` folders.",
"""from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_auc_score, log_loss

project = Path.cwd()
if not (project/'data'/'processed'/'consignment_dispatch_training.csv').exists():
    project = project.parent
assert (project/'data'/'processed'/'consignment_dispatch_training.csv').exists(), 'Run Notebook 00 first.'
artifacts = project/'artifacts'; artifacts.mkdir(exist_ok=True)
FIG_DIR = project/'reports'/'figures'; FIG_DIR.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.dpi':100,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False})
print('Project:', project)""")

nb.step("Read the prepared 66-feature consignment table and the feature dictionary",
"We begin from Notebook 00's output, not from raw tables.",
"`consignment_dispatch_training.csv` + `FEATURE_DICTIONARY.csv`.",
"Shape, class balance and one-row-per-consignment check.",
"""data = pd.read_csv(project/'data'/'processed'/'consignment_dispatch_training.csv', parse_dates=['actual_departure_at'])
feature_dictionary = pd.read_csv(project/'docs'/'FEATURE_DICTIONARY.csv')
print(data.shape, '| features in dictionary:', len(feature_dictionary))
print('Duplicate consignment ids:', int(data['consignment_id'].duplicated().sum()))
print('Missed-promise rate:', round(data['missed_promise'].mean(),3))
display(data[['consignment_id','route_id','dispatch_date','service_tier','slack_after_delay_min','dep_delay_min','missed_promise','dataset_split']].head(3))""")

nb.step("Lock the chronological test partition",
"All future dispatches stay untouched during feature engineering and training.",
"`dataset_split` written in Notebook 00 (holdout = dispatches from 2026-04-01).",
"Only training rows are kept in memory; `test_raw_UNTOUCHED.csv` is written without analysis.",
"""train_raw = data[data['dataset_split']=='train'].copy()
test_raw = data[data['dataset_split']=='holdout'].copy()
assert train_raw['dispatch_date'].max() < test_raw['dispatch_date'].min()
train_raw.to_csv(project/'data'/'processed'/'train_raw.csv', index=False)
test_raw.to_csv(project/'data'/'processed'/'test_raw_UNTOUCHED.csv', index=False)
del test_raw, data
print('Training rows:', len(train_raw), '| period', train_raw['dispatch_date'].min(), 'to', train_raw['dispatch_date'].max())
print('Untouched holdout saved. It will NOT be read in notebook 01 or 02.')""")

nb.step("Reserve internal VALIDATION before any feature selection",
"Validation labels must not choose features, medians, caps or PCA axes.",
"Train rows -> development (through 31 Dec 2025) and validation (Jan-Mar 2026).",
"Counts and class rates; all FEFE fitting uses development rows only.",
"""development_raw = train_raw[train_raw['dispatch_date'] < '2026-01-01'].copy()
validation_raw = train_raw[train_raw['dispatch_date'] >= '2026-01-01'].copy()
assert development_raw['dispatch_date'].max() < validation_raw['dispatch_date'].min()
print('FEFE fitting / development:', len(development_raw), '| miss rate', round(development_raw['missed_promise'].mean(),3))
print('Internal validation (replayed only):', len(validation_raw), '| miss rate', round(validation_raw['missed_promise'].mean(),3))""")

nb.md("""## B. Missing values, constants and outliers — fit rules on DEVELOPMENT only
**Missing:** `driver_miss_rate_60d` is NaN when a driver had fewer than 5 resolved consignments; `mins_verified_before_departure` is NaN when contact was never verified. That is *information* (an unverified recipient behaves differently), so we add an explicit missing flag, then impute with a development median.
**Outliers:** very heavy parcels or extreme departure delays can dominate a logistic regression. We learn a 1st / 99th percentile cap on development only and save it.""")

nb.step("Define column groups and drop constant columns",
"A zero-variance column carries no information (and breaks scaling). We test this on development only.",
"`feature_dictionary` types and `development_raw`.",
"Numeric / categorical lists; constant columns removed.",
"""key_cols = ['consignment_id','route_id','dispatch_date','actual_departure_at','dataset_split']
target_cols = ['missed_promise','not_delivered','delivered_late']
category_cols = feature_dictionary.loc[feature_dictionary['dtype']=='categorical','feature_name'].tolist()
numeric_cols = feature_dictionary.loc[feature_dictionary['dtype']=='numeric','feature_name'].tolist()
constant_cols = [c for c in numeric_cols if development_raw[c].nunique(dropna=True) <= 1]
print('Constant columns on development (dropped):', constant_cols)
numeric_cols = [c for c in numeric_cols if c not in constant_cols]
print('Numeric features:', len(numeric_cols), '| categorical features:', len(category_cols))
print(category_cols)
with open(artifacts/'constant_columns.json','w') as file:
    json.dump(constant_cols, file, indent=2)""")

nb.step("Inspect missingness on the development period",
"Missingness may be meaningful and must not be estimated from validation or test.",
"`development_raw`.",
"Columns with missing counts and rates.",
"""missing = pd.DataFrame({'missing_count': development_raw[numeric_cols+category_cols].isna().sum(),
                        'missing_pct': 100*development_raw[numeric_cols+category_cols].isna().mean()}).sort_values('missing_pct', ascending=False)
display(missing[missing['missing_count']>0].round(2))""")

nb.step("Learn and save the percentile-capping rules",
"We cannot calculate new thresholds from validation or test data.",
"Continuous numeric features in `development_raw` (binary 0/1 columns are not capped).",
"`outlier_caps.csv` with lower (p01) and upper (p99) cap per column.",
"""binary_cols = [c for c in numeric_cols if development_raw[c].nunique(dropna=True) <= 2]
cap_cols = [c for c in numeric_cols if c not in binary_cols]
caps = development_raw[cap_cols].quantile([0.01,0.99]).T
caps.columns = ['lower','upper']
caps.to_csv(artifacts/'outlier_caps.csv')
display(caps.loc[['dep_delay_min','total_weight_kg','route_load_ratio','slack_after_delay_min']].round(2))
print('Capped columns:', len(cap_cols), '| binary columns left uncapped:', binary_cols)""")

nb.step("Apply saved caps to the development rows",
"A simple per-column rule; the same cap file is replayed later.",
"`development_raw` and `caps`.",
"`train` has the same rows with extremes clipped.",
"""train = development_raw.copy()
for col in cap_cols:
    train[col] = train[col].clip(lower=caps.loc[col,'lower'], upper=caps.loc[col,'upper'])
print('Rows preserved:', len(train))
print('Example: max dep_delay_min before cap', round(development_raw['dep_delay_min'].max(),1), '-> after cap', round(train['dep_delay_min'].max(),1))""")

nb.step("Add missing flags, learn medians and save",
"A recipient with no verification is different from one verified 40 hours ago. We keep the fact before imputing.",
"Columns with nulls in development; medians for **all** numeric columns so any later null can be filled.",
"`*_missing` flag columns and zero remaining numeric nulls.",
"""missing_cols = [c for c in numeric_cols if train[c].isna().any()]
medians = train[numeric_cols].median().to_dict()
for col in missing_cols:
    train[col+'_missing'] = train[col].isna().astype(int)
for col in numeric_cols:
    train[col] = train[col].fillna(medians[col])
with open(artifacts/'train_medians.json','w') as file:
    json.dump(medians, file, indent=2)
with open(artifacts/'missing_indicator_cols.json','w') as file:
    json.dump(missing_cols, file, indent=2)
print('Missing-flag columns:', missing_cols)
print('Remaining numeric missing values:', int(train[numeric_cols].isna().sum().sum()))""")

nb.step("Encode categories with reproducible levels",
"A future unseen category must not create new columns in the validation / test matrix.",
"`service_tier`, `recipient_type`, `building_access_type` (NaN -> 'Unknown'), `routing_strategy`, driver / vehicle / zone / depot categories.",
"Dummy columns; exact levels and dummy names are saved. Original `service_tier` and `depot_id` are copied for segment reports.",
"""train['segment_service_tier'] = train['service_tier']
train['segment_depot'] = train['depot_id']
category_levels = {}
for col in category_cols:
    category_levels[col] = sorted(train[col].fillna('Unknown').astype(str).unique().tolist())
    train[col] = pd.Categorical(train[col].fillna('Unknown').astype(str), categories=category_levels[col])
train = pd.get_dummies(train, columns=category_cols, drop_first=True, dtype=int)
dummy_cols = [x for x in train.columns if any(x.startswith(c+'_') for c in category_cols)]
with open(artifacts/'category_levels.json','w') as file:
    json.dump(category_levels, file, indent=2)
with open(artifacts/'dummy_columns.json','w') as file:
    json.dump(dummy_cols, file, indent=2)
print('Dummy columns:', len(dummy_cols))
print('Baseline (dropped) level per category:', {c: category_levels[c][0] for c in ['service_tier','building_access_type','depot_id']})
display(train[['consignment_id'] + [c for c in dummy_cols if c.startswith('service_tier') or 'Restricted' in c]].head(3))""")

nb.md("""## C. Correlation screening, with business judgement
A strong correlation **with the target** is a univariate signal; a strong correlation **between two features** is redundancy (it inflates coefficient variance). These are different checks. We never drop a column automatically: we choose the more interpretable one and write the reason.""")

nb.step("Rank features by signed correlation with the target",
"A negative correlation (e.g. more slack -> fewer misses) is as useful as a positive one.",
"Development numeric features and `missed_promise`.",
"Two tails of the ranking and Figure 11.",
"""feature_cols_now = numeric_cols + [c+'_missing' for c in missing_cols] + dummy_cols
target_corr = train[feature_cols_now].corrwith(train['missed_promise']).dropna().sort_values()
print('Most NEGATIVE correlations with a missed promise:'); display(target_corr.head(8).round(3))
print('Most POSITIVE correlations with a missed promise:'); display(target_corr.tail(8).round(3))
top = pd.concat([target_corr.head(8), target_corr.tail(8)])
fig, ax = plt.subplots(figsize=(8,5.2))
ax.barh(top.index, top.values, color=['#2E6F9E' if v<0 else '#C0392B' for v in top.values])
ax.set_title('Figure 11 — Strongest linear correlations with missed_promise (development)'); ax.set_xlabel('correlation')
plt.tight_layout(); plt.savefig(FIG_DIR/'fe_01_target_correlation.png', dpi=120); plt.show()
target_corr.to_csv(artifacts/'target_correlations_train.csv', header=['correlation'])""")

nb.step("Inspect HIGH inter-feature correlations (> 0.80)",
"If two variables overlap heavily, VIF and coefficient standard errors grow and importance is split.",
"Development numeric features.",
"Pairs above 0.80 in absolute correlation.",
"""pairs = train[numeric_cols].corr().abs()
pair_results = []
for i in range(len(pairs.columns)):
    for j in range(i):
        if pairs.iloc[i,j] > 0.80:
            pair_results.append([pairs.columns[j], pairs.columns[i], round(pairs.iloc[i,j],3)])
pair_table = pd.DataFrame(pair_results, columns=['feature_1','feature_2','abs_correlation']).sort_values('abs_correlation', ascending=False)
display(pair_table)""")

nb.step("Make a BUSINESS decision on the correlated pairs",
"Explain why each removed column duplicates another business concept. Do NOT drop columns blindly.",
"Pairs from the previous cell.",
"A retain / drop rationale that can be debated; saved for the documentation.",
"""business_decisions = pd.DataFrame([
 ['planned_stops','route_n_consignments','Identical counts (corr = 1.0): both are stops on the route'],
 ['hours_booking_to_departure','mins_depot_scan_to_departure','Depot scan happens a fixed time after booking (corr = 1.0): same information'],
 ['hours_booking_to_departure','mins_verified_before_departure','Verification follows booking by 15 min; the second also has missing values'],
 ['load_window_min','mins_sorted_to_departure','Both measure how long the vehicle sat in loading; keep the route-plan variable'],
 ['total_weight_kg','total_volume_litres','Heavier parcels are bigger parcels; weight is easier to explain to ops'],
 ['slack_after_delay_min','slack_at_plan_min','Slack after delay already contains the planned slack; dep_delay_min stays separately'],
 ['planned_stop_number','planned_eta_min_from_departure','Later stop = later ETA; stop number is what a controller sees on the manifest'],
 ['planned_stop_number','stop_position_ratio','Ratio is the stop number divided by route size (route size goes into PCA)'],
 ['planned_stop_number, slack_after_delay_min','hours_to_deadline_at_departure','Deadline-minus-T equals slack + planned ETA; corr 0.84 with stop number (VIF > 20 in a first pass)'],
 ['(none)','fc_n_revisions_before_dep','Constant (always 1 revision before departure) - no information'],
], columns=['keep','consider_dropping','business_reason'])
display(business_decisions)
business_decisions.to_csv(artifacts/'business_correlation_decisions.csv', index=False)
drop_for_redundancy = ['route_n_consignments','mins_depot_scan_to_departure','mins_verified_before_departure','mins_sorted_to_departure',
                       'total_volume_litres','slack_at_plan_min','planned_eta_min_from_departure','stop_position_ratio','fc_n_revisions_before_dep',
                       'hours_to_deadline_at_departure']""")

nb.md("""## D. PCA: compress the route-workload block into 3 axes
The route-size variables (`planned_stops`, planned duration, planned distance, parcels and weight on the route, load ratio) are all different views of **"how heavy is this route"**. PCA (fitted on development, scaled with development means / standard deviations) summarises them into 3 orthogonal axes. PCA ignores the target; it only describes variance in X. Loadings tell us what each axis really measures.""")

nb.step("Choose and standardise the workload block",
"PCA needs comparable scales (stops vs kilometres vs kilograms).",
"Six correlated route-workload columns.",
"A standardised matrix, shape (development rows, 6).",
"""pca_inputs = ['planned_stops','planned_duration_minutes','planned_distance_km','route_n_parcels','route_weight_kg','route_load_ratio']
pca_scaler = StandardScaler()
pca_scaled = pca_scaler.fit_transform(train[pca_inputs])
print('Shape before PCA:', pca_scaled.shape)
print('First standardised row:', np.round(pca_scaled[0,:],2))""")

nb.step("Fit PCA, keep 3 components and read the loadings",
"We keep three broad variance axes, not variables chosen by target p-values.",
"Standardised workload block.",
"Explained variance, 3 PCA columns, component loadings, Figure 12.",
"""pca = PCA(n_components=3)
pca_scores = pca.fit_transform(pca_scaled)
for i in range(3):
    train['pca_'+str(i+1)] = pca_scores[:,i]
print('Variance explained by each axis:', np.round(pca.explained_variance_ratio_,3), '| total', round(pca.explained_variance_ratio_.sum(),3))
loadings = pd.DataFrame(pca.components_.T, index=pca_inputs, columns=['PC1','PC2','PC3'])
display(loadings.round(3))
fig, axes = plt.subplots(1,2, figsize=(10,3.6))
axes[0].plot([1,2,3], np.cumsum(pca.explained_variance_ratio_), marker='o'); axes[0].set_ylim(0,1.05); axes[0].set_xticks([1,2,3])
axes[0].set_title('Figure 12a — Cumulative variance explained'); axes[0].set_xlabel('PCA components')
loadings.plot(kind='bar', ax=axes[1]); axes[1].set_title('Figure 12b — PCA loadings'); axes[1].tick_params(axis='x', rotation=45)
plt.tight_layout(); plt.savefig(FIG_DIR/'fe_02_pca.png', dpi=120); plt.show()
loadings.to_csv(artifacts/'pca_loadings.csv')
with open(artifacts/'pca_scaler.pkl','wb') as file: pickle.dump(pca_scaler, file)
with open(artifacts/'pca_3_axes.pkl','wb') as file: pickle.dump(pca, file)
with open(artifacts/'pca_input_features.json','w') as file: json.dump(pca_inputs, file, indent=2)""")

nb.md("""**Reading the loadings:** PC1 is a general *route size / workload* axis (all six load positively). PC2 and PC3 contrast time-and-distance with weight/load (e.g. long routes with light parcels vs heavy loads). The labels are our interpretation, not known in advance.""")

nb.md("""## E. Logistic regression by MLE: significance, VIF, AIC / BIC and backward stepwise
We start from a **business candidate set**, standardise it with a development-fitted scaler and fit an **unregularised logistic regression by maximum likelihood** (scikit-learn with a very large `C`, i.e. no penalty). We compute **Wald z p-values** ourselves from the Hessian, the **likelihood-ratio test** against an intercept-only model, **VIF**, and **AIC / BIC**. A tiny backward-AIC loop shows stepwise selection. Stepwise p-values are not valid post-selection inference; treat the result as evidence, not truth.""")

nb.step("Choose ~25 interpretable predictor candidates",
"Some are raw route / stop / environment facts, others the PCA workload summary and key dummies.",
"Example: `slack_after_delay_min`, `dep_delay_min`, `pca_1`, `fc_traffic_index`, `service_tier_*`.",
"The candidate list and a standardised design matrix `X_candidate`.",
"""candidates = ['pca_1','pca_2','pca_3','slack_after_delay_min','dep_delay_min','planned_stop_number',
              'geo_quality_score','typical_access_score','fc_traffic_index','fc_rain_mm','fc_visibility_km','load_window_min',
              'driver_miss_rate_60d','zone_miss_rate_60d','depot_miss_rate_30d','driver_tenure_days','contact_verified',
              'any_fragile','total_weight_kg','call_before_arrival','vehicle_age_days','days_since_last_service',
              'service_tier_Same-day','service_tier_Standard','building_access_type_Restricted access']
missing_in_train = [c for c in candidates if c not in train.columns]
assert not missing_in_train, missing_in_train
candidate_scaler = StandardScaler()
X_candidate = pd.DataFrame(candidate_scaler.fit_transform(train[candidates]), columns=candidates, index=train.index)
y = train['missed_promise'].astype(int)
print('Candidate count:', len(candidates), '| baseline tier = Priority (Same-day and Standard are shown relative to it)')
display(X_candidate.head(3).round(2))""")

nb.step("Fit LOGISTIC REGRESSION by MLE and compute Wald z-tests",
"The unregularised MLE displays coefficients and significance, not cross-validated predictive performance.",
"Scaled candidate matrix and binary target.",
"Coefficient table with odds ratio, standard error, z, p-value; log-likelihood, AIC, BIC, likelihood-ratio test.",
"""mle = LogisticRegression(C=1e10, max_iter=2000)        # huge C = no penalty = maximum likelihood
mle.fit(X_candidate, y)
Xd = np.column_stack([np.ones(len(X_candidate)), X_candidate.values])
beta = np.concatenate([mle.intercept_, mle.coef_[0]])
p_hat = 1/(1+np.exp(-(Xd @ beta)))
W = p_hat*(1-p_hat)
cov = np.linalg.inv(Xd.T @ (Xd*W[:,None]))
se = np.sqrt(np.diag(cov)); z = beta/se; p_values = 2*norm.sf(np.abs(z))
wald = pd.DataFrame({'coef':beta, 'odds_ratio':np.exp(beta), 'std_err':se, 'z':z, 'p_value':p_values}, index=['const']+candidates)
display(wald.round(4))
n = len(y); k = len(beta)
loglik = -log_loss(y, p_hat, normalize=False)
loglik_null = -log_loss(y, np.full(n, y.mean()), normalize=False)
aic = 2*k - 2*loglik; bic = np.log(n)*k - 2*loglik
lr_stat = 2*(loglik - loglik_null)
from scipy.stats import chi2
print('Log-likelihood %.1f | null %.1f | pseudo R2 %.4f' % (loglik, loglik_null, 1-loglik/loglik_null))
print('AIC %.1f | BIC %.1f | LR test chi2 = %.1f (df=%d), p = %.2e' % (aic, bic, lr_stat, k-1, chi2.sf(lr_stat, k-1)))
wald.to_csv(artifacts/'logit_wald_development.csv')""")

nb.step("VIF: how well do the other predictors explain one predictor?",
"VIF = 1 means no linear redundancy; 5 or 10 are common warning heuristics, not laws.",
"The same standardised candidates (a 12,000-row sample for speed).",
"A descending VIF table.",
"""X_vif = X_candidate.sample(n=min(12000,len(X_candidate)), random_state=42)
vif_rows = []
for col in candidates:
    others = [c for c in candidates if c != col]
    r2 = LinearRegression().fit(X_vif[others], X_vif[col]).score(X_vif[others], X_vif[col])
    vif_rows.append([col, 1/(1-r2)])
vif = pd.DataFrame(vif_rows, columns=['feature','VIF']).sort_values('VIF', ascending=False)
display(vif.round(2))
vif.to_csv(artifacts/'vif_train.csv', index=False)""")

nb.step("Backward STEPWISE selection with AIC (4 removal rounds max)",
"Demonstrates the algorithm without hiding it in a package.",
"A 10,000-row development sample; start with all candidates.",
"Per round: which feature to remove, old / new AIC, and the remaining list.",
"""def_sample = X_candidate.sample(n=min(10000,len(X_candidate)), random_state=42)
small_X, small_y = def_sample, y.loc[def_sample.index]
def aic_of(features):
    m = LogisticRegression(C=1e10, max_iter=2000).fit(small_X[features], small_y)
    prob = m.predict_proba(small_X[features])[:,1]
    return 2*(len(features)+1) + 2*log_loss(small_y, prob, normalize=False)
stepwise_features = candidates.copy()
stepwise_results = []
for round_no in range(4):
    old_aic = aic_of(stepwise_features); best_aic = old_aic; remove_feature = None
    for name in stepwise_features:
        trial_aic = aic_of([x for x in stepwise_features if x != name])
        if trial_aic < best_aic:
            best_aic = trial_aic; remove_feature = name
    stepwise_results.append([round_no+1, remove_feature, round(old_aic,1), round(best_aic,1)])
    if remove_feature is None:
        break
    stepwise_features.remove(remove_feature)
display(pd.DataFrame(stepwise_results, columns=['round','removed','old_AIC','best_AIC']))
print('Stepwise remaining:', stepwise_features)""")

nb.md("""## F. L1 "Lasso" selection and random-forest permutation importance
**Lasso** here means **L1-penalised logistic regression**: some coefficients become exactly zero and the survivors are selection candidates (scale first). **Permutation importance** is computed *after* fitting a forest, by shuffling one validation column and measuring the **drop in ROC-AUC**. It is not the same as impurity importance, and correlated features can split / hide importance.""")

nb.step("Create a broad candidate pool (no PCA source duplicates, no redundant twins)",
"A selection method should see alternatives beyond our hand-picked 26.",
"All engineered numeric features + dummies + missing flags, minus PCA inputs and the redundant twins decided above.",
"Pool size and a preview.",
"""engineered_cols = numeric_cols + [c+'_missing' for c in missing_cols] + dummy_cols + ['pca_1','pca_2','pca_3']
selection_pool = [x for x in engineered_cols if x not in pca_inputs and x not in drop_for_redundancy]
print('Candidate features for L1 / RF:', len(selection_pool))
print(selection_pool[:15])""")

nb.step("Fit L1-penalised logistic regression",
"L1 shrinks some weights all the way to zero and considers all predictors jointly.",
"Scaled development pool and target.",
"Non-zero coefficients, top-15 by absolute weight and relative importance (|beta| / sum |beta|).",
"""lasso_scaler = StandardScaler()
X_lasso = lasso_scaler.fit_transform(train[selection_pool])
l1_model = LogisticRegression(penalty='l1', C=0.05, solver='liblinear', max_iter=500, random_state=42)
l1_model.fit(X_lasso, y)
l1_coef = pd.Series(l1_model.coef_[0], index=selection_pool)
l1_selected = l1_coef[l1_coef!=0].index.tolist()
print('Non-zero L1 coefficients:', len(l1_selected), 'out of', len(selection_pool))
relative_importance = (100*l1_coef.abs()/l1_coef.abs().sum()).sort_values(ascending=False).to_frame('relative_weight_pct')
display(relative_importance.head(15).round(2))
l1_coef.to_csv(artifacts/'l1_train_coefficients.csv', header=['standardized_coef'])""")

nb.step("Random forest on earlier development months, permutation importance on December 2025",
"We reserve **December 2025** inside development as the diagnostic window; validation (2026) and test stay unused.",
"Development months before Dec 2025 -> fit; Dec 2025 -> shuffle-and-score.",
"Diagnostic AUC, impurity vs permutation importance, Figure 13.",
"""rf_fit = train[train['dispatch_date'] < '2025-12-01']
rf_valid = train[train['dispatch_date'] >= '2025-12-01']
rf_selector = RandomForestClassifier(n_estimators=120, max_depth=9, min_samples_leaf=40, n_jobs=-1, random_state=42)
rf_selector.fit(rf_fit[selection_pool], rf_fit['missed_promise'])
rf_auc = roc_auc_score(rf_valid['missed_promise'], rf_selector.predict_proba(rf_valid[selection_pool])[:,1])
print('Development-only December diagnostic AUC:', round(rf_auc,3), '| fit rows', len(rf_fit), '| diagnostic rows', len(rf_valid))
perm = permutation_importance(rf_selector, rf_valid[selection_pool], rf_valid['missed_promise'], scoring='roc_auc', n_repeats=3, random_state=42, n_jobs=1)
rf_importance = pd.DataFrame({'feature':selection_pool, 'impurity_importance':rf_selector.feature_importances_,
                              'permutation_auc_drop':perm.importances_mean}).sort_values('permutation_auc_drop', ascending=False)
display(rf_importance.head(15).round(4))
top = rf_importance.head(12).iloc[::-1]
fig, ax = plt.subplots(figsize=(8,4.4)); ax.barh(top['feature'], top['permutation_auc_drop'], color='#2E6F9E')
ax.set_title('Figure 13 — Random-forest permutation importance (AUC drop, Dec 2025)'); ax.set_xlabel('drop in ROC-AUC when shuffled')
plt.tight_layout(); plt.savefig(FIG_DIR/'fe_03_permutation_importance.png', dpi=120); plt.show()
rf_importance.to_csv(artifacts/'rf_importance_train.csv', index=False)""")

nb.md("""## G. FINAL feature choice + save ALL fitted transformation artifacts
This is a **business-reviewed choice**, not an automated truth: stepwise / L1 / forest importance are evidence, essential concepts (slack, delay, tier, environment, location, history, workload) are retained, and the **three PCA axes** represent the redundant route-workload block. We never change this list after seeing test results.""")

nb.step("Freeze the selected list with a documented business decision",
"AIC / L1 / RF are signals, not rules; the contract must stay identical in Notebooks 02 and 03.",
"Stepwise survivors, L1 non-zeros, permutation importance and business priorities.",
"The explicit final feature list.",
"""must_keep = ['pca_1','pca_2','pca_3','slack_after_delay_min','dep_delay_min','planned_stop_number',
             'geo_quality_score','fc_traffic_index','fc_rain_mm','driver_miss_rate_60d','service_tier_Same-day','service_tier_Standard',
             'building_access_type_Restricted access']
selected_features = [x for x in candidates if x in stepwise_features or x in must_keep]
print('Final features:', len(selected_features))
print(selected_features)
print('Selected but NOT in L1 non-zeros:', [x for x in selected_features if x not in l1_selected])
assert len(selected_features) == len(set(selected_features))
with open(artifacts/'selected_features.txt','w') as file:
    file.write(chr(10).join(selected_features)+chr(10))""")

nb.step("Fit ONE final standardiser and save the engineered development data",
"Development-only means and standard deviations are replayed on validation and test.",
"Selected features on the capped / imputed development rows.",
"`final_scaler.pkl` and the standardised development matrix.",
"""final_scaler = StandardScaler()
X_train_final = final_scaler.fit_transform(train[selected_features])
keep_ids = ['consignment_id','route_id','dispatch_date','segment_service_tier','segment_depot']
train_model = train[keep_ids + ['missed_promise','not_delivered','delivered_late']].copy()
train_model['partition'] = 'development'
train_model[selected_features] = X_train_final
with open(artifacts/'final_scaler.pkl','wb') as file: pickle.dump(final_scaler, file)
print('FEFE fit rows:', len(train_model), '| selected features:', len(selected_features))
display(train_model.head(3).round(2))""")

nb.step("Replay the development-fitted processing on Jan-Mar 2026 VALIDATION without refitting",
"Preprocessing must not learn from validation. The order is: caps -> flags -> medians -> dummies -> PCA scaler -> PCA -> final scaler.",
"`validation_raw` and every saved artifact.",
"Validation matrix with the same selected columns, no nulls, and `train_engineered_ALL_features.csv` / `train_model_selected.csv` saved.",
"""validation = validation_raw.copy()
for col in cap_cols:
    validation[col] = validation[col].clip(lower=caps.loc[col,'lower'], upper=caps.loc[col,'upper'])
for col in missing_cols:
    validation[col+'_missing'] = validation[col].isna().astype(int)
for col in numeric_cols:
    validation[col] = validation[col].fillna(medians[col])
validation['segment_service_tier'] = validation['service_tier']
validation['segment_depot'] = validation['depot_id']
for col in category_cols:
    validation[col] = pd.Categorical(validation[col].fillna('Unknown').astype(str), categories=category_levels[col])
validation = pd.get_dummies(validation, columns=category_cols, drop_first=True, dtype=int)
for col in dummy_cols:
    if col not in validation.columns:
        validation[col] = 0
val_pca = pca.transform(pca_scaler.transform(validation[pca_inputs]))
for i in range(3):
    validation['pca_'+str(i+1)] = val_pca[:,i]
validation_model = validation[keep_ids + ['missed_promise','not_delivered','delivered_late']].copy()
validation_model['partition'] = 'validation'
validation_model[selected_features] = final_scaler.transform(validation[selected_features])

train_model = pd.concat([train_model, validation_model], ignore_index=True)
train_all = pd.concat([train, validation], ignore_index=True)
assert not train_model[selected_features].isna().any().any()
assert len(train_model) == len(train_raw)
train_all.to_csv(project/'data'/'processed'/'train_engineered_ALL_features.csv', index=False)
train_model.to_csv(project/'data'/'processed'/'train_model_selected.csv', index=False)
print('Final TRAIN rows (development + validation):', len(train_model))
display(train_model.groupby('partition').agg(rows=('missed_promise','size'), miss_rate=('missed_promise','mean')).round(3))""")

nb.step("Save a readable feature contract for notebooks 02 and 03",
"A saved model must know exactly which columns and transforms were fitted, in what order.",
"All lists and thresholds from this notebook.",
"`feature_manifest.json` and a count of saved artifacts.",
"""manifest = {
    'target':'missed_promise', 'grain':'one row per consignment, scored at the route actual_departure_at',
    'holdout_starts':'2026-04-01', 'training_ends':'2026-03-31', 'fefe_fitting_ends':'2025-12-31',
    'warmup_months':['2025-01','2025-02'], 'validation_months':['2026-01','2026-02','2026-03'],
    'features':selected_features, 'pca_input_columns':pca_inputs, 'missing_flags':missing_cols,
    'categorical_inputs':category_cols, 'constant_columns_dropped':constant_cols,
    'capacity_per_day':15, 'cost_intervention_inr':120, 'cost_missed_promise_inr':350,
    'rules':'All FEFE fitting on development (Mar-Dec 2025); Jan-Mar 2026 validation transformed without fitting; Apr-Jun 2026 holdout untouched'
}
with open(artifacts/'feature_manifest.json','w') as file:
    json.dump(manifest, file, indent=2)
print('Artifacts saved:', len(list(artifacts.iterdir())))
print(sorted(p.name for p in artifacts.iterdir()))
print('NO holdout processing performed in notebook 01.')""")

run(nb, '/home/claude/repo/notebooks/01_FEFE_Train_Only.ipynb', '/home/claude/repo/notebooks')
