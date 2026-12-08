import sys; sys.path.insert(0,'.')
from nbtools import NB, run
nb=NB()

nb.md("""# 02 — Model training: sampling, time-aware CV, four models + rule baselines, saved artifacts (RouteSure)

**Start here only after Notebooks 00 and 01.** Read the standardised `train_model_selected.csv` and the exact feature list from `feature_manifest.json`. **Do not read `test_raw_UNTOUCHED.csv`.**

We first show random and stratified samples (teaching only), then use a **chronological validation** for real selection: **development** Mar–Dec 2025, **validation** Jan–Mar 2026. After choosing the winner and the threshold on validation, we refit all four models on the full training period (through 31 Mar 2026) and save them.

**Four models:** (1) logistic regression by maximum likelihood (interpretable), (2) decision tree with expanding-time CV, (3) random forest, (4) histogram gradient boosting.  
**Non-ML comparators:** Rule A *premium tier*, Rule B *crowded route*, Rule C *smallest slack first*.  
**Metrics that matter here:** ROC-AUC for ranking, and **precision@15 per day** — the business can only touch 15 consignments per operating day.""")

nb.md("""## A. Load selected train data and demonstrate sampling
Random sampling picks rows at random; stratified sampling preserves the 0/1 class share. For dispatches, however, a random split would put consignments from the **same route / driver / day** on both sides, so **model validation stays chronological**.""")

nb.step("Read the feature manifest, selected list and TRAIN matrix",
"The final features are fixed in Notebook 01 — no re-selection here.",
"`train_model_selected.csv`, `feature_manifest.json`, `train_engineered_ALL_features.csv` (raw columns for rule baselines).",
"A matrix with only selected standardised predictors plus targets and segment columns.",
"""from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.model_selection import train_test_split, TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score

project = Path.cwd()
if not (project/'data'/'processed'/'train_model_selected.csv').exists():
    project = project.parent
(project/'reports').mkdir(exist_ok=True); (project/'models').mkdir(exist_ok=True)
FIG_DIR = project/'reports'/'figures'
plt.rcParams.update({'figure.dpi':100,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False})
CAPACITY_PER_DAY, COST_INTERVENTION, COST_MISS = 15, 120, 350

with open(project/'artifacts'/'feature_manifest.json') as file:
    manifest = json.load(file)
features = manifest['features']
train = pd.read_csv(project/'data'/'processed'/'train_model_selected.csv')
assert train['dispatch_date'].max() == '2026-03-31'
assert not train[features].isna().any().any()
print('Train rows:', len(train), '| Features:', len(features))
display(train[['consignment_id','dispatch_date','partition'] + features[:3] + ['missed_promise']].head(3))""")

nb.step("Randomly sample 1,000 rows — demonstration only",
"Random sampling does not explicitly preserve the missed / on-time balance.",
"`train` with `missed_promise` = 0 / 1.",
"Original vs random-sample miss rate; not used for validation.",
"""random_sample = train.sample(n=1000, random_state=42)
print('Original miss rate:', round(train['missed_promise'].mean(),3))
print('Random 1000 miss rate:', round(random_sample['missed_promise'].mean(),3))
display(random_sample[['consignment_id','route_id','dispatch_date','missed_promise']].head())""")

nb.step("Stratified sample of 1,000 rows — demonstration only",
"Stratification keeps the class proportions by sampling within each class.",
"`train['missed_promise']` as the strata variable.",
"Stratified rate very close to the original; still not our validation scheme.",
"""stratified_sample, unused = train_test_split(train, train_size=1000, stratify=train['missed_promise'], random_state=42)
print('Original rate:', round(train['missed_promise'].mean(),3))
print('Stratified 1000 rate:', round(stratified_sample['missed_promise'].mean(),3))
print('Routes in the random sample that ALSO have siblings left in the rest of the data:',
      int(random_sample['route_id'].isin(train.drop(random_sample.index)['route_id']).sum()), 'of 1000  <- this is the leakage a random split would create')""")

nb.step("Create chronological development and validation datasets",
"A validation row must be later than every development row (the way tomorrow's dispatches are scored).",
"`partition` column written in Notebook 01.",
"Sizes, dates and class rates of both partitions.",
"""dev = train[train['partition']=='development'].copy()
valid = train[train['partition']=='validation'].copy()
print('Development:', len(dev), dev['dispatch_date'].min(), dev['dispatch_date'].max())
print('Validation :', len(valid), valid['dispatch_date'].min(), valid['dispatch_date'].max())
print('Class rates:', round(dev['missed_promise'].mean(),3), round(valid['missed_promise'].mean(),3))
assert dev['dispatch_date'].max() < valid['dispatch_date'].min()

# the business metric: for each operating day take the 15 highest-risk consignments
def daily_top15(frame, score_col):
    top = frame.sort_values(['dispatch_date', score_col], ascending=[True, False]).groupby('dispatch_date').head(CAPACITY_PER_DAY)
    return {'days': frame['dispatch_date'].nunique(), 'flagged': len(top), 'precision_at_15': top['missed_promise'].mean(),
            'misses_caught': int(top['missed_promise'].sum()), 'share_of_all_misses': top['missed_promise'].sum()/frame['missed_promise'].sum()}
print('Random-pick benchmark for precision@15 = base miss rate =', round(valid['missed_promise'].mean(),3))""")

nb.md("""## B. Model 1 — Logistic regression via Maximum Likelihood
`LogisticRegression(C=1e10)` is an unpenalised fit, i.e. **maximum likelihood**. Coefficients (odds ratios) and Wald z-tests make this the explainable baseline for the controllers. Validation probabilities come from months the model never saw.""")

nb.step("Fit MLE logistic regression on development and score validation",
"The interpretable baseline; the intercept is included explicitly.",
"Standardised selected features in `dev`.",
"Validation AUC, precision@15 and a Wald coefficient table.",
"""model_1 = LogisticRegression(C=1e10, max_iter=3000)
model_1.fit(dev[features], dev['missed_promise'])
p_1 = model_1.predict_proba(valid[features])[:,1]
auc_1 = roc_auc_score(valid['missed_promise'], p_1)
print('Model 1 - Logistic MLE validation AUC:', round(auc_1,4))

Xd = np.column_stack([np.ones(len(dev)), dev[features].values])
beta = np.concatenate([model_1.intercept_, model_1.coef_[0]])
p_dev = 1/(1+np.exp(-(Xd @ beta))); W = p_dev*(1-p_dev)
se = np.sqrt(np.diag(np.linalg.inv(Xd.T @ (Xd*W[:,None]))))
wald = pd.DataFrame({'coef':beta, 'odds_ratio_per_1sd':np.exp(beta), 'std_err':se, 'z':beta/se, 'p_value':2*norm.sf(np.abs(beta/se))}, index=['const']+features)
display(wald.sort_values('z', key=abs, ascending=False).round(4))""")

nb.md("""## C. Model 2 — Decision tree with chronological K-fold CV
In cross-validation we train on some folds and validate on others. Shuffled K-fold would let *future weeks* inform *earlier weeks* and let route siblings leak across folds. We use **4 expanding-window `TimeSeriesSplit` folds over WEEKS** — the time-aware version of K-fold.""")

nb.step("Tune tree depth with four expanding week-folds",
"A shallow tree has high bias; a deep one overfits. We compare depths 3, 4, 5, 6 and 8.",
"Development weeks in order; each fold validates on weeks after its training weeks.",
"Mean AUC by depth, and the chosen depth.",
"""dev['week'] = pd.to_datetime(dev['dispatch_date']).dt.to_period('W').astype(str)
dev_weeks = np.array(sorted(dev['week'].unique()))
tscv = TimeSeriesSplit(n_splits=4)
cv_results = []
for depth in [3,4,5,6,8]:
    for fold, (tr_idx, va_idx) in enumerate(tscv.split(dev_weeks), 1):
        fold_train = dev[dev['week'].isin(dev_weeks[tr_idx])]
        fold_valid = dev[dev['week'].isin(dev_weeks[va_idx])]
        tree = DecisionTreeClassifier(max_depth=depth, min_samples_leaf=100, random_state=42)
        tree.fit(fold_train[features], fold_train['missed_promise'])
        cv_results.append([depth, fold, roc_auc_score(fold_valid['missed_promise'], tree.predict_proba(fold_valid[features])[:,1])])
cv_table = pd.DataFrame(cv_results, columns=['max_depth','fold','auc'])
display(cv_table.groupby('max_depth')['auc'].agg(['mean','std']).round(4))
best_depth = int(cv_table.groupby('max_depth')['auc'].mean().idxmax())
print('Selected depth:', best_depth, '| weeks in development:', len(dev_weeks))
cv_table.to_csv(project/'reports'/'decision_tree_cv_folds.csv', index=False)""")

nb.step("Fit the selected tree on development and score validation",
"Use the CV-selected depth; no test scores involved.",
"`best_depth`, `min_samples_leaf=100`.",
"Model 2 validation AUC.",
"""model_2 = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=100, random_state=42)
model_2.fit(dev[features], dev['missed_promise'])
p_2 = model_2.predict_proba(valid[features])[:,1]
auc_2 = roc_auc_score(valid['missed_promise'], p_2)
print('Model 2 - Decision tree validation AUC:', round(auc_2,4))""")

nb.md("""## D. Model 3 — Random Forest and Model 4 — Gradient Boosting
A random forest averages many bootstrapped trees (lower variance than one tree). Gradient boosting adds trees sequentially to correct current errors. We keep parameters transparent; early stopping is **off** because its default random hold-out would mix weeks.""")

nb.step("Train Random Forest and Gradient Boosting; evaluate on validation",
"Two strong ensemble baselines with only a handful of parameters.",
"Selected standardised features.",
"Model 3 and Model 4 validation AUC.",
"""model_3 = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=40, n_jobs=-1, random_state=42)
model_3.fit(dev[features], dev['missed_promise'])
p_3 = model_3.predict_proba(valid[features])[:,1]
auc_3 = roc_auc_score(valid['missed_promise'], p_3)
print('Model 3 - Random Forest validation AUC:', round(auc_3,4))

model_4 = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=5.0,
                                         early_stopping=False, random_state=42)
model_4.fit(dev[features], dev['missed_promise'])
p_4 = model_4.predict_proba(valid[features])[:,1]
auc_4 = roc_auc_score(valid['missed_promise'], p_4)
print('Model 4 - GBM validation AUC:', round(auc_4,4))""")

nb.md("""## E. Non-ML comparators (manual rules) on the same validation months
Rules are turned into scores so they can also be ranked inside each day: **A** premium tier (Priority = 2, Same-day = 1, Standard = 0), **B** crowded route (more planned stops = higher), **C** smallest slack first (less slack after delay = higher).""")

nb.step("Score the three manual rules on validation",
"A model is only worth deploying if it beats simple rules that cost nothing.",
"Raw (unscaled) `planned_stops` and `slack_after_delay_min` from `train_engineered_ALL_features.csv`.",
"Rule scores attached to `valid`.",
"""raw = pd.read_csv(project/'data'/'processed'/'train_engineered_ALL_features.csv', usecols=['consignment_id','planned_stops','slack_after_delay_min'])
raw = raw.rename(columns={'planned_stops':'raw_planned_stops','slack_after_delay_min':'raw_slack_after_delay_min'})
valid = valid.merge(raw, on='consignment_id', how='left', validate='one_to_one')
valid['rule_A_premium'] = valid['segment_service_tier'].map({'Priority':2, 'Same-day':1, 'Standard':0})
valid['rule_B_crowded'] = valid['raw_planned_stops']
valid['rule_C_min_slack'] = -valid['raw_slack_after_delay_min']
for col in ['rule_A_premium','rule_B_crowded','rule_C_min_slack']:
    print(col, 'validation AUC:', round(roc_auc_score(valid['missed_promise'], valid[col]),4))
valid['Logistic_MLE'] = p_1; valid['Decision_Tree'] = p_2; valid['Random_Forest'] = p_3; valid['GBM'] = p_4""")

nb.md("""## F. Choose the winner on VALIDATION and save final models
The external holdout (Apr–Jun 2026) has not been loaded. We choose the winner by **validation ROC-AUC** (threshold-free) and **report precision@15/day alongside**. A decision threshold is picked on **validation F1** (a simple classroom rule) and compared with the economic break-even. Then every model is refit on all training months and saved. No model is fitted or tuned in Notebook 03.""")

nb.step("Leaderboard: four models and three rules",
"Pick the highest AUC as the winner; also see who is best where it counts (top 15 per day).",
"Validation probabilities / rule scores.",
"Sorted leaderboard with AUC, average precision, precision@15/day and share of all misses captured.",
"""rows = []
for name in ['Logistic_MLE','Decision_Tree','Random_Forest','GBM','rule_A_premium','rule_B_crowded','rule_C_min_slack']:
    t = daily_top15(valid, name)
    rows.append([name, roc_auc_score(valid['missed_promise'], valid[name]), average_precision_score(valid['missed_promise'], valid[name]),
                 t['precision_at_15'], t['share_of_all_misses']])
leaderboard = pd.DataFrame(rows, columns=['model','validation_auc','average_precision','precision_at_15_per_day','share_of_misses_in_top15']).sort_values('validation_auc', ascending=False)
display(leaderboard.round(4))
leaderboard.to_csv(project/'reports'/'validation_leaderboard.csv', index=False)
ml_only = leaderboard[leaderboard['model'].isin(['Logistic_MLE','Decision_Tree','Random_Forest','GBM'])]
best_model = ml_only.iloc[0]['model']
print('Winner on VALIDATION AUC:', best_model)
fig, ax = plt.subplots(figsize=(8.5,3.8))
colors = ['#2E6F9E' if m in ['Logistic_MLE','Decision_Tree','Random_Forest','GBM'] else '#B0B7BD' for m in leaderboard['model']]
ax.barh(leaderboard['model'][::-1], leaderboard['validation_auc'][::-1], color=colors[::-1]); ax.set_xlim(0.5, leaderboard['validation_auc'].max()+0.03)
ax.set_title('Figure 14 — Validation ROC-AUC: models (blue) vs manual rules (grey)'); ax.set_xlabel('ROC-AUC (Jan-Mar 2026)')
plt.tight_layout(); plt.savefig(FIG_DIR/'model_01_validation_leaderboard.png', dpi=120); plt.show()""")

nb.step("Fix a decision threshold using VALIDATION data, not test",
"AUC ranks scores; to turn probabilities into 0 / 1 alerts we need a cut-off. We also compare with the economic break-even 120 / 350 = 0.343.",
"Winner's validation probabilities.",
"Threshold table, the F1-optimal threshold, and the saved `model_selection.json`.",
"""p_winner = np.asarray(valid[best_model])
threshold_rows = []
for threshold in np.arange(0.10, 0.81, 0.05):
    predicted = (p_winner >= threshold).astype(int)
    threshold_rows.append([round(float(threshold),2), predicted.mean(), precision_score(valid['missed_promise'], predicted, zero_division=0),
                           recall_score(valid['missed_promise'], predicted, zero_division=0), f1_score(valid['missed_promise'], predicted, zero_division=0)])
threshold_table = pd.DataFrame(threshold_rows, columns=['threshold','share_flagged','precision','recall','f1'])
chosen_threshold = float(threshold_table.sort_values('f1', ascending=False).iloc[0]['threshold'])
break_even = COST_INTERVENTION/COST_MISS
print('Frozen validation threshold (max F1):', chosen_threshold, '| economic break-even probability (100% fix rate):', round(break_even,3))
display(threshold_table.round(3))
threshold_table.to_csv(project/'reports'/'validation_thresholds.csv', index=False)
with open(project/'artifacts'/'model_selection.json','w') as file:
    json.dump({'best_model':best_model, 'threshold':chosen_threshold, 'break_even_probability':round(break_even,4),
               'selection':'Highest validation AUC; threshold maximises validation F1', 'tree_depth':best_depth}, file, indent=2)""")

nb.step("Odds ratios of the logistic model (explainable output for controllers)",
"A controller needs reasons, not only a score. Each odds ratio is the change in odds of a miss for +1 standard deviation (or 0 -> 1 for a dummy).",
"Wald table from Model 1.",
"Figure 15 and the top drivers in plain words.",
"""odds = wald.drop(index='const').sort_values('odds_ratio_per_1sd')
fig, ax = plt.subplots(figsize=(8,6))
ax.barh(odds.index, odds['odds_ratio_per_1sd']-1, left=1, color=['#2E6F9E' if v<1 else '#C0392B' for v in odds['odds_ratio_per_1sd']])
ax.axvline(1, color='black', lw=0.8); ax.set_xlabel('odds ratio per +1 SD  (1 = no effect)')
ax.set_title('Figure 15 — Logistic regression odds ratios (development fit)'); plt.tight_layout(); plt.savefig(FIG_DIR/'model_02_odds_ratios.png', dpi=120); plt.show()
print('Biggest risk REDUCERS :', odds.head(3)['odds_ratio_per_1sd'].round(2).to_dict())
print('Biggest risk RAISERS  :', odds.tail(3)['odds_ratio_per_1sd'].round(2).to_dict())""")

nb.step("Refit ALL four models on full TRAIN (Mar 2025 - Mar 2026), then save the pickles",
"The only holdout scoring happens in Notebook 03. Refit after validation selection to use all available months.",
"All training rows, selected features.",
"Four `.pkl` files in `models/`; these are FINAL before the test is seen.",
"""full_X = train[features]; full_y = train['missed_promise']
models_dir = project/'models'
final_logistic = LogisticRegression(C=1e10, max_iter=3000).fit(full_X, full_y)
final_tree = DecisionTreeClassifier(max_depth=best_depth, min_samples_leaf=100, random_state=42).fit(full_X, full_y)
final_rf = RandomForestClassifier(n_estimators=200, max_depth=10, min_samples_leaf=40, n_jobs=-1, random_state=42).fit(full_X, full_y)
final_gbm = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, l2_regularization=5.0,
                                           early_stopping=False, random_state=42).fit(full_X, full_y)
for fname, mdl in [('model_1_logistic_mle.pkl',final_logistic), ('model_2_decision_tree.pkl',final_tree),
                   ('model_3_random_forest.pkl',final_rf), ('model_4_gbm.pkl',final_gbm)]:
    with open(models_dir/fname,'wb') as file:
        pickle.dump(mdl, file)
final_coef = pd.DataFrame({'feature':features, 'coef':final_logistic.coef_[0], 'odds_ratio_per_1sd':np.exp(final_logistic.coef_[0])}).sort_values('coef')
final_coef.to_csv(project/'reports'/'logistic_final_coefficients.csv', index=False)
print('Saved:', sorted(p.name for p in models_dir.glob('*.pkl')))
print('Still have not opened the Apr-Jun 2026 test set.')""")

run(nb, '/home/claude/repo/notebooks/02_Train_Validate_Models.ipynb', '/home/claude/repo/notebooks')
