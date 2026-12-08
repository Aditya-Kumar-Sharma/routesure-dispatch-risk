import sys; sys.path.insert(0,'.')
from nbtools import NB, run
nb=NB()

nb.md("""# 03 — Final untouched holdout scoring and evaluation (RouteSure)

**Open this notebook ONLY after 01 and 02 have saved everything.** This is the **first time** the holdout (dispatches **1 Apr – 16 Jun 2026**) is loaded for analysis. We do **not fit** medians, caps, encoders, PCA, scalers or models on test data. We only `load` the fitted artifacts and call `clip`, `fillna`, `transform` and `predict`.

The winning model and the classification threshold were **frozen on VALIDATION** in Notebook 02.

**Metrics:** ROC-AUC, confusion matrix, precision / recall / F1, precision–recall trade-off by threshold, decile calibration, and — because the business can only touch **15 consignments per operating day** — **precision@15 per day, misses caught and ₹ economics**, plus performance by **service tier** and **depot**.""")

nb.md("""## A. Load untouched test once, then apply every TRAIN-fitted rule
No `.fit()` in this section. We replay exactly the same order: caps -> missing flags -> medians -> category levels / dummies -> PCA scaler -> PCA -> final scaler.""")

nb.step("Load the feature manifest, frozen selection and untouched test data",
"Everything uses artifacts from Notebook 01 / 02; no target-derived values are estimated on test.",
"`test_raw_UNTOUCHED.csv`, `feature_manifest.json`, `model_selection.json`.",
"Test shape, frozen features, frozen winner and threshold.",
"""from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (roc_auc_score, roc_curve, confusion_matrix, ConfusionMatrixDisplay, precision_score, recall_score,
                             f1_score, accuracy_score, precision_recall_curve, average_precision_score)

project = Path.cwd()
if not (project/'data'/'processed'/'test_raw_UNTOUCHED.csv').exists():
    project = project.parent
FIG_DIR = project/'reports'/'figures'
plt.rcParams.update({'figure.dpi':100,'axes.grid':True,'grid.alpha':.25,'axes.spines.top':False,'axes.spines.right':False})
CAPACITY_PER_DAY, COST_INTERVENTION, COST_MISS = 15, 120, 350

with open(project/'artifacts'/'feature_manifest.json') as file:
    manifest = json.load(file)
with open(project/'artifacts'/'model_selection.json') as file:
    selection = json.load(file)
features = manifest['features']
test_raw = pd.read_csv(project/'data'/'processed'/'test_raw_UNTOUCHED.csv', parse_dates=['actual_departure_at'])
assert test_raw['dispatch_date'].min() >= '2026-04-01'
print('Untouched holdout rows:', len(test_raw), '| days:', test_raw['dispatch_date'].nunique(), '|', test_raw['dispatch_date'].min(), 'to', test_raw['dispatch_date'].max())
print('Feature count:', len(features))
print('Frozen winner:', selection['best_model'], '| validation threshold:', selection['threshold'], '| break-even probability:', selection['break_even_probability'])""")

nb.step("Load saved clipping limits, medians, flags and category levels",
"This is the EXACT configuration learned on the development period.",
"`outlier_caps.csv`, `train_medians.json`, `missing_indicator_cols.json`, `category_levels.json`, `pca_input_features.json`.",
"Cap table head and the list of missing-flag columns.",
"""caps = pd.read_csv(project/'artifacts'/'outlier_caps.csv', index_col=0)
with open(project/'artifacts'/'train_medians.json') as file: medians = json.load(file)
with open(project/'artifacts'/'missing_indicator_cols.json') as file: missing_cols = json.load(file)
with open(project/'artifacts'/'category_levels.json') as file: category_levels = json.load(file)
with open(project/'artifacts'/'pca_input_features.json') as file: pca_inputs = json.load(file)
with open(project/'artifacts'/'dummy_columns.json') as file: dummy_cols = json.load(file)
print('Numeric cap columns:', len(caps), '| missing flags:', missing_cols)
display(caps.head(3))""")

nb.step("Replay train-derived caps, flags and medians on TEST",
"Transformation only: NO medians or percentiles are fitted using the holdout.",
"A test row can have a missing driver history; the flag is created before imputation.",
"Zero missing numeric values and the same flag columns.",
"""test = test_raw.copy()
for col in caps.index:
    test[col] = test[col].clip(lower=caps.loc[col,'lower'], upper=caps.loc[col,'upper'])
for col in missing_cols:
    test[col+'_missing'] = test[col].isna().astype(int)
for col in medians:
    test[col] = test[col].fillna(medians[col])
print('Remaining missing values in saved numeric columns:', int(test[list(medians)].isna().sum().sum()))
print('Test rows flagged as missing driver history:', int(test['driver_miss_rate_60d_missing'].sum()))""")

nb.step("Replay training category levels and dummy column order",
"A new category cannot add new columns or change their order in a saved model.",
"Known tiers / access types become dummy flags; an unseen value becomes all-zero for that block.",
"Dummy names that match the training artifact.",
"""test['segment_service_tier'] = test['service_tier']
test['segment_depot'] = test['depot_id']
for col in category_levels:
    test[col] = pd.Categorical(test[col].fillna('Unknown').astype(str), categories=category_levels[col])
test = pd.get_dummies(test, columns=list(category_levels.keys()), drop_first=True, dtype=int)
for col in dummy_cols:
    if col not in test.columns:
        test[col] = 0
print('Expected dummy columns:', len(dummy_cols))
display(test[['consignment_id','segment_service_tier'] + [c for c in dummy_cols if c.startswith('service_tier')]].head(3))""")

nb.step("Transform TEST with the saved PCA scaler and PCA",
"The workload axes were learned on development only; here we only call `.transform`.",
"The six route-workload columns after cap / median replay.",
"Three principal-component scores per test consignment.",
"""with open(project/'artifacts'/'pca_scaler.pkl','rb') as file: pca_scaler = pickle.load(file)
with open(project/'artifacts'/'pca_3_axes.pkl','rb') as file: pca = pickle.load(file)
pca_scores = pca.transform(pca_scaler.transform(test[pca_inputs]))
for i in range(3):
    test['pca_'+str(i+1)] = pca_scores[:,i]
display(test[['consignment_id','route_id','pca_1','pca_2','pca_3']].head(3).round(3))""")

nb.step("Apply the selected feature contract and the final saved scaler",
"Reproduces the exact numeric columns and scale every saved model expects.",
"Selected features + saved `final_scaler.pkl`.",
"`test_model` with ids, labels and standardised features; no nulls. Engineered test data is saved.",
"""with open(project/'artifacts'/'final_scaler.pkl','rb') as file: final_scaler = pickle.load(file)
assert all(x in test.columns for x in features)
X_test = pd.DataFrame(final_scaler.transform(test[features]), columns=features, index=test.index)
keep_ids = ['consignment_id','route_id','dispatch_date','segment_service_tier','segment_depot']
test_model = test[keep_ids + ['missed_promise','not_delivered','delivered_late']].copy()
test_model[features] = X_test
assert not test_model[features].isna().any().any()
print('Score matrix:', test_model.shape)
test.to_csv(project/'data'/'processed'/'test_engineered_ALL_features.csv', index=False)
test_model.to_csv(project/'data'/'processed'/'test_model_selected.csv', index=False)
display(test_model.head(3).round(2))""")

nb.md("""## B. Load saved models and score the untouched holdout
**All four models are fixed before this notebook.** Comparing all four on test is a final report only; picking new hyper-parameters from these results would turn the test set into a validation set.""")

nb.step("Open all four trained model pickles and score the test",
"No training, optimisation, threshold tuning or retraining is allowed here.",
"`model_1_logistic_mle.pkl` ... `model_4_gbm.pkl`.",
"A `scores` DataFrame with four probabilities, the three manual-rule scores and the actual target.",
"""models = {}
for name, fname in [('Logistic_MLE','model_1_logistic_mle.pkl'), ('Decision_Tree','model_2_decision_tree.pkl'),
                    ('Random_Forest','model_3_random_forest.pkl'), ('GBM','model_4_gbm.pkl')]:
    with open(project/'models'/fname,'rb') as file:
        models[name] = pickle.load(file)
scores = test_model[['consignment_id','route_id','dispatch_date','segment_service_tier','segment_depot','missed_promise']].copy()
for name, mdl in models.items():
    scores[name] = mdl.predict_proba(test_model[features])[:,1]
# manual rules (same definitions as validation, raw capped columns)
scores['rule_A_premium'] = scores['segment_service_tier'].map({'Priority':2, 'Same-day':1, 'Standard':0})
scores['rule_B_crowded'] = test['planned_stops'].values
scores['rule_C_min_slack'] = -test['slack_after_delay_min'].values
print(scores.shape, '| test miss rate:', round(scores['missed_promise'].mean(),3))
display(scores.head(5).round(3))""")

nb.step("Test metric summary using the VALIDATION-frozen threshold",
"AUC uses continuous scores; the other metrics use one frozen threshold across the four models.",
"Actual `missed_promise` and the four saved estimators' probabilities.",
"ROC-AUC, average precision, accuracy, precision, recall and F1 per model, with manual-rule AUCs beneath.",
"""threshold = selection['threshold']
model_names = ['Logistic_MLE','Decision_Tree','Random_Forest','GBM']
metrics_rows = []
for model_name in model_names:
    prob = scores[model_name]; predicted = (prob >= threshold).astype(int)
    metrics_rows.append([model_name, roc_auc_score(scores['missed_promise'], prob), average_precision_score(scores['missed_promise'], prob),
                         accuracy_score(scores['missed_promise'], predicted), precision_score(scores['missed_promise'], predicted, zero_division=0),
                         recall_score(scores['missed_promise'], predicted, zero_division=0), f1_score(scores['missed_promise'], predicted, zero_division=0)])
metrics = pd.DataFrame(metrics_rows, columns=['model','roc_auc','average_precision','accuracy','precision','recall','f1'])
display(metrics.sort_values('roc_auc', ascending=False).round(3))
rule_auc = {r: round(roc_auc_score(scores['missed_promise'], scores[r]),3) for r in ['rule_A_premium','rule_B_crowded','rule_C_min_slack']}
print('Manual-rule ROC-AUC on test:', rule_auc)
metrics.to_csv(project/'reports'/'test_model_metrics.csv', index=False)""")

nb.md("""## C. Evaluate the pre-selected winner using the held-out outcomes
The winner was chosen by validation AUC. Nothing below changes the saved model or cut-off.""")

nb.step("Confusion matrix: TP, TN, FP and FN",
"Translate probabilities into operational right and wrong decisions.",
"Winning model score, validation cut-off, target `missed_promise`.",
"A labelled 2x2 matrix and raw counts.",
"""winner = selection['best_model']
scores['winning_probability'] = scores[winner]
scores['predicted_class'] = (scores['winning_probability'] >= threshold).astype(int)
cm = confusion_matrix(scores['missed_promise'], scores['predicted_class'])
print('TN, FP, FN, TP:', cm[0,0], cm[0,1], cm[1,0], cm[1,1])
fig, ax = plt.subplots(figsize=(4.6,4))
ConfusionMatrixDisplay(cm, display_labels=['On time','Missed']).plot(cmap='Blues', values_format='d', ax=ax, colorbar=False)
ax.set_title('Figure 16 - TEST confusion matrix: ' + winner + ' @ ' + str(threshold)); ax.grid(False)
plt.tight_layout(); plt.savefig(FIG_DIR/'model_03_confusion_matrix.png', dpi=120); plt.show()
print('Alerts raised per day at the frozen threshold:', round(scores['predicted_class'].sum()/scores['dispatch_date'].nunique(),1), '(capacity is 15)')""")

nb.step("ROC curves: four models and the smallest-slack rule",
"Compare true-positive vs false-positive rates across all thresholds; no threshold is reselected here.",
"Probabilities and labels on TEST.",
"One ROC plot with AUC in the legend.",
"""plt.figure(figsize=(7,5))
for model_name in model_names + ['rule_C_min_slack']:
    fpr, tpr, cutoffs = roc_curve(scores['missed_promise'], scores[model_name])
    area = roc_auc_score(scores['missed_promise'], scores[model_name])
    plt.plot(fpr, tpr, label=model_name + ' AUC=' + str(round(area,3)), ls='--' if model_name.startswith('rule') else '-')
plt.plot([0,1],[0,1], ':', color='gray'); plt.xlabel('False positive rate'); plt.ylabel('True positive rate / recall')
plt.title('Figure 17 - ROC on the untouched holdout'); plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR/'model_04_test_roc.png', dpi=120); plt.show()""")

nb.step("Deciles: rank by probability, compare predicted vs actual miss rates",
"If probabilities are calibrated, average predicted and observed rates are similar; top deciles should have clearly higher actual rates.",
"Winning-model probability and the actual 0 / 1.",
"10 rows of average predicted probability and actual miss rate, plus Figure 18.",
"""scores['decile'] = 10 - pd.qcut(scores['winning_probability'].rank(method='first'), q=10, labels=False)
deciles = scores.groupby('decile').agg(consignments=('missed_promise','size'), actual_miss_rate=('missed_promise','mean'),
                                       mean_predicted_probability=('winning_probability','mean')).sort_index()
display(deciles.round(3))
deciles.to_csv(project/'reports'/'test_deciles.csv')
plt.figure(figsize=(8,4))
plt.plot(deciles.index, deciles['actual_miss_rate'], marker='o', label='Actual miss rate', color='#C0392B')
plt.plot(deciles.index, deciles['mean_predicted_probability'], marker='s', label='Mean predicted probability', color='#2E6F9E')
plt.xticks(range(1,11)); plt.xlabel('Risk decile (1 = highest score)'); plt.ylabel('Miss rate'); plt.title('Figure 18 - Decile actual vs predicted (TEST)')
plt.legend(); plt.tight_layout(); plt.savefig(FIG_DIR/'model_05_decile_calibration.png', dpi=120); plt.show()
print('Top-decile miss rate %.3f vs bottom-decile %.3f  (ratio %.1fx)' % (deciles.loc[1,'actual_miss_rate'], deciles.loc[10,'actual_miss_rate'], deciles.loc[1,'actual_miss_rate']/deciles.loc[10,'actual_miss_rate']))""")

nb.md("""## D. Precision–recall trade-off across thresholds
Precision and recall are drawn **against the threshold** on the same axes with F1; the frozen validation cut-off and the economic break-even are marked. Their crossing on test is **not** a licence to re-tune: business costs and the 15-per-day capacity matter more. **Do not change the threshold because of what the test set shows.**""")

nb.step("Precision, recall and F1 versus many thresholds",
"A higher threshold raises precision and lowers recall.",
"Every test probability, thresholds 0.05 - 0.90.",
"Threshold table and Figure 19 (diagnostics only).",
"""pr_rows = []
for cut in np.arange(0.05, 0.91, 0.025):
    y_pred = (scores['winning_probability'] >= cut).astype(int)
    pr_rows.append([round(float(cut),3), y_pred.mean(), precision_score(scores['missed_promise'], y_pred, zero_division=0),
                    recall_score(scores['missed_promise'], y_pred, zero_division=0), f1_score(scores['missed_promise'], y_pred, zero_division=0)])
pr_table = pd.DataFrame(pr_rows, columns=['threshold','share_flagged','precision','recall','f1'])
close_index = (pr_table['precision']-pr_table['recall']).abs().idxmin()
crossing = float(pr_table.loc[close_index,'threshold'])
print('Precision ~ recall crossing (diagnostic only):', crossing, '| VALIDATION-frozen threshold:', threshold, '| break-even:', selection['break_even_probability'])
display(pr_table.iloc[::4].round(3))
pr_table.to_csv(project/'reports'/'test_precision_recall_by_threshold.csv', index=False)
plt.figure(figsize=(9,4.6))
plt.plot(pr_table['threshold'], pr_table['precision'], label='Precision'); plt.plot(pr_table['threshold'], pr_table['recall'], label='Recall')
plt.plot(pr_table['threshold'], pr_table['f1'], label='F1', ls='--')
plt.axvline(crossing, color='gray', ls=':', label='P~R on TEST (do not tune)'); plt.axvline(threshold, color='black', ls='--', label='Frozen validation cut-off')
plt.axvline(selection['break_even_probability'], color='#E07B39', ls='-.', label='Economic break-even 0.343')
plt.xlabel('Classification threshold'); plt.ylabel('Metric value'); plt.ylim(0,1); plt.title('Figure 19 - Threshold trade-off (TEST diagnostics)'); plt.legend(fontsize=8)
plt.tight_layout(); plt.savefig(FIG_DIR/'model_06_threshold_tradeoff.png', dpi=120); plt.show()""")

nb.step("Standard Precision-Recall curve",
"Recall on the x-axis, precision on the y-axis; average precision summarises ranking quality for an imbalanced target.",
"True test target, winning-model probabilities.",
"PR curve with average precision in the title.",
"""precision_values, recall_values, pr_thresholds = precision_recall_curve(scores['missed_promise'], scores['winning_probability'])
ap = average_precision_score(scores['missed_promise'], scores['winning_probability'])
plt.figure(figsize=(6.5,4.5)); plt.plot(recall_values, precision_values, color='#2E6F9E')
plt.axhline(scores['missed_promise'].mean(), color='gray', ls=':', label='base rate'); plt.legend()
plt.xlabel('Recall'); plt.ylabel('Precision'); plt.title('Figure 20 - Precision-Recall curve (AP=' + str(round(ap,3)) + ')')
plt.tight_layout(); plt.savefig(FIG_DIR/'model_07_pr_curve.png', dpi=120); plt.show()""")

nb.md("""## E. The business view: 15 interventions per operating day
The controller does not use a threshold; they take the **top 15 consignments of the day**. We compare the model with the three manual rules and with a random pick, then translate the result into ₹. **Fix rate** (share of flagged misses that an intervention actually saves) is **unknown** — there was no experiment — so we show a range.""")

nb.step("Precision@15 per day: model vs rules vs random",
"This is the number that decides whether the 15 daily slots are well spent.",
"`scores` sorted by day and risk.",
"Table with precision@15, misses caught per day, share of all misses and lift; Figure 21.",
"""def daily_top15(frame, score_col):
    top = frame.sort_values(['dispatch_date', score_col], ascending=[True, False]).groupby('dispatch_date').head(CAPACITY_PER_DAY)
    return top

n_days = scores['dispatch_date'].nunique(); base_rate = scores['missed_promise'].mean()
cap_rows = []
for name in [winner] + [m for m in model_names if m != winner] + ['rule_C_min_slack','rule_A_premium','rule_B_crowded']:
    top = daily_top15(scores, name)
    cap_rows.append([name, top['missed_promise'].mean(), top['missed_promise'].sum()/n_days, top['missed_promise'].sum()/scores['missed_promise'].sum(), top['missed_promise'].mean()/base_rate])
cap_rows.append(['random pick (expected)', base_rate, CAPACITY_PER_DAY*base_rate, CAPACITY_PER_DAY*n_days/len(scores), 1.0])
capacity_table = pd.DataFrame(cap_rows, columns=['ranking','precision_at_15','misses_caught_per_day','share_of_all_misses','lift_vs_random'])
display(capacity_table.round(3))
capacity_table.to_csv(project/'reports'/'test_capacity_top15.csv', index=False)
fig, ax = plt.subplots(figsize=(8.5,4))
colors = ['#2E6F9E' if n in model_names else ('#B0B7BD' if n.startswith('rule') else '#D9D9D9') for n in capacity_table['ranking']]
ax.barh(capacity_table['ranking'][::-1], capacity_table['precision_at_15'][::-1], color=colors[::-1])
ax.axvline(COST_INTERVENTION/COST_MISS, color='#E07B39', ls='-.', label='break-even precision at 100% fix rate (0.343)'); ax.legend(fontsize=8)
ax.set_xlabel('Precision of the 15 flagged consignments per day'); ax.set_title('Figure 21 - Top-15-per-day precision on the holdout')
plt.tight_layout(); plt.savefig(FIG_DIR/'model_08_precision_at_15.png', dpi=120); plt.show()""")

nb.step("Expected rupee value per day under different fix-rate assumptions",
"An intervention costs 120 and each saved miss is worth 350 — but only the share the controller can really fix.",
"Winner's precision@15 and misses caught per day.",
"Table of daily net value for fix rates 100 / 75 / 50 / 25 % and the break-even fix rate.",
"""top_w = daily_top15(scores, winner)
prec15 = top_w['missed_promise'].mean(); caught_per_day = top_w['missed_promise'].sum()/n_days
cost_per_day = CAPACITY_PER_DAY*COST_INTERVENTION
rand_caught = CAPACITY_PER_DAY*base_rate
econ_rows = []
for fix in [1.0, 0.75, 0.5, 0.25]:
    econ_rows.append([int(fix*100), round(caught_per_day*fix*COST_MISS - cost_per_day,0), round(rand_caught*fix*COST_MISS - cost_per_day,0)])
econ = pd.DataFrame(econ_rows, columns=['fix_rate_pct','model_net_inr_per_day','random_pick_net_inr_per_day'])
econ['model_advantage_inr_per_day'] = econ['model_net_inr_per_day'] - econ['random_pick_net_inr_per_day']
display(econ)
breakeven_fix = COST_INTERVENTION/(COST_MISS*prec15)
print('Winner precision@15: %.3f | misses caught per day: %.1f of 15 | daily intervention cost: INR %d' % (prec15, caught_per_day, cost_per_day))
print('Break-even fix rate for the model list: %.1f%%  (random pick would need %.1f%%)' % (100*breakeven_fix, 100*COST_INTERVENTION/(COST_MISS*base_rate)))
econ.to_csv(project/'reports'/'test_economics.csv', index=False)""")

nb.step("Stability of precision@15 by month",
"A model that is good only in one month is risky; the test covers Apr, May and the first half of Jun 2026 (monsoon onset).",
"Daily top-15 sets of the winner.",
"Precision@15 and base miss rate per month.",
"""scores['month'] = scores['dispatch_date'].str[:7]
top_w = daily_top15(scores, winner)
stab = pd.DataFrame({'base_miss_rate': scores.groupby('month')['missed_promise'].mean(),
                     'precision_at_15': top_w.groupby('month')['missed_promise'].mean(),
                     'auc': scores.groupby('month').apply(lambda d: roc_auc_score(d['missed_promise'], d['winning_probability']))})
stab['lift'] = stab['precision_at_15']/stab['base_miss_rate']
display(stab.round(3))""")

nb.md("""## F. Performance by segment (service tier and depot)
An overall AUC can hide weak groups. We report AUC, precision and recall at the frozen threshold, and how many of the daily top-15 slots each segment receives vs how many misses it contains.""")

nb.step("Segment results by service tier and by depot",
"Operations may be asked why Standard-tier or one depot gets few alerts.",
"`scores` with `segment_service_tier`, `segment_depot`.",
"Two tables and Figure 22.",
"""top_w = daily_top15(scores, winner)
seg_tables = {}
for seg_col in ['segment_service_tier','segment_depot']:
    rows = []
    for seg, d in scores.groupby(seg_col):
        pred = d['predicted_class']
        rows.append([seg, len(d), d['missed_promise'].mean(), roc_auc_score(d['missed_promise'], d['winning_probability']),
                     precision_score(d['missed_promise'], pred, zero_division=0), recall_score(d['missed_promise'], pred, zero_division=0),
                     (top_w[seg_col]==seg).sum()/len(top_w), d['missed_promise'].sum()/scores['missed_promise'].sum()])
    seg_tables[seg_col] = pd.DataFrame(rows, columns=['segment','rows','miss_rate','auc','precision','recall','share_of_top15_slots','share_of_all_misses'])
    display(seg_tables[seg_col].round(3))
seg_tables['segment_service_tier'].to_csv(project/'reports'/'test_segment_service_tier.csv', index=False)
seg_tables['segment_depot'].to_csv(project/'reports'/'test_segment_depot.csv', index=False)
fig, axes = plt.subplots(1,2, figsize=(11,3.8))
for ax, (seg_col, title) in zip(axes, [('segment_service_tier','Service tier'),('segment_depot','Depot')]):
    t = seg_tables[seg_col]; x = np.arange(len(t))
    ax.bar(x-0.2, t['share_of_all_misses'], 0.4, label='share of all misses', color='#B0B7BD'); ax.bar(x+0.2, t['share_of_top15_slots'], 0.4, label='share of top-15 slots', color='#2E6F9E')
    ax.set_xticks(x); ax.set_xticklabels(t['segment']); ax.set_title(title); ax.legend(fontsize=8)
fig.suptitle('Figure 22 - Who gets the 15 daily slots vs where the misses are'); plt.tight_layout(); plt.savefig(FIG_DIR/'model_09_segments.png', dpi=120); plt.show()""")

nb.md("""## G. What a controller actually receives: sample output rows
This answers the Step-3 question *"what is one prediction row, and how would the business act on it?"* Reason codes come from the **logistic model** (coefficient x standardised value) so each alert comes with a human-readable cause.""")

nb.step("Sample controller list for one busy test day (top 5 of 15)",
"A risk probability alone is hard to act on; the reasons tell the controller whether to call, check the address or re-sequence.",
"The busiest test day, winner probabilities and the logistic coefficients.",
"A five-row output table and the saved file with the full 15.",
"""busy_day = scores.groupby('dispatch_date').size().idxmax()
day = scores[scores['dispatch_date']==busy_day].copy()
day = day.sort_values('winning_probability', ascending=False).reset_index(drop=True)
day['rank_in_day'] = np.arange(1, len(day)+1)
coef = pd.Series(models['Logistic_MLE'].coef_[0], index=features)
contrib = test_model.loc[test_model['consignment_id'].isin(day['consignment_id']), ['consignment_id']+features].set_index('consignment_id')
contrib = contrib.loc[day['consignment_id']] * coef
reason_names = {'slack_after_delay_min':'tight slack to promise','dep_delay_min':'late departure','planned_stop_number':'late stop on route','fc_traffic_index':'high forecast traffic',
                'fc_rain_mm':'heavy forecast rain','geo_quality_score':'poor geocode','pca_1':'heavy route workload','service_tier_Standard':'Standard tier',
                'service_tier_Same-day':'Same-day tier','building_access_type_Restricted access':'restricted building access'}
def top_reasons(row, k):
    order = row.sort_values(ascending=False).index[:k]
    return [reason_names.get(c, c) for c in order]
day['reason_1'] = [top_reasons(contrib.iloc[i],2)[0] for i in range(len(day))]
day['reason_2'] = [top_reasons(contrib.iloc[i],2)[1] for i in range(len(day))]
day = day.merge(test[['consignment_id','planned_stop_number']], on='consignment_id', how='left')
controller_list = day[['dispatch_date','route_id','consignment_id','planned_stop_number','segment_service_tier','winning_probability','rank_in_day','reason_1','reason_2','missed_promise']].head(15)
controller_list = controller_list.rename(columns={'segment_service_tier':'service_tier','winning_probability':'risk_probability','missed_promise':'actual_outcome_for_audit'})
print('Day:', busy_day, '| consignments scored:', len(day))
display(controller_list.head(5).round(3))
print('Of the 15 flagged that day, actually missed:', int(controller_list['actual_outcome_for_audit'].sum()))
controller_list.round(4).to_csv(project/'reports'/'sample_controller_output_day.csv', index=False)""")

nb.md("""## H. Save scored data and write the business conclusion
None of these files is used to refit or retune any model. If test performance looked weak we would **return to Notebooks 01 / 02**, run an explicit new experiment on training / validation only, version the artifacts and evaluate on a *fresh* future period — repeatedly revising from the same holdout destroys its status as an untouched test.""")

nb.step("Save test scores and the combined reproducible model matrix",
"Keep the consignment grain plus every model's probability for audit.",
"`scores`, `train_model_selected.csv`, `test_model`.",
"CSV outputs under `data/processed/` and `reports/`, and `key_results.json` updated with the test numbers.",
"""scores.drop(columns=['month']).to_csv(project/'data'/'processed'/'test_scores_ALL_models.csv', index=False)
train_model = pd.read_csv(project/'data'/'processed'/'train_model_selected.csv')
all_model = pd.concat([train_model.drop(columns=['partition']), test_model], ignore_index=True)
assert not all_model.duplicated('consignment_id').any()
all_model.sort_values(['dispatch_date','route_id','consignment_id']).to_csv(project/'data'/'processed'/'ALL_dispatches_model_matrix.csv', index=False)
print('Test scores:', scores.shape, '| complete modelled matrix:', all_model.shape)

kr_path = project/'reports'/'key_results.json'
key_results = json.load(open(kr_path))
t_row = metrics[metrics['model']==winner].iloc[0]
key_results['test'] = {'winner':winner, 'threshold':threshold, 'rows':int(len(scores)), 'days':int(n_days), 'miss_rate':round(float(base_rate),4),
    'auc':round(float(t_row['roc_auc']),4), 'precision':round(float(t_row['precision']),4), 'recall':round(float(t_row['recall']),4), 'f1':round(float(t_row['f1']),4),
    'all_models_auc':{r['model']:round(float(r['roc_auc']),4) for _, r in metrics.iterrows()}, 'rule_auc':rule_auc,
    'precision_at_15':round(float(prec15),4), 'misses_caught_per_day':round(float(caught_per_day),2), 'random_precision_at_15':round(float(base_rate),4),
    'lift_at_15':round(float(prec15/base_rate),2), 'share_of_misses_in_top15':round(float(top_w['missed_promise'].sum()/scores['missed_promise'].sum()),4),
    'breakeven_fix_rate':round(float(breakeven_fix),4), 'capacity_table':capacity_table.round(4).to_dict(orient='records'),
    'economics':econ.to_dict(orient='records'), 'confusion':[int(cm[0,0]),int(cm[0,1]),int(cm[1,0]),int(cm[1,1])],
    'deciles_top_bottom':[round(float(deciles.loc[1,'actual_miss_rate']),4), round(float(deciles.loc[10,'actual_miss_rate']),4)],
    'segments_tier':seg_tables['segment_service_tier'].round(4).to_dict(orient='records')}
json.dump(key_results, open(kr_path,'w'), indent=2, default=str)
print('Final outputs saved. No .fit() or test-based tuning done in notebook 03.')""")

nb.step("Business conclusion written from the actual test numbers",
"Link model quality to the 15-per-day capacity and the decision economics, without over-claiming.",
"All results above.",
"A short, honest summary the operations head can read.",
"""t = key_results['test']
print('BUSINESS CONCLUSION (holdout %s to %s, %d operating days, %d consignments)' % (scores['dispatch_date'].min(), scores['dispatch_date'].max(), t['days'], t['rows']))
print('-----')
print('1. Ranking quality: %s reaches ROC-AUC %.3f on untouched dispatches; the best free rule (smallest slack first) reaches %.3f, premium-tier rule %.3f, crowded-route rule %.3f.' % (t['winner'], t['auc'], t['rule_auc']['rule_C_min_slack'], t['rule_auc']['rule_A_premium'], t['rule_auc']['rule_B_crowded']))
print('2. At the daily capacity of 15: %.0f%% of the flagged consignments really miss (random pick: %.0f%%, lift %.1fx). That is about %.1f real misses caught per day out of 15, i.e. %.0f%% of all misses in the period.' % (100*t['precision_at_15'], 100*t['random_precision_at_15'], t['lift_at_15'], t['misses_caught_per_day'], 100*t['share_of_misses_in_top15']))
print('3. Economics: each intervention costs INR 120, a saved miss is worth INR 350. The list pays for itself only if the controller can fix at least %.0f%% of flagged misses (a random list would need %.0f%%).' % (100*t['breakeven_fix_rate'], 100*120/(350*t['random_precision_at_15'])))
print('4. Honest limits: model quality is moderate (AUC ~ %.2f); there is no experiment on whether calls save a delivery, so the INR figures are scenarios, not forecasts. The score ranks risk, it does not measure uplift.' % t['auc'])
print('5. Recommendation: pilot the top-15 list with reason codes for 4-6 weeks with a random hold-out group (to measure the real fix rate), report precision@15 and misses caught weekly, and re-fit monthly on a rolling window.')""")

run(nb, '/home/claude/repo/notebooks/03_Untouched_Test_Scoring.ipynb', '/home/claude/repo/notebooks')
