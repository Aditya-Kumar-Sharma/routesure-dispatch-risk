const pptxgen = require('pptxgenjs');
const { applyTheme } = require('/mnt/skills/public/pptx/scripts/apply_theme.js');
const D = require('./deck_data.json'); const T = D.test;
const pres = new pptxgen(); pres.layout = 'LAYOUT_16x9';
pres.title = 'RouteSure Dispatch Risk'; pres.author = 'Data Analyst';
const THEME = { name:'RouteSure', headFontFace:'Cambria', bodyFontFace:'Calibri',
  colors:{ dk1:'1B2A41', lt1:'FFFFFF', dk2:'324A5F', lt2:'EEF2F6', accent1:'F2A541', accent2:'D1495B', accent3:'2A9D8F', accent4:'3E5C76', accent5:'8FA3B5', accent6:'0F1B2D', hlink:'2A9D8F', folHlink:'8FA3B5' } };
const C = pres.SchemeColor;
const HEX = { navy:'1B2A41', amber:'F2A541', red:'D1495B', teal:'2A9D8F', slate:'3E5C76', mist:'EEF2F6', grey:'6B7C8F' };

pres.defineSlideMaster({ title:'TITLE_DARK', background:{ color:HEX.navy }, objects:[] });
pres.defineSlideMaster({ title:'CONTENT', background:{ color:'FFFFFF' }, slideNumber:{ x:9.2, y:5.2, w:0.5, h:0.3, fontSize:10, color:HEX.grey, align:'right' },
  objects:[
    { placeholder:{ options:{ name:'title', type:'title', x:0.5, y:0.3, w:9.0, h:0.7, fontFace:'Cambria', fontSize:28, bold:true, color:C.text1, valign:'middle', align:'left', margin:0 }, text:'' } }
  ] });
pres.defineSlideMaster({ title:'CLOSE_DARK', background:{ color:HEX.navy }, slideNumber:{ x:9.2, y:5.2, w:0.5, h:0.3, fontSize:10, color:'8FA3B5', align:'right' },
  objects:[ { placeholder:{ options:{ name:'title', type:'title', x:0.5, y:0.3, w:9.0, h:0.7, fontFace:'Cambria', fontSize:28, bold:true, color:C.background1, valign:'middle', align:'left', margin:0 }, text:'' } } ] });

const pct = v => (100*v).toFixed(0)+'%';
function sub(slide, text){ slide.addText(text, { x:0.5, y:1.0, w:9.0, h:0.4, fontSize:14, color:HEX.grey, italic:true, margin:0, isTextBox:true, objectName:'Message' }); }
function stat(slide, x, y, w, big, label, color, size){
  slide.addShape(pres.ShapeType.roundRect, { x, y, w, h:1.15, fill:{ color:HEX.mist }, rectRadius:0.08, line:{ color:HEX.mist }, objectName:'StatCard' });
  slide.addText(big, { x:x+0.1, y:y+0.08, w:w-0.2, h:0.6, fontSize:size||30, bold:true, fontFace:'Cambria', color:color||HEX.navy, margin:0, isTextBox:true });
  slide.addText(label, { x:x+0.1, y:y+0.68, w:w-0.2, h:0.42, fontSize:12, color:HEX.slate, margin:0, valign:'top', isTextBox:true });
}
const chartBase = { catAxisLabelColor:HEX.slate, valAxisLabelColor:HEX.slate, catAxisLabelFontFace:'+mn-lt', valAxisLabelFontFace:'+mn-lt', catAxisLabelFontSize:11, valAxisLabelFontSize:10,
  dataLabelFontFace:'+mn-lt', dataLabelFontSize:11, dataLabelColor:HEX.navy, valGridLine:{ color:'DDE3EA', size:0.5 }, catGridLine:{ style:'none' }, titleFontFace:'+mn-lt', titleFontSize:12, titleColor:HEX.slate, showTitle:true, legendFontFace:'+mn-lt', legendFontSize:11, legendColor:HEX.slate };

// ---------------- 1 TITLE
pres.addSection({ title:'Problem' });
let s = pres.addSlide({ masterName:'TITLE_DARK', sectionTitle:'Problem' });
s.addText('RouteSure Dispatch Risk', { x:0.6, y:0.7, w:8.8, h:0.9, fontSize:44, bold:true, fontFace:'Cambria', color:'FFFFFF', margin:0, isTextBox:true, objectName:'Title' });
s.addText('Which delivery promises will break? Ranked at the moment the vehicle leaves the depot.', { x:0.6, y:1.65, w:8.4, h:0.7, fontSize:18, color:'CADCFC', margin:0, isTextBox:true });
[['26%','of promises missed (base rate)',HEX.amber],['15 of 88','consignments can be touched per day',HEX.amber],['₹120 vs ₹350','cost of a call vs cost of a miss',HEX.amber]].forEach((a,i)=>{
  const x=0.6+i*3.0; s.addShape(pres.ShapeType.roundRect,{ x, y:3.0, w:2.75, h:1.4, fill:{ color:'25375A' }, rectRadius:0.08, line:{ color:'25375A' } });
  s.addText(a[0],{ x:x+0.15, y:3.1, w:2.5, h:0.65, fontSize:26, bold:true, fontFace:'Cambria', color:a[2], margin:0, isTextBox:true });
  s.addText(a[1],{ x:x+0.15, y:3.78, w:2.5, h:0.55, fontSize:13, color:'FFFFFF', margin:0, valign:'top', isTextBox:true }); });
s.addText('Offline, leakage-safe ML case study  |  14 synthetic tables  |  Jan 2025 – Jun 2026', { x:0.6, y:4.85, w:8.8, h:0.35, fontSize:12, color:'8FA3B5', margin:0, isTextBox:true });
s.addNotes('Opening: management wants to know which delivery promises will be missed, using only information known when the van leaves. Only 15 interventions per day are possible out of about 88 consignments. A call costs 120 rupees, a miss costs 350.');

// ---------------- 2 GRAIN + ER
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'Problem' });
s.addText('One row = one consignment, scored at departure', { placeholder:'title' });
sub(s, 'Route is too coarse, parcel double-counts: the commitment (one stop, one deadline) is what a controller acts on.');

const KN=HEX.slate, MX='B57614', FU=HEX.red, MS=HEX.grey;
const bx = { depots:[0.5,1.5,KN===0?0:MS,'8'], drivers:[0.5,2.15,MS,'280'], vehicles:[0.5,2.8,MS,'200'], zones:[3.9,4.2,MS,'40'],
  forecast_updates:[2.2,1.5,MX,'5,116'], dispatch_runs:[2.2,2.4,KN,'4,200'], route_incidents:[2.2,3.3,FU,'434'], maintenance_events:[2.2,4.2,MX,'1,333'],
  dispatch_stops:[3.9,1.5,KN,'46,628'], consignments:[3.9,2.75,KN,'46,628'],
  delivery_outcomes:[5.4,1.5,FU,'46,628'], parcels:[5.4,2.3,KN,'66,276'], scan_events:[5.4,3.1,MX,'332,705'], delivery_attempts:[5.4,3.9,FU,'48,379'] };
const BW=1.35, BH=0.55;
const edges=[['depots','drivers'],['depots','vehicles'],['drivers','dispatch_runs'],['vehicles','dispatch_runs'],['vehicles','maintenance_events'],['dispatch_runs','forecast_updates'],['dispatch_runs','route_incidents'],
 ['dispatch_runs','consignments'],['dispatch_runs','dispatch_stops'],['consignments','dispatch_stops'],['zones','consignments'],['consignments','delivery_outcomes'],['consignments','parcels'],['consignments','delivery_attempts'],['parcels','scan_events']];
edges.forEach(e=>{ const a=bx[e[0]], b=bx[e[1]]; let x1,y1,x2,y2;
  if (Math.abs(a[0]-b[0])<0.05){ x1=a[0]+BW/2; x2=b[0]+BW/2; if (a[1]<b[1]){ y1=a[1]+BH; y2=b[1]; } else { y1=a[1]; y2=b[1]+BH; } }
  else { x1=a[0]+BW; y1=a[1]+BH/2; x2=b[0]; y2=b[1]+BH/2; }
  const x=Math.min(x1,x2), y=Math.min(y1,y2), w=Math.abs(x2-x1), h=Math.abs(y2-y1); const flipV = (y2<y1)!==(x2<x1);
  s.addShape(pres.ShapeType.line,{ x, y, w, h, flipV, line:{ color:'9AA9B8', width:1 } }); });
Object.keys(bx).forEach(k=>{ const b=bx[k];
  s.addShape(pres.ShapeType.roundRect,{ x:b[0], y:b[1], w:BW, h:BH, fill:{ color:b[2] }, rectRadius:0.06, line:{ color:b[2] }, objectName:'Table '+k });
  s.addText([{ text:k.replace('_',' '), options:{ bold:true, breakLine:true } },{ text:b[3]+' rows', options:{ fontSize:10 } }],{ x:b[0], y:b[1], w:BW, h:BH, fontSize:10, color:'FFFFFF', align:'center', valign:'middle', margin:0, isTextBox:true }); });
[['Grain','46,628 consignments (not 4,200 routes, 66,276 parcels)'],['Moment T','recorded vehicle departure of its route'],['Target','not delivered, or delivered after promise deadline']].forEach((a,i)=>{
  const y=1.5+i*1.2; s.addShape(pres.ShapeType.roundRect,{ x:7.0, y, w:2.5, h:1.08, fill:{ color:HEX.mist }, rectRadius:0.08, line:{ color:HEX.mist } });
  s.addText(a[0],{ x:7.12, y:y+0.06, w:2.3, h:0.3, fontSize:14, bold:true, color:HEX.red, margin:0, isTextBox:true });
  s.addText(a[1],{ x:7.12, y:y+0.38, w:2.3, h:0.66, fontSize:12, color:HEX.navy, margin:0, valign:'top', isTextBox:true }); });
s.addText('Blind join of consignments x parcels x scans x attempts = 343,735 rows (7.4x). We aggregate children first, join parents many-to-one.', { x:0.5, y:4.85, w:6.4, h:0.45, fontSize:11, color:HEX.slate, margin:0, isTextBox:true });
s.addText('Box colour: slate = known at dispatch | amber = mixed, filter by time | red = future | grey = master data', { x:0.5, y:5.3, w:8.0, h:0.25, fontSize:10, color:HEX.grey, margin:0, isTextBox:true });
s.addNotes('The ER diagram has 14 tables. Header colour shows when a table can be used. Join explosion demo: 343,735 rows from 46,628 commitments.');

// ---------------- 3 EDA 1
pres.addSection({ title:'EDA' });
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'EDA' });
s.addText('One in four promises is missed', { placeholder:'title' });
sub(s, 'Premium tiers miss most, and the rate jumped in the Jun–Sep 2025 monsoon months.');
s.addChart(pres.charts.BAR, [{ name:'Miss rate', labels:['Standard','Same-day','Priority'], values:[D.tier.Standard,D.tier['Same-day'],D.tier.Priority] }],
  { x:0.5, y:1.5, w:3.6, h:3.4, barDir:'col', chartColors:[HEX.slate], showValue:true, dataLabelFormatCode:'0%', dataLabelPosition:'outEnd', valAxisMaxVal:0.5, valAxisMinVal:0, valAxisLabelFormatCode:'0%', showLegend:false, title:'Miss rate by service tier', ...chartBase });
const mk = Object.keys(D.months);
s.addChart(pres.charts.LINE, [{ name:'Miss rate', labels:mk.map(m=>['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'][+m.slice(5)-1]+" "+m.slice(2,4)), values:mk.map(m=>D.months[m]) }],
  { x:4.2, y:1.5, w:5.3, h:2.35, chartColors:[HEX.red], lineSize:2.5, lineDataSymbolSize:5, valAxisMinVal:0.15, valAxisMaxVal:0.35, valAxisLabelFormatCode:'0%', showLegend:false, title:'Monthly miss rate', ...chartBase, catAxisLabelFontSize:9, catAxisLabelRotate:270 });
s.addText([{ text:'Data quality: ', options:{ bold:true, color:HEX.navy } },{ text:'0 orphan keys, 1,325 duplicate scan ids removed, 3 tables record only post-dispatch events.', options:{ color:HEX.slate } }],
  { x:4.2, y:3.95, w:5.3, h:0.9, fontSize:13, margin:0, valign:'top', isTextBox:true });
s.addNotes('Class balance about 26 percent. Priority 39 percent, Same-day 29 percent, Standard 19 percent. Monsoon months Jun-Sep 2025 are 30-32 percent.');

// ---------------- 4 EDA 2
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'EDA' });
s.addText('Slack beats today\u2019s rules', { placeholder:'title' });
sub(s, 'Minutes between planned arrival and promise deadline separate safe from risky stops far better than tier or route size.');
s.addChart(pres.charts.BAR, [{ name:'Miss rate', labels:['Lowest slack','Q2','Q3','Q4','Highest slack'], values:D.slack }],
  { x:0.5, y:1.5, w:4.6, h:3.4, barDir:'col', chartColors:[HEX.red], showValue:true, dataLabelFormatCode:'0%', dataLabelPosition:'outEnd', valAxisMaxVal:0.6, valAxisMinVal:0, valAxisLabelFormatCode:'0%', showLegend:false, title:'Miss rate by slack quintile (after departure delay)', ...chartBase });
const r = D.rules;
stat(s, 5.4, 1.5, 2.0, r[0].flagged_per_day.toFixed(0)+'/day', 'flagged by Rule A (premium tier), 3x capacity', HEX.red);
stat(s, 7.5, 1.5, 2.0, r[1].flagged_per_day.toFixed(0)+'/day', 'flagged by Rule B (crowded route)', HEX.red);
stat(s, 5.4, 2.8, 2.0, r[0].lift_vs_base.toFixed(2)+'x', 'lift of Rule A over a random pick', HEX.navy);
stat(s, 7.5, 2.8, 2.0, r[1].lift_vs_base.toFixed(2)+'x', 'lift of Rule B over a random pick', HEX.navy);
s.addText('Neither rule ranks stops inside a day. Observed link only: we cannot say past calls caused any improvement.', { x:5.4, y:4.1, w:4.1, h:0.8, fontSize:12, color:HEX.slate, margin:0, valign:'top', isTextBox:true });
s.addNotes('Rule A premium tier: 45 flagged per day, precision 0.33. Rule B crowded route: 25 per day, precision 0.31, base 0.26. Slack quintiles: 51% to 9%.');

// ---------------- 5 FE 1
pres.addSection({ title:'Feature engineering' });
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'Feature engineering' });
s.addText('Only what is known at departure', { placeholder:'title' });
sub(s, 'Every feature carries a timestamp rule; five common leaks were found and blocked.');

const tlBox=(x,w,fill,title,lines,tc)=>{ s.addShape(pres.ShapeType.roundRect,{ x, y:1.5, w, h:1.85, fill:{ color:fill }, rectRadius:0.06, line:{ color:fill } });
  s.addText([{ text:title, options:{ bold:true, color:tc, fontSize:12, breakLine:true } }].concat(lines.map((l,i)=>({ text:l, options:{ color:tc===HEX.navy?HEX.navy:'FFFFFF', fontSize:11, bullet:true, breakLine:i<lines.length-1 } }))),{ x:x+0.1, y:1.55, w:w-0.2, h:1.75, margin:0, valign:'top', paraSpaceAfter:2, isTextBox:true }); };
tlBox(0.5,2.15,'DCE8F2','KNOWN AT T',['booking, deadline','route plan','scans up to T','latest forecast up to T','completed maintenance'],HEX.navy);
s.addShape(pres.ShapeType.roundRect,{ x:2.75, y:1.5, w:0.85, h:1.85, fill:{ color:HEX.navy }, rectRadius:0.06, line:{ color:HEX.navy } });
s.addText('T\nvehicle\ndeparts',{ x:2.75, y:1.5, w:0.85, h:1.85, fontSize:11, bold:true, color:'FFFFFF', align:'center', valign:'middle', margin:0, isTextBox:true });
tlBox(3.7,2.1,HEX.red,'FUTURE',['later forecasts','post-dispatch scans','delivery attempts','route incidents','outcome = TARGET'],'FFFFFF');
const leaks = [['Forecast revisions','use latest issued <= T'],['Scans','de-duplicate, keep <= T; delivered scans are 100% future'],['Maintenance','completed <= T only'],['Past outcomes','count only if case closed < T'],['Attempts, incidents','never used (all after T)']];
leaks.forEach((a,i)=>{ const y=1.5+i*0.66;
  s.addShape(pres.ShapeType.ellipse,{ x:6.05, y:y+0.08, w:0.4, h:0.4, fill:{ color:i<4?HEX.teal:HEX.red }, line:{ color:i<4?HEX.teal:HEX.red } });
  s.addText(i<4?'\u2713':'\u2717',{ x:6.05, y:y+0.08, w:0.4, h:0.4, fontSize:14, bold:true, color:'FFFFFF', align:'center', valign:'middle', margin:0, isTextBox:true });
  s.addText([{ text:a[0]+': ', options:{ bold:true, color:HEX.navy } },{ text:a[1], options:{ color:HEX.slate } }],{ x:6.6, y:y, w:2.9, h:0.58, fontSize:12, margin:0, valign:'middle', isTextBox:true }); });
s.addText('Why a time split: siblings on one route or driver sit on both sides of a random split and inflate scores. Develop Mar–Dec 2025, validate Jan–Mar 2026, hold out Apr–Jun 2026.', { x:0.5, y:3.5, w:5.3, h:1.4, fontSize:13, color:HEX.slate, margin:0, valign:'top', isTextBox:true });
s.addNotes('History features use case_closed_at, not the departure date: the median resolution lag is hours but some outcomes stay unresolved for over a day. Brute-force check matched 200 of 200 sampled rows.');

// ---------------- 6 FE 2
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'Feature engineering' });
s.addText('66 features from 12 tables', { placeholder:'title' });
sub(s, 'Counts, ratios, time gaps and categories, documented with definition, availability time and missing-value rule.');
const gk = Object.keys(D.groups);
s.addChart(pres.charts.BAR, [{ name:'Features', labels:gk, values:gk.map(k=>D.groups[k]) }],
  { x:0.5, y:1.5, w:4.5, h:3.5, barDir:'bar', chartColors:[HEX.slate], showValue:true, dataLabelPosition:'outEnd', showLegend:false, valAxisHidden:true, valGridLine:{ style:'none' }, catAxisOrientation:'maxMin', title:'Features per group', ...chartBase, valGridLine:{ style:'none' } });
const fe = [['slack_after_delay_min','deadline - planned arrival - departure delay'],['fc_traffic_index','forecast issued <= T, latest revision'],['driver_miss_rate_60d','resolved outcomes only, min 5'],['pca_1..3','route workload block (6 correlated columns)'],['mins_loaded_to_departure','pre-departure scan timing']];
fe.forEach((a,i)=>{ const y=1.5+i*0.7;
  s.addShape(pres.ShapeType.roundRect,{ x:5.3, y, w:4.2, h:0.6, fill:{ color:HEX.mist }, rectRadius:0.06, line:{ color:HEX.mist } });
  s.addText([{ text:a[0], options:{ bold:true, color:HEX.red, breakLine:true } },{ text:a[1], options:{ color:HEX.slate } }],{ x:5.4, y:y+0.02, w:4.0, h:0.56, fontSize:11, margin:0, valign:'middle', isTextBox:true }); });
s.addText('Train-only: caps, medians, dummies, PCA, scaler. VIF all < 4 after dropping redundant twins.', { x:5.3, y:5.0, w:4.2, h:0.3, fontSize:10, color:HEX.grey, margin:0, isTextBox:true });
s.addNotes('Features by group. Constant and redundant columns were dropped on development data only. Final model uses 23 features.');

// ---------------- 7 HYPOTHESES
pres.addSection({ title:'Hypotheses' });
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'Hypotheses' });
s.addText('Three hypotheses, one dominant', { placeholder:'title' });
sub(s, 'Cohort gaps and effect sizes matter more than p-values: with 40,000 rows everything is significant.');
const H = [['H1  Route / workload','51% → 9%','miss rate, lowest to highest slack','Cohen d = 0.82; stops: V = 0.09',HEX.red],['H2  Location / parcel','34% vs 24%','restricted vs easy building access','Cramér V = 0.07; geocode ≈ none',HEX.amber],['H3  Dispatch environment','d = 0.34','forecast traffic, missed vs on time','rain: V = 0.10; season confounds',HEX.teal]];
H.forEach((h,i)=>{ const x=0.5+i*3.05;
  s.addShape(pres.ShapeType.roundRect,{ x, y:1.55, w:2.9, h:3.2, fill:{ color:HEX.mist }, rectRadius:0.08, line:{ color:HEX.mist } });
  s.addShape(pres.ShapeType.ellipse,{ x:x+0.2, y:1.75, w:0.35, h:0.35, fill:{ color:h[4] }, line:{ color:h[4] } });
  s.addText(h[0],{ x:x+0.65, y:1.7, w:2.2, h:0.45, fontSize:14, bold:true, color:HEX.navy, margin:0, valign:'middle', isTextBox:true });
  s.addText(h[1],{ x:x+0.2, y:2.35, w:2.5, h:0.8, fontSize:26, bold:true, fontFace:'Cambria', color:h[4]===HEX.amber?'B57614':h[4], margin:0, isTextBox:true });
  s.addText(h[2],{ x:x+0.2, y:3.2, w:2.5, h:0.6, fontSize:13, color:HEX.navy, margin:0, valign:'top', isTextBox:true });
  s.addText(h[3],{ x:x+0.2, y:3.95, w:2.5, h:0.65, fontSize:12, color:HEX.slate, margin:0, valign:'top', isTextBox:true }); });
s.addText('Association only: premium tiers have tighter deadlines, restricted buildings cluster by zone, rain follows season. Incidents are all post-departure and were not used.', { x:0.5, y:4.85, w:9.0, h:0.35, fontSize:11, color:HEX.grey, margin:0, isTextBox:true });
s.addNotes('Chi-square, ANOVA and Mann-Whitney tests were run on training months only.');

// ---------------- 8 MODEL
pres.addSection({ title:'Model' });
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'Model' });
s.addText('Logistic regression ranks best: AUC 0.75', { placeholder:'title' });
sub(s, 'Interpretable and as good as boosted trees; the free smallest-slack rule is a strong rival.');
const names = ['Logistic (MLE)','GBM','Random forest','Decision tree','Min-slack rule','Premium rule','Crowded rule'];
const aucs = [T.all_models_auc.Logistic_MLE,T.all_models_auc.GBM,T.all_models_auc.Random_Forest,T.all_models_auc.Decision_Tree,T.rule_auc.rule_C_min_slack,T.rule_auc.rule_A_premium,T.rule_auc.rule_B_crowded];
s.addChart(pres.charts.BAR, [{ name:'Test AUC', labels:names, values:aucs }],
  { x:0.5, y:1.5, w:5.2, h:3.5, barDir:'bar', chartColors:[HEX.slate,HEX.slate,HEX.slate,HEX.slate,HEX.grey,HEX.grey,HEX.grey], showValue:true, dataLabelFormatCode:'0.000', dataLabelPosition:'outEnd', valAxisMinVal:0.4, valAxisMaxVal:0.85, showLegend:false, catAxisOrientation:'maxMin', title:'ROC-AUC on untouched holdout (Apr–Jun 2026)', ...chartBase });
stat(s, 6.0, 1.5, 1.4, T.auc.toFixed(3), 'test AUC (val. 0.736)', HEX.navy, 24);
stat(s, 7.5, 1.5, 2.0, (T.precision*100).toFixed(0)+'% / '+(T.recall*100).toFixed(0)+'%', 'precision / recall at 0.25', HEX.navy, 22);
s.addText([{ text:'Chosen on validation only: ', options:{ bold:true, color:HEX.navy } },{ text:'winner by AUC, threshold by F1. Four models, week-wise time-series CV for tree depth, holdout opened once.', options:{ color:HEX.slate, breakLine:true } },
  { text:'Top decile misses 68% vs 6.5% in the bottom decile.', options:{ color:HEX.slate } }], { x:6.0, y:2.85, w:3.5, h:2.0, fontSize:13, margin:0, valign:'top', paraSpaceAfter:6, isTextBox:true });
s.addNotes('Confusion matrix TN 3604, FP 1606, FN 597, TP 1256 at threshold 0.25. Best ML model beats best free rule by 0.03 AUC.');

// ---------------- 9 BUSINESS
pres.addSection({ title:'Business' });
s = pres.addSlide({ masterName:'CONTENT', sectionTitle:'Business' });
s.addText('15 slots a day: 55% hit rate', { placeholder:'title' });
sub(s, 'Twice a random pick, but the ₹ case depends on how many flagged misses a controller can really fix.');
const cap = T.capacity_table; const lab = { Logistic_MLE:'Logistic', Random_Forest:'Random forest', GBM:'GBM', Decision_Tree:'Decision tree', rule_C_min_slack:'Min-slack rule', rule_A_premium:'Premium rule', rule_B_crowded:'Crowded rule' };
const ord = ['Logistic_MLE','rule_C_min_slack','rule_A_premium','rule_B_crowded'];
const labs = ord.map(o=>lab[o]).concat(['Random pick']); const vals = ord.map(o=>cap.find(c=>c.ranking===o).precision_at_15).concat([T.random_precision_at_15]);
s.addChart(pres.charts.BAR, [{ name:'Precision@15', labels:labs, values:vals }],
  { x:0.5, y:1.5, w:4.6, h:3.4, barDir:'col', chartColors:[HEX.slate,HEX.grey,HEX.grey,HEX.grey,'C8D0D8'], showValue:true, dataLabelFormatCode:'0%', dataLabelPosition:'outEnd', valAxisMaxVal:0.7, valAxisMinVal:0, valAxisLabelFormatCode:'0%', showLegend:false, title:'Share of the daily 15 that really miss', ...chartBase, catAxisLabelFontSize:10 });
const rows = [[{ text:'Fix rate', options:{ bold:true, color:'FFFFFF', fill:{ color:HEX.navy } } },{ text:'Model ₹/day', options:{ bold:true, color:'FFFFFF', fill:{ color:HEX.navy } } },{ text:'Random ₹/day', options:{ bold:true, color:'FFFFFF', fill:{ color:HEX.navy } } }]];
T.economics.forEach(e=>rows.push([{ text:e.fix_rate_pct+'%' },{ text:(e.model_net_inr_per_day>0?'+':'')+Math.round(e.model_net_inr_per_day).toLocaleString('en-US'), options:{ color:e.model_net_inr_per_day>0?'1E7B6E':'B0293D', bold:true } },{ text:Math.round(e.random_pick_net_inr_per_day).toLocaleString('en-US') }]));
s.addTable(rows, { x:5.4, y:1.55, w:4.1, colW:[1.1,1.5,1.5], fontSize:12, fontFace:'Calibri', color:HEX.navy, border:{ type:'solid', color:'DDE3EA', pt:0.75 }, rowH:0.36, align:'center', valign:'middle' });
s.addText([{ text:'8.3 real misses caught per day ', options:{ bold:true, color:HEX.navy } },{ text:'(34% of all misses). Break-even fix rate: ', options:{ color:HEX.slate } },{ text:'62%', options:{ bold:true, color:HEX.red } },{ text:'; random pick would need 131%.', options:{ color:HEX.slate } }],
  { x:5.4, y:3.5, w:4.1, h:1.0, fontSize:13, margin:0, valign:'top', isTextBox:true });
s.addText('Net per day = misses caught x fix rate x ₹350 − 15 x ₹120. Fix rate is untested.', { x:5.4, y:4.55, w:4.1, h:0.5, fontSize:10, color:HEX.grey, margin:0, valign:'top', isTextBox:true });
s.addNotes('Min slack rule gets 52% precision at 15, the model 55%. Standard tier gets 15% of slots while holding 34% of misses.');

// ---------------- 10 CLOSE
s = pres.addSlide({ masterName:'CLOSE_DARK', sectionTitle:'Business' });
s.addText('Pilot the list, then measure the fix rate', { placeholder:'title' });
const rec = [['Start now','Rank by smallest slack; add the model and reason codes next'],['Pilot 4–6 weeks','Top-15 list with a random hold-out group to measure real fix rate'],['Track weekly','Precision@15, misses caught, ₹ per day, Standard-tier recall'],['Refit monthly','Rolling window; watch drift in monsoon months']];
rec.forEach((a,i)=>{ const x=0.5+(i%2)*4.6, y=1.4+Math.floor(i/2)*1.35;
  s.addShape(pres.ShapeType.roundRect,{ x, y, w:4.4, h:1.2, fill:{ color:'25375A' }, rectRadius:0.08, line:{ color:'25375A' } });
  s.addShape(pres.ShapeType.ellipse,{ x:x+0.2, y:y+0.2, w:0.45, h:0.45, fill:{ color:HEX.amber }, line:{ color:HEX.amber } });
  s.addText(String(i+1),{ x:x+0.2, y:y+0.2, w:0.45, h:0.45, fontSize:16, bold:true, color:HEX.navy, align:'center', valign:'middle', margin:0, isTextBox:true });
  s.addText(a[0],{ x:x+0.8, y:y+0.15, w:3.5, h:0.4, fontSize:16, bold:true, color:'FFFFFF', margin:0, isTextBox:true });
  s.addText(a[1],{ x:x+0.8, y:y+0.55, w:3.5, h:0.6, fontSize:12, color:'CADCFC', margin:0, valign:'top', isTextBox:true }); });
s.addText([{ text:'Limits: ', options:{ bold:true, color:HEX.amber } },{ text:'synthetic data, AUC ≈ 0.75, correlated rows, no causal evidence for calls. ₹ figures are scenarios.', options:{ color:'FFFFFF', breakLine:true } },
  { text:'Repo: notebooks 00 → 03, docs/ (ER diagram, write-up, feature dictionary), models/, reports/.', options:{ color:'8FA3B5' } }], { x:0.5, y:4.2, w:9.0, h:0.9, fontSize:12, margin:0, valign:'top', paraSpaceAfter:6, isTextBox:true });
s.addNotes('Close: start with the free slack rule, pilot with a hold-out to learn the real fix rate, track weekly.');

(async()=>{ await pres.writeFile({ fileName:'../presentation/RouteSure_Dispatch_Risk.pptx' }); await applyTheme('../presentation/RouteSure_Dispatch_Risk.pptx', THEME); console.log('deck written'); })();
