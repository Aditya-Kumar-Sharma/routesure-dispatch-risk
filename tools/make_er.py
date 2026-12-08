import pandas as pd, graphviz
R='/home/claude/repo/data/raw/'
cols={t:list(pd.read_csv(R+t+'.csv',nrows=1).columns) for t in ['depots','zones','drivers','vehicles','dispatch_runs','dispatch_stops','consignments','parcels','forecast_updates','scan_events','maintenance_events','route_incidents','delivery_attempts','delivery_outcomes']}
pk={'depots':'depot_id','zones':'zone_id','drivers':'driver_id','vehicles':'vehicle_id','dispatch_runs':'route_id','dispatch_stops':'stop_id','consignments':'consignment_id','parcels':'parcel_id','forecast_updates':'forecast_id','scan_events':'scan_id','maintenance_events':'maintenance_id','route_incidents':'incident_id','delivery_attempts':'attempt_id','delivery_outcomes':'consignment_id'}
fk={'zones':['depot_id'],'drivers':['home_depot_id'],'vehicles':['home_depot_id'],'dispatch_runs':['depot_id','driver_id','vehicle_id'],'dispatch_stops':['route_id','consignment_id'],
    'consignments':['route_id','recipient_zone_id'],'parcels':['consignment_id'],'forecast_updates':['route_id'],'scan_events':['parcel_id'],'maintenance_events':['vehicle_id'],
    'route_incidents':['route_id'],'delivery_attempts':['consignment_id'],'delivery_outcomes':['consignment_id']}
# colour = availability at the prediction moment T (vehicle departure)
head={'known':'#2E6F9E','mixed':'#E0A030','after':'#C0392B','master':'#5B6770'}
kind={'depots':'master','zones':'master','drivers':'master','vehicles':'master','dispatch_runs':'known','dispatch_stops':'known','consignments':'known','parcels':'known',
      'forecast_updates':'mixed','scan_events':'mixed','maintenance_events':'mixed','route_incidents':'after','delivery_attempts':'after','delivery_outcomes':'after'}
n_rows={'depots':8,'zones':40,'drivers':280,'vehicles':200,'dispatch_runs':4200,'dispatch_stops':46628,'consignments':46628,'parcels':66276,'forecast_updates':5116,'scan_events':332705,'maintenance_events':1333,'route_incidents':434,'delivery_attempts':48379,'delivery_outcomes':46628}
def label(t):
    h=head[kind[t]]
    s=f'<<TABLE BORDER="1" CELLBORDER="0" CELLSPACING="0" CELLPADDING="3" COLOR="{h}"><TR><TD BGCOLOR="{h}" ALIGN="LEFT"><FONT COLOR="white" POINT-SIZE="13"><B>{t}</B></FONT></TD><TD BGCOLOR="{h}" ALIGN="RIGHT"><FONT COLOR="white" POINT-SIZE="9">{n_rows[t]:,} rows</FONT></TD></TR>'
    for c in cols[t]:
        tag='PK' if c==pk[t] else ('FK' if c in fk.get(t,[]) else '')
        txt=f'<B>{c}</B>' if tag else c
        col='#B03A2E' if tag=='FK' else ('#1B4F72' if tag=='PK' else '#222222')
        s+=f'<TR><TD ALIGN="LEFT"><FONT POINT-SIZE="10" COLOR="{col}">{txt}</FONT></TD><TD ALIGN="RIGHT"><FONT POINT-SIZE="8" COLOR="#888888">{tag or "&nbsp;"}</FONT></TD></TR>'
    return s+'</TABLE>>'
g=graphviz.Digraph('ER',format='png'); g.attr(rankdir='LR',splines='spline',nodesep='0.35',ranksep='1.1',fontname='Helvetica',bgcolor='white',dpi='140',labelloc='t',
  label='RouteSure — Entity-Relationship diagram (14 tables)\\nHeader colour = when the table is usable for a prediction made at vehicle departure (T)',fontsize='20')
g.attr('node',shape='plain',fontname='Helvetica')
g.attr('edge',color='#555555',fontname='Helvetica',fontsize='9',arrowhead='crow',arrowtail='tee',dir='both',arrowsize='0.8')
for t in cols: g.node(t,label(t))
# parent -> child  (1 -- many)
edges=[('depots','zones','depot_id'),('depots','drivers','home_depot_id'),('depots','vehicles','home_depot_id'),('depots','dispatch_runs','depot_id'),('drivers','dispatch_runs','driver_id'),('vehicles','dispatch_runs','vehicle_id'),
('vehicles','maintenance_events','vehicle_id'),('dispatch_runs','dispatch_stops','route_id'),('dispatch_runs','consignments','route_id'),('dispatch_runs','forecast_updates','route_id'),('dispatch_runs','route_incidents','route_id'),
('consignments','dispatch_stops','consignment_id (1:1)'),('zones','consignments','recipient_zone_id'),('consignments','parcels','consignment_id'),('parcels','scan_events','parcel_id'),('consignments','delivery_attempts','consignment_id'),('consignments','delivery_outcomes','consignment_id (1:1)')]
for a,b,l in edges: g.edge(a,b,label=l)
g.render('/home/claude/repo/docs/ER_DIAGRAM',cleanup=True); 
g.format='svg'; g.render('/home/claude/repo/docs/ER_DIAGRAM',cleanup=True)
# second picture: what is known when
tl=graphviz.Digraph('TL',format='png'); tl.attr(rankdir='LR',dpi='140',bgcolor='white',fontname='Helvetica',labelloc='t',label='Prediction grain and the moment of prediction',fontsize='18')
tl.attr('node',shape='box',style='rounded,filled',fontname='Helvetica',fontsize='12')
tl.node('a','Booking +\\nplan created',fillcolor='#D6E6F2'); tl.node('b','Loading\\n+ pre-dispatch scans',fillcolor='#D6E6F2'); tl.node('c','Forecast issued\\n(<= T only)',fillcolor='#D6E6F2')
tl.node('T','VEHICLE DEPARTS\\n= prediction moment T\\n1 row = 1 consignment',fillcolor='#2E6F9E',fontcolor='white',fontsize='13')
tl.node('d','Later forecast revisions,\\npost-dispatch scans',fillcolor='#F5C6C0'); tl.node('e','Delivery attempts,\\nroute incidents',fillcolor='#F5C6C0'); tl.node('f','Delivered / failed\\nvs promise deadline\\n= TARGET',fillcolor='#C0392B',fontcolor='white'); tl.node('g','Case closed\\n(outcome resolved)\\n-> usable as HISTORY\\nfor LATER routes',fillcolor='#F9E3B0')
for x,y in [('a','b'),('b','c'),('c','T'),('T','d'),('d','e'),('e','f'),('f','g')]: tl.edge(x,y)
tl.render('/home/claude/repo/docs/PREDICTION_TIMELINE',cleanup=True)
