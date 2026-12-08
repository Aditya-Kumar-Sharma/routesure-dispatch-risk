import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(12,4)); ax.set_xlim(0,12); ax.set_ylim(0,4); ax.axis('off')
ax.add_patch(plt.Rectangle((0,0.2),5.6,3.0,color='#E3EEF7')); ax.add_patch(plt.Rectangle((6.4,0.2),5.6,3.0,color='#FBE4E1'))
ax.text(2.8,3.0,'KNOWN AT DISPATCH  (usable as features)',ha='center',fontsize=12,weight='bold',color='#1B2A41')
ax.text(9.2,3.0,'AFTER DEPARTURE  (future information — never a feature)',ha='center',fontsize=12,weight='bold',color='#8E2433')
left=['Booking +\npromise deadline','Route plan\ncreated','Loading + pre-dispatch\nscans (<= T)','Latest forecast\nissued (<= T)','Completed\nmaintenance (<= T)']
for i,s in enumerate(left):
    x=0.15+i*1.1; ax.add_patch(FancyBboxPatch((x,1.0),1.0,1.4,boxstyle='round,pad=0.02',fc='white',ec='#2E6F9E')); ax.text(x+0.5,1.7,s,ha='center',va='center',fontsize=8)
right=['Later forecast\nrevisions','Post-dispatch\nscans','Delivery\nattempts','Route\nincidents','Delivered / failed\nvs deadline\n= TARGET','Case closed ->\nhistory for\nLATER routes']
for i,s in enumerate(right):
    x=6.5+i*0.92; c='#C0392B' if 'TARGET' in s else ('#E0A030' if 'history' in s else '#C0392B'); ax.add_patch(FancyBboxPatch((x,1.0),0.84,1.4,boxstyle='round,pad=0.02',fc='white',ec=c,lw=2 if 'TARGET' in s else 1)); ax.text(x+0.42,1.7,s,ha='center',va='center',fontsize=7)
ax.add_patch(FancyBboxPatch((5.65,0.5),0.7,2.4,boxstyle='round,pad=0.02',fc='#1B2A41',ec='#1B2A41')); ax.text(6.0,1.7,'T\nvehicle\ndeparts',ha='center',va='center',color='white',fontsize=9,weight='bold')
ax.text(6,0.0,'Prediction grain: 1 row = 1 consignment, scored at T = recorded vehicle departure',ha='center',fontsize=11,color='#1B2A41',style='italic')
plt.savefig('/home/claude/repo/docs/PREDICTION_TIMELINE.png',dpi=140,bbox_inches='tight'); print('ok')
