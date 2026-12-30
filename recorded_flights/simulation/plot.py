"""Run after clip.py with Matplotlib installed to reproduce the clipping figure."""
from pathlib import Path
import numpy as np, json
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
matplotlib.rcParams.update({'pdf.fonttype':42,'font.size':8,'font.family':'DejaVu Sans',
'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
'axes.linewidth':.55,'xtick.major.size':2.2,'ytick.major.size':0})
p=Path(__file__).resolve().parent
fig,(a,b)=plt.subplots(1,2,figsize=(7.08,2.16),gridspec_kw={'width_ratios':[1.18,1]})
fig.subplots_adjust(left=.069,right=.99,bottom=.218,top=.86,wspace=.32)
t=json.loads((p/'test_clip.json').read_bytes())
s=json.loads((p/'replica_clip.json').read_bytes())
x=np.arange(4)
for ax,heading in zip([a,b],['(a)  Same frames at four crop levels','(b)  Censored shape minus visible parts']):
    ax.set_axisbelow(True)
    ax.grid(axis='y',color='#d6dce1',lw=.55)
    ax.set_title(heading,loc='left',fontsize=8.4,fontweight=600,pad=6)
    ax.set_xticks(x,['100','75','50','25'])
    ax.set_xlabel('Recovered span retained (%)',labelpad=2)
    ax.tick_params(axis='both',labelsize=7.7)
    ax.spines['bottom'].set_color('#748191')
colors=['#087571','#a94310','#254579','#59525d']
for n,name,mark,c,offset,ls in zip(['face_width','floor','box_censored','support'],
    ['Front face','Ray floor','Censored','Parts'],['D','^','s','o'],[colors[1],colors[3],colors[2],colors[0]],[1.1,-1,1.6,-.85],['-','--',':','-']):
    vals=np.array(t['cm'][n])[:,0]
    a.plot(x,vals,color=c,marker=mark,markersize=3.9,lw=1.55,ls=ls,clip_on=False)
    a.text(3.1,vals[-1]+offset,name,va='center',fontsize=7.7,color=c)
a.set(ylabel='Mean error (cm)',ylim=(0,25),xlim=(-.14,4.33),yticks=[0,5,10,15,20,25])
b.axhline(0,color='#565b64',lw=.78)
for data,dx,color,marker,label in [(t,-.095,colors[2],'o','Nominal'),(s,.095,colors[1],'s','Follow-up')]:
    means,lo,hi=np.array(data['box_gap']).T
    b.errorbar(x+dx,means,yerr=[means-lo,hi-means],fmt=marker,capsize=2.5,ms=4,color=color,
               mfc=color if dx<0 else 'white',label=label,lw=1.15)
b.set(ylim=(-1,3.85),xlim=(-.37,3.37),yticks=[-1,0,1,2,3],ylabel='Paired difference (cm)')
b.legend(loc='upper right',bbox_to_anchor=(1.047,1.035),ncol=1,handletextpad=0,fontsize=7.3,
         frameon=False,borderpad=.05,labelspacing=.12)
fig.savefig(p/'clipping.pdf',metadata={'CreationDate':None})
