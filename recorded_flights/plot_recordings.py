"""Recreate the two recorded-flight comparisons from matched camera views."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent
z=d/'ends/scores'
s=pd.read_csv(z/'position.csv').query("panel=='unused' & subset=='all'").sort_values('fraction',ascending=False)
p=pd.read_csv(d/'matched/results/summary.csv').query("panel=='session' & fit=='omit'").sort_values('width',ascending=False)
assert len(s)==len(p)==4
plt.rcParams.update({'font.size':8,'font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.left':False,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65})
fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.22))
dark='#183f59';rust='#b84617';teal='#007368'
for ax,title in [(a,'(a)   Added silhouette information   /   14 flights'),(b,'(b)   Acquisition group held out   /   8 flights')]:
    ax.set_title(title,loc='left',fontweight='bold',pad=7,fontsize=8)
    ax.set_xticks(range(4),['100%','75%','50%','25%'])
    ax.set_xlim(-.38,3.42)
    ax.set_xlabel('Horizontal span retained')
    ax.tick_params(axis='both',length=0,pad=4)
    ax.grid(axis='y',lw=.5,color='#d5dfe4')
    ax.set_axisbelow(True)
a.axhline(0,color='#46555d',lw=.85)
a.set_ylabel('Reduction in mean error\nwith full model (cm)')
a.set_ylim(-4,12)
a.set_yticks([-4,0,4,8,12])
for name,dx,mark,color,lab in [('box',-.085,'o',teal,'vs box'),('global',.085,'s',rust,'vs whole mask')]:
    y=s[name+'_gain']
    a.errorbar(np.arange(4)+dx,y,yerr=[y-s[name+'_lo'],s[name+'_hi']-y],color=color,fmt=mark,lw=1.15,ms=4,
        capsize=2.8,label=lab)
a.legend(loc='upper left',fontsize=7.4,frameon=False,ncol=2,columnspacing=1,handlelength=1)
b.set_ylabel('Mean position error (cm)')
for k,m,c,lab in [('trained','^',rust,'Adapted pose'),('trained_cap','s',dark,'Adapted, depth clipped'),('sil','o',teal,'Full silhouette model')]:
    b.plot(np.arange(4),p[k],color=c,marker=m,ms=4,lw=1.25,linestyle='--' if k=='trained_cap' else '-',label=lab)
b.set_ylim(0,151)
b.set_yticks([0,30,60,90,120,150])
b.legend(loc='upper left',frameon=False,fontsize=7.15,handlelength=1.35,handletextpad=.65)
fig.subplots_adjust(left=.098,right=.995,bottom=.21,top=.866,wspace=.34)
(d/'paper').mkdir(exist_ok=True)
(d/'internal').mkdir(exist_ok=True)
fig.savefig(d/'paper/recordings.pdf',bbox_inches='tight',pad_inches=.025)
fig.savefig(d/'internal/fig_check.png',dpi=185,bbox_inches='tight',pad_inches=.025)

