"""Conditional and unconditional outcomes on the same camera. Only group tables are needed."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd, numpy as np
d=Path(__file__).resolve().parent
x=pd.read_csv(d/'track/results/summary.csv')
x=x[x.backend=='gate'].set_index(['arm','method','phase'])
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.linewidth':.6,'pdf.fonttype':42})
fig,axs=plt.subplots(1,3,figsize=(7.12,2.72),sharey=True)
fig.subplots_adjust(left=.077,right=.982,bottom=.265,top=.82,wspace=.11)
labels=['1–4','5','6','7','8','9']
for j,(ax,arm,title) in enumerate(zip(axs,['clean','narrow','wide'],['Unaltered','Narrow post','Wide screen'])):
    ax.set_title(title,fontsize=9,pad=5,weight='semibold',loc='left')
    ax.axvspan(.5,3.5,fc=('#f0f2f4' if j==0 else '#f9e9d9'),zorder=-1)
    for method,name,c,l,m in [('single','Current image','#ae3e14','-','o'),('hold','Hold last trusted','#5b6188','--','s'),('flow','Extrapolate with flow','#006862','-','^')]:
        val=[x.loc[(arm,method,s),'within50'] for s in ['pre']+['frame'+str(i) for i in range(5,10)]]
        ax.plot(range(6),val,label=name,lw=1.35,ls=l,c=c,marker=m,ms=3.7,mew=.55,mfc='white' if method=='hold' else c)
    ax.set(ylim=(-4,103),xlim=(-.23,5.23),yticks=range(0,101,20))
    ax.set_xticks(range(6),labels)
    ax.grid(axis='y',c='#c3cbd1',alpha=.65,lw=.4);ax.tick_params(length=2)
    ax.spines[['top','right']].set_visible(False)
axs[0].set_ylabel('Within 50 cm (%)')
fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.51,-.015))
fig.text(.514,.107,'Frame in the nine-image window',ha='center',fontsize=8)
fig.savefig(d/'results/temporal.pdf',metadata={'CreationDate':None,'ModDate':None})
if __name__=='__main__':fig.savefig(d/'results/temporal.png',dpi=168)

