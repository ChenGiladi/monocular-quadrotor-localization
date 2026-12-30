"""Draw the paired, whole-flight contrasts in the supplement."""
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path(__file__).resolve().parent
s=pd.read_csv(p/'results/mav.csv', dtype={'panel':str})
s=s[(s.group=='all')&(s.base=='always')].set_index('panel')
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','pdf.fonttype':42,
    'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#a1abb7',
    'axes.titleweight':'bold','axes.titlesize':10,'axes.titlelocation':'left','text.color':'#152838'})
fig,(a,b)=plt.subplots(1,2,figsize=(7.1,2.85),gridspec_kw=dict(width_ratios=(1,1.05)))
fig.subplots_adjust(wspace=.70,left=.077,right=.974,bottom=.185,top=.84)
g=s.loc[['100','75','50','25']]
for k,lab,col,mark,style in [('never','Neither','#657888','s','--'),('always','Both','#bb4c11','o','-'),('gate','Selective','#006d73','^',':')]:
    a.plot(range(4),g[k],color=col,lw=1.4,marker=mark,ms=4.5,ls=style,label=lab)
a.legend(frameon=False,fontsize=8,loc='upper left',handlelength=2.3)
a.set_xticks(range(4),['100','75','50','25'])
a.set(xlabel='Width retained (%)',ylim=(0,120),ylabel='Position error (cm)')
a.set_title('(a)  Controlled cuts',pad=10)
a.grid(axis='y',color='#e3eaee')
a.set_axisbelow(True)
r=s.loc[['balanced','100','75','50','25','systematic','projected']]
yy=[7,5.7,4.7,3.7,2.7,1,0]
b.axvline(0,color='#657888',lw=1,ls='--')
b.axhspan(6.4,7.6,color='#e1f0f1')
b.axhline(1.9,color='#b5c1c9',lw=.8)
for (key,row),y in zip(r.iterrows(),yy):
    b.errorbar(row['diff'],y,xerr=[[row['diff']-row.lo],[row.hi-row['diff']]],color='#006d73' if y>1 else '#394c7c',
               marker='D' if y==7 else 'o',capsize=2,ms=4.2,lw=1.4)
b.set_yticks(yy,['Balanced','100%','75%','50%','25%','Systematic','Crossing'],fontsize=8.5)
b.set(ylim=(-.54,7.62),xlim=(-3.3,2.2),xlabel='Difference in error (cm)')
b.set_title('(b)  Selective minus both',pad=10)
b.spines['left'].set_visible(False)
b.tick_params(axis='y',length=0)
(p/'internal').mkdir(exist_ok=True)
fig.savefig(p/'internal/selection.pdf',metadata={'CreationDate':None})
fig.savefig(p/'internal/selection.png',dpi=160)

