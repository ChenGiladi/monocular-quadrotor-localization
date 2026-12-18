"""Display recorded pixels and measured scene summaries without rerunning models."""
from pathlib import Path
import json, numpy as np
from geometry.observer import shadow_mask,_bright,_component
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
here=Path(__file__).resolve().parent
out=here/'outputs/figures'
out.mkdir(parents=True,exist_ok=True)
def read(s):return json.loads((here/'results'/(s+'.json')).read_text())
mpl.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,'xtick.major.width':.6,'ytick.major.width':.6,'axes.labelcolor':'#243344','xtick.color':'#243344','ytick.color':'#243344','text.color':'#192a39'})
teal='#00796b';blue='#30538b';red='#ba4b1c';grey='#d5dee2'
def example():
    path=here/'data/test/lateral_00.npz'
    with np.load(path) as d:
        candidates=[]
        for i,rgb in enumerate(d['rgb']):
            m=shadow_mask(rgb)
            if not m.any() or not _component(_bright(rgb)).any():continue
            h=m.sum(0);n=(m&_bright(rgb)).sum(0);hi=np.percentile(h[h>0],90)
            front=n>=.56*np.maximum(h,hi)
            y,x=np.nonzero(m)
            if x.min()<3 or x.max()>156 or front.sum()<3:continue
            candidates.append((int((h>0).sum()-front.sum()),i))
        j=max(candidates)[1] if candidates else 10
        image=d['rgb'][j]
    m=shadow_mask(image);b=m&_bright(image)
    y,x=np.nonzero(m)
    h=m.sum(0);n=b.sum(0);hi=np.percentile(h[h>0],90)
    front=n>=.56*np.maximum(h,hi)
    l=max(int(x.min())-3,0);r=min(int(x.max())+4,160)
    top=max(int(y.min())-2,0);bot=min(int(y.max())+3,120)
    fig,axes=plt.subplots(3,1,figsize=(3.45,3.0),gridspec_kw={'height_ratios':[1,1,1.25]})
    fig.subplots_adjust(left=.13,right=.965,top=.98,bottom=.145,hspace=.21)
    shade=np.full((*m.shape,3),[241,245,246],np.uint8)
    shade[m]=[233,137,67];shade[b]=[0,119,108]
    for ax,arr,lab in zip(axes[:2],[image,shade],['a','b']):
        ax.imshow(arr,interpolation='nearest',aspect='equal')
        ax.set_xlim(l-.5,r-.5);ax.set_ylim(bot-.5,top-.5)
        ax.set_axis_off()
        ax.text(-.055,.55,lab,transform=ax.transAxes,weight='bold',ha='right',va='center')
    a=axes[2]
    a.bar(np.arange(160),h,width=.92,color='#e98943',label='Recovered')
    a.bar(np.arange(160),n,width=.92,color=teal,label='Bright')
    a.plot(np.flatnonzero(front),np.full(front.sum(),h.max()+1.1),'_',color=blue,ms=5)
    a.set(xlim=(l-.5,r-.5),ylim=(0,h.max()+3),xlabel='Image column (pixels)',ylabel='Pixels')
    a.text(-.095,.98,'c',ha='right',va='center',weight='bold',transform=a.transAxes)
    from matplotlib.lines import Line2D
    handles,labs=a.get_legend_handles_labels()
    a.legend([*handles,Line2D([0],[0],color=blue)],[*labs,'Front'],loc='lower center',bbox_to_anchor=(.5,1.005),frameon=False,ncol=3,fontsize=6.5,columnspacing=.8,handlelength=1.1,borderaxespad=0)
    fig.savefig(out/'parts.pdf',bbox_inches='tight',pad_inches=.035)
    plt.close(fig)
    print('Illustration',j,flush=True)
    (out/'illustration.json').write_text(json.dumps({'key':f'lateral_00.{j}'}))
def results():
    rows=read('test_rows');summary=read('test_summary');scenes=sorted(set(r['scene'] for r in rows))
    def scenescore(k):return np.array([np.mean([v['errors'][k] for v in rows if v['scene']==s]) for s in scenes])
    fig,(a,b)=plt.subplots(1,2,figsize=(7.0,2.86))
    fig.subplots_adjust(.092,.18,.975,.86,wspace=.38)
    methods=['support','face_width','box_censored','shadow_tree','depth']
    names=['Visible parts','Front face','Censored box','Two masks','Depth + tree']
    for k,c,lab in zip(methods,[teal,blue,'#804ca6','#b67300',red],names):
        es=np.sort(scenescore(k))*100
        a.step(es,np.arange(1,len(es)+1)/len(es),where='post',c=c,lw=1.8 if k=='support' else 1.2,label=lab)
    a.set(xlabel='Mean center error per scene (cm)',ylabel='Cumulative fraction',ylim=(0,1.02),xscale='log')
    a.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x,_:f'{x:g}'))
    a.legend(frameon=False,loc='upper left',bbox_to_anchor=(-.05,-.26),ncol=3,fontsize=6.8,handlelength=1.2,columnspacing=1.0)
    a.set_title('(a) Distribution across encounters',fontsize=9,loc='left',weight='bold')
    x=np.arange(3)
    for i,(k,c,lab) in enumerate([('support',teal,'Visible parts'),('shadow_tree','#b67300','Two masks'),('enhanced',blue,'Two masks + depth'),('depth',red,'Depth + tree')]):
        vals=[np.mean([v for v,s in zip(scenescore(k),scenes) if int(s[-2:])<8])*100]+[read(split+'_summary')['methods'][k]['score'][0]*100 for split in ['yaw','scale']]
        b.bar(x+.20*(i-1.5),vals,width=.18,color=c,label=lab)
    b.set_xticks(x,['Nominal','Yaw','Size'])
    b.set(ylabel='Mean center error (cm)')
    b.set_ylim(0,b.get_ylim()[1]*1.55)
    b.legend(frameon=False,fontsize=7,loc='upper left',handlelength=1.1)
    b.set_title('(b) Changes in target geometry',fontsize=9,loc='left',weight='bold')
    for ax in [a,b]:ax.grid(axis='y',color=grey,lw=.5);ax.set_axisbelow(True)
    fig.savefig(out/'encounters.pdf',bbox_inches='tight',pad_inches=.035);plt.close(fig)
    # Empirical score and precision on the actual test series
    rad=read('radii')
    fig,a=plt.subplots(figsize=(3.43,2.25))
    for k,c,lab in [('fixed',blue,'Fixed'),('scaled',teal,'Scaled')]:
        def denom(v):return 1 if k=='fixed' else (.01+max(0,v['xyz']['support'][2]-.22)**2/(.44*103.92304845413264))*(1+v['clip'])
        maxv=[max(r['errors']['support']/(denom(r)*rad[k]['q']) for r in rows if r['scene']==s) for s in scenes]
        a.step(np.sort(maxv),np.arange(1,len(maxv)+1)/len(maxv),where='post',lw=1.5,c=c,label=lab)
    a.axvline(1,c=red,ls='--',lw=1)
    a.axhline(.9,c='#838a94',ls=':',lw=.9)
    a.set(xlabel='Largest error / radius within a scene',ylabel='Fraction of scenes',ylim=(0,1.04),xscale='log')
    a.legend(frameon=False,fontsize=7,loc='upper left',bbox_to_anchor=(.01,.87))
    a.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x,_:f'{x:g}'))
    fig.savefig(out/'coverage.pdf',bbox_inches='tight',pad_inches=.04);plt.close(fig)
if __name__=='__main__':
    example()
    if (here/'results/radii.json').exists():results()
