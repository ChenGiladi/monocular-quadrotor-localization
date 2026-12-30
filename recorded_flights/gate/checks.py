"""Independent accounting checks and descriptive selection diagnostics."""
from pathlib import Path
import pandas as pd,numpy as np
from collections import Counter
B=Path(__file__).resolve().parent
O=B/'results'
def verify():
    g=pd.read_csv(B/'measured.csv.gz')
    h=g[g.role=='test']
    d=pd.read_csv(B/'internal/view_effects.csv.gz')
    assert len(d)==h.returned.sum() and len(h[h.fraction==1])==723
    assert len(g[g.role=='fit'].groupby(['air','seq']))==46
    assert not set(zip(h.air,h.seq))&set(zip(g[g.role=='fit'].air,g[g.role=='fit'].seq))
    assert not d.duplicated(['air','seq','idx','fraction','keep']).any()
    names=['never','only_u','only_z','always']
    expected=np.take_along_axis(d[names].values,(d.choose_u+d.choose_z*2).values[:,None],axis=1).ravel()
    np.testing.assert_allclose(expected,d.gate,atol=1e-8)
    assert ((d.gate-d.oracle)>=-1e-8).all()
    a=pd.read_csv(O/'mav.csv',dtype={'panel':str})
    full=d[d.groupby(['air','seq','idx']).idx.transform('size')==7]
    position=[]
    records=[]
    for label,df in [('balanced',full),('projected',d[d.cross==1]),('systematic',d[(d.uniform==1)&(d.fraction==1)]),
                     *[(str(int(f*100)),full[full.fraction==f]) for f in [1,.75,.5,.25]]]:
        group=df.groupby(['air','seq','idx'])
        assert not (df.cross==1).any() or label in ['projected','systematic']
        per=[]
        for (air,seq),s in df.groupby(['air','seq']):
            w=np.where(s.fraction==1,2,1)
            per.append(np.average(s[names+['gate','oracle']].to_numpy(),weights=w,axis=0))
        agg=a[(a.panel==label)&(a.group=='all')].iloc[0]
        np.testing.assert_allclose(np.mean(per,axis=0),agg[names+['gate','oracle']].values.astype(float),atol=1e-8)
        assert len(per)==agg.flights and group.ngroups==agg.images
        for action,before,after in [('choose_u','u0_loss','u1_loss'),('choose_z','z0_loss','z1_loss')]:
            on=df[action]==1;gain=df[before]-df[after];change=abs(gain)>1e-10
            correct=(on==(gain>0))&change
            gain3=np.where(df.choose_z==1,df.only_z-df.always,df.never-df.only_u) if action=='choose_u' else np.where(df.choose_u==1,df.only_u-df.always,df.never-df.only_z)
            position.append(dict(panel=label,action=action,views=len(df),applied=on.sum(),helpful=(on&(gain3>1e-10)).sum(),
                harmful=(on&(gain3< -1e-10)).sum(),missed=(~on&(gain3>1e-10)).sum(),avoided=(~on&(gain3< -1e-10)).sum(),
                tied=(abs(gain3)<=1e-10).sum()))
            records.append(dict(panel=label,action=action,views=len(df),candidate=change.sum(),applied=on.sum(),helpful=(on&(gain>1e-10)).sum(),
                harmful=(on&(gain< -1e-10)).sum(),missed=(~on&(gain>1e-10)).sum(),avoided=(~on&(gain< -1e-10)).sum(),correct=correct.sum()))
    pos=pd.DataFrame(position)
    assert (pos.helpful+pos.harmful+pos.missed+pos.avoided+pos.tied==pos.views).all()
    pos.to_csv(O/'position_actions.csv',index=False)
    df=pd.DataFrame(records)
    df.to_csv(O/'diagnostics.csv',index=False)
    assert (df.helpful+df.harmful+df.missed+df.avoided==df.candidate).all()
    print(df.to_string(index=False))
    print('Verified policy choices and flight weights.')
def outside():
    f=B/'internal/transfer_views.csv.gz'
    if not f.exists():return
    a=pd.read_csv(f)
    table=pd.read_csv(O/'transfer.csv')
    for (k,v),g in a.groupby(['recording','fraction']):
        n=g.groupby(['seq','idx']).idx.transform('size')
        use=g[n==(1 if v==1 else 2)]
        cols=['mid_px','edge_px','gate_px','gate_rel','gate_deg']
        row=table[(table.recording==k)&(table.width==v)].iloc[0]
        mean=use.groupby('idx')[cols].mean().mean()
        np.testing.assert_allclose(mean,row[cols].values.astype(float),atol=1e-8)
        assert len(use)==row.n and len(g)==row.returned
    if (B/'other/manifest.csv').exists():
        d=a[a.recording.str.startswith('ETH')]
        check=[]
        for tag,v in d.groupby('recording'):
            good=set(v[(v.fraction==1)&(v.mid_px<=24)].idx)
            for x,part in v.groupby('fraction'):
                u=part[part.idx.isin(good)]
                u=u[u.groupby('idx').idx.transform('size')==(1 if x==1 else 2)]
                check.append(dict(recording=tag,width=x,initial_matches=len(good),originals=u.idx.nunique(),available=len(u),
                                **u[['mid_px','edge_px','gate_px','choose_u']].mean().to_dict()))
        print(pd.DataFrame(check).round(3))
        pd.DataFrame(check).to_csv(O/'association.csv',index=False)
def supplemental():
    from evaluate import contrast
    key=['air','seq','idx','keep','fraction']
    raw=pd.read_csv(B/'measured.csv.gz')
    d=pd.read_csv(B/'internal/view_effects.csv.gz')
    d=d.merge(raw[raw.role=='test'][key+['side']],on=key,validate='one_to_one')
    d['contact_only']=np.where(d.side!=0,d.always,d.never)
    flight=['air','seq']
    full=d[d.groupby(flight+['idx']).idx.transform('size')==7]
    rows=[]
    for label,x in [('balanced',full),('projected',d[d.cross==1]),('systematic',d[(d.uniform==1)&(d.fraction==1)]),
                    *[(str(int(f*100)),full[full.fraction==f]) for f in [1,.75,.5,.25]]]:
        m=x.groupby(flight+['idx','fraction'])[['contact_only','gate']].mean().groupby(flight+['idx']).mean().groupby(flight).mean()
        rows.append(dict(panel=label,flights=len(m),**m.mean().to_dict(),**contrast(m.gate-m.contact_only)))
    pd.DataFrame(rows).to_csv(O/'contact.csv',index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

if __name__=='__main__':verify();outside();supplemental()

