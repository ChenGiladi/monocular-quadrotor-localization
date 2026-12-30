"""Test the calibration lower quartile on distinct flights. Reuse the locked detector."""
from trial import *
import trial as t

def correct(row):
    m=dict(params[row.air])
    m['aspect']=lower[row.air]
    z=t.lookup[row.air,row.seq]
    p=optical(row.air,np.array(z['pos'][row.idx]),z['quat'][row.idx])
    mid,edge,depth,movement=predict(row,m)
    assert np.isclose(score(mid,p),row.mid) and np.isclose(score(mid,p,depth),row.mid_xyz)
    return score(edge,p),score(edge,p,depth),movement
def aggregate(df,label):
    f=df.groupby(['air','seq'])[['mid','edge','low','mid_xyz','edge_xyz','low_xyz']].mean()
    row=dict(group=label,n=len(df),flights=len(f),moved=(df.delta!=0).sum(),**f.mean().to_dict())
    b=np.random.default_rng(1414).integers(len(f),size=(20000,len(f)))
    for endpoint in ['edge','low','edge_xyz','low_xyz']:
        delta=(f['mid_xyz' if endpoint.endswith('xyz') else 'mid']-f[endpoint]).to_numpy()
        lo,hi=np.percentile(delta[b].mean(axis=1),[2.5,97.5])
        row.update({endpoint+'_diff':delta.mean(),endpoint+'_lo':lo,endpoint+'_hi':hi,endpoint+'_wins':int((delta>0).sum())})
    return row

if __name__=='__main__':
    sample=manifest(HERE/'follow.csv')
    groups=list(map(keys,[sample,manifest(HERE/'extended.csv'),manifest(HERE/'rgb/calibration_manifest.csv'),manifest(HERE/'rgb/train_manifest.csv')]))
    assert sum(map(len,groups))==len(set.union(*groups))
    assert len(sample)==464 and len(groups[0])==29
    t.lookup=read_archive()
    t.params=params=json.loads((OUT/'calibration.json').read_text())
    lower=pd.read_csv(OUT/'fit.csv').groupby('air')['aspect'].quantile(.25).to_dict()
    print('Lower quartiles',lower,flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        data=pd.DataFrame(r for block in ex.map(t.trial,sample) for r in block)
    print('all',len(data),'missing',(~data.returned).sum(),flush=True)
    assert data.returned.all()
    data[['low','low_xyz','delta']]=[correct(r) for _,r in data.iterrows()]
    data.to_csv(OUT/'follow_trial.csv',index=False)
    full=data[data.fraction==1]
    print('full',len(full),'cross',full.cross.sum(),'other not clear',((full.cross==0)&~full.clear).sum())
    xs=['air','seq','idx']
    subset=data[data.fraction<1]
    assert (subset.groupby(xs).size()==6).all()
    table=pd.concat([full.merge(subset[xs].drop_duplicates(),on=xs),subset])
    out=[]
    for frac,f in table.groupby('fraction'):
        out.append(aggregate(f,'s'+str(int(frac*100))))
        for air,a in f.groupby('air'):
            out.append(aggregate(a,'s'+str(int(frac*100))+air))
    tab=pd.DataFrame(out)
    tab.to_csv(OUT/'follow_summary.csv',index=False)
    print(tab[['group','n','flights','mid','edge','low','low_diff','low_lo','low_hi','low_wins','mid_xyz','low_xyz']].round(3).to_string(index=False))
    tab=table.groupby(['fraction','air','seq'])[['mid','low','edge','mid_xyz','low_xyz']].mean()
    tab.to_csv(OUT/'follow_flights.csv')
