"""Cross-check the geometry and comparison with PnP predictions on the same natural frames."""
import numpy as np,pandas as pd
from height_score import D,O,switch,ID,SEQ
T=D/'outputs'
def natural():
    d=pd.read_csv(T/'trial.csv').query('fraction==1 and cross==1')
    p=pd.read_csv(T/'pose_diagnostics.csv').query('cross==1')
    obs=pd.read_csv(O/'observations.csv').query('sample=="natural"')
    merged=d.merge(p[ID+['xyz','floor']].rename(columns={'xyz':'pnp_cm','floor':'pnp_ray_cm'}),on=ID,validate='1:1')
    g=merged.merge(obs[ID+['floor','ray_norm','z_best']],on=ID,validate='1:1')
    assert len(d)==len(p)==len(g)==236
    assert np.allclose(g.floor*100,g.edge)
    a,b,c=pd.read_csv(O/'calibration.csv',index_col=0).loc[g.air].values.T
    g['switch_cm']=100*np.hypot(g.floor,g.ray_norm*(switch(g.depth.values,a,b,c)-g.z_best))
    k=g.groupby(SEQ)[['pnp_cm','pnp_ray_cm','edge','edge_xyz','switch_cm']].mean()
    k.to_csv(O/'natural_comparison.csv')
    print(k.mean(),(k.pnp_cm<k.switch_cm).sum(),(k.pnp_ray_cm<k.edge).sum())
def test():
    for invalid in (0,-1,np.nan,np.inf):
        with np.testing.assert_raises(ValueError):
            switch(invalid,1.,2.,3.)
    with np.testing.assert_raises(ValueError):
        switch(1.,1.,2.,np.inf)
    with np.testing.assert_raises(ValueError):
        switch(1.,1.,3.,2.)
    z=np.array([.2,1.,2.,3.,3.+1e-8,5.])
    np.testing.assert_array_equal(switch(z,1.,2.,3.),[1,1,2,3,2,2])
    t=pd.read_csv(O/'observations.csv').query('returned==1')
    a,b,c=pd.read_csv(O/'calibration.csv',index_col=0).loc[t.air].values.T
    flag=t.depth>c
    # The depth substitution must help exactly on the near side of the bisector.
    err=lambda z:np.hypot(t.floor,t.ray_norm*(z-t.z_best))
    np.testing.assert_array_equal((err(b)<err(c))[flag],(t.z_best<(b+c)/2)[flag])
    f=t.assign(win_if_switch=t.z_best<(b+c)/2,flag=flag)
    w=f.groupby(['sample','fraction','flag']).win_if_switch.agg(['sum','size'])
    w.to_csv(O/'bisector.csv')
    print(w.loc['new'].to_string() if 'new' in set(f['sample']) else '')
    if 'new' not in set(t['sample']):return
    fresh=pd.read_csv(D/'height/mavfresh/fresh_trial.csv')
    assert len(fresh.query('fraction==1'))==272
    t=t[t['sample']=='new'].merge(fresh,on=ID+['keep','fraction'],suffixes=('','_measured'),validate='1:1')
    q=t[['ref_x','ref_y','ref_z']].values
    # Independently invert the five lens coefficients rather than call the estimator.
    u=(t.u.values+t.delta.values-976.8189)/1979.4
    v=(t.v.values-533.9717)/1979.1
    x,y=u.copy(),v.copy()
    for _ in range(24):
        r=x*x+y*y
        den=1+r*(-.2306+r*(.1497-r*.0522086113480487))
        x,y=(u+2*.00089582*x*y+.00086321*(r+2*x*x))/den,(v+.00089582*(r+2*y*y)+2*.00086321*x*y)/den
    rays=np.column_stack([x,y,np.ones(len(x))])
    lo,med,hi=np.percentile(pd.read_csv(O/'training.csv').query('air=="mavic2"').z,[5,50,95])
    z=np.array([med if h>hi else max(lo,h) for h in t.depth])
    t['independent']=100*np.linalg.norm(q-z[:,None]*rays,axis=1)
    measured=100*np.hypot(t.floor,t.ray_norm*(z-t.z_best))
    print('maximum absolute difference cm',abs(t.independent-measured).max())
    assert abs(t.independent-measured).max()<.01
    print(t.groupby(['fraction','seq']).independent.mean().groupby('fraction').mean())
if __name__=='__main__':
    natural()
    test()
