"""Independent projection, sequence roles, image reuse and timing checks."""
from pathlib import Path
from collections import Counter
from itertools import product
import csv, sys
import numpy as np
BASE=Path(__file__).resolve().parent
ROOT=BASE.parents[1]
sys.path.insert(0,str(ROOT))
import select_images
from check_sequences import A,K,D,LIMITS
def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def ids(rows):
    return {(r['air'],r['seq']) for r in rows}
def geometry(rows):
    ref=np.array([[r['ref_'+s] for s in 'xyz'] for r in rows],float)
    q=np.array([[r['q'+s] for s in 'xyzw'] for r in rows],float)
    t=np.array([[r['t'+s] for s in 'xyz'] for r in rows],float)
    q=q/np.linalg.norm(q,axis=1,keepdims=True)
    pts=np.array([list(product(*LIMITS[r['air']])) for r in rows],float)
    u=q[:,None,:3];w=q[:,None,3:]
    rot=pts+2*np.cross(u,np.cross(u,pts)+w*pts)
    cam=(rot+t[:,None,:])@A[:,:3].T+A[:,3]
    delta=np.abs(cam.mean(axis=1)-ref).max()
    assert delta<1.e-12 and cam[:,:,2].min()>0
    x,y=(cam[:,:,:2]/cam[:,:,2:]).transpose(2,0,1)
    r2=x*x+y*y
    k1,k2,p1,p2,k3=D
    scale=1+r2*(k1+r2*(k2+r2*k3))
    a=K[0,0]*(scale*x+2*p1*x*y+p2*(r2+2*x*x))+K[0,2]
    b=K[1,1]*(scale*y+2*p2*x*y+p1*(r2+2*y*y))+K[1,2]
    cross=np.any((a<0)|(a>=1920)|(b<0)|(b>=1080),axis=1)
    assert np.array_equal(cross,[int(r['cross']) for r in rows])
    print('max center discrepancy (m)',delta,'projected crossings',int(cross.sum()))
def main():
    from prepare import history
    test=read(BASE/'manifest.csv')
    donor=read(BASE/'donors.csv')
    tests,donors,old,hashes=history()
    assert ids(test)==tests and ids(donor)==donors
    assert len(test)==723 and len(donor)==54
    assert not tests&donors and not ids(test)&ids(read(ROOT/'follow.csv')+read(ROOT/'height/mavfresh/fresh.csv'))
    all_rows=test+donor
    imgs={(r['air'],r['file']) for r in all_rows}
    assert len(imgs)==len(all_rows) and not old&imgs
    digests={r['sha256'] for r in all_rows}
    # Two source-check photos outside the panel manifests.
    hashes.update({'6dafac1f56cf6130e79b2706a4e5d2ee763f8b7f6a6b684c67ef1997ea4cff8f',
                   '711f994edea62ee67f778a64a2859b88268b33075c0a27f2182f82e78418c9fa'})
    # Earlier background candidates in the source cache, absent from the final manifests.
    hashes.update("""8cbc3b1924008088585d1e306c7ac3eb988bc09dde71e8ea766b7122a150817f
    1a85bb56a10c13a858290173f5fa83a6b99493da950fcd087c650690842588d1
    22a1c9886075d090c6b3eaaf7083c8635e0c21ac7927356f84079b812e8cb99c
    c93e4155780f0de764a36bb0491da50a5e6a67e87819d7e58c271abd2fabe48c
    278579bae8c9253cf83fd144326fb656ccd1df0ca41eacf41a859aad401a1ef8
    c4f43a64e34c715db0c36ad145535b1a5dd34a2ba0d64343aaf6b63b9a0be8d5
    5bb0f21f2e42559cdc260affd5ad5a2e7edb1eaa01aacb4e2607389bfc11059a
    8e59a73803443d5cb33c80ba5de4d0da89998da319e7f89723d8ac213d200089
    11bf03439b247e296769a26eb93b38b73cd948d8ec35d9b39478dcc1f53297cc""".split())
    assert len(hashes)==1704
    assert len(digests)==len(all_rows) and not hashes&digests
    assert all(float(r['max_abs'])==0 for r in all_rows)
    assert all(len(r['label_sha'])==len(r['sha256'])==64 for r in all_rows)
    assert all(int(r['uniform']) or int(r['cross']) for r in test)
    assert sum(int(r['uniform']) for r in test)==492
    assert sum(int(r['cross']) for r in test)==271
    assert set(Counter((r['air'],r['seq'][:2]) for r in donor).values())=={9}
    assert set(Counter((r['air'],r['seq']) for r in test if int(r['uniform'])).values())=={12}
    assert max(Counter((r['air'],r['seq']) for r in test).values())<=20
    geometry(test);geometry(donor)
    print('N crossing flights',len(ids([r for r in test if int(r['cross'])])))
    for rows in (test,donor):
        diff=[abs(int(r['dt_labels'])) for r in rows]
        print(len(rows),'nonzero time offsets',sum(v>0 for v in diff),'maximum (ns)',max(diff))
if __name__=='__main__':main()

