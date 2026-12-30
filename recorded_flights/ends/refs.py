"""Retain reference x,y for the secondary, shared test panel. Re-run after assembling inputs."""
from extract import m,pd,np,HERE,ROOT,ID
def refs():
    lookup=m.read_archive()
    t=pd.read_csv(ROOT/'outputs/trial.csv')
    data=t[t.fraction<1].drop_duplicates(ID)
    out=[]
    for r in data.itertuples():
        v=lookup[r.air,r.seq]
        p=m.optical(r.air,np.array(v['pos'][r.idx]),v['quat'][r.idx])
        assert abs(p[2]-r.ref_z)<1e-10
        out.append([r.air,r.seq,r.idx,p[0],p[1]])
    assert len(out)==244
    pd.DataFrame(out,columns=ID+['ref_x','ref_y']).to_csv(HERE/'first_refs.csv',index=False)
if __name__=='__main__':refs()
