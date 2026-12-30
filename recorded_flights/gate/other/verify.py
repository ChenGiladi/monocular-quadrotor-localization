"""Check all original and cut observation keys, frame provenance and edge contact, without scoring predictions."""
from fetch import BASE,check,video,CAL
import hashlib,json
import pandas as pd
import numpy as np

def verify():
    a=pd.read_csv(BASE/'selection.csv')
    m=pd.read_csv(BASE/'manifest.csv')
    assert len(a)==841
    assert not a.duplicated(['seq','idx']).any()
    assert not m.duplicated(['seq','idx','fraction','keep']).any()
    assert a.gray_sha256.nunique()==len(a)
    assert set(a.seq)==set(m.seq)=={'ETH1','ETH2'}
    for k,n,h in [(1,4080,'0266b9f5746383f6f18d88cf81d62881f30acfbaa316d44681b6899eb6160eb3'),
                  (2,4332,'6f9c4ef92cd933b1d436e4ad541121ccb2d68d9a8ef9bfbb5ad9fd10da888f9c')]:
        assert hashlib.sha256(video(k).read_bytes()).hexdigest()==h
        lab=np.loadtxt(check(f'dataset{k}/detections/cam3.txt'),skiprows=1)
        s=a[a.seq==f'ETH{k}']
        np.testing.assert_array_equal(s.idx,np.arange(10,n+1,10))
        np.testing.assert_allclose(s[['ref_u','ref_v']],lab[s.idx-1,1:3],rtol=0,atol=1e-9)
        valid=np.logical_and(s.ref_u.between(0,1920,inclusive='neither'),s.ref_v.between(0,1080,inclusive='neither'))
        assert (s.labeled==valid).all()
        d=m[m.seq==f'ETH{k}']
        np.testing.assert_allclose(d[['ref_u','ref_v']],lab[d.idx-1,1:3],rtol=0,atol=1e-9)
        assert set(s.idx[valid & (s.interior==1)])==set(d.idx)
        assert len(d)==7*d.idx.nunique()
        assert (d.frame_width==1920).all() and (d.frame_height==1080).all()
        cal=json.loads(check(CAL).read_text())
        for j,col in enumerate(['fx','fy']):
            assert (d[col]==cal['K-matrix'][j][j]).all()
        first=d[d.fraction==1].set_index('idx')
        assert (first.side==0).all() and (first.returned==1).all() and (first.keep=='both').all()
        assert (first.lo==0).all() and (first.hi==1920).all()
        for f in [.75,.5,.25]:
            ncols=np.ceil(f*first.w)
            left=first.u-(first.w-1)/2
            right=left+first.w
            for name in ['left','right']:
                cut=d[(d.fraction==f)&(d.keep==name)].set_index('idx').loc[first.index]
                assert (cut.lo==(0 if name=='left' else right-ncols)).all()
                assert (cut.hi==(1920 if name=='right' else left+ncols)).all()
                ok=cut[cut.returned==1]
                start=ok.u-(ok.w-1)/2
                end=start+ok.w
                assert (start>=ok.lo).all() and (end<=ok.hi).all()
                assert (ok.side==((end==ok.hi).astype(int)-(start==ok.lo).astype(int))).all()
                assert cut.loc[cut.returned==0,['u','v','w','h','side']].isna().all().all()
        print(k,len(s),s.labeled.sum(),len(first),len(d),d.returned.sum())
if __name__=='__main__':verify()

