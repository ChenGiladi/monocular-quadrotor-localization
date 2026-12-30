"""Post hoc visual screening of all projected crossings, with independent decisions kept separate."""
from pathlib import Path
import numpy as np
import pandas as pd
import sys
from evaluate import contrast

ROOT=Path(__file__).resolve().parent
ID=['air','seq','idx']
classes=['Y','N','U']
def panels():
    d=pd.read_csv(ROOT/'mav/manifest.csv')
    g=d[d.cross==1].reset_index(drop=True)
    assert len(g)==271 and not g.duplicated(ID).any()
    return g
def sequence(n,seed):
    return np.random.default_rng(seed).permutation(n)
def make_sheets():
    import hashlib,cv2
    g=panels()
    cache=[]
    cv2.setNumThreads(1)
    for r in g.itertuples():
        buf=(ROOT/'mav/internal/raw'/r.air/'JPEGImages'/r.file).read_bytes()
        assert hashlib.sha256(buf).hexdigest()==r.sha256
        im=cv2.imdecode(np.frombuffer(buf,dtype=np.uint8),1)
        cache.append(cv2.resize(im,(512,288),interpolation=cv2.INTER_AREA))
    for tag,seed in [('R',24687),('S',64273)]:
        folder=ROOT/'internal/sheets'/tag
        folder.mkdir(exist_ok=True,parents=True)
        ix=sequence(len(g),seed)
        for j in range(0,len(g),12):
            sheet=np.zeros((4*318,3*520,3),np.uint8)
            for k,i in enumerate(ix[j:j+12]):
                y,x=318*(k//3),520*(k%3)
                sheet[y+24:y+312,x+4:x+516]=cache[i]
                cv2.putText(sheet,str(j+k+1),(x+6,y+19),cv2.FONT_HERSHEY_SIMPLEX,.66,(255,255,255),2,cv2.LINE_AA)
            cv2.imwrite(str(folder/f'{j//12+1:02d}.jpg'),sheet,[cv2.IMWRITE_JPEG_QUALITY,96])
def join_readings(g):
    data=pd.read_csv(ROOT/'readings.csv',dtype=str)
    assert list(data.columns)==['sheet','R','S']
    assert list(data.sheet.astype(int))==list(range(1,24))
    out=g[ID].copy()
    for label,seed in [('R',24687),('S',64273)]:
        assert list(data[label].str.len())==[12]*22+[7]
        letters=np.array(list(''.join(data[label])))
        assert set(letters)<=set(classes)
        out[label]=letters[np.argsort(sequence(len(g),seed))]
    return out
def agree(frame):
    t=pd.crosstab(frame.R,frame.S).reindex(index=classes,columns=classes,fill_value=0)
    a=t.to_numpy()
    obs=a.trace()/len(frame)
    exp=a.sum(0)@a.sum(1)/len(frame)**2
    row={i+j:int(t.loc[i,j]) for i in classes for j in classes}
    return dict(**row,total=len(frame),agreement=obs,kappa=(obs-exp)/(1-exp))
def run():
    out=ROOT/'results'
    h=join_readings(panels())
    d=pd.read_csv(ROOT/'internal/view_effects.csv.gz').query("fraction==1")
    p=pd.read_csv(ROOT/'natural_test.csv.gz')
    assert len(d)==len(p)==723 and p.returned.all()
    d=d.merge(p[ID+['err0','err1']],on=ID,validate='one_to_one')
    g=d[d.cross==1].merge(h,on=ID,validate='one_to_one')
    assert len(g)==271
    a=agree(g)
    print(a)
    pd.DataFrame([a]).to_csv(out/'agreement.csv',index=False)
    r=[]
    for kind,sub in [('systematic',d[d.uniform==1]),('projected',g),('both_yes',g[(g.R=='Y')&(g.S=='Y')]),
                     ('both_no',g[(g.R=='N')&(g.S=='N')]),('uncertain_or_split',g[~((g.R==g.S)&(g.R!='U'))]),
                     ('R_yes',g[g.R=='Y']),('S_yes',g[g.S=='Y']),('either_yes',g[(g.R=='Y')|(g.S=='Y')])]:
        if sub.empty:continue
        x=sub.groupby(ID[:2])[['never','only_z','always','gate','err0','err1']].mean()
        r.append(dict(group=kind,n=len(sub),flights=len(x),**x.mean().to_dict(),**contrast(x.gate-x.always)))
    m=pd.DataFrame(r)
    assert m.iloc[2:5].n.sum()==271
    print(m.round(3).to_string(index=False))
    m.to_csv(out/'visibility.csv',index=False)
if __name__=='__main__':
    if '--sheets' in sys.argv:make_sheets()
    else:run()

