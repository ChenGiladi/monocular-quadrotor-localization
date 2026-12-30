"""MAV6D RGB transfer audit against the image-clipped projected annotation hull.
No annotation is passed to a detector. The background method uses fixed-view,
independently sampled training donors. Hits are overlap screens, not pose scores.
"""
import hashlib
import sys
import csv,json
import zipfile
from pathlib import Path
import numpy as np
import cv2
DIR=Path(__file__).resolve().parent
ROOT=DIR.parent
DATA=DIR/'internal/raw'
sys.path.insert(0,str(ROOT/'study'))
from geometry.observer import _bright,_component,shadow_mask

def foreground(im,bg):
    """RGB or BGR uint8, same channel order in both, returns boolean component."""
    d=cv2.absdiff(cv2.GaussianBlur(im,(5,5),0),cv2.GaussianBlur(bg,(5,5),0))
    mask=(d.max(axis=2)>35).astype(np.uint8)
    opened=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    closed=cv2.morphologyEx(opened,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))
    return _component(closed)
def rows(file):
    return list(csv.DictReader((DIR/file).open(encoding='utf-8-sig')))
def predictions(im,bg):
    rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    return {'bright':_component(_bright(rgb)), 'recovered':shadow_mask(rgb),
            'background':foreground(im,bg)}
def evaluate(mask,region):
    n=mask.sum()
    overlap=int((mask&region).sum())
    den=int(n+region.sum()-overlap)
    y,x=np.nonzero(mask)
    centroid=bool(n and region[int(round(y.mean())),int(round(x.mean()))])
    return dict(found=int(n>0),overlap=int(overlap>0),centroid=int(centroid),
                iou=overlap/den if den else 0,component_size=int(n))
def getbytes(row,folder):
    path=DATA/row['air']/folder/row['file']
    if folder!='JPEGImages':path=path.with_suffix('.txt')
    b=path.read_bytes()
    assert row[folder+'_sha256']==hashlib.sha256(b).hexdigest()
    return b
def audit(row,bg):
    b=getbytes(row,'JPEGImages')
    im=cv2.imdecode(np.frombuffer(b,np.uint8),cv2.IMREAD_COLOR)
    assert im.shape==(1080,1920,3) and im.shape==bg.shape
    pred=predictions(im,bg)
    uv=np.array(getbytes(row,'labels_yolo6d').split(),float)[1:19].reshape(9,2)*[1920,1080]
    outside=((uv[1:]<0)|(uv[1:]>=[1920,1080])).any()
    assert int(outside)==int(row['cross'])
    hull=cv2.convexHull(np.rint(uv[1:]).astype(np.int32))
    region=cv2.fillConvexPoly(np.zeros(im.shape[:2],np.uint8),hull,1).astype(bool)
    res={k:row[k] for k in ['air','seq','idx','file','sample','cross']}
    res['hull_pixels']=int(region.sum())
    for name,mask in pred.items():
        for k,val in evaluate(mask,region).items():res[f'{name}_{k}']=val
    return res
def summarize(batch):
    out={'n':len(batch)}
    for m in ['bright','recovered','background']:
        for k in ['found','overlap','centroid']:
            out[f'{m}_{k}']=sum(r[f'{m}_{k}'] for r in batch)
        iou=np.array([r[f'{m}_iou'] for r in batch])
        out[f'{m}_median_iou']=float(np.median(iou))
        out[f'{m}_iou25']=int((iou>=.25).sum())
    return out
def main():
    from sample_rgb import dump
    cv2.setNumThreads(2)
    assert hashlib.sha256((ROOT/'study/geometry/observer.py').read_bytes().replace(b'\r\n',b'\n')).hexdigest()=='1fd3148fb08ed28829718339257bf67e67f962074b1b95a5242d166bf27c879c'
    test=rows('manifest.csv')
    train=rows('train_manifest.csv')
    def flights(batch): return {(r['air'],r['seq']) for r in batch}
    assert not flights(train)&flights(test)
    assert len(test)==95 and len(train)==36
    scores=[]
    cached={}
    for r in test:
        air=r['air']
        session=r['seq'][:2]
        if (air,session) not in cached:
            cached[(air,session)]=cv2.imread(str(DIR/'internal'/f'bg_{air}_{session}.png'))
        scores.append(audit(r,cached[(air,session)]))
    dump(scores,DIR/'pixel_scores.csv')
    summ={}
    for group,pred in [('uniform',lambda r:r['sample']=='uniform'),
                       ('extra',lambda r:r['sample']=='extra'),
                       ('all_crossing',lambda r:r['cross']=='1'),
                       ('all_inside',lambda r:r['cross']=='0'),
                       ('all',lambda r:True)]:
        subset=[r for r in scores if pred(r)]
        summ[group]=summarize(subset)
        print(group,summ[group])
        for air in ('phantom4','mavic2'):
            summ[group+'_'+air]=summarize([r for r in subset if r['air']==air])
    (DIR/'pixel_summary.json').write_text(json.dumps(summ,indent=2)+'\n')
    grouped=[]
    for air,seq in sorted(flights(test)):
        for group in ('uniform','extra'):
            subset=[r for r in scores if (r['air'],r['seq'],r['sample'])==(air,seq,group)]
            grouped.append(dict(air=air,seq=seq,group=group,**summarize(subset)))
    dump(grouped,DIR/'pixel_by_flight.csv')
if __name__=='__main__': main()
