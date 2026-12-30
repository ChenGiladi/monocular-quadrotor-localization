"""Rebuild DPJAIT binary supports from the original camera clips. Python 3.12."""
from pathlib import Path
import csv
import json
import sys

import cv2
import numpy as np

BASE = Path(__file__).resolve().parent
CACHE = BASE / 'internal'
DPJ = BASE.parents[1] / 'dpj'
sys.path.insert(0, str(DPJ))
# diagnostic.py interprets its first two arguments as the input and table paths.
source = Path(sys.argv[1]).resolve() if len(sys.argv)>1 else DPJ/'internal/data/Real_Data'
sys.argv[1:] = [str(source), str(DPJ/'outputs')]
import pixel_check as px
from pixel_check import d


def clipped_masks(roi, base, x0, y0, x, w):
    """Return binary supports on the integer grid inside the measured percentiles."""
    boxes = dict(px.measure(roi, base, x0, y0, x, w))
    delta = cv2.absdiff(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), base)
    binary = (delta >= 22).astype('uint8')
    for f, removed in px.FRAC:
        key = f, removed
        lo = int(round(x+(1-f)*w)) if removed=='left' else x0
        hi = int(round(x+f*w)) if removed=='right' else x0+roi.shape[1]
        mask = cv2.morphologyEx(binary[:,lo-x0:hi-x0], cv2.MORPH_OPEN, np.ones((2,2),np.uint8))
        v,u = np.nonzero(mask)
        if len(u)<48:
            assert key not in boxes
            continue
        l,r = np.percentile(u,[1,99])
        t,b = np.percentile(v,[1,99])
        if min(r-l+1,b-t+1)<5:
            assert key not in boxes
            continue
        assert boxes.pop(key)==[lo+l-.5,y0+t-.5,r-l+1,b-t+1]
        a,c = int(np.ceil(l)),int(np.ceil(t))
        shape = mask[c:int(np.floor(b))+1,a:int(np.floor(r))+1]
        assert shape.any()
        yield key,(lo+a,y0+c,shape,b-t+1)
    assert not boxes


def extract(cam_info, H):
    cam,K,_,B,_ = cam_info
    path = d.inp(d.SRC/'R03_D1'/f'{cam}.avi')
    bg = px.background(cam,path)
    cap = cv2.VideoCapture(str(path))
    assert (cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_WIDTH),
            cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) == (25,1924,1082)
    info = []
    packed = []
    depths = []
    pos = 0
    j = 0
    for i in range(int(cap.get(cv2.CAP_PROP_FRAME_COUNT))):
        assert cap.grab()
        if j>=len(B) or int(B[j,0])!=i:
            continue
        ok,im = cap.retrieve()
        assert ok
        _,x,y,w,h = B[j].astype(int)
        x0,y0 = max(0,x-24),max(0,y-24)
        win = np.s_[y0:y+h+24,x0:x+w+24]
        seen = dict(clipped_masks(im[win],bg[win],x0,y0,x,w))
        assert (1.,'none') in seen
        for key,(u,v,mask,box_height) in seen.items():
            vec = np.packbits(mask)
            paired = key[0]==1. or all((key[0],s) in seen for s in ('left','right'))
            info.append((i,px.FRAC.index(key),u,v,*mask.shape,pos,len(vec),int(paired)))
            depths.append(K[0,0]*H/box_height)
            packed.append(vec)
            pos += len(vec)
        j += 1
    cap.release()
    assert j==len(B)
    np.savez_compressed(CACHE/(cam+'.npz'), index=np.array(info), depth=np.array(depths),
                        bits=np.concatenate(packed))
    print('verified',cam,len(B),'originals',len(info),'total supports',flush=True)


if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    cv2.setNumThreads(1)
    ref = json.loads((d.OUT/'pixel_audit.json').read_text())
    cams,_ = d.extract('R03_D1')
    for c in cams:
        extract(c, ref['H'])
    assert all(ref['sha256'][k]==val for k,val in d.FILES.items())
    assert len(d.FILES)==10
    print('All file identities checked.',flush=True)

