"""Evaluate only the color gate on the archived camera crop. See SOURCE.txt."""
from pathlib import Path
import cv2, sys, csv, hashlib, json
import numpy as np
root, data=map(Path,sys.argv[1:3])
sys.path.insert(0,str(root.resolve()))
from geometry.observer import _bright,_component,shadow_mask
def period():
    vid=data/'R02_D1.mp4'
    boxes=data/'detector.csv'
    cap=cv2.VideoCapture(str(vid))
    raw=np.loadtxt(boxes,delimiter=',')
    assert raw.shape==(1514,8)
    rows=[]
    for i,r in enumerate(raw):
        ok,frame=cap.read()
        assert ok and i==r[0] and frame.shape==(540,960,3)
        mask=_component(_bright(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)))
        x,y,w,h=r[1:5].astype(int)
        x-=800
        y-=500
        assert x>=0 and y>=0 and x+w<=960 and y+h<=540
        n=int(mask.sum())
        inside=int(mask[y:y+h,x:x+w].sum())
        recovered=shadow_mask(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB))
        rows.append([i,n,inside,int(recovered.sum()),int(recovered[y:y+h,x:x+w].sum())])
    assert not cap.read()[0]
    cap.release()
    p=Path(__file__).resolve().parent
    with (p/'gate.csv').open('w',newline='') as f:
        c=csv.writer(f)
        c.writerow(['frame','component_px','in_detection_px','recovered_px','recovered_in_detection_px'])
        c.writerows(rows)
    a=np.asarray(rows)
    res=dict(n=len(a),gates=int(sum(a[:,1]>0)),overlaps=int(sum(a[:,2]>0)),
        recovered_overlaps=int(sum(a[:,4]>0)),version=cv2.__version__,sha256={q.name:hashlib.sha256(q.read_bytes()).hexdigest() for q in (vid,boxes)})
    print(res)
    (p/'gate.json').write_text(json.dumps(res,indent=2)+'\n')
if __name__=='__main__':
    period()
