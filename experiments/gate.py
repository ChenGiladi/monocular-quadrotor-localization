"""Evaluate only the color gate on the archived camera crop. See the local field folder."""
from paths import OUTPUT, REPO
from pathlib import Path
import cv2, sys, csv, hashlib, json
import numpy as np
root=REPO
sys.path.insert(0,str(root.resolve()))
if len(sys.argv) != 2:
    raise SystemExit('Pass the local field directory as the only argument.')
data = Path(sys.argv[1]).resolve()
from geometry.observer import _bright,_component,shadow_mask
def main():
    vid=data/'R02_D1.mp4'
    boxes=data/'detector.csv'
    for path, expected in ((vid, "b57417859dfe661aba20cec28570507edd57c7b3836d10f0591ae639bd816dea"),
                           (boxes, "133fe887aaf93783456801733649b52d61f3b001876b044ce02e768fa1d2bfa2")):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(f"Unexpected input: {path.name}")
    cap=cv2.VideoCapture(str(vid))
    raw=np.loadtxt(boxes,delimiter=',')
    if raw.shape != (1514,8): raise ValueError("expected 1514 detections")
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
    extra, _ = cap.read()
    if extra:
        raise ValueError("unexpected extra frame")
    cap.release()
    p=OUTPUT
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
    main()
