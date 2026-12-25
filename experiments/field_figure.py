"""Illustrate the middle DPJAIT frame (see the local field folder) and the frozen gate."""
from paths import OUTPUT, REPO
from pathlib import Path
import sys,cv2,numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
matplotlib.rcParams['pdf.fonttype']=42
p=OUTPUT
sys.path.insert(0,str(REPO))
if len(sys.argv) != 2:
    raise SystemExit('Pass the local field directory as the only argument.')
FIELD = Path(sys.argv[1]).resolve()
from geometry.observer import _bright,_component,shadow_mask
d=FIELD
boxes=np.loadtxt(d/'detector.csv',delimiter=',')
idx=len(boxes)//2
cap=cv2.VideoCapture(str(d/'R02_D1.mp4'))
cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
ok,bgr=cap.read()
cap.release()
assert ok
im=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
x,y,w,h=map(int,boxes[idx,1:5])
x-=800
y-=500
fig,ax=plt.subplots(figsize=(3.42,2.27))
fig.subplots_adjust(left=.002,right=.998,bottom=.016,top=.85)
ax.imshow(im,interpolation='none')
ax.set_axis_off()
marks=[]
for name,color,box in [('YOLOv5','#00ece1',(x,y,w,h)),('Bright','#ffdf4a',cv2.boundingRect(_component(_bright(im)).astype('uint8'))),('Recovered','#ff71c6',cv2.boundingRect(shadow_mask(im).astype('uint8')))]:
    print(name,box)
    x,y,w,h=box
    ax.add_patch(Rectangle((x-0.5,y-0.5),w,h,fill=False,lw=1.08,edgecolor=color))
    marks.append(Rectangle((0,0),1,1,facecolor=color,edgecolor='#3e4147',lw=.45,label=name))
fig.legend(handles=marks,loc='upper center',bbox_to_anchor=(.5,1.02),ncol=3,fontsize=8,handlelength=1,handletextpad=.45,columnspacing=1.2,frameon=False)
fig.savefig(p/'flight.pdf',metadata={'CreationDate':None})
