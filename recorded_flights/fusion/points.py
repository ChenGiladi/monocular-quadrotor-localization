"""Retrospective point correspondence on 6-frame clips. No pose is read."""
from pathlib import Path
from collections import defaultdict
import csv,time,sys,numpy as np,os,json,hashlib
D=Path(__file__).resolve().parent
A=D/'internal/points'
S=D/'track/internal'
sys.path[:0]=[str(A/p) for p in ('co-tracker','cowtracker2','libs')]
import torch
torch.set_num_threads(2)
torch.manual_seed(301226)
torch.backends.cuda.matmul.allow_tf32=False
def predictor(name):
    if name=='cotracker3':
        from cotracker.predictor import CoTrackerPredictor
        model=CoTrackerPredictor(checkpoint=str(A/'scaled_offline.pth')).eval().cuda()
        def track(frames,p):
            video=torch.from_numpy(frames).permute(0,3,1,2)[None].cuda().float()
            q=torch.from_numpy(p[None].astype('float32')).cuda()
            xy,vis=model(video,queries=q)
            return xy[0,:,0].cpu().numpy(),vis[0,:,0].cpu().numpy()
    elif name=='cowtracker2':
        from cowtracker2 import CoWTracker2,track_points
        model=CoWTracker2.from_pretrained(str(A/'cowtracker2.safetensors')).eval()
        def track(frames,p):
            out=track_points(model,frames,p)
            return out['tracks'][:,0],out['visible'][:,0]
    else:raise KeyError(name)
    return track
def rows(s):
    with (S/s).open(newline='') as f:return list(csv.DictReader(f))
@torch.inference_mode()
def run(k):
    rgb=np.load(S/'rgb.npy',mmap_mode='r')
    v=rows('views.csv')
    blocks=defaultdict(list)
    for x in rows('streams.csv'):
        if int(x['frame'])>=3:blocks[(x['episode'],x['arm'])].append(int(x['view']))
    assert len(blocks)==351 and len(rgb)==len(v)==1755
    print('loading',k,flush=True)
    track=predictor(k)
    t=time.time()
    file=A/(k+'_tracks.csv')
    with file.with_suffix('.tmp').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(['episode','arm','frame','view','u','v','visible','query_u','query_v'])
        for i,((episode,arm),views) in enumerate(blocks.items()):
            a=v[views[0]]
            assert a['condition']=='clean' and int(a['frame'])==3 and int(a['returned'])==1
            assert [int(v[j]['frame']) for j in views]==list(range(3,9))
            q=np.array([float(a['u']),float(a['v'])])
            p=np.r_[0.,(q+.5)/5.-.5][None]
            xy,vis=track(rgb[views],p)
            assert xy.shape==(6,2) and np.isfinite(xy).all()
            xy=(xy+.5)*5.-.5
            for fno,j in enumerate(views):
                writer.writerow([episode,arm,fno+3,j,*xy[fno],int(vis[fno]),*q])
            if i%30==0:
                print(i+1,round(time.time()-t,2),'s',torch.cuda.max_memory_allocated(),flush=True);f.flush()
    os.replace(file.with_suffix('.tmp'),file)
    print('completed',len(blocks),round(time.time()-t,2),flush=True)
if __name__=='__main__':run(sys.argv[1])
