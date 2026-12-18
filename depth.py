from pathlib import Path
import sys,os,json,time,hashlib,platform
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'sim'))
from uav_uncertainty.perception import red_drone_mask
def model_load():
    from gpu_depth import CudaMetricDepth
    return CudaMetricDepth(Path(os.environ.get('UAV_CKPT',str(HERE/'models/metric-depth'))),image_size=252,threads=2)
def summarize(d,m):
    v=np.log(np.maximum(d[m],1e-5))
    s=np.median(v)
    return np.array([s,np.median(np.abs(v-s))])
def data(split):
    root=HERE/'data'/split
    idx=json.loads((root/'index.json').read_text())
    for filename,(seed,n,digest) in idx['records'].items():
        path=root/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with np.load(path) as d:
            rgb,K=d['rgb'],d['K']
            assert len(rgb)==n
            for i,r in enumerate(rgb):
                yield path.stem,i,r,K
def run(model,split):
    t=time.perf_counter()
    values={}
    out=HERE/'features'
    out.mkdir(exist_ok=True)
    for scene,i,rgb,K in data(split):
        m=red_drone_mask(rgb)
        if not m.any(): continue
        d=model.predict(rgb)
        assert np.isfinite(d).all()
        values[f'{scene}.{i}']=summarize(d,m).tolist()
        if len(values)%400==0:print(split,len(values),round(time.perf_counter()-t,1),flush=True)
    print(split,len(values),round(time.perf_counter()-t,1),flush=True)
    import transformers
    record=dict(identity=model.identity,versions=[platform.python_version(),transformers.__version__,np.__version__],values=values)
    (out/(split+'.json')).write_text(json.dumps(record,allow_nan=False,indent=1))
if __name__=='__main__':
    net=model_load()
    print(net.identity,flush=True)
    for split in sys.argv[1:]:run(net,split)
