"""Acceleration for the feature cache. No reference positions enter inference."""
from depth import HERE,model_load,data,summarize,red_drone_mask
import numpy as np
import json,sys,time,platform,torch,transformers
def blocks(rows,n):
    pending=[]
    for scene,i,rgb,K in rows:
        m=red_drone_mask(rgb)
        if m.any():pending.append((f'{scene}.{i}',rgb,m))
        if len(pending)==n:
            yield pending
            pending=[]
    if pending:yield pending
def run(net,split,n=16):
    t=time.perf_counter();values={};check=[]
    for j,items in enumerate(blocks(data(split),n)):
        rgb=[r for k,r,m in items]
        inputs=net.processor(images=rgb,return_tensors='pt',size={'height':252,'width':252})
        inputs={k:v.to('cuda') for k,v in inputs.items()}
        with torch.inference_mode():
            pred=net.model(**inputs).predicted_depth
            d=torch.nn.functional.interpolate(pred[:,None],size=rgb[0].shape[:2],mode='bicubic',align_corners=False)[:,0].cpu().numpy()
        d=np.maximum(d,.01).astype(np.float32)
        assert np.isfinite(d).all()
        for (key,r,m),arr in zip(items,d):
            values[key]=summarize(arr,m).tolist()
        if split=='train' and j<2:
            for (key,r,m),arr in zip(items,d):
                ref=net.predict(r)
                check.append([key,float(np.max(abs(ref-arr))),float(np.max(abs(summarize(ref,m)-summarize(arr,m))))])
        if j%40==0:print(split,len(values),round(time.perf_counter()-t,2),flush=True)
    print(split,len(values),round(time.perf_counter()-t,2),flush=True)
    if check:print('check(max absolute, m and log-feature)',np.max([v[1:] for v in check],0),flush=True)
    record=dict(identity=net.identity,versions=[platform.python_version(),transformers.__version__,np.__version__],batch_size=n,
        shape=list(inputs['pixel_values'].shape[-2:]),single_frame_check=check,values=values)
    out=HERE/'features'
    out.mkdir(exist_ok=True)
    f=out/(split+'.json')
    if f.exists():
        prev=json.loads(f.read_text())
        if 'batch_size' not in prev:
            backup=out/('single_'+split+'.json')
            if not backup.exists():backup.write_bytes(f.read_bytes())
            assert set(prev['values'])==set(values)
            err=np.abs(np.array(list(prev['values'].values()))-np.array(list(values.values())))
            print('maximum paired feature difference',err.max(),flush=True)
            record['max_single_difference']=float(err.max())
    f.write_text(json.dumps(record,allow_nan=False,indent=1))
if __name__=='__main__':
    model=model_load()
    for split in sys.argv[1:]:
        start=time.time()
        while not (HERE/'data'/split/'index.json').exists():
            if time.time()-start>1800:raise TimeoutError(split)
            time.sleep(4)
        run(model,split)
