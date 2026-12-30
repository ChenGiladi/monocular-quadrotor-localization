"""Forward-only adapter for the two CTU YOLOv5-6D checkpoints.
Only data are read. No dependency on the detector repository at runtime.
"""
from pathlib import Path
import hashlib
import torch
from torch.nn import functional as F
BASE=Path(__file__).resolve().parent

class Record:
    """Inert record for module attributes, without any executable model methods."""
    def __new__(cls,*args,**kwargs):
        return object.__new__(cls)
    def __init__(self,*args,**kwargs):
        pass
    def __setstate__(self,state):
        if isinstance(state,dict):
            self.__dict__.update(state)

def read(air):
    names="""models.common.Bottleneck models.common.C3 models.common.Concat
        models.common.Conv models.common.DWConv models.common.SPPF models.yolo.Model
        models.yolo.Pose torch.nn.modules.activation.SiLU torch.nn.modules.batchnorm.BatchNorm2d
        torch.nn.modules.container.ModuleList torch.nn.modules.container.Sequential
        torch.nn.modules.conv.Conv2d torch.nn.modules.pooling.MaxPool2d torch.nn.modules.upsampling.Upsample
        numpy.dtype numpy.ndarray numpy.core.multiarray._reconstruct""".split()
    maps=[(type(x.rsplit('.',1)[-1],(Record,),{}),x) for x in names]
    file=BASE/'internal'/(air+'.pt')
    assert air in ['mavic2','phantom4']
    with file.open('rb') as f: h=hashlib.file_digest(f,'sha256').hexdigest()
    expected={'mavic2':'4d9b03f4900171d7067c3ad0e5fd5a087a7d5ddd6fb4fad92a1dd8b7d026dcd6',
              'phantom4':'cecef6178e1786ace6e619e5c39a89fbbc760ad3279c4d23c0ea929ad349188a'}[air]
    if h!=expected:raise ValueError('Incorrect checkpoint hash')
    # Always restricted tensor loading. Only locally defined inert records are mapped.
    with torch.serialization.safe_globals(maps):
        checkpoint=torch.load(file,map_location='cpu',weights_only=True)
    return checkpoint.get('ema') or checkpoint['model']

def build(m,device):
    """Make a pure inference function for one part of the architecture."""
    name=type(m).__name__
    children=m._modules
    if name in ('Conv','DWConv','Conv2d'):
        raw=m if name=='Conv2d' else children['conv']
        w=raw._parameters['weight'].detach().float()
        b=raw._parameters['bias']
        if b is not None:b=b.detach().float()
        if name!='Conv2d':
            bn=children['bn']
            assert type(children['act']).__name__=='SiLU' and b is None
            scale=bn._parameters['weight'].detach().float()/(bn._buffers['running_var'].float()+bn.eps).sqrt()
            b=bn._parameters['bias'].detach().float()-bn._buffers['running_mean'].float()*scale
            w=w*scale[:,None,None,None]
        stride,padding,dilation,g=raw.stride,raw.padding,raw.dilation,raw.groups
        w=w.to(device)
        if b is not None:b=b.to(device)
        def conv(x):
            y=F.conv2d(x,w,b,stride,padding,dilation,g)
            return y if name=='Conv2d' else F.silu(y)
        return conv
    if name=='Sequential':
        layers=[build(c,device) for c in children.values()]
        def sequence(x):
            for op in layers:x=op(x)
            return x
        return sequence
    if name=='C3':
        l,r,merge,inner=(build(children[k],device) for k in ('cv1','cv2','cv3','m'))
        return lambda x:merge(torch.cat([inner(l(x)),r(x)],1))
    if name=='Bottleneck':
        left,right=(build(children[k],device) for k in ('cv1','cv2'))
        add=m.add
        return lambda x:x+right(left(x)) if add else right(left(x))
    if name=='SPPF':
        reduce,merge=(build(children[k],device) for k in ('cv1','cv2'))
        pool=children['m']
        def feature_pyramid(x):
            parts=[reduce(x)]
            for _ in range(3):
                parts.append(F.max_pool2d(parts[-1],pool.kernel_size,pool.stride,pool.padding))
            return merge(torch.cat(parts,1))
        return feature_pyramid
    if name=='Upsample':
        assert m.scale_factor==2 and m.mode=='nearest'
        return lambda x:F.interpolate(x,scale_factor=2,mode='nearest')
    if name=='Concat':
        assert m.d==1
        return lambda x:torch.cat(x,1)
    if name=='Pose':
        assert (m.na,m.no)==(3,20)
        heads=[build(f,device) for f in children['m']._modules.values()]
        steps=m.stride.tolist()
        assert steps==[8.,16.,32.]
        grids=[]
        for k in steps:
            u=torch.arange(int(640/k),device=device,dtype=torch.float32)
            i,j=torch.meshgrid(u,u,indexing='ij')
            grids.append(torch.stack([j,i],-1).repeat(1,1,9))
        def detect(xs):
            out=[]
            for x,head,stride,grid in zip(xs,heads,steps,grids):
                h=head(x)
                b,c,r,s=h.shape
                p=h.view(b,3,20,r,s).permute(0,1,3,4,2).contiguous()
                p[...,:2].sigmoid_()
                p[...,:18]=(2*p[...,:18]-.5+grid)*stride
                p[...,18:].sigmoid_()
                out.append(p.view(b,-1,20))
            return torch.cat(out,dim=1)
        return detect
    raise ValueError(name)

@torch.no_grad()
def detector(air,device,strongest=False):
    layers=read(air)._modules['model']._modules
    graph=[(item.f,build(item,device)) for item in layers.values()]
    def apply(batch):
        values=[batch]
        for link,op in graph:
            x=values[-1] if link==-1 else [values[-1] if k==-1 else values[k+1] for k in link]
            values.append(op(x))
        pred=values[-1]
        confidence=pred[...,18]*pred[...,19]
        picks=[]
        # The reference box_filter sorts only when more than ten exceed 0.01.
        for raw,c in zip(pred,confidence):
            indices=torch.where(c>.01)[0]
            if not len(indices):picks.append((None,0.));continue
            best=indices[c[indices].argsort(descending=True)[0]] if strongest or len(indices)>10 else indices[0]
            xy=raw[best,:18].reshape(9,2).cpu().numpy()
            picks.append((xy,float(c[best])))
        return picks
    return apply

