"""Fixed RGB-only observation trajectories for crossed-flight trials."""
from pathlib import Path
import sys, os, time, hashlib, json, xml.etree.ElementTree as ET
import numpy as np
HERE=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
SRC=HERE/'sim'
sys.path[:0]=[str(SRC)]
from deterministic_sim import DeterministicStudySim
import mujoco
from uav_uncertainty.study_simulation import StudySimConfig, FAMILIES

class Variant(DeterministicStudySim):
    def __init__(self,cfg,angle,scale):
        self.angle,self.scale=angle,scale
        super().__init__(cfg)
    def _xml(self):
        xml=super()._xml()
        if self.scale==1: return xml
        root=ET.fromstring(xml)
        for geom in root.findall("./worldbody/body[@name='crossing_drone']/geom"):
            for k in ('size','fromto'):
                if k in geom.attrib:
                    geom.set(k,' '.join(str(float(q)*self.scale) for q in geom.get(k).split()))
        return ET.tostring(root,encoding='unicode')
    def _set_crossing_drone(self,t):
        super()._set_crossing_drone(t)
        self.data.mocap_quat[self._mocap_id]=[np.cos(self.angle/2),0.,0.,np.sin(self.angle/2)]

# Independent seed ranges. The shifts repeat a subset of test scenes, one factor at a time.
SPLITS=dict(smoke=(900000,1),train=(910000,16),dev=(920000,8),test=(930000,32),yaw=(930000,8),scale=(930000,8))
def run(split,k,j):
    seed=SPLITS[split][0]+100*k+j
    rng=np.random.default_rng(seed+3000000)
    speed,offset,phase=rng.uniform([.26,-.16,-np.pi],[.66,.16,np.pi])
    angle=np.deg2rad(30.*(-1)**j) if split=='yaw' else 0.
    scale=1.+.15*(-1)**j if split=='scale' else 1.
    family=FAMILIES[k]
    cfg=StudySimConfig(seed=seed,family=family,layout_seed=seed,actor_seed=seed+1000000,appearance_seed=seed+2000000,control_dt=.2,duration=8.)
    sim=Variant(cfg,angle,scale)
    data=[]
    try:
        for frame in range(30):
            t=frame*.2
            pose=sim.camera_pose()
            rgb=sim.render().copy()
            cmd=np.array([speed,.10*np.sin(1.25*t+phase)+offset,.08*np.sin(1.4*t+phase)])
            truth=sim.data.mocap_pos[sim._mocap_id].copy()
            target=pose[:3,:3].T@(truth-pose[:3,3])
            sim.step(cmd)
            contact=bool(sim.reference(include_depth=False)['collision'])
            data.append([rgb,pose,target,truth,cmd,contact,t])
            if contact: break
        return dict(zip(['rgb','pose','truth','world','cmd','contact','t'],map(np.array,zip(*data))),K=sim.intrinsics(),seed=seed,angle=angle,scale=scale,family=family)
    finally: sim.close()
if __name__=='__main__':
    for split in sys.argv[1:]:
        start=time.time()
        folder=HERE/'data'/split
        folder.mkdir(parents=True,exist_ok=True)
        rec={}
        for j in range(SPLITS[split][1]):
            for k,family in enumerate(FAMILIES):
                path=folder/f'{family}_{j:02d}.npz'
                if not path.is_file():
                    d=run(split,k,j)
                    np.savez_compressed(path,**d)
                with np.load(path) as d:
                    rec[path.name]=[int(d['seed']),len(d['rgb']),hashlib.sha256(path.read_bytes()).hexdigest()]
            print(split,j+1,round(time.time()-start,1),flush=True)
        (folder/'index.json').write_text(json.dumps(dict(version=mujoco.__version__,source=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),records=rec),indent=1))
