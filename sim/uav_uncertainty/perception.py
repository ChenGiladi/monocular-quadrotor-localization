"""RGB-only depth and limited-appearance detection; labels never enter this module."""
from pathlib import Path
import json
import hashlib
import numpy as np
import cv2
from .geometry import backproject, project, transform_points, warp_depth

MODEL_ID = 'depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf'
FEATURE_SCHEMA = ['depth_m_div80','abs_aligned_depth_residual','flow_residual_x_div_width',
                  'flow_residual_y_div_height','correspondence_valid','object_mask',
                  'rgb_gray_div255','pose_quality']


class MetricDepth:
    def __init__(self, model_path, image_size=252, threads=4):
        import torch
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation
        torch.set_num_threads(threads)
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(model_path, local_files_only=True, use_fast=False)
        self.model = AutoModelForDepthEstimation.from_pretrained(model_path, local_files_only=True).eval()
        if getattr(self.model.config, 'depth_estimation_type', None) != 'metric':
            raise ValueError('A metric checkpoint is required; relative-depth output is not accepted.')
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.image_size = image_size
        acquisition=Path(model_path)/'acquisition.json'
        self.identity={'model_id':MODEL_ID,'revision':json.loads(acquisition.read_text())['revision'] if acquisition.exists() else None,'acquisition_sha256':hashlib.sha256(acquisition.read_bytes()).hexdigest() if acquisition.exists() else None,'image_size':image_size,'checkpoint_sha256':hashlib.sha256((Path(model_path)/'model.safetensors').read_bytes()).hexdigest()}

    def predict(self, rgb):
        inputs = self.processor(images=rgb, return_tensors='pt', size={'height':self.image_size,'width':self.image_size})
        with self.torch.inference_mode():
            prediction = self.model(**inputs).predicted_depth
            depth = self.torch.nn.functional.interpolate(prediction[:,None],size=rgb.shape[:2],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        return np.maximum(depth,.01).astype(np.float32)


def red_drone_mask(rgb):
    """Declared color-marker detector for the pilot, not a general drone recognizer."""
    rgb = rgb.astype(np.float32)
    mask = ((rgb[:,:,0]>65)&(rgb[:,:,0]>1.65*rgb[:,:,1]+10)&(rgb[:,:,0]>1.55*rgb[:,:,2]+10)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return np.zeros(mask.shape,dtype=bool)
    idx=1+np.argmax(stats[1:,cv2.CC_STAT_AREA])
    return labels==idx if stats[idx,cv2.CC_STAT_AREA]>=5 else np.zeros(mask.shape,dtype=bool)


def observation_from_depth(depth, mask, K, center_offset=.12):
    """Apparent visible-surface estimate plus declared fixed center-offset approximation."""
    valid = mask & np.isfinite(depth) & (depth>.05) & (depth<80)
    if valid.sum()<5:
        return None
    v,u=np.nonzero(valid)
    z=float(np.median(depth[valid]))+center_offset
    ray=np.linalg.solve(K,np.array([np.median(u),np.median(v),1.]))
    return ray*z


def temporal_features(rgb, depth, mask, K, camera_to_world, previous=None, pose_quality=1., output_shape=(32,48)):
    h,w=depth.shape
    gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
    residual=np.zeros((h,w),np.float32)
    flow_residual=np.zeros((h,w,2),np.float32)
    valid=np.zeros((h,w),bool)
    if previous is not None:
        T=np.linalg.inv(camera_to_world)@previous['pose']
        warped,valid,_=warp_depth(previous['depth'],K,T)
        residual=np.where(valid,abs(depth-warped)/np.maximum(warped,.05),0)
        # Backward optical flow and current-depth rigid flow share the CURRENT grid.
        observed=cv2.calcOpticalFlowFarneback(gray,previous['gray'],None,.5,3,15,3,5,1.2,0)
        forward=cv2.calcOpticalFlowFarneback(previous['gray'],gray,None,.5,3,15,3,5,1.2,0)
        old_points=transform_points(backproject(depth,K),np.linalg.inv(T))
        old_uv,z=project(old_points,K)
        v,u=np.indices((h,w)); grid=np.stack((u,v),-1)
        rigid=old_uv-grid
        forward_at=cv2.remap(forward,(u+observed[:,:,0]).astype(np.float32),(v+observed[:,:,1]).astype(np.float32),cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=100)
        valid &= (z>0)&(np.linalg.norm(observed+forward_at,axis=-1)<2)
        flow_residual=np.nan_to_num(observed-rigid,nan=0,posinf=0,neginf=0)
        flow_residual[~valid]=0
        residual[~valid]=0
    channels=[np.clip(depth/80,0,1),np.clip(residual,0,5),flow_residual[:,:,0]/w,
              flow_residual[:,:,1]/h,valid.astype(float),mask.astype(float),gray/255.,np.full((h,w),pose_quality)]
    out_h,out_w=output_shape
    features=np.stack([cv2.resize(c.astype(np.float32),(out_w,out_h),interpolation=cv2.INTER_AREA) for c in channels])
    small_mask=cv2.resize(mask.astype(np.float32),(out_w,out_h),interpolation=cv2.INTER_AREA)
    for index in (0,4,5,6,7): features[index]=np.clip(features[index],0,1)
    small_mask=np.clip(small_mask,0,1)
    return features.astype(np.float32),small_mask.astype(np.float32),{'gray':gray,'depth':depth.copy(),'pose':camera_to_world.copy()}


class DepthAssistedVO:
    """Experimental metric-depth PnP visual odometry; not VIO and not a validated pose source."""
    def __init__(self,K,initial_camera_to_world):
        self.K=K
        self.pose=initial_camera_to_world.copy()
        self.previous=None
        self.orb=cv2.ORB_create(nfeatures=600,fastThreshold=8)

    def update(self,rgb,depth):
        gray=cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY)
        static_mask=(~red_drone_mask(rgb)).astype(np.uint8)*255
        kp,desc=self.orb.detectAndCompute(gray,static_mask)
        status='initialized' if self.previous is None else 'insufficient_features'
        if self.previous is not None and desc is not None and self.previous['desc'] is not None:
            matches=cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(self.previous['desc'],desc,k=2)
            good=[m[0] for m in matches if len(m)==2 and m[0].distance<.75*m[1].distance]
            if len(good)>=8:
                prev_uv=np.array([self.previous['kp'][m.queryIdx].pt for m in good])
                cur_uv=np.array([kp[m.trainIdx].pt for m in good])
                pixels=np.rint(prev_uv).astype(int)
                z=self.previous['depth'][pixels[:,1],pixels[:,0]]
                pts=(np.c_[prev_uv,np.ones(len(prev_uv))]@np.linalg.inv(self.K).T)*z[:,None]
                ok,rv,tv,inliers=cv2.solvePnPRansac(pts.astype(np.float32),cur_uv.astype(np.float32),self.K,None,iterationsCount=100,reprojectionError=3,flags=cv2.SOLVEPNP_EPNP)
                if ok and inliers is not None and len(inliers)>=8 and np.linalg.norm(tv)<1:
                    T=np.eye(4); T[:3,:3]=cv2.Rodrigues(rv)[0]; T[:3,3]=tv.ravel()
                    self.pose=self.pose@np.linalg.inv(T)
                    status='tracked'
                else:
                    status='rejected_motion'
        self.previous={'kp':kp,'desc':desc,'depth':depth.copy()}
        return self.pose.copy(),status
