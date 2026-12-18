"""Float32 CUDA execution of the unchanged frozen metric-depth model."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
import numpy as np
import torch
from uav_uncertainty.perception import MetricDepth

class CudaMetricDepth(MetricDepth):
    def __init__(self,*args,**kwargs):
        if not torch.cuda.is_available():raise RuntimeError('CUDA is required for the frozen GPU comparison')
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        super().__init__(*args,**kwargs)
        self.model=self.model.to('cuda')
        self.identity.update(device='cuda',precision='float32_no_tf32',torch_version=torch.__version__,cuda_version=torch.version.cuda,gpu=torch.cuda.get_device_name(0),deterministic_algorithms=True)

    def predict(self,rgb):
        inputs=self.processor(images=rgb,return_tensors='pt',size={'height':self.image_size,'width':self.image_size})
        inputs={k:v.to('cuda') for k,v in inputs.items()}
        with torch.inference_mode():
            prediction=self.model(**inputs).predicted_depth
            depth=torch.nn.functional.interpolate(prediction[:,None],size=rgb.shape[:2],mode='bicubic',align_corners=False)[0,0].cpu().numpy()
        return np.maximum(depth,.01).astype(np.float32)
