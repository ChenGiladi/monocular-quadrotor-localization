"""One detected frame, the input image, visible mask and center error."""
from pathlib import Path
import cv2
import numpy as np
from geometry.observer import shadow_mask, support_only

ROOT=Path(__file__).resolve().parent
with np.load(ROOT/"data/test/lateral_00.npz",allow_pickle=False) as scene:
    image=scene["rgb"][14]
    est=support_only(image,scene["K"])
    gt=scene["truth"][14]
    print(f"lateral_00.14 at {scene['t'][14]:.1f} s")
    print("Estimate (m)",est,"| truth (m)",gt)
    print(f"3D error {100*np.linalg.norm(est-gt):.2f} cm")
    out=ROOT/"outputs"/"example"
    out.mkdir(parents=True,exist_ok=True)
    ok,_png=cv2.imencode(".png",image[:,:,::-1])
    if not ok:raise RuntimeError("RGB encoding failed")
    (out/"rgb.png").write_bytes(_png.tobytes())
    ok,_png=cv2.imencode(".png",shadow_mask(image).astype(np.uint8)*255)
    if not ok:raise RuntimeError("Mask encoding failed")
    (out/"mask.png").write_bytes(_png.tobytes())
