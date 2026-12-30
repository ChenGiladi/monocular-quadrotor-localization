"""Depth Anything 3 single-image inference, using the publisher's model and processor."""

import json
import sys

import numpy as np
import torch
from fast_acquire import BASE, DA3_CODE, MODELS, digest


def build(key, args, meta):
    code = BASE / ("Depth-Anything-3-" + DA3_CODE) / "src"
    sys.path.insert(0, str(code))
    from depth_anything_3.cfg import create_object, load_config
    from depth_anything_3.utils.alignment import apply_metric_scaling
    from depth_anything_3.utils.io.input_processor import InputProcessor
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    repo, rev, sha = MODELS[key]
    folder = (args.models_dir if key != "da2" else BASE) / key
    weights = folder / "model.safetensors"
    if digest(weights) != sha:
        raise ValueError("Wrong DA3 weights")
    name = {"da3s": "da3-small", "da3m": "da3metric-large"}[key]
    config = load_config(str(code / "depth_anything_3" / "configs" / (name + ".yaml")))
    hf = json.loads((folder / "config.json").read_text())
    if hf["model_name"] != name or OmegaConf.to_container(config, resolve=True) != hf["config"]:
        raise ValueError("Official config disagrees with checkpoint")
    # Bypass file export and visualization modules, without altering the DA3 network.
    if key == "da3m":
        # Avoid materialising a second set of 335M parameters. The SDK reads
        # scalar drop-path rates during construction, so keep that grid on CPU.
        from functools import partial
        from unittest.mock import patch

        rates = partial(torch.linspace, device="cpu")
        with torch.device("meta"), patch.object(torch, "linspace", rates):
            net = create_object(config)
    else:
        net = create_object(config)
    state = load_file(str(weights), device="cpu")
    if not all(k.startswith("model.") for k in state):
        raise ValueError("Unexpected DA3 state dict")
    # The repository registers the same auxiliary LayerNorm module four times.
    # Safetensors stores tied parameters once. Resolve only exact shared objects.
    params = dict(net.named_parameters(remove_duplicate=False))
    keys = {k[6:]: v for k, v in state.items()}
    ties = {}
    for key_name in set(net.state_dict()) - set(keys):
        if key_name not in params:
            raise ValueError(f"Missing buffer {key_name}")
        candidates = [k for k in keys if k in params and params[k] is params[key_name]]
        if not candidates:
            raise ValueError(f"Missing untied parameter {key_name}")
        peer = min(candidates)
        keys[key_name] = keys[peer]
        ties[key_name] = peer
    net.load_state_dict(keys, strict=True, assign=True)
    meta["tied_parameter_aliases"] = ties
    net = net.eval().to("cuda")
    proc = InputProcessor()
    is_metric = key == "da3m"
    torch.manual_seed(2025)
    meta["inference_seed"] = 2025
    meta.update(
        model_id=repo,
        revision=rev,
        source_revision=DA3_CODE,
        checkpoint_sha256=sha,
        precision="SDK bfloat16 autocast, float32 head",
        frames=1,
        processor="InputProcessor(process_res=504, process_res_method=upper_bound_resize)",
        convention="metric axial depth (m)" if is_metric else "relative depth",
        config_sha256=digest(folder / "config.json"),
    )

    # B is an independent image, N is always 1. The metric head uses pooled sky
    # statistics, so its call batch must also be 1 to avoid cross-frame information.
    def predict(images):
        n, h, w, _ = images.shape
        if is_metric and n != 1:
            raise ValueError("Metric head requires independent calls")
        intrinsics = None
        if is_metric:
            k = np.array(
                [[args.focal, 0, w / 2], [0, args.focal_y, h / 2], [0, 0, 1]], np.float32
            )
            intrinsics = k[None]
        x, _, k = proc(
            list(images),
            intrinsics=intrinsics,
            process_res=504,
            process_res_method="upper_bound_resize",
            num_workers=1,
        )
        if x.ndim != 4 or len(x) != n:
            raise ValueError(x.shape)
        x = x[:, None].to("cuda")
        meta["network_hw"] = list(x.shape[-2:])
        with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=not is_metric):
            y = net(x).depth
        if y.ndim != 4 or y.shape[:2] != (n, 1):
            raise ValueError(y.shape)
        if is_metric:
            meta.update(
                focal_px=args.focal,
                focal_y_px=args.focal_y,
                processed_fx=float(k[0, 0, 0]),
                processed_fy=float(k[0, 1, 1]),
                conversion="SDK apply_metric_scaling, mean transformed focal length / 300",
            )
            y = apply_metric_scaling(y, k[:, None].to("cuda"))
        return y[:, 0].float()

    return predict
