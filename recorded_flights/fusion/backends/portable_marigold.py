"""Replay the Marigold V2 NF4 flight panel using local, publisher-supplied assets.

The released package supplies the network, graph and LoRA configuration.
This module controls tensor placement, input order, seeding and output.
It has no dependency on an earlier study checkout or an online model service.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CORE = "d88843b959503d3951d5557889ac75a16eaaee52d8c18fd634fa557d5db86334"
UPSTREAM = "9926d93b0780de5f64bee20895b25a56a98ffbf8"
QWEN = "d3968ef930e841f4c73640fb8afa3b306a78167e"
MARIGOLD = "cdf9810fb690886391a63aec012b5f501064fb0d"
STOPS = (261, 302, 650)
SEED = 2025
RESIDENT = 9
EXP = "marigoldv2.experiments.20260316_qwen_depth"
PREFIX = "qwen_edit_2509_qwen_depth_realimg512"
CONFIG = "evaluation/config/inference_depth.yaml"
SOURCES = {
    CONFIG: "d26c2d96a91e0cf80cf278b83658260167c6e381d2320d2d8116754e8d463e40",
    EXP.replace(".", "/") + "/component_loader.py":
        "414f68f775a5fd43a09b5c3b0413bbbaa1aa4dd9551711e44714650a7e4b2113",
    EXP.replace(".", "/") + "/network_graph.py":
        "3ad2bb19743015480d95e2ac1898a4cf4a063b7461318e191af6ed1dfd85d28c",
}
ASSETS = {
    "Marigold-V2/depth/Log-stage2/trainables.safetensors": "3edec69490ba8e8fdc8d63e130f93cb93f514360d415a22701250b2535056892",
    "Marigold-V2/qwen_text_embeddings/qwen_edit_2509_qwen_depth_realimg512_prompt_embeds.pt": "ba752b582571d990c75ad6aac2a2eeb0cf04c2fe01b233b1675028eabf342a6d",
    "Marigold-V2/qwen_text_embeddings/qwen_edit_2509_qwen_depth_realimg512_prompt_mask.pt": "80973a6521f21a5a6faf6402cae185dafef840d91e654efbeb1097914e634798",
    "Qwen-Image-Edit-2509/model_index.json": "5ba11ceee68457ad6a48b899b8c9493e347f4685e11e5eeca952a13f16549e35",
    "Qwen-Image-Edit-2509/transformer/config.json": "247c94f9b923a7d6b6035ca76d27b556bd0efd1a8c7672f31f037644fcce340e",
    "Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00001-of-00005.safetensors": "784a8efc4dcea09ba20b534bbe9e5fae3367d929525031a4bd26c5ddb7eb18e5",
    "Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00002-of-00005.safetensors": "86ce21e5e3bdecfbeaa31aa587c03d0d1af6ab05d79c127149e8217f81e0247f",
    "Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00003-of-00005.safetensors": "c6a046daa991f3b32c3ae39ff95e6e7220455265fcbbb643e9f556bea8641d02",
    "Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00004-of-00005.safetensors": "c28bf871d5db0a6397843eca3987e58ba2c3013d287d5d4a1271d68e158ce7e8",
    "Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model-00005-of-00005.safetensors": "dd2844e5cafb03b16bed9556aa29c15396a787e17c38a0eda7f5a1281497c76a",
    "Qwen-Image-Edit-2509/transformer/diffusion_pytorch_model.safetensors.index.json": "034f003b74493730e1c595b2e23232e99d9e28bcef3b4c10c56d1b53eee4b435",
    "Qwen-Image-Edit-2509/vae/config.json": "c448160dba5ce79c965cb075ee02e18d1c42eb6424f787e5869790d577b56a65",
    "Qwen-Image-Edit-2509/vae/diffusion_pytorch_model.safetensors": "0c8bc8b758c649abef9ea407b95408389a3b2f610d0d10fcb054fe171d0a8344"
}


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_code(source):
    for name, expected in SOURCES.items():
        data = (source / name).read_bytes().replace(b"\r\n", b"\n")
        check(hashlib.sha256(data).hexdigest() == expected, f"Source mismatch for {name}")


def images(path):
    rgb = np.load(path, allow_pickle=False, mmap_mode="r")
    check(rgb.shape == (650, 216, 384, 3) and rgb.dtype == np.uint8
          and rgb.flags.c_contiguous, "Expected C-order 650 x 216 x 384 x 3 RGB uint8")
    check(hashlib.sha256(rgb).hexdigest() == CORE, "Different core images or row order")
    return rgb


def input_tensor(rgb):
    import torch
    frames = np.stack([cv2.resize(im, (384, 224), interpolation=cv2.INTER_LINEAR)
                       for im in rgb])
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 127.5 - 1


def maps(values):
    check(values.ndim == 3 and np.isfinite(values).all(), "Invalid relative-depth maps")
    return np.stack([cv2.resize(v, (192, 108), interpolation=cv2.INTER_LINEAR)
                     for v in values])


def infer(steps, rgb):
    import torch
    batch = {"rgb_norm": input_tensor(rgb), "out": {}}
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for step in steps:
            step(batch)
    y = batch["out"]["prediction"][:, 0].float().cpu().numpy()
    check(len(y) == len(rgb), "Unexpected prediction count")
    return maps(y)


def assign_tensor(model, quantizer, key, tensor):
    """Quantize each matrix on CUDA before placing nonresident blocks in RAM."""
    import torch
    from accelerate.utils import set_module_tensor_to_device
    from bitsandbytes.nn import Linear4bit

    parts = key.split(".")
    host = parts[0] == "transformer_blocks" and int(parts[1]) >= RESIDENT
    device = "cpu" if host else "cuda:0"
    parent = model.get_submodule(key.rsplit(".", 1)[0])
    if isinstance(parent, Linear4bit) and parts[-1] == "weight":
        quantizer.create_quantized_param(model, tensor, key, "cuda:0", {key: tensor})
        parent._parameters["weight"] = parent.weight.to(device)
        parent.quant_state = parent.weight.quant_state
    else:
        # Detach host tensors from the memory-mapped file before closing it.
        value = tensor.clone() if host else tensor
        if isinstance(parent, Linear4bit):
            check(parts[-1] == "bias", key)
            quantizer.create_quantized_param(model, value, key, device, {key: value})
        else:
            set_module_tensor_to_device(model, key, device, value=value, dtype=torch.bfloat16)


def streaming_factory(cls, **options):
    """Replace only the base checkpoint reader in the released component loader."""
    import torch
    from accelerate import init_empty_weights
    from diffusers.quantizers.bitsandbytes.bnb_quantizer import BnB4BitDiffusersQuantizer
    from safetensors import safe_open

    folder = Path(options["pretrained_model_name_or_path"]) / options["subfolder"]
    settings = options["quantization_config"]
    check(settings.load_in_4bit and settings.bnb_4bit_quant_type == "nf4"
          and not settings.bnb_4bit_use_double_quant
          and settings.bnb_4bit_compute_dtype == torch.bfloat16, "Expected NF4 with BF16")
    index = folder / "diffusion_pytorch_model.safetensors.index.json"
    locations = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    config = cls.load_config(folder)
    with init_empty_weights(include_buffers=False):
        model = cls.from_config(config)
    schema = {k: v.shape for k, v in model.state_dict().items()}
    check(len(model.transformer_blocks) == 60 and schema.keys() == locations.keys(),
          "Unexpected transformer schema")
    quantizer = BnB4BitDiffusersQuantizer(settings, pre_quantized=False)
    quantizer._process_model_before_weight_loading(
        model, device_map={"": "cuda:0"},
        keep_in_fp32_modules=list(getattr(model, "_keep_in_fp32_modules", None) or []))
    shards = sorted(set(locations.values()))
    check(len(shards) == 5, "Expected five transformer shards")
    for shard in shards:
        check("Qwen-Image-Edit-2509/transformer/" + shard in ASSETS, shard)
        keys = sorted(key for key, file in locations.items() if file == shard)
        with safe_open(str(folder / shard), framework="pt", device="cpu") as weights:
            check(sorted(weights.keys()) == keys, f"Shard mismatch in {shard}")
            for key in keys:
                data = weights.get_tensor(key)
                check(data.shape == schema[key] and data.dtype == torch.bfloat16, key)
                assign_tensor(model, quantizer, key, data)
                del data
        del weights
        torch.cuda.empty_cache()
    check(not any(p.is_meta for p in model.parameters()), "Uninitialized base parameter")
    quantizer._process_model_after_weight_loading(model)
    return model


def set_device(block, device):
    from bitsandbytes.nn import Linear4bit
    block.to(device)
    for layer in block.modules():
        if isinstance(layer, Linear4bit):
            weight = layer.weight
            check(weight.bnb_quantized and weight.quant_state is not None, "Missing NF4 state")
            weight.quant_state.to(weight.device)
            layer.quant_state = weight.quant_state
            check(weight.quant_state.absmax.device == weight.device and
                  weight.quant_state.code.device == weight.device, "Mismatched NF4 state")


def attach_offload(model):
    def before(block, inputs):
        set_device(block, "cuda:0")

    def after(block, inputs, output):
        set_device(block, "cpu")

    for index, block in enumerate(model.transformer_blocks):
        set_device(block, "cuda:0" if index < RESIDENT else "cpu")
        if index >= RESIDENT:
            block.register_forward_pre_hook(before)
            block.register_forward_hook(after, always_call=True)


def load_graph(source, assets):
    from diffusers.models import modeling_utils
    from omegaconf import OmegaConf
    from safetensors.torch import load_file

    sys.path.insert(0, str(source))
    from marigoldv2.core.registry import REGISTRY
    component = importlib.import_module(EXP + ".component_loader")
    cfg = OmegaConf.load(source / CONFIG)
    base = str(assets / "Qwen-Image-Edit-2509")
    depth = assets / "Marigold-V2"
    cfg.paths = OmegaConf.create(dict(ckpt_qwen_image_edit=base,
                                     ckpt_qwen_image_edit_transformer=base,
                                     embed_dir=str(depth / "qwen_text_embeddings")))
    REGISTRY["cfg"] = cfg
    with patch.object(modeling_utils, "_caching_allocator_warmup", lambda *a, **k: None):
        component.LoadQwenImageEditVAE()()
    cls = component.QwenImageTransformer2DModel
    with patch.object(cls, "from_pretrained", classmethod(streaming_factory)):
        component.LoadQwenImageEditTransformerFlexible()()
    models = REGISTRY["network_components"]
    diffuser = models["Diffuser"]
    attach_offload(diffuser)
    checkpoint = load_file(depth / "depth/Log-stage2/trainables.safetensors", device="cpu")
    check(len(checkpoint) == 1556, "Changed trainable checkpoint")
    for name, expected in (("VAE", 108), ("Diffuser", 1446)):
        subset = {key.split(".", 1)[1]: value for key, value in checkpoint.items()
                  if key.startswith(name + ".")}
        check(len(subset) == expected, f"Unexpected trainables for {name}")
        if name == "Diffuser":
            adapters = {key for key, _ in diffuser.named_parameters() if "lora_" in key}
            check(adapters == subset.keys(), "Adapter names differ from the depth checkpoint")
        result = models[name].load_state_dict(subset, strict=False)
        check(not result.unexpected_keys, "Unknown parameters in " + name)
        models[name].eval().requires_grad_(False)
    check(sum(k.startswith("iREPAStudentProjector.") for k in checkpoint) == 2,
          "Expected the two training-only projector parameters")
    graph = importlib.import_module(EXP + ".network_graph")
    return [graph.QwenImageEncode(), graph.QwenImageEdit2509Step({"prefix": PREFIX}),
            graph.QwenImageDecode(), graph.SelectChannel(
                {"input_key": "pixel_pred", "output_key": "prediction", "channel": "mean"})]


def bounds(stop, drop_at=None):
    """Half-open row ranges. A one-row retry persists across later checkpoints."""
    start = 0
    for end in STOPS:
        while start < end:
            size = 1 if drop_at is not None and start >= drop_at else 3
            yield start, min(start + size, end)
            start += min(size, end - start)
        if end == stop:
            return


def save(output, data, meta):
    output.parent.mkdir(exist_ok=True, parents=True)
    tmp = output.with_suffix(".tmp.npy")
    np.save(tmp, data, allow_pickle=False)
    active = meta["drop_at"] is not None and meta["drop_at"] < len(data)
    meta = dict(meta, n=len(data), min=float(data.min()), max=float(data.max()),
                maps_sha256=digest(tmp), bs=1 if active else 3,
                drop_at=meta["drop_at"] if active else None)
    tmp.replace(output)
    info = output.with_suffix(".json")
    pending = info.with_suffix(".json.tmp")
    pending.write_text(json.dumps(meta, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    pending.replace(info)


def run(rgb, steps, output, stop, drop_at):
    import torch
    meta = dict(name="marigold", upstream=UPSTREAM, qwen_revision=QWEN,
                marigold_revision=MARIGOLD, image_bytes_sha256=CORE,
                torch=torch.__version__, opencv=cv2.__version__, numpy=np.__version__,
                seed=SEED, resident_blocks=RESIDENT, shape=[224, 384], drop_at=drop_at,
                convention="raw relative prediction, mean channel")
    output_data = np.empty((stop, 108, 192), dtype=np.float32)
    batches = iter(bounds(stop, drop_at))
    for start, end in batches:
        try:
            block = infer(steps, rgb[start:end])
        except Exception as error:
            if meta["drop_at"] is not None and start >= meta["drop_at"]:
                raise
            print(f"Retry from row {start} with batch size 1 ({type(error).__name__})",
                  flush=True)
            meta["drop_at"] = start
            break
        output_data[start:end] = block
        if end in STOPS:
            save(output, output_data[:end], meta)
    else:
        return
    # The exception and failed batch tensors are out of scope before retry.
    torch.cuda.empty_cache()
    for i in range(meta["drop_at"], stop):
        output_data[i:i+1] = infer(steps, rgb[i:i+1])
        if i+1 in STOPS:
            save(output, output_data[:i+1], meta)


def self_test():
    """CPU fixtures for color order, normalization, interpolation and row boundaries."""
    import torch
    rgb = np.zeros((3, 216, 384, 3), np.uint8)
    rgb[0, :, :, 0] = 255
    rgb[1, :, :, 2] = 255
    rgb[2, :, :, 1] = np.arange(216, dtype=np.uint8)[:, None]
    tensor = input_tensor(rgb)
    check(tensor.device.type == "cpu" and tensor.shape == (3, 3, 224, 384), "RGB shape")
    check(tensor.dtype == torch.float32, "Unexpected computation type")
    check(tensor[0, :, 0, 0].tolist() == [1, -1, -1], "Red channel")
    check(tensor[1, :, 0, 0].tolist() == [-1, -1, 1], "Blue channel")
    y = maps(tensor[:, 1].numpy())
    check(y.shape == (3, 108, 192) and y.dtype == np.float32, "Output grid")
    check((y[0] == -1).all() and (np.diff(y[2, :, 0]) > 0).all(), "Relative values")
    plan = list(bounds(650))
    check(len(plan) == 217 and plan[86:88] == [(258, 261), (261, 264)]
          and plan[100:102] == [(300, 302), (302, 305)], "Batch alignment")
    check(list(bounds(650, 300))[100:] == [(i, i+1) for i in range(300, 650)],
          "One-row fallback")
    print("CPU preprocessing, output grid and batching passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--assets", type=Path)
    parser.add_argument("--input", type=Path, default=ROOT / "internal/input/core.npy")
    parser.add_argument("--output", type=Path, default=ROOT / "internal/maps/marigold.npy")
    parser.add_argument("--stop", type=int, choices=STOPS, default=650)
    parser.add_argument("--drop-at", type=int, help="First zero-based row retried singly")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-input", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    cv2.setNumThreads(1)
    if args.source is not None:
        verify_code(args.source)
    if args.self_test:
        self_test()
    if args.check_input:
        images(args.input)
        print("Verified core RGB bytes", CORE)
    if args.self_test or args.check_input:
        return
    if not args.source or not args.assets:
        parser.error("Inference requires --source and --assets")
    if args.drop_at is not None and args.drop_at not in {i for i, _ in bounds(args.stop)}:
        parser.error("--drop-at must be a batch start in the requested prefix")
    check(args.output.suffix == ".npy" and args.output.resolve() != args.input.resolve(),
          "Use a distinct .npy map destination")
    rgb = images(args.input)
    import torch
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 CUDA required")
    for file, expected in ASSETS.items():
        check(digest(args.assets / file) == expected, f"Checkpoint mismatch for {file}")
    steps = load_graph(args.source.resolve(), args.assets.resolve())
    run(rgb, steps, args.output, args.stop, args.drop_at)


if __name__ == "__main__":
    main()
