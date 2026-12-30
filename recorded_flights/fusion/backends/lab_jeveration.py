"""Run the released Jeveration depth head on independent RGB frames, with bounded GPU residency."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sys
import time

os.environ.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                  HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_PROGRESS_BARS="1")
import numpy as np
import torch
from torch.nn.functional import interpolate

WEIGHTS = {
    "weights/jeveration.pt": "93ed4b40ac245922bb59159e8643f5444f8b028473e671227ded848eba27b694",
    "backbone/model.safetensors-00001-of-00002.safetensors": "26a93f066e1916adb13453dae5a0c707c0fbc71299ed98779571a907b8e74c61",
    "backbone/model.safetensors-00002-of-00002.safetensors": "cb544bd9bfae93dc59b0f22b292f5933573854a7f9b97835c67060d7d910e188",
    "backbone/tokenizer.json": "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42",
    "backbone/config.json": "ddc63e1c717afa86c865bb5e01313d89d72bb53b97ad4a8a03ba8510c0621670",
    "backbone/tokenizer_config.json": "316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8",
    "backbone/model.safetensors.index.json": "cf3f798ee02ba45f9622aa8892a47369ab667d0afbf154ee7c2212de42e6302d",
    "backbone/chat_template.jinja": "a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715",
    "backbone/merges.txt": "a9d356d7bdf1ef4949e3e748e95b8e10ad9d4e2e838eddc38a0a7b6b94d1db8d",
    "backbone/vocab.json": "ce99b4cb2983d118806ce0a8b777a35b093e2000a503ebde25853284c9dfa003",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stream(blocks, device):
    """Reuse one contiguous GPU buffer per dtype for all streamed transformer layers."""
    if not blocks:
        return
    layouts, capacity = [], {}
    for block in blocks:
        groups = {}
        for name, p in block.named_parameters():
            groups.setdefault(p.dtype, []).append((name, p))
        layouts.append((block, groups))
        for dtype, group in groups.items():
            capacity[dtype] = max(capacity.get(dtype, 0), sum(p.numel() for _, p in group))
    scratch = {dt: torch.empty(n, dtype=dt, device=device) for dt, n in capacity.items()}
    for block, groups in layouts:
        transfers = []
        for dtype, group in groups.items():
            flat = torch.cat([p.detach().view(-1) for _, p in group]).pin_memory()
            buf = scratch[dtype][:flat.numel()]
            transfers.append((buf, flat))
            i = 0
            for name, p in group:
                owner, _, key = name.rpartition(".")
                alias = buf[i:i+p.numel()].view_as(p)
                setattr(block.get_submodule(owner), key, torch.nn.Parameter(alias, requires_grad=False))
                i += p.numel()
        for owner in block.modules():
            for name, buf in owner.named_buffers(recurse=False):
                setattr(owner, name, buf.to(device))

        def before_forward(module, inputs, transfers=transfers):
            for target, source in transfers:
                target.copy_(source, non_blocking=True)
        block.register_forward_pre_hook(before_forward)


def load(args, meta):
    sys.path.insert(0, str(args.source.resolve()))
    from jeveration import JeverationPipeline, config
    from jeveration.backbone import load_backbone, load_text_tokenizer
    from jeveration.kernels import fix_kernel_configs
    from jeveration.model import Jeveration
    from jeveration.prompts import SourcePromptTokenizer

    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    backbone = str(args.assets/"backbone")
    lm, visual = load_backbone(backbone, torch.bfloat16)
    with torch.device("meta"):
        model = Jeveration(lm, visual)
    ck = torch.load(args.assets/"weights/jeveration.pt", map_location="cpu",
                    mmap=True, weights_only=True)["ema"]
    if ck.keys() != model.checkpoint_parameters().keys():
        raise ValueError("Unexpected checkpoint parameter set")
    for key in ("head","z_in","z_pos","mask_emb","t_mlp","h_mlp","cond","code_head","code_wide"):
        delattr(model, key)
    for key in list(model.dense_heads):
        if key != "depth":
            del model.dense_heads[key]
    for name, p in model.checkpoint_parameters().items():
        owner, _, key = name.rpartition(".")
        if ck[name].shape != p.shape:
            raise ValueError(name)
        dtype = torch.bfloat16 if key in ("lora_A", "lora_B") else p.dtype
        value = torch.nn.Parameter(ck[name].to(dtype), requires_grad=False)
        setattr(model.get_submodule(owner), key, value)
    del ck
    tok = SourcePromptTokenizer(load_text_tokenizer(backbone))
    # All frames use the same prompt, so only its embedding rows are needed.
    ids = tok.head_ids + tok.mid_ids + tok.tail_ids + tok.encode(config.DENSE_INSTRUCTIONS["depth"], cut=False)
    keep = torch.tensor(sorted(set(ids)))
    lookup = torch.full((lm.embed_tokens.num_embeddings,), -1, dtype=torch.long)
    lookup[keep] = torch.arange(len(keep))
    embedding = torch.nn.Embedding.from_pretrained(lm.embed_tokens.weight.detach().index_select(0, keep))
    embedding.register_buffer("lookup", lookup)

    def take_rows(module, inputs):
        return (module.lookup[inputs[0]],)
    embedding.register_forward_pre_hook(take_rows)
    lm.embed_tokens = embedding
    for name, module in model.named_children():
        if name != "lm":
            module.to(device)
    model.dense_queries = torch.nn.Parameter(model.dense_queries.to(device), requires_grad=False)
    for name, module in lm.named_children():
        if name != "layers":
            module.to(device)
    budget = args.layer_mib * 2**20
    offloaded = []
    for i, layer in enumerate(lm.layers):
        size = sum(p.numel()*p.element_size() for p in layer.parameters())
        if size <= budget:
            layer.to(device)
            budget -= size
        else:
            offloaded.append(i)
    stream([lm.layers[i] for i in offloaded], device)
    pipe = object.__new__(JeverationPipeline)
    pipe.device, pipe.model, pipe.sptok = device, model.eval(), tok
    meta.update(network_hw=list(config.DENSE_INPUT_HW), cpu_offloaded_layers=offloaded,
                total_layers=len(lm.layers), unfixed_kernels=fix_kernel_configs(),
                backbone=config.BACKBONE[0], backbone_revision=config.BACKBONE[1])
    return pipe


def publish(args, data, meta, stem):
    path = args.output/(stem+".npy")
    tmp = args.output/(stem+".partial.npy")
    if path.exists() or path.with_suffix(".json").exists():
        raise FileExistsError(path)
    np.save(tmp, data, allow_pickle=False)
    record = dict(meta, rows=len(data), output_shape=list(data.shape),
                  maps_sha256=digest(tmp), invalid_pixels=int(np.isnan(data).sum()),
                  min_depth_m=float(np.nanmin(data)), max_depth_m=float(np.nanmax(data)))
    tmp.replace(path)
    path.with_suffix(".json").write_text(json.dumps(record, indent=2, allow_nan=False)+"\n")
    print("Saved", stem, len(data), "rows", record["maps_sha256"], flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("source","assets","input","output"):
        ap.add_argument("--"+arg, type=Path, required=True)
    ap.add_argument("--limit", type=int, default=650)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--layer-mib", type=int, default=1200)
    ap.add_argument("--gpu-mib", type=int, default=3900)
    args = ap.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    images = np.load(args.input, mmap_mode="r", allow_pickle=False)
    if images.shape[1:] != (216,384,3) or images.dtype != np.uint8 or not 1 <= args.limit <= len(images):
        raise ValueError(images.shape)
    if args.batch < 1 or (args.output/"jeveration.npy").exists():
        raise ValueError("Invalid batch or occupied output folder")
    torch.set_num_threads(4)
    torch.manual_seed(2025)
    free, total = torch.cuda.mem_get_info()
    if free < (args.gpu_mib + 600)*2**20:
        raise RuntimeError(f"GPU headroom too low, {free/2**20:.0f} MiB free")
    torch.cuda.set_per_process_memory_fraction(args.gpu_mib*2**20/total)
    torch.cuda.reset_peak_memory_stats()
    meta = dict(name="jeveration", model_id="linlinlinlinsdada/Jeveration",
                revision="48c66dceebe76fbfa588072547d5360f8029ee29",
                source_revision="e0cc08bb8fa4a0c0c060cd189e55901010c2c92c",
                checkpoint_sha256=WEIGHTS, script_sha256=digest(Path(__file__)),
                source=args.input.name, source_sha256=digest(args.input),
                convention="metric depth (m)", invalid="NaN", gpu=torch.cuda.get_device_name(),
                gpu_budget_mib=args.gpu_mib, cuda=torch.version.cuda, torch=torch.__version__,
                precision="BF16 backbone and LoRA, original depth head, BF16 autocast",
                resize="official bilinear log-depth to RGB grid, exponentiate, then bilinear to 108x192, align_corners=False",
                versions={p:importlib.metadata.version(p) for p in ("numpy","transformers","flash-linear-attention","triton","accelerate")})
    print("Checking checkpoints", flush=True)
    for path, expected in WEIGHTS.items():
        if digest(args.assets/path) != expected:
            raise ValueError(path)
    print("Verified", len(WEIGHTS), "files", flush=True)
    start = time.perf_counter()
    pipe = load(args, meta)
    torch.cuda.synchronize()
    meta["load_s"] = time.perf_counter()-start
    print("Loaded", meta["load_s"], "s", len(meta["cpu_offloaded_layers"]), "streamed", flush=True)

    @torch.inference_mode()
    def predict(batch):
        val = pipe.dense_predict(batch.copy(), tasks=("depth",))["depth"]
        z = interpolate(val[:,None].float(), size=(108,192), mode="bilinear", align_corners=False)
        pred = z[:,0].cpu().numpy()
        pred[~np.isfinite(pred) | (pred <= 0)] = np.nan
        if np.any(np.isnan(pred).all(axis=(1,2))):
            raise ValueError("Empty depth map")
        return pred

    data = np.empty((args.limit,108,192), np.float32)
    hasher = hashlib.sha256()
    i, batch = 0, args.batch
    begin = time.perf_counter()
    for end in sorted({min(302,args.limit),args.limit}):
        while i < end:
            stop = min(i+batch,end)
            try:
                arr = predict(images[i:stop])
            except torch.cuda.OutOfMemoryError:
                if batch == 1 or i:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
                print("Reducing batch",batch,flush=True)
                continue
            data[i:stop] = arr
            hasher.update(images[i:stop])
            i = stop
            if i <= batch or i % 32 < batch or i == end:
                print("Rows",i,"elapsed",round(time.perf_counter()-begin,2),
                      "peak MiB",round(torch.cuda.max_memory_allocated()/2**20),
                      "free MiB",round(torch.cuda.mem_get_info()[0]/2**20),flush=True)
        meta.update(batch=batch, runtime_s=time.perf_counter()-begin,total_s=time.perf_counter()-start,
                    input_shape=list(images[:end].shape), image_bytes_sha256=hasher.hexdigest(),
                    peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
        if end == args.limit:
            repeat = predict(images[:min(batch,end)])
            meta["repeat_max_abs_m"] = float(np.nanmax(np.abs(repeat-data[:len(repeat)])))
        publish(args,data[:end],meta,"jeveration" if end==args.limit else "lab_prefix302")


if __name__ == "__main__":
    main()

