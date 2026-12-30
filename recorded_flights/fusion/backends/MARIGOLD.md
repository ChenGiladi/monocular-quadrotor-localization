# Marigold V2 relative depth on the flight panel

The input is the 650-view RGB array produced by `prepare.py`. The output is the raw mean channel of the released depth graph. Its values can be negative. There is no conversion to metres, clipping, inversion, per-image normalization or alignment to a reference depth. Run the commands from `fusion/`.

## Source and environment

Use the public GitHub repository `huawei-bayerlab/marigold-v2` at commit `9926d93b0780de5f64bee20895b25a56a98ffbf8`. Place that checkout in `upstream/`. The program checks the inference configuration, component loader and network graph against SHA-256 digests normalized to LF line endings. Use an isolated Python 3.12 environment on Linux with an NVIDIA GPU supporting BF16. The original environment used PyTorch 2.10.0 with CUDA 12.8, NumPy 2.2.5, OpenCV 4.13.0.92, Diffusers 0.38.0, bitsandbytes 0.49.2, Accelerate 1.13.0, PEFT 0.18.1 and Transformers 5.4.0. The pinned upstream package specifies the non-PyTorch dependencies.

~~~sh
git -C upstream checkout --detach 9926d93b0780de5f64bee20895b25a56a98ffbf8
python3.12 -m venv .venv-marigold
. .venv-marigold/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e upstream
python -m pip check
python -B backends/portable_marigold.py --source upstream --self-test
python -B backends/portable_marigold.py --check-input
~~~

The CPU self-test exercises channel order, interpolation and batching on synthetic data. The input check verifies C-order RGB bytes, excluding the NumPy header, against `d88843b959503d3951d5557889ac75a16eaaee52d8c18fd634fa557d5db86334`. The separate inference command requires the external model files.

## Checkpoints

Obtain the files directly from the following Hugging Face repositories under their respective terms. Allow about 43 GB for the model files. Keep all five transformer shards on local storage. The adapter verifies 13 file hashes before loading weights. The prompt embeddings and stage-two training checkpoint come from the depth model. The transformer and VAE base weights come from Qwen.

~~~sh
hf download Qwen/Qwen-Image-Edit-2509 \
  --revision d3968ef930e841f4c73640fb8afa3b306a78167e \
  --local-dir checkpoints/Qwen-Image-Edit-2509 \
  --include model_index.json transformer/config.json \
  transformer/diffusion_pytorch_model.safetensors.index.json \
  'transformer/diffusion_pytorch_model-*-of-00005.safetensors' \
  vae/config.json vae/diffusion_pytorch_model.safetensors
hf download huawei-bayerlab/marigold-v2-0 \
  --revision cdf9810fb690886391a63aec012b5f501064fb0d \
  --local-dir checkpoints/Marigold-V2 \
  --include depth/Log-stage2/trainables.safetensors \
  qwen_text_embeddings/qwen_edit_2509_qwen_depth_realimg512_prompt_embeds.pt \
  qwen_text_embeddings/qwen_edit_2509_qwen_depth_realimg512_prompt_mask.pt
~~~

## Inference and scoring

~~~sh
python -B backends/portable_marigold.py --source upstream --assets checkpoints
~~~

Use the analysis environment described in the flight guide to compute the foreground descriptors after all 650 predictions are complete.

~~~sh
python -B map_features.py marigold --n 650
~~~

The input `internal/input/core.npy` has shape `[650,216,384,3]` and type `uint8`. Each RGB image is resized with OpenCV bilinear interpolation to 384 × 224 pixels, converted to channels-first float32 and scaled by dividing by 127.5 and subtracting one. Before every batch the PyTorch and CUDA seeds are reset to 2025. The graph uses BF16 autocast, the released prompt, one transformer step and the VAE decoder. TF32 and cuDNN benchmarking are disabled. The raw mean channel is resized by bilinear interpolation to 192 × 108 pixels as float32.

Batches of three restart at cumulative row counts 261 and 302. The last batch of the second segment has two rows. An uninterrupted pass takes 217 batches. On a failed batch the original protocol retries from that batch's first row and uses singletons for every remaining row. The `drop_at` entry in `internal/maps/marigold.json` records that zero-based index, or null for an uninterrupted run. To reproduce a known transition, supply that index with `--drop-at`. Batch boundaries matter because the VAE samples a latent.

The file `internal/maps/marigold.npy` and its JSON record are replaced after 261, 302 and 650 rows. Check `n` before scoring. The optional `--stop` accepts these same prefix lengths. The compact comparison requires all 650 rows.

## Implementation and scope

The earlier camera-observation experiment used a separate NF4 streaming loader. The flight configuration keeps nine of the 60 transformer blocks on the GPU and moves the other 51 from host memory for each forward pass. The public adapter reads one local shard at a time, quantizes weights on CUDA and delegates adapter construction and inference to the publisher's code. It loads 108 VAE and 1,446 transformer trainable tensors. Two training-only projection tensors are excluded. No earlier experiment checkout, custom file-copy helper or derived checkpoint is required.

The portable input and output transforms and seeded CPU fixtures were checked against the flight driver at batch sizes one, two and three. Full CUDA prediction parity between the two loaders has not been measured.
