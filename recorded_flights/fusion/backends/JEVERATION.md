# Jeveration depth maps

Jeveration predicts one depth value in metres at each image location. The depth head uses the frozen Qwen3.5-4B backbone with the released LoRA adapters. The authors trained the dense tasks on NYUv2. See [Liu et al., sections 4.1 and 4.3 and supplement S4](https://arxiv.org/pdf/2611.24738) and the [inference code](https://github.com/Carol-lyh/Jeveration/tree/e0cc08bb8fa4a0c0c060cd189e55901010c2c92c).

## Environment

Run the commands from the directory containing `backends/` on Linux with Python 3.12, Git and an NVIDIA GPU supporting BF16. The measured configuration used a GeForce RTX 4070 Ti, CUDA 12.8 and PyTorch 2.11. The depth process loads four language layers on the GPU and streams the other 28 from pinned host memory. Check physical GPU memory with `nvidia-smi` before starting. The two runs used a 3,900 MiB PyTorch allocation limit with at least 5,000 MiB free at launch.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install transformers==5.12.1 tokenizers==0.22.2 huggingface_hub==1.13.0 \
  accelerate==1.13.0 flash-linear-attention==0.5.2 einops==0.8.1 \
  numpy==2.4.3 pillow==12.1.1 safetensors==0.8.0rc0
python -m pip check
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
```

## Source and weights

The public checkpoints occupy about 13.3 GB. The inference process runs offline and checks ten weight and configuration files against SHA-256 digests.

```bash
git clone https://github.com/Carol-lyh/Jeveration.git upstream
git -C upstream checkout --detach e0cc08bb8fa4a0c0c060cd189e55901010c2c92c
export HF_HUB_DISABLE_IMPLICIT_TOKEN=1
hf download linlinlinlinsdada/Jeveration jeveration.pt \
  --revision 48c66dceebe76fbfa588072547d5360f8029ee29 --local-dir assets/weights
hf download Qwen/Qwen3.5-4B \
  model.safetensors-00001-of-00002.safetensors model.safetensors-00002-of-00002.safetensors \
  model.safetensors.index.json config.json tokenizer.json tokenizer_config.json \
  chat_template.jinja merges.txt vocab.json preprocessor_config.json video_preprocessor_config.json LICENSE \
  --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir assets/backbone
```

## Replay the flight inputs

Use the RGB array from the common image preparation step. It contains 8,011 independent views in row order, with shape `[8011,216,384,3]`, C order and type `uint8`. Each prediction uses only the RGB view. The code reads no masks, reference positions or flight labels.

```bash
python backends/lab_jeveration_replay.py --source upstream --assets assets \
  --input internal/input/rgb.npy --output internal/jeveration
mkdir -p internal/maps
cp internal/jeveration/jeveration.npy internal/maps/jeveration.npy
```

The replay uses a fresh output directory. It runs the first 650 views and the remaining 7,361 in separate processes, with a batch size of four and a checkpoint after 302 rows in each process. This preserves the original batch boundaries. Each process repeats its first batch and records the maximum absolute difference. The replay checks the source revision, image order and SHA-256 digests before combining the results.

For a short check on the first four rows, use a separate output directory.

```bash
python backends/lab_jeveration.py --source upstream --assets assets \
  --input internal/input/rgb.npy --limit 4 --batch 4 --output internal/jeveration_check
```

## Interpreting the output

The released pipeline resizes RGB to 576 × 768 pixels, interpolates log depth to the input grid and exponentiates it. The final bilinear resize uses metric values and `align_corners=False`. The combined file `internal/jeveration/jeveration.npy` is a C-order `float32` array of shape `[8011,108,192]`. Nonfinite or nonpositive predictions become `NaN`. Each map must contain a valid depth value.

`jeveration.json` records the image and prediction digests, versions, precision, execution times and repeated-batch differences. Runtime includes batching, transfers and prediction assembly, with loading reported separately. The single-image latency is not measured by this batch run. Kernel selection can change the last digits across separate processes. The metadata lists any kernels that retained automatic tuning.

