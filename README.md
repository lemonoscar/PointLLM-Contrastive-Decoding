<p align="center">
  <h1 align="center"><img src="assets/icon.png" align="center" width="6.5%"><strong>PointLLM Contrastive Decoding (Inference Only)</strong></h1>
</p>

## Overview
- This repo is a lightweight fork for experimenting with contrastive decoding on PointLLM inference. Training code has been removed; only inference and evaluation utilities are retained.
- Contrastive decoding here is **plug-in style**: it wraps inference, contrasts a full point cloud (anchor) against a fuzzy view (explorer), and picks tokens that are both grounded and informative.
- Original PointLLM paper/code by Runsen Xu et al. (arXiv:2308.16911). Huge thanks to the authors for the base model and data pipeline.

## What’s Included
- `pointllm/model/contrastive_decoding.py`: dual-branch contrastive decoder (full vs. fuzzy point clouds) with separate KV caches.
- `pointllm/data/utils.py`: `make_fuzzy_point_cloud` to downsample + jitter a point cloud for the exploratory branch.
- `pointllm/eval/PointLLM_chat.py`: chat entry with flags to enable contrastive decoding during inference. No training changes are required.
- Optional low-VRAM: pass `--load_in_4bit` (or `--load_in_8bit`) to quantize the LLM with bitsandbytes; keep point backbone/projector in FP16.

## Contrastive Decoding (Full vs. Fuzzy)
- Two views of the same object:
  - Anchor: full point cloud (precise, conservative).
  - Explorer: fuzzy point cloud (downsampled + jittered, freer).
- At each step, explorer proposes top-k tokens; scoring uses `log p_explorer - alpha * log p_anchor`. Higher `alpha` enforces anchor fidelity.
- Independent KV caches keep both branches efficient. This is inference-only and does not touch training.

### Usage (Chat)
```bash
python pointllm/eval/PointLLM_chat.py \
  --model_name RunsenXu/PointLLM_7B_v1.2 \
  --use_contrastive_point \
  --contrastive_top_k 6 \
  --contrastive_alpha 0.6 \
  --anchor_temperature 0.2 \
  --fuzzy_temperature 0.8 \
  --fuzzy_keep_ratio 0.5 \
  --fuzzy_noise_std 0.005 \
  --max_new_tokens 512
```
Keep batch size 1 for now. Lower `fuzzy_keep_ratio` or higher `fuzzy_noise_std` makes the explorer freer; raise `alpha` to make outputs stricter.

## Minimal Setup for Testing

1) Install env (tested on Python 3.10, PyTorch 2.0+):
```bash
conda create -n pointllm python=3.10 -y
conda activate pointllm
pip install --upgrade pip
pip install -e .
```
2) Prepare data: place Objaverse point clouds under `data/objaverse_data` as `{object_id}_8192.npy` (see original PointLLM dataset format).
3) Download a PointLLM checkpoint (e.g., RunsenXu/PointLLM_7B_v1.2) via Hugging Face.
4) Run the chat command above with your `object_id` when prompted.

## Notes
- This fork focuses on inference; training code has been stripped out.
- Expect roughly 2x forward cost versus greedy because of dual branches.

## Acknowledgements
- Base model, data format, and original paper: Runsen Xu et al., “PointLLM: Empowering Large Language Models to Understand Point Clouds” (arXiv:2308.16911).
- Thanks to the PointLLM authors for releasing code, data, and checkpoints.
