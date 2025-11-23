<p align="center">
  <h1 align="center"><img src="assets/icon.png" align="center" width="6.5%"><strong>PointLLM Contrastive Decoding (Inference & Eval)</strong></h1>
</p>

## Overview
- Inference-focused fork of PointLLM with a plug-in contrastive decoding path for point-cloud understanding. Training code is removed; inference, chat, and evaluation are kept.
- Two-branch decoding contrasts a full point cloud (anchor) against a fuzzy view (explorer) to pick tokens that are both grounded and informative.
- Original PointLLM by Runsen Xu et al. (arXiv:2308.16911); this repo builds on their model, data format, and evaluation pipelines.

## Key Components
- `pointllm/model/contrastive_decoding.py`: dual-branch contrastive decoding with separate KV caches.
- `pointllm/data/utils.py`: `make_fuzzy_point_cloud` to downsample+jitter explorer views.
- `pointllm/eval/PointLLM_chat.py`: CLI chat with flags to toggle contrastive decoding and quantization.
- `pointllm/eval/eval_objaverse.py`: generation + GPT-based evaluation for Objaverse captioning/classification.
- `pointllm/eval/eval_modelnet_cls.py`: ModelNet classification generation + evaluation.
- `pointllm/eval/chat_gradio.py`: lightweight Gradio demo for interactive chats.

## Environment
Tested on Python 3.10, PyTorch 2.0+.
```bash
conda create -n pointllm python=3.10 -y
conda activate pointllm
pip install --upgrade pip
pip install -e .
```

## Data & Checkpoints
- Objaverse point clouds: place under `data/objaverse_data` as `{object_id}_8192.npy` (same format as the original release).
- ModelNet: use the provided config in `pointllm/data/modelnet_config`.
- Checkpoints: e.g., `RunsenXu/PointLLM_7B_v1.2` from Hugging Face.

## Contrastive Chat (CLI)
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
- Keep batch size 1 for now. Lower `fuzzy_keep_ratio` or increase `fuzzy_noise_std` to free the explorer; raise `alpha` for stricter grounding.
- Optional low-VRAM: `--load_in_4bit` (or `--load_in_8bit`); point backbone/projector stay FP16.

## Evaluation Pipelines
- **Objaverse captioning/classification** (`pointllm/eval/eval_objaverse.py`)
  ```bash
  python pointllm/eval/eval_objaverse.py \
    --model_name RunsenXu/PointLLM_7B_v1.2 \
    --data_path data/objaverse_data \
    --anno_path data/anno_data/PointLLM_brief_description_val_200_GT.json \
    --prompt_index 2 \
    --task_type captioning \
    --start_eval \
    --gpt_type gpt-4-0613
  ```
  - Outputs land in `model_name/evaluation/`, e.g., `*_Objaverse_<task>_prompt<prompt>.json` and evaluated files with `_evaluated_<gpt>.json`.
- **ModelNet classification** (`pointllm/eval/eval_modelnet_cls.py`)
  ```bash
  python pointllm/eval/eval_modelnet_cls.py \
    --model_name RunsenXu/PointLLM_7B_v1.2 \
    --prompt_index 0 \
    --start_eval \
    --gpt_type gpt-3.5-turbo-0613
  ```
  - Results and evaluated outputs are also under `model_name/evaluation/`.
- Evaluators rely on GPT scoring; ensure the chosen `gpt_type` has access.

## Gradio Demo
```bash
python pointllm/eval/chat_gradio.py --model_name RunsenXu/PointLLM_7B_v1.2 --use_contrastive_point
```

## Notes
- Inference-only fork; expect ~2x forward cost vs greedy because of dual decoding branches.
- Keep random seeds fixed when evaluating to avoid shuffling object IDs.

## Acknowledgements
- Base model, data format, and original paper: Runsen Xu et al., “PointLLM: Empowering Large Language Models to Understand Point Clouds” (arXiv:2308.16911).
- Thanks to the PointLLM authors for releasing code, data, and checkpoints.
