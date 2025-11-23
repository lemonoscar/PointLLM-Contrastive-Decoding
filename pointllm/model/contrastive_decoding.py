import torch
import torch.nn.functional as F
from typing import Optional, Sequence, Union

from transformers import StoppingCriteriaList


def _step_logits(model, point_clouds, input_ids, attention_mask, past_key_values):
    """Run one forward step with caching."""
    step_input_ids = input_ids if past_key_values is None else input_ids[:, -1:]
    outputs = model(
        input_ids=step_input_ids,
        attention_mask=attention_mask,
        past_key_values=past_key_values,
        use_cache=True,
        point_clouds=point_clouds,
    )
    logits = outputs.logits[:, -1, :]
    return logits, outputs.past_key_values


def contrastive_point_decoding(
    model,
    tokenizer,
    full_point_clouds: torch.FloatTensor,
    fuzzy_point_clouds: torch.FloatTensor,
    input_ids: torch.LongTensor,
    attention_mask: Optional[torch.LongTensor] = None,
    max_new_tokens: int = 512,
    contrastive_top_k: int = 6,
    alpha: float = 0.6,
    temperature_anchor: float = 0.2,
    temperature_fuzzy: float = 0.8,
    stopping_criteria: Optional[Sequence] = None,
    eos_token_id: Optional[Union[int, Sequence[int]]] = None,
):
    """
    Contrastive decoding that contrasts full vs. fuzzy point cloud views.

    Args:
        model: PointLLM causal LM.
        tokenizer: Tokenizer for eos/stop handling.
        input_ids: Prompt tokens (B, L), typically batch size 1.
        attention_mask: Padding mask aligned with input_ids; defaults to all ones.
        full_point_clouds: Anchor point clouds (B, N, C).
        fuzzy_point_clouds: Noisier point clouds (B, N_fuzzy, C).
        max_new_tokens: Generation budget.
        contrastive_top_k: Candidate pool from fuzzy branch.
        alpha: Weight on anchor branch (higher enforces anchor).
        temperature_anchor: Softmax temperature for anchor logits.
        temperature_fuzzy: Softmax temperature for fuzzy logits.
        stopping_criteria: Optional stopping list (e.g., KeywordsStoppingCriteria).
        eos_token_id: EOS id or list thereof.
    """
    model.eval()
    device = input_ids.device
    batch_size = input_ids.size(0)
    if batch_size != 1:
        raise ValueError("contrastive_point_decoding currently supports batch size 1.")

    contrastive_top_k = max(1, int(contrastive_top_k))
    eos_token_ids = []
    if eos_token_id is None and getattr(tokenizer, "eos_token_id", None) is not None:
        eos_token_ids = [tokenizer.eos_token_id]
    elif eos_token_id is not None:
        eos_token_ids = [eos_token_id] if isinstance(eos_token_id, int) else list(eos_token_id)

    stop_criteria = StoppingCriteriaList(list(stopping_criteria) if stopping_criteria else [])

    output_ids = input_ids
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, device=device)
    else:
        attention_mask = attention_mask.to(device=device)
        if attention_mask.shape != input_ids.shape:
            raise ValueError("attention_mask must have the same shape as input_ids.")
    past_anchor = None
    past_fuzzy = None

    for _ in range(max_new_tokens):
        logits_fuzzy, past_fuzzy = _step_logits(
            model, fuzzy_point_clouds, output_ids, attention_mask, past_fuzzy
        )
        logits_anchor, past_anchor = _step_logits(
            model, full_point_clouds, output_ids, attention_mask, past_anchor
        )

        logits_fuzzy = logits_fuzzy.float() / max(temperature_fuzzy, 1e-4)
        logits_anchor = logits_anchor.float() / max(temperature_anchor, 1e-4)

        logp_fuzzy = F.log_softmax(logits_fuzzy, dim=-1)
        logp_anchor = F.log_softmax(logits_anchor, dim=-1)

        top_k = min(contrastive_top_k, logp_fuzzy.size(-1))
        top_values, top_indices = torch.topk(logp_fuzzy, k=top_k, dim=-1)

        anchor_selected = torch.gather(logp_anchor, dim=-1, index=top_indices)
        scores = top_values - alpha * anchor_selected
        best_idx = torch.argmax(scores, dim=-1)
        next_token = top_indices.gather(-1, best_idx.unsqueeze(-1))

        output_ids = torch.cat([output_ids, next_token], dim=-1)
        new_mask = torch.ones((batch_size, 1), device=device, dtype=attention_mask.dtype)
        attention_mask = torch.cat([attention_mask, new_mask], dim=-1)

        if eos_token_ids and next_token.item() in eos_token_ids:
            break
        if stop_criteria and stop_criteria(output_ids, None):
            break

    return output_ids
