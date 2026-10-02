"""Batched forward passes, activation capture and generation, all hook-aware."""

import torch
from tqdm import tqdm

from mech_interp.utils.hooks import apply_hooks
from mech_interp.utils.models import get_layers


def _batches(items, batch_size):
    for i in range(0, len(items), batch_size):
        yield items[i : i + batch_size]


def _tokenize(tokenizer, prompts, device):
    """Left-padded batch with position ids that ignore padding (so padded rows match unpadded ones)."""
    enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
    position_ids = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
    return enc.input_ids, enc.attention_mask, position_ids


@torch.no_grad()
def get_activations(model, tokenizer, prompts, positions, layers=None, batch_size=32, desc="acts",
                    include_final=False):
    """Residual-stream activations resid_pre[l] at the given (negative) token positions.

    Prompts are left-padded, so negative positions index the same template tokens in
    every row. Returns a float32 CPU tensor of shape [n_prompts, n_positions, n_layers, d_model].
    With `include_final`, the output of the last decoder layer is appended as one extra "layer".
    """
    all_layers = get_layers(model)
    layers = list(range(len(all_layers))) if layers is None else list(layers)
    buffer = {}

    def final_hook(module, inputs, output):
        hs = output[0] if isinstance(output, tuple) else output
        buffer["final"] = hs[:, positions, :].float().cpu()

    fwd_hooks = [(all_layers[-1], final_hook)] if include_final else []
    keys = layers + (["final"] if include_final else [])

    def make_hook(l):
        def hook(module, args, kwargs):
            hs = args[0] if args else kwargs["hidden_states"]
            buffer[l] = hs[:, positions, :].float().cpu()

        return hook

    pre_hooks = [(all_layers[l], make_hook(l)) for l in layers]
    out = []
    for batch in tqdm(list(_batches(prompts, batch_size)), desc=desc, leave=False):
        input_ids, attn, pos_ids = _tokenize(tokenizer, batch, model.device)
        with apply_hooks(pre_hooks, fwd_hooks):
            model(input_ids=input_ids, attention_mask=attn, position_ids=pos_ids, logits_to_keep=1)
        out.append(torch.stack([buffer[k] for k in keys], dim=2))
    return torch.cat(out, dim=0)


@torch.no_grad()
def last_token_logits(model, tokenizer, prompts, hooks=((), ()), batch_size=32):
    """Next-token logits at the final prompt position, as float32 CPU tensor [n_prompts, vocab]."""
    out = []
    for batch in _batches(prompts, batch_size):
        input_ids, attn, pos_ids = _tokenize(tokenizer, batch, model.device)
        with apply_hooks(*hooks):
            logits = model(
                input_ids=input_ids, attention_mask=attn, position_ids=pos_ids, logits_to_keep=1
            ).logits
        out.append(logits[:, -1, :].float().cpu())
    return torch.cat(out, dim=0)


@torch.no_grad()
def generate(model, tokenizer, prompts, hooks=((), ()), max_new_tokens=256, batch_size=32, desc="generate",
             temperature=None):
    """Completions (decoded, prompt stripped); greedy unless `temperature` is given. Hooks stay active for
    every decoding step."""
    completions = []
    for batch in tqdm(list(_batches(prompts, batch_size)), desc=desc, leave=False):
        enc = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        with apply_hooks(*hooks):
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=temperature is not None,
                temperature=temperature,
                top_p=None,
                top_k=None,
                pad_token_id=tokenizer.pad_token_id,
            )
        new_tokens = out[:, enc.input_ids.shape[1] :]
        completions.extend(tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
    return completions
