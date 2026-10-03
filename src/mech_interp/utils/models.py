"""Model / tokenizer loading and chat-prompt formatting."""

import os

import torch
from dotenv import load_dotenv
from transformers import AutoModelForCausalLM, AutoTokenizer

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))

# Placeholder used to locate the instruction inside a rendered chat template.
_PLACEHOLDER = "<<<INSTRUCTION_PLACEHOLDER>>>"


def load_env():
    """Load API keys (HF_TOKEN, OPENAI_API_KEY) from the project's .env.

    The .env is git-ignored, so a worktree under .claude/worktrees/ has none; fall back to the main checkout's.
    """
    main_root = PROJECT_ROOT.split(os.sep + os.path.join(".claude", "worktrees") + os.sep)[0]
    for root in (PROJECT_ROOT, main_root):
        if os.path.exists(os.path.join(root, ".env")):
            load_dotenv(os.path.join(root, ".env"))
            return


def load_model(model_name, dtype=torch.bfloat16, device="cuda"):
    """Load an HF causal LM + tokenizer in eval mode, with left padding for batched generation."""
    load_env()
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map=device)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def get_layers(model):
    """Return the ModuleList of decoder blocks (Llama/Qwen/Mistral/Gemma-style `model.model.layers`)."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise NotImplementedError(f"Don't know where the decoder layers live for {type(model).__name__}")


def format_prompts(tokenizer, instructions, system_prompt=None):
    """Render user instructions through the chat template, ending with the assistant generation prompt."""
    prompts = []
    for inst in instructions:
        messages = [{"role": "user", "content": inst}]
        if system_prompt is not None:
            messages.insert(0, {"role": "system", "content": system_prompt})
        prompts.append(
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )
    return prompts


def post_instruction_tokens(tokenizer, system_prompt=None):
    """Token ids of the template suffix after the user instruction (e.g. `<|im_end|>\\n<|im_start|>assistant\\n`).

    These "end-of-instruction" positions are where Arditi et al. read activations from,
    since they are identical across prompts and sit right before the model's response.
    """
    rendered = format_prompts(tokenizer, [_PLACEHOLDER], system_prompt)[0]
    suffix = rendered.split(_PLACEHOLDER, 1)[1]
    return tokenizer(suffix, add_special_tokens=False).input_ids
