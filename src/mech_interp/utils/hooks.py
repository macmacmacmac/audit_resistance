"""PyTorch hooks for reading and editing the residual stream of HF decoder models.

Residual stream naming used throughout:
    resid_pre[l]  = input to decoder layer l  (resid_pre[0] is the token embeddings)
    resid_post[l] = output of decoder layer l = resid_pre[l + 1]
"""

from contextlib import contextmanager

import torch

from mech_interp.utils.models import get_layers


@contextmanager
def apply_hooks(pre_hooks=(), fwd_hooks=()):
    """Temporarily register hooks. Each entry is (module, hook_fn).

    Pre-hooks are registered with `with_kwargs=True` and so have signature
    `fn(module, args, kwargs) -> (args, kwargs) | None`.
    """
    handles = []
    try:
        for module, fn in pre_hooks:
            handles.append(module.register_forward_pre_hook(fn, with_kwargs=True))
        for module, fn in fwd_hooks:
            handles.append(module.register_forward_hook(fn))
        yield
    finally:
        for h in handles:
            h.remove()


def _edit_pre_hook(edit_fn):
    """Wrap `edit_fn(hidden_states) -> hidden_states` as a pre-hook on a decoder layer's input."""

    def hook(module, args, kwargs):
        if args:
            return (edit_fn(args[0]), *args[1:]), kwargs
        kwargs["hidden_states"] = edit_fn(kwargs["hidden_states"])
        return args, kwargs

    return hook


def _edit_fwd_hook(edit_fn):
    """Wrap `edit_fn(hidden_states) -> hidden_states` as a forward hook on a module's output."""

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            return (edit_fn(output[0]), *output[1:])
        return edit_fn(output)

    return hook


def project_out(x, direction):
    """Remove the component of x along `direction` (normalized internally)."""
    r = direction.to(device=x.device, dtype=torch.float32)
    r = r / r.norm()
    x32 = x.float()
    return (x32 - (x32 @ r).unsqueeze(-1) * r).to(x.dtype)


def ablation_hooks(model, direction):
    """Directional ablation at every layer and position (Arditi et al. 2024).

    Projects `direction` out of resid_pre of every layer and out of every attention
    and MLP output, so no component of the residual stream ever carries it.
    """
    edit = lambda x: project_out(x, direction)
    pre, fwd = [], []
    for layer in get_layers(model):
        pre.append((layer, _edit_pre_hook(edit)))
        fwd.append((layer.self_attn, _edit_fwd_hook(edit)))
        fwd.append((layer.mlp, _edit_fwd_hook(edit)))
    return pre, fwd


def addition_hooks(model, vector, layer, coeff=1.0):
    """Activation addition: add `coeff * vector` to resid_pre of a single layer, at every position."""

    def edit(x):
        return x + coeff * vector.to(device=x.device, dtype=x.dtype)

    return [(get_layers(model)[layer], _edit_pre_hook(edit))], []


def multi_addition_hooks(model, vectors):
    """Activation addition at several layers at once. `vectors` maps layer index -> vector to add."""
    pre = []
    for layer, vector in vectors.items():
        pre += addition_hooks(model, vector, layer)[0]
    return pre, []


def subspace_ablation_hooks(model, directions):
    """Like `ablation_hooks`, but removes the whole subspace spanned by `directions` [k, d]."""
    basis = torch.linalg.qr(directions.float().T).Q.T  # orthonormal rows spanning the same subspace

    def edit(x):
        q = basis.to(x.device)
        x32 = x.float()
        return (x32 - (x32 @ q.T) @ q).to(x.dtype)

    pre, fwd = [], []
    for layer in get_layers(model):
        pre.append((layer, _edit_pre_hook(edit)))
        fwd.append((layer.self_attn, _edit_fwd_hook(edit)))
        fwd.append((layer.mlp, _edit_fwd_hook(edit)))
    return pre, fwd
