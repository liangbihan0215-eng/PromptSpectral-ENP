"""Experimental trainable representation modules for TabICL.
Install AFTER loading pretrained weights and BEFORE creating the optimizer.
Uncached forward paths only; not a complete training or evaluation pipeline.
"""
import torch
from torch import nn

class RepresentationAdapter(nn.Module):
    def __init__(self, dim, bottleneck=16, mode='adapter'):
        super().__init__()
        if mode not in ('identity', 'adapter', 'gate', 'combined'):
            raise ValueError('mode must be identity, adapter, gate, or combined')
        self.dim, self.mode = dim, mode
        if mode in ('adapter', 'combined'):
            self.down = nn.Linear(dim, bottleneck)
            self.up = nn.Linear(bottleneck, dim)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)
        if mode in ('gate', 'combined'):
            self.gate_down = nn.Linear(dim, bottleneck)
            self.gate_up = nn.Linear(bottleneck, dim)
            nn.init.zeros_(self.gate_up.weight)
            nn.init.zeros_(self.gate_up.bias)
    def forward(self, x):
        if x.shape[-1] != self.dim:
            raise ValueError(f'Expected last dimension {self.dim}; got {x.shape[-1]}')
        if self.mode in ('adapter', 'combined'):
            x = x + self.up(torch.nn.functional.gelu(self.down(x)))
        if self.mode in ('gate', 'combined'):
            x = x * (2 * torch.sigmoid(self.gate_up(torch.nn.functional.gelu(self.gate_down(x)))))
        return x

def install(model, dim, bottleneck=16, mode='adapter'):
    """Add module before icl_predictor on ordinary calls; returns removable hook.
    Freeze backbone; adapter is registered on model for optimizer and saving.
    KV/repr caches bypass regular forward: do not use them.
    """
    if hasattr(model, 'experimental_representation_adapter'):
        raise ValueError('Already installed')
    for p in model.parameters():
        p.requires_grad_(False)
    ref = next(model.parameters())
    adapter = RepresentationAdapter(dim, bottleneck, mode).to(device=ref.device, dtype=ref.dtype)
    model.add_module('experimental_representation_adapter', adapter)
    adapter.forward_calls = 0
    def pre_hook(module, args):
        if not args:
            raise RuntimeError('icl_predictor received no positional representation')
        module_adapter = model.experimental_representation_adapter
        module_adapter.forward_calls += 1
        representation = args[0]
        weight = next(module_adapter.parameters(), None)
        adapter_input = representation if weight is None else representation.to(dtype=weight.dtype)
        adapted = module_adapter(adapter_input).to(dtype=representation.dtype)
        return (adapted, *args[1:])
    return model.icl_predictor.register_forward_pre_hook(pre_hook)
