"""The transformer we train, built with TransformerLens so every internal signal can be recorded later.

Size: 4 layers, 4 attention heads per layer, a 128-number residual stream. About 0.9M parameters.
"""

import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig

from .tokens import vocab_size


def get_device():
    return "mps" if torch.backends.mps.is_available() else "cpu"


def make_config(size=8, n_ctx=512, device=None):
    return HookedTransformerConfig(
        n_layers=4,        # 4 rounds of "read the residual stream, think, write back"
        d_model=128,       # the residual stream: 128 numbers per token position
        n_heads=4,         # 4 attention heads per layer (each can look back at different tokens)
        d_head=32,
        d_mlp=512,         # each MLP widens to 512 "neurons" and back to 128
        n_ctx=n_ctx,       # longest sequence it can read (one whole game)
        d_vocab=vocab_size(size),
        act_fn="gelu",
        normalization_type="LN",
        seed=0,
        device=device or get_device(),
    )


def make_model(size=8, device=None):
    return HookedTransformer(make_config(size, device=device))


def save_checkpoint(model, path, **extra):
    torch.save({"config": model.cfg.to_dict(), "state_dict": model.state_dict(), **extra}, path)


def load_model(path, device=None):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = HookedTransformerConfig.from_dict({**ckpt["config"], "device": device or get_device()})
    model = HookedTransformer(cfg)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model
