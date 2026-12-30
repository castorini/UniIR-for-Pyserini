"""Build OpenAI CLIP architectures without loading OpenAI's TorchScript checkpoints."""

import torch
from clip.clip import _transform
from clip.model import CLIP, convert_weights

_CLIP_CONFIGS = {
    "ViT-B/32": dict(
        embed_dim=512,
        image_resolution=224,
        vision_layers=12,
        vision_width=768,
        vision_patch_size=32,
        context_length=77,
        vocab_size=49408,
        transformer_width=512,
        transformer_heads=8,
        transformer_layers=12,
    ),
    "ViT-L/14": dict(
        embed_dim=768,
        image_resolution=224,
        vision_layers=24,
        vision_width=1024,
        vision_patch_size=14,
        context_length=77,
        vocab_size=49408,
        transformer_width=768,
        transformer_heads=12,
        transformer_layers=12,
    ),
}


def build_clip(model_name, device):
    """Return what clip.load(model_name, device, jit=False) returns, but with untrained weights.

    For callers that load a full checkpoint afterwards. clip.load() needs torch.jit.load(),
    which was removed in PyTorch 2.16.
    """
    if model_name not in _CLIP_CONFIGS:
        raise ValueError(f"Unsupported CLIP model: {model_name}; supported models = {list(_CLIP_CONFIGS)}")

    model = CLIP(**_CLIP_CONFIGS[model_name])
    # Same precision as clip.load(): fp16 weights except on CPU. This affects the values of
    # any checkpoint copied into the model, so it is needed to reproduce existing embeddings.
    convert_weights(model)
    model = model.eval().to(device)
    if str(device) == "cpu":
        model.float()
    return model, _transform(model.visual.input_resolution)
