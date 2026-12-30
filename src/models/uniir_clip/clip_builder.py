"""Replacement for clip.load(), which needs torch.jit.load() and so fails on PyTorch 2.16."""

from clip.clip import _transform
from clip.model import CLIP, convert_weights
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# OpenAI's weights, converted from TorchScript to safetensors
_OPENAI_WEIGHTS = {
    "ViT-B/32": "timm/vit_base_patch32_clip_224.openai",
    "ViT-L/14": "timm/vit_large_patch14_clip_224.openai",
}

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
    """Return the same model and preprocessing as clip.load(), but with untrained weights."""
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


def load_openai_weights(clip_model, model_name, download_root=None):
    """Load OpenAI's pretrained weights into a model from build_clip()."""
    path = hf_hub_download(_OPENAI_WEIGHTS[model_name], "open_clip_model.safetensors", cache_dir=download_root)
    state_dict = load_file(path)
    if not hasattr(clip_model, "text_projection"):  # CLIPFeatureFusion removes it
        del state_dict["text_projection"]
    clip_model.load_state_dict(state_dict)
