"""Load the original MedCLIP ResNet50 with a modern Transformers installation."""
import importlib
import sys
import types
from pathlib import Path
from unittest.mock import patch

import torch
from PIL import Image
from torchvision import transforms as T
from transformers import AutoConfig, AutoModel, AutoTokenizer

def load_medclip(source_root, checkpoint, device="cuda:0", assets_dir=None):
    # Bypass the package initializer, which imports a removed CLIP processor.
    package = types.ModuleType("medclip")
    package.__path__ = [str(Path(source_root) / "medclip")]
    sys.modules.setdefault("medclip", package)
    upstream = importlib.import_module("medclip.modeling_medclip")
    constants = upstream.constants
    config_location = Path(assets_dir) / "text_config" if assets_dir else constants.BERT_TYPE
    config = AutoConfig.from_pretrained(config_location)
    config.output_hidden_states = True
    tokenizer_location = Path(assets_dir) / "tokenizer" if assets_dir else constants.BERT_TYPE
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_location, use_fast=True)
    resnet = upstream.torchvision.models.resnet50
    # A strict checkpoint load supplies every learned tensor.
    with patch.object(upstream.torchvision.models, "resnet50", lambda **kwargs: resnet(weights=None)):
        with patch.object(upstream.AutoModel, "from_pretrained", lambda *args, **kwargs: AutoModel.from_config(config)):
            with patch.object(upstream.AutoTokenizer, "from_pretrained", lambda *args, **kwargs: tokenizer):
                model = upstream.MedCLIPModel(vision_cls=upstream.MedCLIPVisionModel)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    # Modern BERT recreates this deterministic legacy buffer instead of storing it.
    legacy_buffer = "text_model.model.embeddings.position_ids"
    if legacy_buffer not in model.state_dict():
        state.pop(legacy_buffer, None)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), tokenizer

def image_tensor(image, size=224, mean=0.5862785803043838, std=0.27950088968644304):
    image = image.convert("L")
    width, height = image.size
    side = max(size, width, height)
    canvas = Image.new("L", (side, side))
    canvas.paste(image, ((side - width) // 2, (side - height) // 2))
    canvas = canvas.resize((size, size), Image.Resampling.BICUBIC)
    return T.functional.normalize(T.functional.to_tensor(canvas), [mean], [std])

def tokenize(tokenizer, descriptions):
    return tokenizer(list(descriptions), padding=True, truncation=True, max_length=77, return_tensors="pt")

@torch.inference_mode()
def match(image, descriptions, model, tokenizer):
    device = next(model.parameters()).device
    pixels = image_tensor(image).unsqueeze(0).to(device)
    tokens = tokenize(tokenizer, descriptions).to(device)
    image_emb = torch.nn.functional.normalize(model.vision_model(pixels), dim=-1)
    text_emb = torch.nn.functional.normalize(model.text_model(tokens.input_ids, tokens.attention_mask), dim=-1)
    return (image_emb @ text_emb.T).squeeze(0).cpu()


def load_projection_delta(model, file):
    """Apply the saved research adapter to the original MedCLIP checkpoint."""
    delta = torch.load(file, map_location="cpu", weights_only=True)
    model.vision_model.model.fc.load_state_dict(delta["vision_projection"], strict=True)
    model.text_model.projection_head.load_state_dict(delta["text_projection"], strict=True)
    with torch.no_grad():
        model.logit_scale.copy_(delta["logit_scale"])
    return model
