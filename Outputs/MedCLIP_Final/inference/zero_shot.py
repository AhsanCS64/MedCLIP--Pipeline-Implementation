"""Rank the five supported ChestMNIST findings with pretrained MedCLIP prompts."""
import json

import torch
import torch.nn.functional as F
from PIL import Image

from cli_common import EXPORT_ROOT, emit, load_from_args, parser
from medclip_inference import image_tensor, tokenize

@torch.inference_mode()
def rank_findings(image, model, tokenizer, prompts, chestmnist_thumbnail=False):
    if chestmnist_thumbnail:
        image = image.convert("L").resize((224, 224), Image.Resampling.BICUBIC)
    device = next(model.parameters()).device
    pixels = image_tensor(image).unsqueeze(0).to(device)
    candidate_text = [text for descriptions in prompts.values() for text in descriptions]
    tokens = tokenize(tokenizer, candidate_text).to(device)
    v = F.normalize(model.vision_model(pixels), dim=-1)
    t = F.normalize(model.text_model(tokens.input_ids, tokens.attention_mask), dim=-1)
    scores = (v @ t.T).flatten()
    counts = [len(descriptions) for descriptions in prompts.values()]
    items = [(label, float(chunk.mean())) for label, chunk in zip(prompts, scores.split(counts))]
    items.sort(key=lambda item: item[1], reverse=True)
    return [{"rank": rank, "class": label, "cosine": score} for rank, (label, score) in enumerate(items, 1)]

def main():
    p = parser(__doc__, allow_adapted=False)
    p.add_argument("image")
    p.add_argument("--chestmnist-thumbnail", action="store_true", help="Upscale a low-resolution ChestMNIST thumbnail before padding.")
    args = p.parse_args()
    model, tokenizer = load_from_args(args)
    cfg = json.loads((EXPORT_ROOT / "configs/experiment_config.json").read_text())
    with Image.open(args.image) as image:
        emit(rank_findings(image, model, tokenizer, cfg["prompt_bank"], args.chestmnist_thumbnail))

if __name__ == "__main__":
    main()
