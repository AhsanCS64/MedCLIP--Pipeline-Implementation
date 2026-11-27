"""Rank a collection of chest radiographs against one clinical description."""
import torch
import torch.nn.functional as F
from PIL import Image

from cli_common import emit, load_from_args, parser
from medclip_inference import image_tensor, tokenize

@torch.inference_mode()
def rank_images(description, images, model, tokenizer, top_k=10, batch_size=24):
    if not images or top_k < 1 or batch_size < 1:
        raise ValueError("Supply images and use positive top_k and batch_size values.")
    device = next(model.parameters()).device
    tokens = tokenize(tokenizer, [description]).to(device)
    t = F.normalize(model.text_model(tokens.input_ids, tokens.attention_mask), dim=-1)
    values = []
    for start in range(0, len(images), batch_size):
        pixels = torch.stack([image_tensor(image) for image in images[start:start + batch_size]]).to(device)
        v = F.normalize(model.vision_model(pixels), dim=-1)
        values.extend((v @ t.T).flatten().cpu().tolist())
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)[:top_k]
    return [{"rank": rank, "index": idx, "cosine": values[idx]} for rank, idx in enumerate(order, 1)]

def main():
    p = parser(__doc__)
    p.add_argument("images", nargs="+")
    p.add_argument("--description", required=True)
    p.add_argument("--top-k", type=int, default=10)
    args = p.parse_args()
    model, tokenizer = load_from_args(args)
    images = []
    for path in args.images:
        with Image.open(path) as image:
            images.append(image.convert("L"))
    ranks = rank_images(args.description, images, model, tokenizer, top_k=args.top_k)
    emit([dict(entry, image=args.images[entry["index"]]) for entry in ranks])

if __name__ == "__main__":
    main()
