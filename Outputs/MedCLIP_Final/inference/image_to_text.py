"""Rank candidate clinical descriptions for one chest radiograph."""
import torch
import torch.nn.functional as F
from PIL import Image

from cli_common import emit, load_from_args, parser
from medclip_inference import image_tensor, tokenize

@torch.inference_mode()
def rank_descriptions(image, descriptions, model, tokenizer, independent_text=True):
    descriptions = list(descriptions)
    if not descriptions:
        raise ValueError("Supply at least one candidate description.")
    device = next(model.parameters()).device
    pixels = image_tensor(image).unsqueeze(0).to(device)
    v = F.normalize(model.vision_model(pixels), dim=-1)
    groups = ([text] for text in descriptions) if independent_text else (descriptions,)
    vectors = []
    for group in groups:
        tokens = tokenize(tokenizer, group).to(device)
        vectors.append(F.normalize(model.text_model(tokens.input_ids, tokens.attention_mask), dim=-1))
    values = (v @ torch.cat(vectors).T).flatten().cpu().tolist()
    order = sorted(range(len(values)), key=values.__getitem__, reverse=True)
    return [{"rank": rank, "index": idx, "description": descriptions[idx], "cosine": values[idx]} for rank, idx in enumerate(order, 1)]

def main():
    p = parser(__doc__)
    p.add_argument("image")
    p.add_argument("--description", action="append", required=True)
    p.add_argument("--joint-tokenization", action="store_true", help="Use the same jointly padded text batch as the original repository example.")
    args = p.parse_args()
    model, tokenizer = load_from_args(args)
    with Image.open(args.image) as image:
        emit(rank_descriptions(image, args.description, model, tokenizer, independent_text=not args.joint_tokenization))

if __name__ == "__main__":
    main()
