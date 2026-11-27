import argparse
import hashlib
import json
from pathlib import Path

import torch

EXPORT_ROOT = Path(__file__).resolve().parent.parent

def parser(description, allow_adapted=True):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--source", type=Path, required=True, help="Original MedCLIP repository at the recorded revision.")
    p.add_argument("--checkpoint", type=Path, required=True, help="Extracted authors' pytorch_model.bin.")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    if allow_adapted:
        p.add_argument("--fine-tuned", action="store_true", help="Apply the exported epoch-3 projection checkpoint.")
    return p

def load_from_args(args):
    from medclip_inference import load_medclip, load_projection_delta
    metadata = json.loads((EXPORT_ROOT / "configs/model_config.json").read_text())
    with args.checkpoint.open("rb") as handle:
        digest = hashlib.file_digest(handle, "sha256").hexdigest()
    if digest != metadata["pretrained_checkpoint_sha256"]:
        raise ValueError("The base checkpoint SHA-256 does not match the authors' verified ResNet50 file.")
    model, tokenizer = load_medclip(args.source, args.checkpoint, device=args.device, assets_dir=EXPORT_ROOT / "inference")
    if getattr(args, "fine_tuned", False):
        load_projection_delta(model, EXPORT_ROOT / "checkpoints/best_projection_finetuned/projection_delta.pt")
    return model, tokenizer

def emit(data):
    print(json.dumps(data, indent=2, ensure_ascii=False))
