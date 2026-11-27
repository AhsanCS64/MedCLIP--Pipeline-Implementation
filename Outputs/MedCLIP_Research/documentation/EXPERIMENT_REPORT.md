# MedCLIP research experiment

## Background and architecture

MedCLIP extends image–text contrastive learning to medical data in which an image and a report need not originate from the same study. Ordinary CLIP assigns one positive match per paired example in its contrastive batch. MedCLIP uses clinically derived observation vectors for images and text to give semantically related examples a positive training signal across studies. The official code softmaxes the observation-vector dot products in each direction and computes symmetric cross-entropy against the image–text similarity logits.

This notebook uses the authors' MedCLIP ResNet50 with Bio_ClinicalBERT and the released projection heads. The text encoder averages hidden states from layers 1, 2, and the last layer across layers and tokens before projecting. Both branches map to 512 dimensions. The temperature scales cosine similarity during training.

## Data

- **ChestMNIST 64 × 64** from MedMNIST+ supplies frontal radiographs and text-mined NIH ChestXray14 labels. Five observations overlap the authors' competition prompt set. The run uses 2048 training, 1024 validation, and 2500 test images selected within the official splits. Half the training subset was deliberately sampled from images with at least one target label. Validation and test were sampled uniformly with a fixed seed. The recorded split indices reproduce this selection. ChestMNIST has no reports.
- **Indiana University Chest X-ray Collection** supplies paired image and radiology-report rows through the MLforHealthcare mirror. Retrieval uses 96 test rows. The first usable rows were selected deterministically, with identical normalized report text deduplicated. These rows were used only for pretrained retrieval. The selected row indices are recorded.
- **Authors' example radiograph** supplies the qualitative image-to-text demonstration using two descriptions adapted from the repository README. The comparison is a demonstration of scores without an annotated correctness target.

## Implementation and protocol

The notebook fetches the original code and ResNet checkpoint. The loader bypasses an obsolete Transformers processor import, constructs the original encoder classes, then loads every learned tensor with strict key matching. It discards the legacy deterministic BERT position-ID buffer when the installed Transformers version regenerates it internally. The inference wrapper preserves grayscale square padding, bicubic resize, MedCLIP normalization, and the 77-token limit. ChestMNIST thumbnails are upscaled to 224 × 224 before applying the wrapper so the small radiograph fills the encoder input.

The pretrained baseline averages each image's cosine similarity against each class's 12 official prompts. For a small unpaired adaptation experiment, the two backbone encoders were frozen. Image and prompt embeddings were cached before their respective projection heads. The authors' soft semantic matching loss was used with five binary image labels and one-hot labels on independently sampled official class prompts. This tests projection adaptation with weak labels and templates. It does not recreate the paper's use of independently collected clinical report sentences, richer medical observation vectors, or full-scale pretraining.

Training used AdamW with learning rate 0.0001, batch size 64, and 4 epochs. The epoch with the highest validation macro AUROC was 3. The visual feature pass took 13.8 seconds. Training and validation loop time was 0.88 seconds. Peak allocated CUDA memory during that loop was 604 MiB. Both variants used their own classwise F1-maximizing thresholds on validation; AUROC and average precision use raw test scores. The test subset was scored after model selection.

## ChestMNIST held-out results

| Model | Macro AUROC | Macro average precision | Macro F1 | Macro precision | Macro recall | Exact-match accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Pretrained | 0.3535 | 0.0470 | 0.1039 | 0.0580 | 0.5406 | 0.0248 |
| Projection fine-tuned | 0.8081 | 0.2532 | 0.3025 | 0.2326 | 0.4572 | 0.5900 |

Pretrained AUROC and average precision measure zero-shot class-prompt ranking. F1, precision, recall, and exact-match accuracy use validation-calibrated thresholds. Per-label results and support are in `results/metrics.json`. Accuracy uses exact matches across all five targets. Class imbalance makes it useful to read that accuracy alongside macro AUROC and average precision. The pretrained prompts ranked below random by macro AUROC on this subset. Projection adaptation substantially improved these scores. This run does not isolate the effects of low resolution, dataset shift, and prompt wording.

## Pretrained Indiana University retrieval

| Direction | R@1 | R@5 | R@10 |
|---|---:|---:|---:|
| Image to report | 0.00% | 4.17% | 8.33% |
| Report to image | 1.04% | 3.12% | 8.33% |
| Random ordering | 1.04% | 5.21% | 10.42% |

The retrieval metric counts the exact row match as relevant. Clinically similar reports from other rows may also describe a radiograph correctly. This small subset and its near-random exact-pair recall do not establish reliable study retrieval. Reports were limited to the first 77 tokens, and the mirror does not expose study IDs for grouping additional views.

## Qualitative outputs

- `visualizations/similarity_examples.png` shows both candidate text scores for the authors' example image.
- `visualizations/retrieval_examples.png` shows the three highest-ranked images for one real test report. The exact query and row identifiers are in `results/retrieval_example.json`.
- `visualizations/zero_shot_example.png` compares the five class-prompt scores for one held-out ChestMNIST image.
- `visualizations/loss_curves.png` gives the full adaptation loss history.

## Reproduction and limitations

Use the notebook's asset download and experiment cells on a Kaggle CUDA session. The source revision, archive URL and weight SHA-256, data hash, software versions, independent split indices, class prompts, and scores are exported. The checkpoint contains only the learned projection weights and logit scale from this experiment and requires the original pretrained checkpoint. The original 533 MB weight file is referenced in the configuration. A fresh model load with the exported tokenizer and BERT config, followed by the delta checkpoint, reproduced the in-session similarity scores.

Metrics are for a seeded subset, a single run, and low-resolution, weakly labeled radiographs. They cannot be directly compared with the paper's benchmark metrics. The results are for research evaluation. A larger patient-grouped analysis could use more independently collected, label-extracted text and multiple seeds, and retrieval could evaluate both study identity and finding-level relevance.

## References

- Wang et al., *MedCLIP: Contrastive Learning from Unpaired Medical Images and Text*, EMNLP 2022. https://aclanthology.org/2022.emnlp-main.256/
- Authors' code and checkpoint links. https://github.com/RyanWangZf/MedCLIP
- MedMNIST+ dataset record. https://zenodo.org/records/10519652
- Indiana University Chest X-ray Collection resource used for retrieval. https://huggingface.co/datasets/MLforHealthcare/Indiana_University_Chest_X-ray_Collection
- Medical imaging survey resource. https://github.com/zhaozh10/Awesome-CLIP-in-Medical-Imaging
