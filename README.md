# MedCLIP — Medical Vision-Language Learning

**An implementation and experimental study of MedCLIP, exploring semantic contrastive learning, medical image-text alignment, downstream classification, and cross-modal retrieval.**

<p align="center">
  <img src="https://img.shields.io/badge/Model-MedCLIP-8A2BE2?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Framework-PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Domain-Medical%20AI-159D91?style=for-the-badge" />
  <img src="https://img.shields.io/badge/Status-Completed-2E8B57?style=for-the-badge" />
</p>

## Overview

MedCLIP is a medical vision-language learning framework designed to address a fundamental limitation of conventional image-text contrastive learning: the requirement for directly paired images and text.

Unlike conventional CLIP training, which generally treats corresponding image-text pairs as positive matches, MedCLIP leverages shared clinical observations to establish semantic relationships between independently sampled medical images and text.

This repository contains an implementation and experimental investigation of the authors' released MedCLIP architecture and pretrained checkpoint, followed by projection-head fine-tuning and downstream evaluation.

The implementation explores:

- Medical image and clinical text representation learning.
- Semantic soft-target contrastive learning.
- Projection-head fine-tuning.
- Multilabel chest X-ray classification.
- Prompt-based zero-shot classification.
- Image-to-report and report-to-image retrieval.
- Independent inference and checkpoint verification.

**This work is a modified downstream implementation and experimental study, not an exact reproduction of the original MedCLIP paper.**

## Original Research and Implementation

| Resource | Reference |
|---|---|
| Original paper | [MedCLIP: Contrastive Learning from Unpaired Medical Images and Text](https://aclanthology.org/2022.emnlp-main.256/) |
| Official implementation | [RyanWangZf/MedCLIP](https://github.com/RyanWangZf/MedCLIP) |
| Source code revision | `9c3396f20d5d54e4fae241b8cb06ca45848e98c9` |
| Medical imaging datasets and methods | [Awesome-CLIP-in-Medical-Imaging](https://github.com/zhaozh10/Awesome-CLIP-in-Medical-Imaging) |

The implementation uses the authors' released MedCLIP ResNet50 architecture, Bio_ClinicalBERT text encoder, and pretrained checkpoint.

## Architecture

### Model Components

| Component | Implementation |
|---|---|
| Image encoder | ResNet50 |
| Text encoder | Bio_ClinicalBERT |
| Image projection | Trainable linear projection |
| Text projection | Trainable linear projection |
| Shared embedding dimension | 512 |
| Similarity function | Cosine similarity |
| Temperature | Learnable logit scale |
| Training objective | Symmetric soft-target contrastive loss |

### Training Strategy

The original pretrained image and text encoders were kept frozen during downstream adaptation.

Fine-tuning updated:

- Image projection head.
- Text projection head.
- Learnable logit scale (temperature).

The resulting experiment investigates whether adapting the shared embedding projections can improve medical image-text representations without updating the pretrained backbone weights.

### Semantic Contrastive Learning

MedCLIP uses clinical observation labels to construct soft semantic matching targets.

For a batch of independently sampled images and text descriptions:

1. Image and text representations are extracted independently.
2. Clinical observation vectors are compared to construct a semantic similarity matrix.
3. The similarity matrix is converted into soft targets using directional softmax operations.
4. Image-to-text and text-to-image contrastive objectives are calculated.
5. The two directional losses are combined into a symmetric objective.

This allows semantically related image-text combinations to contribute to the learning objective without requiring every image to have a directly corresponding report.

**Implementation detail:** The experiment follows the authors' released code, which constructs semantic targets using the dot product of clinical label vectors. The paper's Equation 3 describes cosine-normalized label similarity. This code-versus-paper discrepancy is documented in the experimental report.

## Datasets

### 1. ChestMNIST

Source: [MedMNIST](https://medmnist.com/)

Used for downstream multilabel classification and projection-head adaptation.

- 64 × 64 chest X-ray images.
- Five selected clinical findings.
- Training, validation and test subsets selected from their respective official partitions.
- Deliberately increased representation of images containing at least one target finding in the training subset.
- Validation and test subsets sampled uniformly using fixed indices.

ChestMNIST does not provide paired radiology reports. Therefore, independently sampled clinical prompts were used during contrastive adaptation.

### 2. Indiana University Chest X-ray Collection

Source: [Indiana University Chest X-ray Collection](https://openi.nlm.nih.gov/)

Used for image-report retrieval experiments.

The collection provides chest radiographs alongside associated radiology reports.

### 3. Open-i Metadata

Source: [Open-i Metadata Mirror](https://huggingface.co/datasets/ykumards/open-i/tree/790f3151f867653cd90371e28cbca2f131dea8f2)

Used to construct an additional clinical shared-finding retrieval evaluation.

Report annotations were linked using unique, token-normalized exact matches between Findings and Impression sections. Ambiguous matches were excluded.

## Experiments and Results

### Experiment 1 — Projection-Head Fine-Tuning

The original pretrained model was evaluated against the projection-fine-tuned model on the same held-out ChestMNIST test subset.

Best validation epoch: **3**

| Metric | Pretrained | Fine-tuned |
|---|---:|---:|
| Macro ROC-AUC | 0.3535 | **0.8081** |
| Macro Average Precision | 0.0470 | **0.2532** |
| Macro F1 | 0.1039 | **0.3025** |
| Macro Precision | 0.0580 | **0.2326** |
| Macro Recall | **0.5406** | 0.4572 |
| Exact-Match Accuracy | 0.0248 | **0.5900** |

The fine-tuned model showed substantial improvements in threshold-independent ranking metrics.

However, its exact-match accuracy remained below the 0.7548 always-negative baseline, reflecting the strong imbalance in the selected test subset.

### Experiment 2 — Per-Class Classification

Fine-tuned macro ROC-AUC across the five findings:

| Clinical Finding | Pretrained | Fine-tuned |
|---|---:|---:|
| Atelectasis | 0.4085 | **0.7434** |
| Cardiomegaly | 0.3411 | **0.8676** |
| Consolidation | 0.4783 | **0.7518** |
| Edema | 0.3313 | **0.8231** |
| Pleural Effusion | 0.2083 | **0.8549** |

All five findings showed improved ROC-AUC after projection-head adaptation.

### Experiment 3 — Prompt-Based Zero-Shot Classification

A fixed bank of 12 author-written clinical prompts per finding was used to calculate image-text cosine similarity.

The model ranked the five supported findings for an input chest X-ray.

This demonstrates the zero-shot inference pipeline, but the reported qualitative example is not an aggregate zero-shot benchmark.

The adapted model also uses projection heads trained with ChestMNIST labels, so its prompt-based evaluation should not be interpreted as strictly zero-shot adaptation.

### Experiment 4 — Image-Text Retrieval

Two retrieval directions were evaluated:

- Image-to-report retrieval.
- Report-to-image retrieval.

The initial Indiana University evaluation used 96 image-report rows and exact-pair Recall@K.

An additional shared-finding evaluation was constructed using Open-i report metadata.

#### Shared-Finding Retrieval Results

| Metric | Image → Report | Report → Image |
|---|---:|---:|
| mAP | 12.12% | 7.55% |
| Precision@1 | 22.22% | 0.00% |
| Precision@5 | 5.56% | 0.00% |
| Precision@10 | 3.89% | 1.11% |
| Recall@1 | 4.17% | 0.00% |
| Recall@5 | 5.56% | 0.00% |
| Recall@10 | 6.94% | 2.08% |

#### Random-Ranking Baseline

A random-ranking baseline was calculated using **10,000 permutations per query**, preserving the same candidate pools and evaluation protocol.

| Direction | Metric | MedCLIP | Random |
|---|---|---:|---:|
| Image → Report | mAP | 12.12% | 14.81% |
| Image → Report | P@1 | 22.22% | 10.44% |
| Image → Report | P@5 | 5.56% | 10.44% |
| Image → Report | P@10 | 3.89% | 10.44% |
| Report → Image | mAP | 7.55% | 14.81% |
| Report → Image | P@1 | 0.00% | 10.44% |
| Report → Image | P@5 | 0.00% | 10.44% |
| Report → Image | P@10 | 1.11% | 10.44% |

The retrieval experiment did not demonstrate overall improvement over random ranking.

Image-to-report retrieval showed a higher-than-random Precision@1, but its overall mAP remained below the random expectation.

These findings indicate that improvements in downstream classification discrimination do not necessarily translate into stronger clinical cross-modal retrieval.

**Evaluation limitation:** The shared-finding experiment contained only 18 eligible queries per direction. Report-derived annotations were used as proxies for image findings, rather than independently adjudicated image labels.

## Implementation Verification

Several audits were performed to establish that the implementation and exported inference pipeline behave as intended.

### Gradient and Freezing Audit

| Component | Gradient Norm |
|---|---:|
| Vision projection | 0.028257 |
| Text projection | 0.136170 |
| Learnable logit scale | 0.008486 |
| Frozen backbone parameters | 0 / 358 |

Both projection heads and the learnable logit scale received gradients. Neither pretrained encoder received gradients.

### Independent Inference Verification

The exported model was reloaded in a fresh Python subprocess.

Verification included:

- Notebook and standalone score comparison.
- Ranking-order comparison.
- Original pretrained checkpoint loading.
- Fine-tuned projection checkpoint reload.
- Image-to-text inference.
- Text-to-image inference.
- Zero-shot inference.

The exported inference pipeline reproduced the original notebook scores and rankings within numerical precision.

### Artifact Integrity

The final export underwent SHA-256 verification.

Final export:

- 39 SHA-256 entries.
- 15 report links.
- 5 verified figures.
- Final report and retrieval comparison checksums recorded.

The manifest contains file paths, file sizes and SHA-256 hashes.

## Repository Structure

```text
MedCLIP/
│
├── medclip.ipynb
│
├── MedCLIP_Final/
│   ├── checkpoints/
│   │   ├── pretrained/
│   │   └── best_projection_finetuned/
│   │
│   ├── inference/
│   │   ├── medclip_inference.py
│   │   ├── image_to_text.py
│   │   ├── text_to_image.py
│   │   └── zero_shot.py
│   │
│   ├── evaluation/
│   │   ├── metrics.json
│   │   ├── per_class_metrics.csv
│   │   ├── retrieval_metrics.json
│   │   └── evaluation_report.json
│   │
│   ├── visualizations/
│   │
│   ├── configs/
│   │
│   ├── documentation/
│   │   └── MEDCLIP_EXPERIMENT_REPORT.md
│   │
│   ├── requirements.txt
│   └── manifest.json
│
└── README.md
```

Additional evaluation outputs, including the shared-finding retrieval analysis and random-ranking baseline, are provided in the uploaded evaluation artifacts.

## Reproducibility and Inference

The notebook contains the complete implementation and experimental workflow.

The exported inference package contains the model configuration, tokenizer, preprocessing settings, pretrained checkpoint reference and fine-tuned projection checkpoint.

### Requirements

- Python
- PyTorch
- torchvision
- Transformers
- NumPy
- Pillow

Install the Python dependencies listed in `MedCLIP_Final/requirements.txt`.

PyTorch and torchvision should be installed separately using versions appropriate for the target CPU or CUDA environment.

The original pretrained backbone weights are referenced in the checkpoint source metadata. They must be obtained from the original authors' release if not already available locally.

For exact reproduction of the experimental workflow, use the Kaggle notebook and its recorded dataset selections and configuration.

## Limitations

The experiments have several limitations:

1. The work is not a full reproduction of the original MedCLIP paper.
2. ChestMNIST provides low-resolution images and no paired radiology reports.
3. The training subset deliberately oversamples images containing at least one positive target finding.
4. Patient-level overlap could not be independently verified.
5. The downstream experiment uses a single training seed.
6. The qualitative zero-shot demonstration is not a comprehensive benchmark.
7. Clinical retrieval was evaluated on a small candidate pool with limited eligible queries.
8. Report-derived finding annotations are imperfect proxies for image-level clinical ground truth.
9. The effect of replacing the released-code dot-product semantic targets with the paper-described cosine-normalized targets was not experimentally evaluated.

These limitations should be considered when interpreting the results and assessing generalization.

## Conclusion

This project demonstrates a working implementation of the original MedCLIP architecture and released semantic contrastive learning mechanism, followed by downstream projection-head adaptation and independent inference verification.

The experiments show substantial improvements in ChestMNIST classification ranking metrics after fine-tuning. However, the clinical retrieval evaluation did not establish performance above a random-ranking baseline overall.

The findings highlight an important distinction between learning discriminative representations for downstream classification and establishing robust clinical image-text alignment.

Beyond the numerical results, this implementation provided practical experience with medical vision-language architectures, semantic contrastive learning, clinical annotation, cross-modal retrieval, evaluation methodology and reproducible model deployment.

## Acknowledgements

This project builds upon the research and publicly released implementation by the original MedCLIP authors.

**Original paper:** Wang et al., *MedCLIP: Contrastive Learning from Unpaired Medical Images and Text*, EMNLP 2022.

All original model architecture, pretrained weights and research contributions are attributed to their respective authors.

---

<p align="center">
  <b>MedCLIP — Medical Vision-Language Learning</b><br/>
  Implementation · Experimentation · Evaluation · Reproducibility
</p>
