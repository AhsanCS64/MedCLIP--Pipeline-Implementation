# MedCLIP experiment report

## 1. Authors’ methodology

MedCLIP learns chest X-ray and clinical language representations from image and text pools that can be sampled independently. Clinical observations give semantically related images and text a shared training signal across studies. MedCLIP contrasts this with the one-positive-per-query labeling commonly used in paired CLIP training. The original study maps image labels and clinical text entities into a common clinical finding space. Its underlying contributions and original benchmarks are described in [Wang et al., EMNLP 2022](https://aclanthology.org/2022.emnlp-main.256/), particularly Sections 3.2–3.3 and 4.7.

The released ResNet variant uses **ResNet50** (stage depths 3, 4, 6, and 3) for images and **Bio_ClinicalBERT** for text. The text branch averages hidden states 1, 2, and the final layer across token positions and layers. Linear heads map 2,048-dimensional image features and 768-dimensional text features to a 512-dimensional shared space. Normalized embeddings yield cosine logits, scaled by a learned inverse temperature. The authors’ original classes and pretrained ResNet checkpoint were used here. A small compatibility loader bypassed the obsolete processor import, restored every learned tensor with strict key matching, and dropped the legacy deterministic BERT position-ID buffer that modern Transformers recreates.

### Symmetric soft-target loss

For a semantic score matrix S (images × texts), the image-to-text target distribution is softmax(S) across candidate texts per image. The text-to-image distribution is softmax(Sᵀ) across candidate images per text. The model applies the corresponding log-softmax to the scaled embedding logits. Cross-entropy is calculated in each direction and averaged. The existing training loop shuffles image indices and samples text prompts independently. A batch compares 64 images to 40 independently sampled prompts, eight prompts from each of the five findings. A shared finding increases the target weight for each relevant combination.

### Released code and paper equation

The released source at the recorded revision constructs S as **L_img @ L_text.T**. Equation 3 in the paper describes **Sᵢⱼ = (ℓᵢ · ℓⱼ) / (‖ℓᵢ‖₂ ‖ℓⱼ‖₂)**. The dot product is sensitive to label-vector magnitude. Cosine divides out that magnitude. Here, for image labels [1, 1, 0] and a one-hot text label [1, 0, 0], the dot product is **1** and the cosine is **1/√2 ≈ 0.707**. For one positive image label, a matching one-hot prompt receives **1** either way. A zero image-label vector gives a uniform image-to-text soft target under the released dot product. Cosine needs an explicit zero-norm convention. Both loss directions use the released implementation in this run. We verified the released source from the recorded Git commit and exercised the existing implementation with a single backward pass. There were zero optimizer steps in the audit.

## 2. Implementation and experiment audit

The original pretrained model was loaded and checked against the recorded SHA-256. Both encoders were effectively frozen through evaluation mode, cached detached features, and exclusion from the optimizer. The original notebook leaves their parameter `requires_grad` flags enabled, but the actual training graph has no path back through the cached features. The gradient audit confirmed nonzero norms of **0.028257**, **0.13617**, and **0.0084863** for the vision projection, text projection, and logit scale respectively. None of the **358** backbone parameter tensors received a gradient. An independent calculation of the two directional cross-entropies reproduced their symmetric mean.

### Data and labeling

- **ChestMNIST 64 × 64** derives from NIH ChestXray14 and provides weak, report-mined image labels. The deterministic subsets from the official arrays contain 2,048 training, 1,024 validation, and 2,500 test images. The training subset deliberately samples half its rows from images with a supported positive label. Validation and test were sampled uniformly within their official arrays. There were no exact pixel-hash collisions across the three sampled partitions. The archive lacks patient identifiers, so independent subject-level verification was unavailable.
- The class order was **Atelectasis, Cardiomegaly, Consolidation, Edema, Pleural Effusion**. Their ChestMNIST source columns are **0, 1, 8, 9, 2**. Column 2 is named *Effusion* in the source. “All five negative” refers only to these targets.
- During adaptation, the text pool consisted of the authors’ class prompts with one-hot finding labels, and the image pool used binary finding labels. The full paper setup uses UMLS-aligned clinical text and a 14-finding space.
- **Indiana University (IU)** paired radiographs and reports came from the MLforHealthcare mirror test partition. The original evaluation used 96 rows after exact report-string deduplication. IU inputs were used for pretrained retrieval and the two retrieval illustrations. The available mirror schema exposes report and image rows but no study IDs for grouping multiple views.

### Configuration

The original run used a Kaggle Tesla T4, a ResNet50 feature pass with FP16 autocast, FP32 projection and scoring, AdamW with learning rate 0.0001, 64 images per batch, and four epochs. Preprocessing uses grayscale and black square padding, bicubic resize to 224 × 224, and normalization with mean 0.5862785803043838 and standard deviation 0.27950088968644304. ChestMNIST images were upscaled before the standard pipeline. The exported Bio_ClinicalBERT tokenizer caps text at 77 tokens.

| Epoch | Training loss | Validation loss | Validation macro ROC-AUC |
|---:|---:|---:|---:|
| 1 | 3.91907 | 3.92227 | 0.77872 |
| 2 | 3.91019 | 3.92146 | 0.79912 |
| 3 | 3.90887 | 3.92046 | 0.80378 |
| 4 | 3.90809 | 3.92187 | 0.79638 |

Epoch **3** had the highest validation macro ROC-AUC (0.80378). The exported projection checkpoint is byte-identical to the original best checkpoint. Scoring validation with the reloaded delta reproduced the selected epoch’s macro ROC-AUC. The file contains the two projections and logit scale. The original base weights are required.

## 3. Experimental findings

### ChestMNIST classification

The pretrained variant ranks findings with mean cosine similarity across the 12 official class prompts per finding. The adapted variant uses the same class prompts after supervised projection fine-tuning. We verified that both variants were scored on the same official test indices and labels, and recomputed thresholds exclusively from the original validation scores (one F1-maximizing threshold per class and variant). All saved test metrics were independently recomputed. Macro metrics weight each of the five findings equally. Threshold-dependent pretrained metrics use validation calibration; AUROC and average precision use score rankings. The standalone zero-shot demonstration uses the base checkpoint and ranks classes without applying thresholds.

| Metric | Pretrained | Projection fine-tuned |
|---|---:|---:|
| Macro ROC-AUC | 0.3535 | 0.8081 |
| Macro average precision | 0.0470 | 0.2532 |
| Macro F1 | 0.1039 | 0.3025 |
| Macro precision | 0.0580 | 0.2326 |
| Macro recall | 0.5406 | 0.4572 |
| Exact-match accuracy | 0.0248 | 0.5900 |

Exact match requires all five binary predictions to agree on each image. In this subset, **1887 of 2,500** images were negative for all five target labels, so an always-negative predictor would obtain **75.48%** exact-match accuracy and zero positive-class macro F1. Of the fine-tuned model’s **1475** exact matches, **1337** were all-negative images and **138** included at least one positive target. Its macro F1 of 0.3025 averages positive-class F1 across findings. This explains why exact match and macro F1 tell different stories on this imbalanced subset. The fine-tuned model improved AUROC and average precision with a decrease in macro recall at the selected thresholds. The pretrained AUROC was below 0.5 on this subset, and the experiment does not isolate why.

[Per-class ROC-AUC, AP, precision, recall, F1 and confusion counts](../evaluation/per_class_metrics.csv) · [Training curves](../visualizations/training_curves.png) · [ROC curves](../visualizations/roc_curves.png) · [Precision–recall curves](../visualizations/precision_recall_curves.png) · [Confusion matrices](../visualizations/confusion_matrices.png)

### Prediction distributions

Counts of test images by number of positive findings. Predicted labels use the saved classwise validation thresholds.

| Source | 0 | 1 | 2 | 3 | 4 | 5 |
|---|---:|---:|---:|---:|---:|---:|
| Observed labels | 1,887 | 467 | 126 | 19 | 1 | 0 |
| Pretrained predictions | 4 | 16 | 803 | 1,187 | 458 | 32 |
| Fine-tuned predictions | 1,498 | 560 | 339 | 97 | 6 | 0 |

[Per-class positive rates, thresholds, and score quantiles](../evaluation/prediction_distributions.csv) · [Cardinality counts](../evaluation/prediction_distributions.json)

### Indiana University exact-pair retrieval

| Direction | Recall@1 | Recall@5 | Recall@10 |
|---|---:|---:|---:|
| Image to report | 0.00% | 4.17% | 8.33% |
| Report to image | 1.04% | 3.12% | 8.33% |
| Uniform random ranking | 1.04% | 5.21% | 10.42% |

A hit means the paired row was within the top K. The paper instead matched CheXpert-5x200 images to MIMIC-CXR sentences by shared clinical finding and reported Precision@K. Several different reports can be clinically relevant to the same image. The near-random exact-pair scores here are a limited result for this test subset and protocol. They cannot be compared numerically with the paper’s shared-finding scores.

### Shared-finding retrieval and random-ranking baseline

Of the original 96 Indiana University retrieval rows, 84 linked uniquely to Open-i reports by exact matching of normalized Findings and Impression. Twelve ambiguous links were excluded. A candidate counted as relevant when it shared at least one of the five curated findings. All candidates from the query study were excluded. This left 18 evaluable queries per direction with at least one relevant candidate.

The baseline independently permuted each query’s original candidate pool in 10,000 repetitions using seed 20261127. Each repetition used the same relevance labels and macro averaging as MedCLIP. The table reports the random mean ± sample standard deviation across repetitions. The simulated means were checked against analytic expectations.

| Metric (%) | MedCLIP image → report | Random image → report | MedCLIP report → image | Random report → image |
|---|---:|---:|---:|---:|
| mAP | 12.12 | 14.81 ± 1.49 | 7.55 | 14.83 ± 1.50 |
| P@1 | 22.22 | 10.45 ± 7.16 | 0.00 | 10.47 ± 7.12 |
| P@5 | 5.56 | 10.44 ± 3.14 | 0.00 | 10.45 ± 3.12 |
| P@10 | 3.89 | 10.44 ± 2.14 | 1.11 | 10.47 ± 2.14 |
| R@1 | 4.17 | 1.21 ± 0.91 | 0.00 | 1.21 ± 0.90 |
| R@5 | 5.56 | 6.03 ± 1.99 | 0.00 | 6.04 ± 1.99 |
| R@10 | 6.94 | 12.05 ± 2.70 | 2.08 | 12.08 ± 2.72 |

[Retrieval comparison plot](../visualizations/retrieval_random_comparison.png) · [Baseline metrics and reproducibility settings](../../MedCLIP_Random_Baseline/random_ranking_baseline.json) · [Study links and relevance audit](../../MedCLIP_Evaluation/shared_finding_retrieval_queries.json)

MedCLIP exceeded the random mean for image-to-report Precision@1 and Recall@1. Image-to-report mAP and all measured report-to-image metrics were below their random means. The mAP comparison was 12.12% versus 14.81% for image-to-report and 7.55% versus 14.83% for report-to-image. These comparisons describe the evaluated sample. The error bars quantify random-ranking variability with those queries held fixed.

Open-i’s manual tags describe report findings at the study level. A tagged finding may be invisible in an individual view. Sparse labels, absent consolidation tags in the linked subset, and the 18-query sample limit the clinical conclusions. Shared-tag relevance also omits information such as laterality and severity. These results characterize a small retrieval benchmark and cannot establish clinical retrieval performance or reproduce the paper’s CheXpert–MIMIC Precision@K benchmark.

### Qualitative demonstrations

1. **Image to text.** One IU radiograph was ranked against six real IU reports. The observed ranks, cosine scores, and known pairing are in [demonstrations.json](../evaluation/demonstrations.json). The [image-to-text figure](../visualizations/image_text_examples.png) displays the query and report excerpts.
2. **Text to image.** One IU report ranked 96 radiographs. The [retrieval figure](../visualizations/retrieval_examples.png) shows the top five, and the JSON includes the full query and top ten. The pairing flag indicates the source row, independently of any other possible clinically relevant matches.
3. **Zero-shot classification.** The pretrained model ranked the five study findings for one held-out ChestMNIST image. The [zero-shot figure](../visualizations/zero_shot_example.png) marks its recorded positive labels. This example was selected because it has two supported positives. The pretrained model ranked Consolidation first and placed the two recorded positives, Atelectasis and Cardiomegaly, fourth and fifth. The classification table contains the aggregate metrics.

## 4. Reproducibility

The final notebook cells reused existing checkpoints, dataset splits, cached inference, and original test predictions. Independent subprocess verification loaded the published base checkpoint and exported tokenizer/BERT config, ran the three exported inference functions, and reproduced their notebook reference ranks. Applying the exported delta also reproduced the original adapted example scores. The standalone zero-shot numerical comparison allows a small FP32 versus FP16-backbone difference. See [verification.json](../evaluation/verification.json) for measured errors.

Use Python 3.11 or later and install the matching PyTorch/torchvision pair from the [official PyTorch installer](https://pytorch.org/get-started/locally/) for your GPU or CPU. `requirements.txt` lists the remaining inference dependencies, and `configs/environment.json` records exact Kaggle package versions.

```bash
python -m pip install -r requirements.txt
git clone https://github.com/RyanWangZf/MedCLIP.git upstream-medclip
git -C upstream-medclip checkout --detach 9c3396f20d5d54e4fae241b8cb06ca45848e98c9
curl -fL https://storage.googleapis.com/pytrial/medclip-pretrained.zip -o medclip-pretrained.zip
python -m zipfile -e medclip-pretrained.zip base-weights
```

Find the extracted `pytorch_model.bin` under `base-weights` and replace `PATH_TO_BASE_WEIGHTS` below. The CLI checks the SHA-256 recorded in `configs/model_config.json`. All image arguments are local paths. The CLI selects CUDA when available and accepts `--device cpu`.

```bash
python inference/image_to_text.py --source upstream-medclip --checkpoint PATH_TO_BASE_WEIGHTS xray.png --description "Bibasilar atelectasis" --description "Small pleural effusion"
python inference/text_to_image.py --source upstream-medclip --checkpoint PATH_TO_BASE_WEIGHTS xray_a.png xray_b.png --description "Small left pleural effusion" --top-k 2
python inference/zero_shot.py --source upstream-medclip --checkpoint PATH_TO_BASE_WEIGHTS xray.png
```

Use `--fine-tuned` with either retrieval CLI to apply the exported epoch-3 checkpoint. The reported IU retrieval uses the pretrained branch. Use `--chestmnist-thumbnail` in the zero-shot CLI when using an original 64 × 64 ChestMNIST thumbnail. `evaluation/test_predictions.npz`, `evaluation/validation_predictions.npz`, and `configs/split_indices.npz` preserve the scores, labels and original array positions for the audited metric calculations.

## 5. Limitations and conclusions

The experiment verified the authors’ original architecture and checkpoint, demonstrated their released semantic matching mechanism, and measured projection adaptation on a small weakly labeled benchmark with author-written prompts. The study did not estimate the separate effect of semantic matching against another objective. The low-resolution ChestMNIST samples and the available IU rows differ from the paper’s training and benchmarking populations. Results use one seed and one selected checkpoint. The low IU retrieval scores and the limitations of exact-match accuracy should be considered when interpreting the classification gain. This is a verified downstream implementation and evaluation of MedCLIP. The full pretraining study and its benchmark protocol were outside the scope of this run.

## Sources

- [MedCLIP paper](https://aclanthology.org/2022.emnlp-main.256/)
- [Authors’ MedCLIP source and documentation](https://github.com/RyanWangZf/MedCLIP)
- [Authors’ released loss at the audited revision](https://github.com/RyanWangZf/MedCLIP/blob/9c3396f20d5d54e4fae241b8cb06ca45848e98c9/medclip/losses.py)
- [MedMNIST+ archive](https://zenodo.org/records/10519652) and [ChestMNIST label metadata](https://github.com/MedMNIST/MedMNIST/blob/main/medmnist/info.py)
- [Indiana University Chest X-ray Collection mirror used for this run](https://huggingface.co/datasets/MLforHealthcare/Indiana_University_Chest_X-ray_Collection)
- [Awesome CLIP in Medical Imaging](https://github.com/zhaozh10/Awesome-CLIP-in-Medical-Imaging)
