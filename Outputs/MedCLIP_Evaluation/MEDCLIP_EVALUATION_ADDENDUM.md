# MedCLIP evaluation addendum

The [original experiment report](../MedCLIP_Final/documentation/MEDCLIP_EXPERIMENT_REPORT.md) records the training, validation-calibrated classification, and exact-pair retrieval experiments. This addendum evaluates the saved checkpoints and rankings with threshold-free classification and study-level retrieval relevance. It uses the existing results without training.

## Threshold-free ChestMNIST classification

All 2,500 images in the original held-out subset were evaluated. The official ChestMNIST test partition has 22,433 images. The score for each of five findings is mean cosine similarity to its 12 fixed author-written prompts. Both variants use the same images and prompts. The pretrained row is zero-shot. The adapted row uses the projection heads learned from ChestMNIST training labels. AUROC and average precision are calculated from the rankings. Those ranking metrics also appeared in the original evaluation and are reported here independently of validation thresholds.

| Finding | Positive labels | Pretrained ROC-AUC | Adapted ROC-AUC | Pretrained AP | Adapted AP |
|---|---:|---:|---:|---:|---:|
| Atelectasis | 270 | 0.4085 | 0.7434 | 0.0868 | 0.2947 |
| Cardiomegaly | 58 | 0.3411 | 0.8676 | 0.0162 | 0.2661 |
| Consolidation | 98 | 0.4783 | 0.7518 | 0.0415 | 0.1002 |
| Edema | 48 | 0.3313 | 0.8231 | 0.0154 | 0.1002 |
| Pleural Effusion | 306 | 0.2083 | 0.8549 | 0.0753 | 0.5049 |
| Macro | | 0.3535 | 0.8081 | 0.0470 | 0.2532 |

[Download the numeric classification results](threshold_free_classification.csv)

## Shared-finding retrieval on Indiana University

The base model's original scores were reused. Of 96 mirror rows, **84** had a unique report match by token-normalized Findings and Impression. **12** were ambiguous and **0** unmatched. Only uniquely linked rows entered the candidate pool. The [original collection publication](https://pubmed.ncbi.nlm.nih.gov/26133894/) describes manual coding of the report findings. We used the MeSH field from a [pinned mirror](https://huggingface.co/datasets/ykumards/open-i/tree/790f3151f867653cd90371e28cbca2f131dea8f2).

A candidate was relevant if its study shared at least one of the five target findings with the query. We excluded every candidate from the query study and scored only queries with at least one remaining relevant study. Manual annotations apply to the report and study. They serve as a proxy for the corresponding image views. A report finding need not be visible on every associated view. Consequently, this experiment measures retrieval by documented study findings. The earlier exact-pair benchmark uses a different definition of relevance and a different candidate pool.

| Finding | Linked rows with the manual tag |
|---|---:|
| Atelectasis | 5 |
| Cardiomegaly | 11 |
| Consolidation | 0 |
| Edema | 2 |
| Pleural Effusion | 6 |

| Direction | Queries | P@1 | P@5 | P@10 | R@1 | R@5 | R@10 | mAP | Random expected P@K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Image to report | 18 | 22.22% | 5.56% | 3.89% | 4.17% | 5.56% | 6.94% | 12.12% | 10.44% |
| Report to image | 18 | 0.00% | 0.00% | 1.11% | 0.00% | 0.00% | 2.08% | 7.55% | 10.44% |

Recall@K is the fraction of all relevant candidates found by rank K, averaged over eligible queries. The results JSON also gives the fraction of queries with at least one hit. The small, annotation-linked subset and uneven label coverage limit generalization.

[Aggregate results](shared_finding_retrieval.json) · [Study links and per-query results](shared_finding_retrieval_queries.json)
