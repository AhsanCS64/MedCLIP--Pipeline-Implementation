# MedCLIP random-ranking baseline

This check uses the same 84 linked rows and the same 18 eligible queries per direction as the [shared-finding evaluation](../MedCLIP_Evaluation/MEDCLIP_EVALUATION_ADDENDUM.md). Each query excludes candidates from its own study. Each of 10,000 replicates ranks every eligible query’s candidate pool uniformly at random and averages metrics over queries. SD is the sample standard deviation across replicate-level macro averages. The analytic expectations check the simulation. Scores and checkpoints are reused.

| Direction | Metric | MedCLIP | Random mean ± SD | Exact random expectation |
|---|---|---:|---:|---:|
| image to report | mAP | 12.12% | 14.81% ± 1.49% | 14.81% |
| image to report | P@1 | 22.22% | 10.45% ± 7.16% | 10.44% |
| image to report | P@5 | 5.56% | 10.44% ± 3.14% | 10.44% |
| image to report | P@10 | 3.89% | 10.44% ± 2.14% | 10.44% |
| image to report | R@1 | 4.17% | 1.21% ± 0.91% | 1.20% |
| image to report | R@5 | 5.56% | 6.03% ± 1.99% | 6.02% |
| image to report | R@10 | 6.94% | 12.05% ± 2.70% | 12.05% |
| report to image | mAP | 7.55% | 14.83% ± 1.50% | 14.81% |
| report to image | P@1 | 0.00% | 10.47% ± 7.12% | 10.44% |
| report to image | P@5 | 0.00% | 10.45% ± 3.12% | 10.44% |
| report to image | P@10 | 1.11% | 10.47% ± 2.14% | 10.44% |
| report to image | R@1 | 0.00% | 1.21% ± 0.90% | 1.20% |
| report to image | R@5 | 0.00% | 6.04% ± 1.99% | 6.02% |
| report to image | R@10 | 2.08% | 12.08% ± 2.72% | 12.05% |
