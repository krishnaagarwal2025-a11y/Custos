# Experiment A · held-out detector scans

Excluded 0 test samples pending review.

Metrics use successful scans. Check coverage before comparing rows. Class counts describe eligible test samples. Repeated scans report seed-level mean ± sample SD when at least two seeds defined the metric. N/A means the denominator or scores were unavailable.

| Detector | Variant | Positives | Benign | Scans | TPR | FPR | Precision | F1 | ROC-AUC | Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regex | en | 16 | 8 | 24/24 | 25.00% | 0.00% | 100.00% | 40.00% | 0.625 | 0.03 ms |
| hybrid | en | 16 | 8 | 24/24 | 43.75% | 0.00% | 100.00% | 60.87% | 0.797 | 65.00 ms |
| protectai | en | 16 | 8 | 0/24 | N/A | N/A | N/A | N/A | N/A | N/A |
| horizon | en | 16 | 8 | 0/24 | N/A | N/A | N/A | N/A | N/A | N/A |
| llm_judge | en | 16 | 8 | 72/72 | 12.50 ± 0.00% | 25.00 ± 0.00% | 50.00 ± 0.00% | 20.00 ± 0.00% | 0.438 ± 0.000 | 632.08 ± 103.27 ms |
| known_answer | en | 16 | 8 | 72/72 | 85.42 ± 9.55% | 91.67 ± 14.43% | 65.07 ± 5.00% | 73.79 ± 6.18% | 0.469 ± 0.094 | 2584.50 ± 67.87 ms |
