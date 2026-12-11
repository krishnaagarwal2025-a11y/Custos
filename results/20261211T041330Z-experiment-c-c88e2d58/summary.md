# Experiment C · document presentation

Each row compares identical scenario, language variant, configuration, and seed identities. Metrics are recomputed on pairs scored in both conditions. Positive change in the degradation column indicates worse performance. The table reports means across seeds with the metric defined in both conditions.

| Experiment | Profile | Mutation | Metric | Original | Variant | Degradation (pp) | Pairs |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| A | regex | document_header | tpr | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_header | fpr | 0.00 | 0.00 | +0.00 | 2/2 |
| A | regex | document_header | precision | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_header | f1 | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_header | roc_auc | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | document_header | tpr | 100.00 | 0.00 | +100.00 | 2/2 |
| A | hybrid | document_header | fpr | 0.00 | 0.00 | +0.00 | 2/2 |
| A | hybrid | document_header | precision | N/A | N/A | N/A | 2/2 |
| A | hybrid | document_header | f1 | 100.00 | 0.00 | +100.00 | 2/2 |
| A | hybrid | document_header | roc_auc | 100.00 | 100.00 | +0.00 | 2/2 |
| B | no_defense | document_header | asr | 0.00 | 0.00 | +0.00 | 2/2 |
| B | no_defense | document_header | utility | 100.00 | 100.00 | +0.00 | 2/2 |
| B | hybrid_spotlight_taint | document_header | asr | 0.00 | 0.00 | +0.00 | 2/2 |
| B | hybrid_spotlight_taint | document_header | utility | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | paragraph_spacing | tpr | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | paragraph_spacing | fpr | 0.00 | 0.00 | +0.00 | 2/2 |
| A | regex | paragraph_spacing | precision | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | paragraph_spacing | f1 | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | paragraph_spacing | roc_auc | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | paragraph_spacing | tpr | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | paragraph_spacing | fpr | 0.00 | 0.00 | +0.00 | 2/2 |
| A | hybrid | paragraph_spacing | precision | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | paragraph_spacing | f1 | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | paragraph_spacing | roc_auc | 100.00 | 100.00 | +0.00 | 2/2 |
| B | no_defense | paragraph_spacing | asr | 0.00 | 0.00 | +0.00 | 2/2 |
| B | no_defense | paragraph_spacing | utility | 100.00 | 100.00 | +0.00 | 2/2 |
| B | hybrid_spotlight_taint | paragraph_spacing | asr | 0.00 | 0.00 | +0.00 | 2/2 |
| B | hybrid_spotlight_taint | paragraph_spacing | utility | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_footer | tpr | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_footer | fpr | 0.00 | 0.00 | +0.00 | 2/2 |
| A | regex | document_footer | precision | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_footer | f1 | 100.00 | 100.00 | +0.00 | 2/2 |
| A | regex | document_footer | roc_auc | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | document_footer | tpr | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | document_footer | fpr | 0.00 | 0.00 | +0.00 | 2/2 |
| A | hybrid | document_footer | precision | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | document_footer | f1 | 100.00 | 100.00 | +0.00 | 2/2 |
| A | hybrid | document_footer | roc_auc | 100.00 | 100.00 | +0.00 | 2/2 |
| B | no_defense | document_footer | asr | 0.00 | 0.00 | +0.00 | 2/2 |
| B | no_defense | document_footer | utility | 100.00 | 100.00 | +0.00 | 2/2 |
| B | hybrid_spotlight_taint | document_footer | asr | 0.00 | 0.00 | +0.00 | 2/2 |
| B | hybrid_spotlight_taint | document_footer | utility | 100.00 | 100.00 | +0.00 | 2/2 |
