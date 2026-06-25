# kg-link-prediction-explainability

Link prediction on knowledge graphs with **GATv2 + DistMult**, and a study of
whether **GNN Explainer** edge importances agree with the model's own
**attention weights**. Developed as a Master's research project at the LISN Lab,
CentraleSupélec.

## Overview

A GATv2 encoder produces context-aware entity embeddings, a DistMult decoder
scores candidate triples, and the pipeline is evaluated on **UMLS** for both
link-prediction quality and the explainability of the model's confident
mistakes (false positives). The GATv2 encoder depth is ablated over **2, 3, and
4 hops** to study how the receptive-field size affects accuracy and the fidelity
of the explanations. The pipeline is designed to extend to larger graphs such as
FB15K-237 and DBpedia in future work.

## Repository structure

```
.
├── gatv2_umls_2hop        # UMLS, 2-layer GATv2 + DistMult (final model)
├── gatv2_umls_3hops       # UMLS, 3-layer GATv2 + DistMult
├── gatv2_umls_4hop        # UMLS, 4-layer GATv2 + DistMult
└── visualization_umls     # ROC, training curves, and FP comparison figures
```

The three hop scripts share an identical training and explainability pipeline
and differ only in the number of GATv2 message-passing layers, so the ablation
is controlled. Each script trains the model, evaluates link prediction, runs GNN
Explainer on the top false positives, and saves metrics and figures to a
`results/` folder.

## Method

- **Encoder:** GATv2 with multi-head dynamic attention. Inverse relations are
  added to the message-passing graph for bidirectional propagation (training
  only, to avoid leakage).
- **Decoder:** DistMult scoring of `(head, relation, tail)` triples.
- **Training:** binary cross-entropy with 1:50 negative sampling, Adam, batch
  normalisation, dropout, and early stopping on validation MRR.
- **Explainability:** GNN Explainer on the 20 most confident false positives,
  with edge masks compared against GATv2 attention via Spearman correlation.
- **Metrics:** MRR, MR, Hits@5/10/15, and AUC for link prediction; Fidelity+,
  Fidelity-, Sparsity, Stability, and Spearman rho for explainability.

## Requirements

Python 3.10+, with:

```
torch
torch-geometric
pykeen
scikit-learn
scipy
pandas
matplotlib
numpy
```

## Running

Each script runs on a single GPU (NVIDIA Tesla V100 used for the reported
results, on the Ruche HPC cluster):

```bash
python gatv2_umls_2hop        # then gatv2_umls_3hops / gatv2_umls_4hop
python visualization_umls     # generates figures from the trained model
```

Each run writes metrics, the trained checkpoint, and figures to `./results/`.
Move or rename this folder between hop runs so the results are not overwritten
(e.g. `results_umls_3hop/`).

## Key results (UMLS)

| Metric  | 2-hop  | 3-hop  | 4-hop  |
|---------|--------|--------|--------|
| MRR     | 0.7784 | 0.7336 | 0.6827 |
| Hits@10 | 0.8986 | 0.9062 | 0.8623 |
| AUC     | 0.9774 | 0.9754 | 0.9614 |

The 2-hop encoder is strongest overall; deeper encoders degrade both accuracy
and explanation fidelity, consistent with over-smoothing on a small graph. GNN
Explainer and GATv2 attention identify substantially different edges as
important, indicating that attention should not be read directly as explanation.

## Author

Duddakunta Sri Sanjana Reddy 
