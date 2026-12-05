<div align="center">

# Scenty Constellation
### The Hidden Map of Perfume

*Every fragrance tells a story. Every shared note connects another star.*

<img src="background.jpeg" alt="Cinnamon, vanilla blossoms and driftwood — Scenty Constellation's visual identity" width="100%" />

![Python](https://img.shields.io/badge/Python-3.x-61031c?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-Web%20App-61031c?style=flat-square&logo=flask)
![Graph Mining](https://img.shields.io/badge/Graph%20Mining-NetworkX-B98955?style=flat-square)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-CatBoost-B98955?style=flat-square)
![Project](https://img.shields.io/badge/Project-Academic%20Research-78845C?style=flat-square)

**1,479 perfumes · 420 fragrance notes · 14 fragrance families · 15,361 graph relationships**

[Overview](#overview) · [Features](#features) · [Architecture](#architecture) · [Results](#experimental-results) · [Getting started](#getting-started) · [Report](#project-report)

</div>

---

## Overview

Scenty Constellation is an academic graph-mining and machine-learning project that explores the invisible relationships between perfumes. Instead of treating each fragrance as an isolated product, it represents perfumes as nodes in a weighted network, connected through their olfactory characteristics.

The project investigates a central question: **how closely do communities discovered from fragrance notes correspond to existing fragrance families?** It extends that analysis into a practical, explainable perfume discovery application that lets users explore related fragrances, inspect their connections and predict the family of a new combination of notes.

The system combines graph theory, feature engineering, unsupervised learning, supervised classification and personalized recommendation — all accessible through a lightweight local web interface.

## Features

| Module | What you can do |
| :--- | :--- |
| **Perfume Recommender** | Search by perfume name or brand, adjust the balance between direct similarity and graph proximity, and explore ranked matches with shared-note explanations. |
| **Constellation Explorer** | Explore perfume neighborhoods or communities, color nodes by family or community, zoom and pan, and inspect notes and weighted neighbors. |
| **Family Classifier** | Compose a fragrance using note autocomplete and receive a predicted family with model probabilities. |
| **Model Results** | Compare held-out NMI, AMI, ARI, accuracy and macro-F1 across the evaluated methods. |

The interface uses a warm cinnamon-inspired glassmorphism design, with responsive layouts, expandable recommendation details and links between the recommender and graph explorer. No frontend build tools or separate API server are required.

## Dataset

The project uses the public [Scento Perfume Dataset](https://github.com/Scento-com/perfume-dataset).

| Property | Value |
| :--- | ---: |
| Perfumes | 1,479 |
| Distinct fragrance notes | 420 |
| Reference fragrance families | 14 |
| Final weighted graph edges | 15,361 |
| Held-out test perfumes | 296 |

Each perfume is represented using its published notes and mapped ingredient categories. Names and brands are used for display rather than as classifier inputs. Reference family labels are used for supervised learning and evaluation, not for constructing the recommendation graph.

## Architecture

```mermaid
flowchart TD
    A[Scento perfume dataset] --> B[Cleaning and note normalization]
    B --> C[Feature engineering]
    C --> D[Hybrid similarity and kNN graph]
    C --> E[Inductive classifiers]
    D --> F[Community detection and graph learning]
    D --> G[Personalized PageRank]
    E --> H[Evaluation and model exports]
    F --> H
    G --> I[Flask application]
    D --> I
    H --> I
    I --> J[HTML / CSS / JavaScript interface]
    J --> K[Recommender]
    J --> L[Constellation]
    J --> M[Family classifier]
    J --> N[Model results]
```

The original graph study uses Neo4j and Graph Data Science (GDS) with a Jaccard-threshold network. The extended experiments use Python to investigate richer representations and alternative learning methods. The deployed application loads the final notebook exports directly; it does not retrain models at startup.

### Methods explored

| Area | Techniques |
| :--- | :--- |
| Feature engineering | Binary note vectors, TF-IDF, material-family features, note pairs, character n-grams, truncated SVD |
| Graph construction | Jaccard baseline, hybrid similarity, weighted k-nearest-neighbor graph |
| Community discovery | Louvain, Label Propagation, Leiden, K-means, spectral and agglomerative clustering |
| Supervised learning | Logistic regression, ExtraTrees, CatBoost, linear and RBF SVM |
| Graph learning | Label diffusion, GraphSAGE-style aggregation, GAT-style attention, supervised contrastive learning |
| Optimization | Optuna hyperparameter search, class weighting, soft voting, validation-optimized probability blending |

### How recommendations work

For query perfume `q` and candidate perfume `j`, the system combines direct hybrid similarity with normalized personalized PageRank:

$$
\operatorname{score}(q,j)=(1-w)S_{qj}+w\widehat{\pi}_{j}
$$

- `w` is the graph weight, configurable between 0 and 1 (default: 0.4).
- Personalized PageRank uses a restart probability of 0.15 (`alpha = 0.85`).
- The query perfume is excluded, and remaining PageRank values are normalized by their maximum.
- Shared notes are obtained by intersecting the two perfume note sets.

For example, the default blend uses 60% direct similarity and 40% network proximity. A score is a relative ranking signal, **not a probability that a user will like the perfume**.

### Family prediction

The deployed classifier is **CatBoost, depth 4**, selected using standalone inductive validation NMI. The Flask backend reuses the fitted note encoder, TF-IDF transformer and normalized material-family features saved during training. Unknown notes are ignored; an entirely unrecognized input is rejected.

Graph neural models and the mixed ensemble are experimental catalogue-based methods. They are not used to classify arbitrary new note combinations in the application.

## Experimental results

Results below come from the final internal held-out test of 296 perfumes. Identical note signatures were grouped during splitting to reduce leakage. The three task categories are shown separately because their evaluation protocols differ.

| Method | Task | NMI | AMI | ARI | Accuracy | Macro-F1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| Original Louvain | Clustering | 0.2431 | 0.0980 | 0.0511 | — | — |
| Original Label Propagation | Clustering | 0.2251 | 0.0200 | 0.0082 | — | — |
| **K-means + SVD** | Clustering | **0.4234** | **0.3512** | **0.2364** | — | — |
| **CatBoost depth 4** | Inductive | **0.6170** | **0.5815** | **0.5463** | **75.00%** | 0.5213 |
| Soft voting | Inductive | 0.6031 | 0.5649 | 0.5322 | 73.65% | 0.5145 |
| Rich logistic regression | Inductive | 0.5714 | 0.5262 | 0.5083 | 72.30% | **0.5735** |
| GraphSAGE | Transductive | 0.4738 | 0.4174 | 0.3923 | 64.19% | 0.4530 |
| GAT | Transductive | 0.4686 | 0.4104 | 0.3822 | 63.85% | 0.4652 |
| Final blend | Mixed | 0.6019 | 0.5635 | 0.5476 | 74.66% | 0.5301 |

Full results for all 18 methods: [`heldout_metrics.csv`](v3_results/heldout_metrics.csv).

<div align="center">
<img src="v3_results/heldout_metrics.png" alt="Held-out model evaluation chart" width="90%" />
</div>

### Key findings

- Latent K-means achieved stronger partition agreement than the threshold-graph baselines on the same evaluation subset.
- A relatively simple CatBoost model achieved the highest supervised NMI and accuracy, outperforming several more complex approaches.
- Rich logistic regression achieved the strongest macro-F1, highlighting the importance of evaluating minority families.
- The mixed ensemble achieved the highest ARI (0.5476), but did not outperform CatBoost on NMI or accuracy.
- NMI close to 1 was not achieved. The experiments demonstrate meaningful structure rather than perfect taxonomy recovery.

No recommendation accuracy is reported because the dataset contains no consumer relevance labels. Graph learning uses a transductive protocol with unlabeled test-node features; classification and clustering scores should not be interpreted as interchangeable measures of performance.

## Getting started

### Prerequisites

- Python (a compatible Python 3 environment)
- Git and Git LFS if model files are stored using LFS
- A web browser

Clone or download this repository, then open a terminal in its root directory. If using Git LFS, retrieve the actual model files:

```bash
git lfs install
git lfs pull
```

Create an isolated Python environment and install the dependencies.

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

**Windows (PowerShell)**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Start the application:

```bash
python app.py
```

Open **[http://127.0.0.1:5000](http://127.0.0.1:5000)** in your browser. Keep the terminal running. The included exports enable local inference without a GPU, Neo4j server or another training session.

If port 5000 is occupied, change the port in the final `app.run(...)` line of `app.py` to 5001. If model deserialization fails, match the training library versions (the exported scikit-learn models were trained with 1.6.1). Only load trusted model bundles.

## Repository structure

```text
Scenty_Constellation/
├── app.py                          # Flask backend and inference
├── index.html                      # Complete browser interface
├── background.jpeg                 # Application artwork
├── requirements.txt                # Python dependencies
├── README.md
├── Scenty_Constellation_Report.pdf   # Detailed academic report
└── v3_results/
    ├── perfumes.json               # Ordered perfume catalogue
    ├── similarity.npy              # Hybrid similarity matrix
    ├── recommendation_edges.csv    # Weighted graph relationships
    ├── recommendation_graph.npz     # Sparse graph export
    ├── trained_models.joblib        # Classifiers and fitted preprocessing
    ├── rich_models.joblib           # Additional experimental models
    ├── GraphSAGE.pt / GAT.pt        # Graph model checkpoints
    ├── graph_model_inputs.npz       # Graph model input tensors
    ├── heldout_metrics.csv         # Final evaluation scores
    ├── heldout_predictions.csv     # Selected blend predictions
    ├── heldout_metrics.png         # Model evaluation chart
    ├── confusion_matrix.png        # Selected blend confusion matrix
    └── ...                         # Validation and training histories
```

All exports must come from the same training run so that catalogue ordering, graph identifiers and feature preprocessing remain consistent.

## API reference

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| GET | `/api/catalog` | Perfumes, notes and communities |
| GET | `/api/recommend` | Ranked recommendations (`id`, `graph_weight`, `top_k`) |
| GET | `/api/graph` | Bounded neighborhood or community (`mode`, `id`, `limit`) |
| POST | `/api/predict-family` | Predict from a JSON object containing a `notes` array |
| GET | `/api/metrics` | Evaluation results |


## Limitations and future work

Published note lists do not capture ingredient concentrations, evaporation stages or individual perception. Rare families have limited training examples, and the evaluation is internal rather than an independent external benchmark. Future work could include larger datasets, repeated grouped evaluation, calibrated probabilities and user studies to measure actual recommendation relevance.

## Author

**Sara Bencheqroune** — Academic Data Mining / Graph Mining project.

Dataset credit: [Scento](https://github.com/Scento-com/perfume-dataset). The scientific references and algorithm credits are documented in the project report.

---

<div align="center">
<em>Discover fragrances through the connections they leave behind.</em>
</div>
