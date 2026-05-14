# LDA Project: Linear Discriminant Analysis & Latent Dirichlet Allocation

> Two powerful machine learning techniques that share an acronym but solve very different problems.

---

## Table of Contents

- [Overview](#overview)
- [Project Structure](#project-structure)
- [Techniques](#techniques)
  - [Linear Discriminant Analysis](#1-linear-discriminant-analysis-supervised)
  - [Latent Dirichlet Allocation](#2-latent-dirichlet-allocation-unsupervised)
- [Getting Started](#getting-started)
- [Results](#results)
- [Key Differences](#key-differences)
- [References](#references)

---

## Overview

This repository demonstrates two machine learning methods both abbreviated as **LDA**:

| Method | Type | Task |
|---|---|---|
| **Linear Discriminant Analysis** | Supervised | Classification & Dimensionality Reduction |
| **Latent Dirichlet Allocation** | Unsupervised | Topic Modeling on Text |

---

## Project Structure

```
lda-project/
│
├── linear_lda/
│   ├── linear_lda.py        # Classification + 2D projection on Iris dataset
│   └── README.md            # Module-level docs
│
├── topic_lda/
│   ├── topic_lda.py         # Topic modeling on 20 Newsgroups dataset
│   └── README.md            # Module-level docs
│
├── requirements.txt
└── README.md                ← You are here
```

---

## Techniques

### 1. Linear Discriminant Analysis (Supervised)

**What it does:**
Finds a linear combination of features that maximally separates two or more classes. It can be used for both **classification** and **dimensionality reduction**.

**How it works:**
1. Computes the mean of each class
2. Calculates within-class and between-class scatter matrices
3. Finds the axes (linear discriminants) that maximize class separation
4. Projects data onto those axes

**Dataset used:** [Iris Dataset](https://scikit-learn.org/stable/auto_examples/datasets/plot_iris_dataset.html) (150 samples, 4 features, 3 classes)

**Run it:**
```bash
python linear_lda/linear_lda.py
```

**Expected output:**
- Classification report (precision, recall, F1-score)
- Confusion matrix heatmap → saved as `lda_confusion_matrix.png`
- 2D projection plot → saved as `lda_projection.png`

---

### 2. Latent Dirichlet Allocation (Unsupervised)

**What it does:**
A probabilistic generative model that discovers hidden **topics** in a collection of text documents. Each document is represented as a mixture of topics, and each topic is a distribution over words.

**How it works:**
1. Represents each document as a bag of words
2. Assumes documents are generated from a mixture of hidden topics
3. Iteratively estimates topic-word and document-topic distributions
4. Outputs the most probable words per topic

**Dataset used:** [20 Newsgroups](https://scikit-learn.org/stable/datasets/real_world.html#the-20-newsgroups-text-dataset) (subset: `sci.space`, `rec.sport.hockey`, `talk.politics.guns`)

**Run it:**
```bash
python topic_lda/topic_lda.py
```

**Expected output:**
- Top 10 words per discovered topic printed to console
- Topic distribution bar chart per document → saved as `topic_distribution.png`

---

## Getting Started

### Prerequisites

- Python 3.8+
- pip

### Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-username/lda-project.git
cd lda-project

# 2. (Optional) Create a virtual environment
python -m venv venv
source venv/bin/activate        # On Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

### Dependencies (`requirements.txt`)

```
scikit-learn
matplotlib
seaborn
numpy
```

---

## Results

### Linear Discriminant Analysis — 2D Projection

The Iris dataset projected onto 2 linear discriminants clearly separates the three flower classes, demonstrating LDA's power as a dimensionality reduction tool.

> 📊 Output: `linear_lda/lda_projection.png`, `linear_lda/lda_confusion_matrix.png`

### Latent Dirichlet Allocation — Discovered Topics

With 3 topics on the newsgroups subset, the model recovers coherent themes. Example output:

```
Topic #0: space nasa orbit shuttle launch satellite moon mission earth probe
Topic #1: gun guns firearms weapon crime law amendment rights police federal
Topic #2: hockey game team players season league nhl score play win
```

> 📊 Output: `topic_lda/topic_distribution.png`

---

## Key Differences

| | Linear Discriminant Analysis | Latent Dirichlet Allocation |
|---|---|---|
| **Type** | Supervised | Unsupervised |
| **Input** | Labeled numerical features | Raw text documents |
| **Output** | Class labels + reduced dimensions | Topic-word distributions |
| **Goal** | Maximize class separability | Discover hidden topics |
| **sklearn module** | `discriminant_analysis` | `decomposition` |
| **Requires labels?** | ✅ Yes | ❌ No |

---

## References

- Scikit-learn: [LinearDiscriminantAnalysis](https://scikit-learn.org/stable/modules/generated/sklearn.discriminant_analysis.LinearDiscriminantAnalysis.html)
- Scikit-learn: [LatentDirichletAllocation](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.LatentDirichletAllocation.html)
- Blei, D. M., Ng, A. Y., & Jordan, M. I. (2003). *Latent Dirichlet Allocation*. Journal of Machine Learning Research.
- Fisher, R. A. (1936). *The use of multiple measurements in taxonomic problems*.

---

*Built with Python & scikit-learn*