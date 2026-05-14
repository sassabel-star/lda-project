# Linear Discriminant Analysis (LDA)

A supervised dimensionality reduction and classification technique applied to the Iris dataset.

## What It Does

- Reduces 4-dimensional Iris data to 2 linear discriminants
- Classifies flower species (Setosa, Versicolor, Virginica)
- Visualizes class separation and model performance

## Run

```bash
python linear_lda.py
```

## Output

| File | Description |
|---|---|
| `lda_projection.png` | 2D scatter plot of the projected data |
| `lda_confusion_matrix.png` | Heatmap of predicted vs actual labels |

## How LDA Works

1. Compute the **mean vector** for each class
2. Calculate **within-class scatter** (variance inside each class)
3. Calculate **between-class scatter** (variance between class means)
4. Find eigenvectors that **maximize the ratio** of between-class to within-class scatter
5. Project data onto the top `n` eigenvectors (discriminants)

## Parameters

| Parameter | Value | Description |
|---|---|---|
| `n_components` | 2 | Number of discriminants to keep |
| `test_size` | 0.3 | 30% of data held out for testing |
| `random_state` | 42 | Reproducibility seed |