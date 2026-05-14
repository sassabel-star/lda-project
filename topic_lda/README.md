# Latent Dirichlet Allocation (LDA)

An unsupervised probabilistic topic model applied to the 20 Newsgroups text dataset.

## What It Does

- Discovers hidden topics in a collection of news articles
- Represents each document as a mixture of topics
- Identifies the most representative words per topic

## Run

```bash
python topic_lda.py
```

## Output

| Output | Description |
|---|---|
| Console | Top 10 words for each discovered topic |
| `topic_distribution.png` | Bar chart of topic proportions per document |

## How LDA Works

1. Represent each document as a **bag of words** (word counts)
2. Assume each document is a **mixture of K topics**
3. Assume each topic is a **distribution over vocabulary words**
4. Use **variational Bayes** to iteratively estimate:
   - Which topic generated each word token
   - The topic mixture for each document
5. Converge to stable topic-word and document-topic distributions

## Parameters

| Parameter | Value | Description |
|---|---|---|
| `n_components` | 3 | Number of topics to discover |
| `max_iter` | 10 | Maximum EM iterations |
| `max_features` | 1000 | Vocabulary size limit |
| `max_df` | 0.95 | Ignore words in >95% of docs |
| `min_df` | 2 | Ignore words in <2 docs |

## Dataset

**20 Newsgroups** subset — 3 categories:
- `sci.space`
- `rec.sport.hockey`
- `talk.politics.guns`