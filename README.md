# Task 3 — Classical NLP Baseline and Embeddings

This project creates a deterministic 540-row labeled support-ticket dataset with account, billing, and technical categories. Text is lowercased, punctuation is removed, and whitespace tokenization is applied before fitting a TF-IDF + LogisticRegression pipeline. A stratified train/test split keeps class proportions stable.

The dataset is template-generated for a reproducible pipeline exercise, so its high held-out score should not be read as a real-world benchmark.

The script reports accuracy, macro F1, a confusion matrix, and the ten highest-weight TF-IDF features per class. It also loads `glove-wiki-gigaword-50`, prints nearest words and the `king - man + woman` analogy, then compares LogisticRegression on averaged GloVe sentence vectors with the TF-IDF features. A small standard-library loader reads the official compressed vectors, so Gensim does not need to build a wheel.

## Run

```bash
python -m pip install -r requirements.txt
python task3.py
```

The first run downloads and checksum-validates the pretrained 66 MB GloVe archive into a user cache; the model is not committed. The labeled CSV is included and is regenerated deterministically if removed. Metrics are written to `outputs/metrics.json`.

## Demonstrated run

The 540-row run produced TF-IDF accuracy/macro F1 of 1.000/1.000 and GloVe mean-vector accuracy/macro F1 of 1.000/1.000 on the fixed split. GloVe returned `queen` for `king - man + woman`; the metrics JSON records both confusion matrices.
