"""Task 3: TF-IDF baseline and pretrained GloVe sentence embeddings."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path

import numpy as np
from gensim import downloader as gensim_api
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ticket_dataset.csv"
LABELS = ["account", "billing", "technical"]


def clean_text(text: str) -> str:
    """Lowercase, replace punctuation with spaces, and normalize whitespace."""
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s]", " ", text.lower())).strip()


def generate_dataset(path: Path = DATA_PATH, examples_per_class: int = 180) -> None:
    """Create a deterministic, labeled short-ticket dataset if none is present."""
    if path.exists():
        return
    rng = random.Random(731)
    options = {
        "billing": {
            "templates": [
                "I was charged {amount} after the {payment} for {service}; please {action}.",
                "The {invoice} has a {problem} for {service}, and I need a {refund}.",
                "My {payment} failed for {service} but the {amount} still appears on the {invoice}.",
                "Please review the {charge} on my {service} and {action} the {payment}.",
            ],
            "amount": ["duplicate fee", "wrong amount", "extra charge", "late fee"],
            "payment": ["card payment", "bank payment", "monthly payment", "online payment"],
            "service": ["subscription", "mobile plan", "internet plan", "premium service"],
            "action": ["refund it", "check the charge", "correct the bill", "reverse the payment"],
            "invoice": ["invoice", "bill", "billing statement", "receipt"],
            "problem": ["incorrect charge", "unexpected fee", "wrong total", "duplicate payment"],
            "refund": ["refund", "credit", "billing review", "payment correction"],
            "charge": ["charge", "invoice total", "billing error", "payment amount"],
        },
        "technical": {
            "templates": [
                "The {app} {failure} when I open it on my {device}; please fix this {error}.",
                "I see a {error} while using {app} on my {device} after the {update}.",
                "{app} will not {action} and the {network} connection keeps {failure}.",
                "There is a {error} in the {feature} and the {app} stopped responding.",
            ],
            "app": ["mobile app", "desktop app", "website", "dashboard"],
            "failure": ["crashes", "freezes", "fails to load", "keeps restarting"],
            "device": ["laptop", "phone", "tablet", "computer"],
            "error": ["server error", "technical issue", "loading error", "system bug"],
            "update": ["software update", "latest update", "system upgrade", "new release"],
            "action": ["connect", "sync", "start", "open"],
            "network": ["wifi", "network", "internet", "server"],
            "feature": ["search feature", "settings page", "upload tool", "login screen"],
        },
        "account": {
            "templates": [
                "I cannot {login} to my {account} because my {credential} was {cause}.",
                "Please help me {reset} the {password} for my {account} after this {problem}.",
                "My {profile} is {status} and I need to update my {email} {action}.",
                "I need to {verify} my {account} to restore {access}.",
            ],
            "login": ["sign in", "log in", "access", "authenticate"],
            "account": ["user account", "customer account", "online account", "member account"],
            "credential": ["password", "username", "email address", "security code"],
            "cause": ["rejected", "locked", "forgotten", "expired"],
            "reset": ["reset", "change", "recover", "update"],
            "password": ["password", "login details", "account credentials", "passcode"],
            "problem": ["account issue", "login problem", "access error", "verification issue"],
            "profile": ["profile", "account", "user details", "contact information"],
            "status": ["locked", "out of date", "unverified", "inactive"],
            "email": ["email address", "phone number", "recovery email", "contact details"],
            "action": ["on my account", "in the profile", "for login", "to regain access"],
            "verify": ["verify", "confirm", "activate", "validate"],
            "access": ["account access", "my profile", "login access", "my account"],
        },
    }

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["text", "label"])
        for label in LABELS:
            spec = options[label]
            for _ in range(examples_per_class):
                template = rng.choice(spec["templates"])
                fields = {key: rng.choice(values) for key, values in spec.items() if key != "templates"}
                writer.writerow([clean_text(template.format(**fields)), label])


def load_dataset(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if len(rows) < 300:
        raise ValueError(f"Expected at least 300 labeled texts, found {len(rows)}")
    texts = [clean_text(row["text"]) for row in rows]
    labels = np.asarray([row["label"] for row in rows])
    return texts, labels


def report_metrics(name: str, truth: np.ndarray, predicted: np.ndarray) -> dict[str, object]:
    accuracy = float(accuracy_score(truth, predicted))
    macro_f1 = float(f1_score(truth, predicted, average="macro"))
    matrix = confusion_matrix(truth, predicted, labels=LABELS)
    print(f"{name}: accuracy={accuracy:.3f}, macro F1={macro_f1:.3f}")
    print(f"Confusion matrix (labels={LABELS}):\n{matrix}")
    return {"accuracy": accuracy, "macro_f1": macro_f1, "confusion_matrix": matrix.tolist()}


def mean_embedding(text: str, vectors) -> np.ndarray:
    words = [word for word in clean_text(text).split() if word in vectors]
    if not words:
        return np.zeros(vectors.vector_size, dtype=np.float32)
    return np.mean([vectors[word] for word in words], axis=0).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    generate_dataset(args.data)
    texts, labels = load_dataset(args.data)
    print(f"Dataset: {len(texts)} texts, classes={LABELS}")

    train_texts, test_texts, y_train, y_test = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # Fit the vocabulary only on the training partition.
    tfidf_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            tokenizer=str.split,
            token_pattern=None,
            lowercase=False,
            ngram_range=(1, 2),
            sublinear_tf=True,
        )),
        ("classifier", LogisticRegression(max_iter=2000, random_state=42)),
    ])
    tfidf_pipeline.fit(train_texts, y_train)
    tfidf_predictions = tfidf_pipeline.predict(test_texts)
    tfidf_metrics = report_metrics("TF-IDF baseline", y_test, tfidf_predictions)

    vectorizer = tfidf_pipeline.named_steps["tfidf"]
    classifier = tfidf_pipeline.named_steps["classifier"]
    feature_names = vectorizer.get_feature_names_out()
    print("Top 10 TF-IDF features per class:")
    for class_name, coefficients in zip(classifier.classes_, classifier.coef_):
        top_indices = np.argsort(coefficients)[-10:][::-1]
        print(f"  {class_name}: {', '.join(feature_names[top_indices])}")

    print("Loading GloVe vectors: glove-wiki-gigaword-50 (first run downloads the model).")
    glove = gensim_api.load("glove-wiki-gigaword-50")
    for word in ("king", "computer"):
        nearest = glove.most_similar(word, topn=5)
        print(f"5 nearest to {word}: {', '.join(term for term, _ in nearest)}")
    analogy = glove.most_similar(positive=["king", "woman"], negative=["man"], topn=1)[0][0]
    print(f"king - man + woman -> {analogy}")

    train_vectors = np.vstack([mean_embedding(text, glove) for text in train_texts])
    test_vectors = np.vstack([mean_embedding(text, glove) for text in test_texts])
    embedding_classifier = LogisticRegression(max_iter=2000, random_state=42)
    embedding_classifier.fit(train_vectors, y_train)
    embedding_predictions = embedding_classifier.predict(test_vectors)
    embedding_metrics = report_metrics("GloVe mean-vector baseline", y_test, embedding_predictions)
    print(
        "Accuracy comparison: "
        f"TF-IDF={tfidf_metrics['accuracy']:.3f}, "
        f"GloVe mean vectors={embedding_metrics['accuracy']:.3f}"
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset_rows": len(texts),
        "labels": LABELS,
        "tfidf": tfidf_metrics,
        "glove_mean_vectors": embedding_metrics,
    }
    (args.output_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved metrics: {args.output_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
