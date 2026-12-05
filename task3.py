"""Task 3: TF-IDF baseline and pretrained GloVe sentence embeddings."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import random
import re
from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "ticket_dataset.csv"
LABELS = ["account", "billing", "technical"]
GLOVE_NAME = "glove-wiki-gigaword-50"
GLOVE_URL = f"https://github.com/RaRe-Technologies/gensim-data/releases/download/{GLOVE_NAME}/{GLOVE_NAME}.gz"
GLOVE_MD5 = "c289bc5d7f2f02c6dc9f2f9b67641813"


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


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_glove_vectors() -> tuple[dict[str, int], np.ndarray]:
    """Download/cache and parse the official GloVe 50d archive without Gensim."""
    archive = Path.home() / ".cache" / "dl-assessment-task3" / f"{GLOVE_NAME}.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists() or _md5(archive) != GLOVE_MD5:
        temporary = archive.with_name(archive.name + ".download")
        print("Downloading the 66 MB GloVe archive (no wheel build is needed).")
        urlretrieve(GLOVE_URL, temporary)
        if _md5(temporary) != GLOVE_MD5:
            temporary.unlink(missing_ok=True)
            raise ValueError("GloVe archive checksum mismatch; please rerun the download")
        temporary.replace(archive)

    with gzip.open(archive, "rt", encoding="utf-8") as handle:
        expected_rows, dimensions = map(int, handle.readline().split())
        words = []
        vectors = np.empty((expected_rows, dimensions), dtype=np.float32)
        for row_index, line in enumerate(handle):
            parts = line.rstrip().split()
            if len(parts) != dimensions + 1:
                raise ValueError(f"Malformed GloVe row {row_index + 2}")
            words.append(parts[0])
            vectors[row_index] = np.asarray(parts[1:], dtype=np.float32)
    if len(words) != expected_rows:
        raise ValueError(f"Expected {expected_rows} GloVe rows, found {len(words)}")
    return {word: index for index, word in enumerate(words)}, vectors


def most_similar(positive: list[str], negative: list[str], vocab: dict[str, int], vectors: np.ndarray, topn: int = 5):
    query = np.sum([vectors[vocab[word]] for word in positive], axis=0)
    if negative:
        query -= np.sum([vectors[vocab[word]] for word in negative], axis=0)
    denominator = max(float(np.linalg.norm(query)), 1e-12)
    scores = vectors @ query / (np.maximum(np.linalg.norm(vectors, axis=1), 1e-12) * denominator)
    excluded = set(positive + negative)
    for word in excluded:
        scores[vocab[word]] = -np.inf
    best = np.argpartition(scores, -topn)[-topn:]
    best = best[np.argsort(scores[best])[::-1]]
    inverse_vocab = {index: word for word, index in vocab.items()}
    return [(inverse_vocab[index], float(scores[index])) for index in best]


def mean_embedding(text: str, vocab: dict[str, int], vectors: np.ndarray) -> np.ndarray:
    indices = [vocab[word] for word in clean_text(text).split() if word in vocab]
    if not indices:
        return np.zeros(vectors.shape[1], dtype=np.float32)
    return vectors[indices].mean(axis=0)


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

    print("Loading GloVe vectors: glove-wiki-gigaword-50.")
    vocab, glove_vectors = load_glove_vectors()
    for word in ("king", "computer"):
        nearest = most_similar([word], [], vocab, glove_vectors, topn=5)
        print(f"5 nearest to {word}: {', '.join(term for term, _ in nearest)}")
    analogy = most_similar(["king", "woman"], ["man"], vocab, glove_vectors, topn=1)[0][0]
    print(f"king - man + woman -> {analogy}")

    train_vectors = np.vstack([mean_embedding(text, vocab, glove_vectors) for text in train_texts])
    test_vectors = np.vstack([mean_embedding(text, vocab, glove_vectors) for text in test_texts])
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
