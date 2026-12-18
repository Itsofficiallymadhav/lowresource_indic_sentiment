"""Run after Week2_B_Baseline.ipynb. Keep the original test sets and encoder fixed."""
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from importlib.metadata import version

from pathlib import Path
import hashlib
import json
import unicodedata
import zipfile
import numpy as np
import pandas as pd
import requests
import torch
from transformers import AutoModel, AutoTokenizer

folder = Path(__file__).resolve().parent
baseline = folder / "outputs/three_class"
out = folder / "outputs/hindi_sentiment"
out.mkdir(exist_ok=True)
archive = folder.parent / "Week_1/data/iitp.zip"
archive.parent.mkdir(parents=True, exist_ok=True)
url = "https://www.kaggle.com/api/v1/datasets/download/warcoder/iit-patna-product-reviews"
if not archive.exists():
    response = requests.get(url, timeout=120)
    response.raise_for_status()
    if not response.content.startswith(b"PK"):
        raise ValueError("Expected the IIT Patna product reviews ZIP from Kaggle")
    archive.write_bytes(response.content)

expected_sha = "490aa7948c219904a46a55eba8a53a7cb54fdf955317d70444ff42915deacd39"
if hashlib.sha256(archive.read_bytes()).hexdigest() != expected_sha:
    raise ValueError("The IIT Patna archive has changed. Check the source before rerunning.")

def text_key(text):
    text = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")

data_path = folder / "data/week2_dataset_three_class.csv"
settings = json.loads((baseline / "run_settings.json").read_text())
assert hashlib.sha256(data_path.read_bytes()).hexdigest() == settings["dataset_sha256"]
data = pd.read_csv(data_path)
with np.load(baseline / "vectors_xlm-roberta-base.npz") as cache:
    rows = data[["review_id", "language", "text"]].values.tolist()
    assert hashlib.sha256(json.dumps(rows, ensure_ascii=False).encode()).hexdigest() == str(cache["input_sha256"])
    assert str(cache["model_name"]) == "xlm-roberta-base" and int(cache["max_tokens"]) == 128
    original = cache["vectors"]
assert np.isfinite(original).all() and original.shape == (len(data), 768)

# Keep the published splits. Exclude duplicates, ambiguous labels and overlap with earlier data.
frames = []
with zipfile.ZipFile(archive) as z:
    for split in ["train", "valid", "test"]:
        with z.open(f"iitp-product-reviews/hi/hi-{split}.csv") as f:
            df = pd.read_csv(f, names=["label", "text"])
        df["part"] = split
        frames.append(df)
extra = pd.concat(frames, ignore_index=True)
extra["text"] = extra["text"].str.normalize("NFC").str.replace(r"\s+", " ", regex=True).str.strip()
extra["label_id"] = extra["label"].map({"negative": 0, "positive": 1, "neutral": 2})
assert extra.label_id.notna().all() and extra.text.notna().all()
extra["key"] = extra.text.map(text_key)
keep = extra.text.str.contains(r"[\u0900-\u097f]") & extra.key.ne("")
keep &= ~extra.key.isin(data.text.map(text_key))
keep &= extra.groupby("key").part.transform("nunique").eq(1)
keep &= extra.groupby("key").label_id.transform("nunique").eq(1)
extra = extra[keep].drop_duplicates("key").reset_index(drop=True)

texts = extra.text.tolist()
key = hashlib.sha256(json.dumps(texts, ensure_ascii=False).encode()).hexdigest()
cache_path = out / "iitp_vectors.npz"
vectors = None
if cache_path.exists():
    with np.load(cache_path) as cache:
        if str(cache["key"]) == key and "revision" in cache and str(cache["revision"]) == settings["revision"]:
            vectors = cache["vectors"]
if vectors is None:
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(settings["model"], revision=settings["revision"])
    encoder = AutoModel.from_pretrained(settings["model"], revision=settings["revision"]).to(device).eval()
    order = np.argsort([len(ids) for ids in tokenizer(texts)["input_ids"]])
    vectors = np.empty((len(texts), 768), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(texts), 32):
            indices = order[start:start+32]
            batch = tokenizer([texts[i] for i in indices], padding=True, truncation=True,
                              max_length=128, return_tensors="pt").to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1)
            vectors[indices] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
            if start % 512 == 0:
                print(device, min(start+32, len(texts)), "of", len(texts), flush=True)
    assert np.isfinite(vectors).all()
    np.savez(cache_path, key=key, vectors=vectors, revision=settings["revision"])

# Compare both training sets using the same settings as the Week 2 sentiment model.
assert vectors.shape == (len(extra), 768) and np.isfinite(vectors).all()
train = (data.language == "hi") & (data.part == "train") & data.label_id.notna()
x = original[train]
y = data.loc[train, "label_id"].to_numpy(dtype=int)
params = settings["chosen"]["xlm-roberta-base | sentiment"]
results = []

def evaluate(name, lang, part, source, features, labels):
    probs = model.predict_proba(features)
    assert np.isfinite(probs).all()
    pred = model.classes_[probs.argmax(axis=1)]
    # Check the predicted classes directly from the logistic regression coefficients.
    clf = model[-1]
    logits = np.einsum("ij,kj->ik", model[0].transform(features), clf.coef_) + clf.intercept_
    assert np.isfinite(logits).all() and np.array_equal(pred, clf.classes_[logits.argmax(axis=1)])
    actual = labels.to_numpy(dtype=int)
    p, r, f, support = precision_recall_fscore_support(actual, pred, labels=[0, 1, 2], zero_division=0)
    results.append(dict(run=name, language=lang, part=part, source=source,
                        train_rows=len(y), n=len(actual), accuracy=(actual == pred).mean(),
                        macro_f1=f[support > 0].mean(), neutral_total=support[2],
                        neutral_correct=((actual == 2) & (pred == 2)).sum(),
                        neutral_precision=p[2], neutral_recall=r[2], neutral_f1=f[2]))

added = extra.part == "train"
for name in ["baseline", "with_iitp"]:
    if name == "with_iitp":
        x = np.vstack([x, vectors[added]])
        y = np.concatenate([y, extra.loc[added, "label_id"].to_numpy(dtype=int)])
    model = make_pipeline(StandardScaler(), LogisticRegression(
        C=params["C"], class_weight=params["class_weight"], max_iter=2000, random_state=settings["seed"]))
    model.fit(x, y)
    assert np.isfinite(model[-1].coef_).all() and model[-1].n_iter_.max() < 2000
    for lang, part in [("hi", "val"), ("hi", "test"), ("bn", "test"), ("mr", "test")]:
        rows = data[(data.language == lang) & (data.part == part) & data.label_id.notna()]
        evaluate(name, lang, part, "all", original[rows.index], rows.label_id)
        for source, group in rows.groupby("source"):
            evaluate(name, lang, part, source, original[group.index], group.label_id)
    for part in ["valid", "test"]:
        rows = extra[extra.part == part]
        evaluate(name, "hi", part, "IITP", vectors[rows.index], rows.label_id)

scores = pd.DataFrame(results)

scores.to_csv(out / "comparison.csv", index=False)
info = dict(url=url, archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
            original_sha256=settings["dataset_sha256"], encoder=settings["model"], max_tokens=128,
            revision=settings["revision"],
            seed=settings["seed"], C=params["C"], class_weight=params["class_weight"],
            counts=pd.crosstab(extra.part, extra.label).to_dict("index"),
            versions={pkg: version(pkg) for pkg in ["numpy","pandas","scikit-learn","torch","transformers"]})
(out / "settings.json").write_text(json.dumps(info, indent=2) + "\n")

# Try smaller weights for IITP and adjust the weight of Factual reviews.
# Give each Hindi validation dataset an equal say for sentiment.

trials = []
report = []

def predict(model, features):
    values = model[0].transform(features)
    clf = model[-1]
    logits = np.einsum("ij,kj->ik", values, clf.coef_) + clf.intercept_
    assert np.isfinite(logits).all()
    pred = model.predict(features)
    assert np.array_equal(pred, (logits[:, 0] > 0) if logits.shape[1] == 1 else logits.argmax(axis=1))
    return pred

def measure(model, features, labels, target):
    if isinstance(model, tuple):
        gate, reviews = model
        pred = np.where(predict(gate, features) == 1, 2, predict(reviews, features))
    else:
        pred = predict(model, features)
    p, r, f, n = precision_recall_fscore_support(labels, pred, labels=[0, 1, 2], zero_division=0)
    return dict(n=len(labels), accuracy=(pred == labels).mean(), macro_f1=f[n > 0].mean(),
                support=n[target], predicted=(pred == target).sum(), precision=p[target],
                recall=r[target], f1=f[target])

for task, column, target, weights in [
    ("sentiment", "label_id", 2, [0, 0.05, 0.1, 0.25, 0.5, 1]),
    ("intent", "intent_id", 1, [1, 0.25, 0.5, 0.75, 1.5, 2])
]:
    labelled = data[data[column].notna()]
    hindi = labelled[labelled.language == "hi"]
    train = hindi[hindi.part == "train"]
    val = hindi[hindi.part == "val"]
    x = original[train.index]
    y = train[column].to_numpy(dtype=int)
    best_score = -1
    protected_score = -1
    C = settings["chosen"]["xlm-roberta-base | " + task]["C"]
    for weight in weights:
        features, labels = x, y
        if task == "sentiment" and weight > 0:
            features = np.vstack([x, vectors[added]])
            labels = np.concatenate([y, extra.loc[added, "label_id"].to_numpy(dtype=int)])
            row_weight = np.ones(len(labels))
            row_weight[len(y):] = weight
            # Balance classes after accounting for the weight of each review.
            totals = np.bincount(labels, weights=row_weight)
            fit_weight = row_weight * row_weight.sum() / (3 * totals[labels])
        else:
            row_weight = np.ones(len(y))
            fit_weight = compute_sample_weight("balanced", y)
            if task == "intent":
                fit_weight[y == target] *= weight

        model = make_pipeline(StandardScaler(), LogisticRegression(
            C=C, max_iter=2000, random_state=settings["seed"]))
        model.fit(features, labels, standardscaler__sample_weight=row_weight,
                  logisticregression__sample_weight=fit_weight)
        assert np.isfinite(model[-1].coef_).all() and model[-1].n_iter_.max() < 2000
        stats = measure(model, original[val.index], val[column], target)
        score = stats["macro_f1"]
        iitp_f1 = None
        if task == "sentiment":
            valid = extra[extra.part == "valid"]
            iitp_f1 = measure(model, vectors[valid.index], valid.label_id, target)["macro_f1"]
            score = (score + iitp_f1) / 2
        trials.append(dict(task=task, weight=weight, **stats, iitp_macro_f1=iitp_f1, score=score))
        if weight == weights[0]:
            reference = model
            original_score = stats["macro_f1"]
        if stats["macro_f1"] >= original_score and score > protected_score:
            protected_score, protected_weight, protected = score, weight, model
        if score > best_score:
            best_score, best_weight, selected = score, weight, model

    runs = [("baseline", weights[0], reference), ("selected", best_weight, selected)]
    if task == "sentiment":
        # Keep the original validation macro-F1 at least as high as the baseline.
        runs.append(("protected", protected_weight, protected))
    else:
        # First detect inquiries. Only reviews teach the second classifier.
        def binary_model(features, labels):
            classifier = make_pipeline(StandardScaler(), LogisticRegression(
                C=C, class_weight="balanced", max_iter=2000, random_state=settings["seed"]))
            classifier.fit(features, labels)
            assert classifier[-1].n_iter_.max() < 2000
            return classifier

        gate = binary_model(x, (y == 2).astype(int))
        reviews = binary_model(x[y != 2], y[y != 2])
        two_stage = (gate, reviews)
        stats = measure(two_stage, original[val.index], val[column], target)
        trials.append(dict(task="two_stage", weight=1, **stats, score=stats["macro_f1"]))
        runs.append(("two_stage", 1, two_stage))

    for run, weight, model in runs:
        for lang in ["hi", "bn", "mr"]:
            test = labelled[(labelled.part == "test") & (labelled.language == lang)]
            for source, group in [("all", test), *test.groupby("source")]:
                stats = measure(model, original[group.index], group[column], target)
                report.append(dict(task=task, run=run, weight=weight, language=lang, source=source, **stats))
        if task == "sentiment":
            test = extra[extra.part == "test"]
            stats = measure(model, vectors[test.index], test.label_id, target)
            report.append(dict(task=task, run=run, weight=weight, language="hi", source="IITP", **stats))

validation = pd.DataFrame(trials)
comparison = pd.DataFrame(report)
validation.to_csv(out / "validation.csv", index=False)
comparison.to_csv(out / "weighted_results.csv", index=False)
if __name__ == "__main__":
    print(validation.round(4).to_string(index=False))
    print(comparison[comparison.source.isin(["all", "IITP"])].round(4).to_string(index=False))
