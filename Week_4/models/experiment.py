import sys
from itertools import product

import joblib
import numpy as np
import pandas as pd
from data import LOCAL, OUT
from features import MODEL, encode, frame
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax, softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import StandardScaler

SEEDS = [42, 43, 44]
BUDGETS = [30, 100, 300, 900]  # labels per class
LABELS = [0, 1, 2]


def macro(y, pred):
    return f1_score(y, pred, labels=LABELS, average="macro", zero_division=0)


def dense_model(x, y):
    scale = StandardScaler().fit(x)
    model = LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced").fit(scale.transform(x), y)
    assert model.n_iter_.max() < 1000
    w = model.coef_ / scale.scale_
    b = model.intercept_ - (w * scale.mean_).sum(1)
    assert np.isfinite(w).all() and np.isfinite(b).all()
    return w, b


def logits(x, params):
    w, b = params
    return np.einsum("ij,kj->ik", x, w) + b


def sparse_model(text, y):
    features = FeatureUnion(
        [
            (
                "char",
                TfidfVectorizer(
                    analyzer="char", ngram_range=(2, 5), min_df=2, max_features=100000, sublinear_tf=True
                ),
            ),
            (
                "word",
                TfidfVectorizer(
                    tokenizer=str.split,
                    token_pattern=None,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=40000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )
    x = features.fit_transform(text)
    model = LogisticRegression(C=4, max_iter=1000, class_weight="balanced", solver="liblinear")
    model.fit(x, y)
    assert model.n_iter_.max() < 1000
    return features, model


def sparse_logits(text, params):
    features, model = params
    # Use the same score shape as the softmax classifier.
    return model.decision_function(features.transform(text))


def temperature(scores, y):
    def nll(t):
        return -log_softmax(scores / t, axis=1)[np.arange(len(y)), y].mean()

    fit = minimize_scalar(nll, bounds=(0.1, 10), method="bounded")
    return float(fit.x) if fit.success else 1.0


def fuse(prob, weights, strength=0):
    # Confidence influences the per-example mixing weight. The static mixture is strength 0.
    entropy = -(prob * np.log(np.maximum(prob, 1e-12))).sum(axis=2) / np.log(3)
    gate = np.asarray(weights)[:, None] * np.exp(-strength * entropy)
    gate /= gate.sum(0, keepdims=True)
    return (prob * gate[:, :, None]).sum(0)


def choose_mix(prob, y, adaptive):
    # Grid is fixed before testing. Prefer simpler settings when tied.
    n = len(prob)
    candidates = [np.asarray(w) / 4 for w in product(range(5), repeat=n) if sum(w) == 4]
    best = (-1, None, None)
    for strength in [0, 1, 2, 4] if adaptive else [0]:
        for weights in candidates:
            pred = fuse(prob, weights, strength).argmax(1)
            score = macro(y, pred)
            if score > best[0]:
                best = (score, weights, strength)
    return best


def run(mode="xlmr"):
    data = frame()
    all_native = pd.read_csv(LOCAL / "native.csv")
    feature = {"xlmr": encode("xlmr")}
    if mode == "xlmt":
        feature["xlmt"] = encode("xlmt")
    y = data.label_id.to_numpy(int)
    source_train = data.index[data.part.eq("original_train") & data.language.eq("hi")].to_numpy()
    source_head = dense_model(feature["xlmr"][source_train], y[source_train])
    # Another genuinely Hindi-only source prior, pretrained on social media but with no task tuning.
    tweet_prior = dense_model(feature["xlmt"][source_train], y[source_train]) if "xlmt" in feature else None
    selection, metrics = [], []
    for lang in ["hi", "bn", "mr"]:
        native = data[data.language.eq(lang)]
        tr = native[native.part.eq("train")]
        dev = native.index[native.part.eq("val")].to_numpy()
        groups = {"fresh": native.index[native.part.eq("fresh")].to_numpy()}
        for src, part in native[native.part.eq("original_test")].groupby("source"):
            groups[src] = part.index.to_numpy()
        eval_ids = np.concatenate([dev, *groups.values()])
        source_raw = logits(feature["xlmr"][eval_ids], source_head)
        tweet_raw = logits(feature["xlmt"][eval_ids], tweet_prior) if tweet_prior else None

        def record(method, budget, seed, p, dev=dev, groups=groups, lang=lang):
            a = len(dev)
            for subset, ids in groups.items():
                pr = p[a : a + len(ids)].argmax(1)
                assert len(pr) == len(ids)
                actual = y[ids]
                f = f1_score(actual, pr, labels=LABELS, average=None, zero_division=0)
                present = np.unique(actual)
                metrics.append(
                    [
                        lang,
                        subset,
                        method,
                        budget,
                        seed,
                        len(ids),
                        accuracy_score(actual, pr),
                        f[present].mean(),
                        f[2],
                        int(np.sum(pr == 2)),
                    ]
                )
                a += len(ids)

        # Source calibration uses target dev labels; zero-shot scores are also reported raw.
        record("Hindi-only", 0, 0, softmax(source_raw, axis=1))
        if tweet_raw is not None:
            record("Hindi-only XLM-T", 0, 0, softmax(tweet_raw, axis=1))

        full = all_native[all_native.language.eq(lang) & all_native.part.eq("train")]
        full_lex = sparse_model(full.text.tolist(), full.label_id.to_numpy(int))
        raw = sparse_logits(data.loc[eval_ids, "text"].tolist(), full_lex)
        record("native lexical all", len(full), 0, softmax(raw, axis=1))
        for seed in SEEDS:
            # Nest budget samples in a single class-specific random ordering.
            shuffled = tr.groupby("label", group_keys=False).sample(frac=1, random_state=seed)
            for count in BUDGETS:
                ids = shuffled.groupby("label", group_keys=False).head(count).index.to_numpy()
                assert len(ids) == count * 3
                if count == BUDGETS[-1] and seed != SEEDS[0]:
                    continue
                lex = sparse_model(data.loc[ids, "text"].tolist(), y[ids])
                raw_scores = [
                    source_raw,
                    logits(feature["xlmr"][eval_ids], dense_model(feature["xlmr"][ids], y[ids])),
                    sparse_logits(data.loc[eval_ids, "text"].tolist(), lex),
                ]
                names = ["source", "dense", "lexical"]
                if "xlmt" in feature:
                    raw_scores.append(
                        logits(feature["xlmt"][eval_ids], dense_model(feature["xlmt"][ids], y[ids]))
                    )
                    names.append("tweet")
                scales = [temperature(raw[: len(dev)], y[dev]) for raw in raw_scores]
                prob = np.stack([softmax(raw / t, axis=1) for raw, t in zip(raw_scores, scales)])
                for i, method in enumerate(names[1:], 1):
                    record(method, len(ids), seed, prob[i])
                # Compare static weights and entropy-dependent weights on exactly the same views.
                for adaptive, method in [(False, "static fusion"), (True, "adaptive fusion")]:
                    score, weights, strength = choose_mix(prob[:, : len(dev)], y[dev], adaptive)
                    selection.append(
                        [
                            lang,
                            len(ids),
                            seed,
                            method,
                            score,
                            strength,
                            *weights.tolist(),
                            *([0] if len(weights) == 3 else []),
                        ]
                    )
                    record(method, len(ids), seed, fuse(prob, weights, strength))
                print(
                    lang,
                    seed,
                    len(ids),
                    "validation",
                    round(score, 4),
                    "weights",
                    weights,
                    "strength",
                    strength,
                    flush=True,
                )
                if count == BUDGETS[-1]:
                    # Save the explicitly selected validation model for repeatable inference.
                    params = {
                        "source": source_head,
                        "dense": dense_model(feature["xlmr"][ids], y[ids]),
                        "lexical": lex,
                        "scales": scales,
                        "weights": weights,
                        "strength": strength,
                        "names": names,
                        "model": MODEL,
                    }
                    if "xlmt" in feature:
                        params["tweet"] = dense_model(feature["xlmt"][ids], y[ids])
                    joblib.dump(params, LOCAL / (lang + "_" + mode + "_head.joblib"))
    columns = [
        "language",
        "subset",
        "method",
        "training_labels",
        "seed",
        "n",
        "accuracy",
        "macro_f1",
        "neutral_f1",
        "predicted_neutral",
    ]
    result = pd.DataFrame(metrics, columns=columns)
    result.to_csv(OUT / (mode + "_metrics.csv"), index=False)
    chosen = pd.DataFrame(
        selection,
        columns=[
            "language",
            "training_labels",
            "seed",
            "method",
            "val_macro_f1",
            "entropy_strength",
            "source",
            "dense",
            "lexical",
            "tweet",
        ],
    )
    chosen.to_csv(OUT / (mode + "_validation.csv"), index=False)
    print(
        result.groupby(["language", "subset", "method", "training_labels"])
        .macro_f1.mean()
        .round(4)
        .to_string(),
        flush=True,
    )


def allocation():
    """Use the same 540 labelled examples for each allocation, with no extra dev set."""
    from sklearn.model_selection import StratifiedKFold

    data = frame()
    xr, xt = encode("xlmr"), encode("xlmt")
    y = data.label_id.to_numpy(int)
    prior_rows = data.index[data.part.eq("original_train")].to_numpy()
    prior = dense_model(xr[prior_rows], y[prior_rows])

    def scores(train, test):
        lex = sparse_model(data.loc[train, "text"].tolist(), y[train])
        return np.stack(
            [
                logits(xr[test], prior),
                logits(xr[test], dense_model(xr[train], y[train])),
                sparse_logits(data.loc[test, "text"].tolist(), lex),
                logits(xt[test], dense_model(xt[train], y[train])),
            ]
        )

    records = []
    for lang in ["hi", "bn", "mr"]:
        pool = data[data.part.eq("train") & data.language.eq(lang)]
        test = data.index[data.part.eq("fresh") & data.language.eq(lang)].to_numpy()
        for seed in SEEDS:
            draw = pool.groupby("label").sample(n=180, random_state=seed)
            ids = draw.index.to_numpy()
            assert len(ids) == 540 and not np.intersect1d(ids, test).size
            for per_class in [30, 150, 180]:
                train = draw.groupby("label").head(per_class).index.to_numpy()
                dev = np.setdiff1d(ids, train)
                if len(dev):
                    calibration = scores(train, dev)
                else:
                    # Every calibration prediction comes from a fold that excluded that row.
                    dev = ids.copy()
                    calibration = np.empty((4, len(ids), 3))
                    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
                    for fit, held in folds.split(ids, y[ids]):
                        calibration[:, held] = scores(ids[fit], ids[held])
                scales = [temperature(a, y[dev]) for a in calibration]
                calibrated = np.stack([softmax(a / t, axis=1) for a, t in zip(calibration, scales)])
                _, weights, strength = choose_mix(calibrated, y[dev], True)
                predictions = scores(train, test)
                probs = np.stack([softmax(a / t, axis=1) for a, t in zip(predictions, scales)])
                pred = fuse(probs, weights, strength).argmax(1)
                records.append(
                    [
                        lang,
                        seed,
                        len(ids),
                        len(train),
                        len(ids) - len(train),
                        len(test),
                        macro(y[test], pred),
                        *weights,
                        strength,
                    ]
                )
        print("Label allocation complete", lang, flush=True)
    columns = [
        "language",
        "seed",
        "total_labels",
        "train",
        "separate_dev",
        "test",
        "macro_f1",
        "source",
        "dense",
        "lexical",
        "tweet",
        "strength",
    ]
    pd.DataFrame(records, columns=columns).to_csv(OUT / "allocation.csv", index=False)


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "xlmr"
    if mode == "allocation":
        allocation()
    elif mode in ["xlmr", "xlmt"]:
        run(mode)
    else:
        raise SystemExit("Use xlmr, xlmt or allocation")
