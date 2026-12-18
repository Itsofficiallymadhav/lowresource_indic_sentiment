import hashlib
import json
import sys
import unicodedata
import zipfile

import joblib
import numpy as np
import pandas as pd
import torch
from data import LOCAL, NAMES, ORIGINAL, OUT, ROOT, digest
from experiment import (
    dense_model,
    fuse,
    logits,
    macro,
    sparse_logits,
)
from features import MODEL, encode, frame, model_cache
from scipy.special import softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer


def iitp():
    archive = ROOT / "Week_1/data/iitp.zip"
    info = json.loads((ROOT / "Week_2/outputs/hindi_sentiment/settings.json").read_text())
    assert digest(archive) == info["archive_sha256"]
    parts = []
    with zipfile.ZipFile(archive) as f:
        for part in ["train", "valid", "test"]:
            with f.open("iitp-product-reviews/hi/hi-" + part + ".csv") as z:
                parts.append(pd.read_csv(z, names=["label", "text"]).assign(part=part))
    d = pd.concat(parts, ignore_index=True)
    d["text"] = d.text.str.normalize("NFC").str.replace(r"\s+", " ", regex=True).str.strip()

    def old_key(t):
        return "".join(
            c for c in unicodedata.normalize("NFKC", t).casefold() if unicodedata.category(c)[0] in "LMN"
        )

    d["key"] = d.text.map(old_key)
    original = pd.read_csv(ORIGINAL)
    keep = d.text.str.contains(r"[\u0900-\u097f]") & d.key.ne("") & ~d.key.isin(original.text.map(old_key))
    keep &= d.groupby("key").part.transform("nunique").eq(1)
    keep &= d.groupby("key").label.transform("nunique").eq(1)
    d = d[keep].drop_duplicates("key").reset_index(drop=True)
    d["label_id"] = d.label.str.capitalize().map({s: i for i, s in enumerate(NAMES)})
    with np.load(ROOT / "Week_2/outputs/hindi_sentiment/iitp_vectors.npz") as f:
        assert (
            str(f["key"])
            == hashlib.sha256(json.dumps(d.text.tolist(), ensure_ascii=False).encode()).hexdigest()
        )
        x = f["vectors"]
    return d, x


def extra_eval():
    # 150 more validation examples per class were never used in the initial experiment.
    native = pd.read_csv(LOCAL / "native.csv")
    used = frame()
    val = native[native.part.eq("val") & ~native.key.isin(used.key.dropna())]
    reserve = val.groupby(["language", "label"]).sample(n=150, random_state=2028).copy()
    assert set(reserve.key).isdisjoint(set(used.key.dropna()))
    review, _ = iitp()
    return pd.concat(
        [
            reserve.assign(source="second_holdout"),
            review[review.part.eq("test")].assign(language="hi", source="IITP"),
        ],
        ignore_index=True,
    )


def extra_features(name, data, tag="extra"):
    model_id, rev = MODEL[name]
    fingerprint = hashlib.sha256(
        json.dumps([name, rev, 128, data.text.tolist()], ensure_ascii=False).encode()
    ).hexdigest()
    path = LOCAL / (tag + "_" + name + ".npz")
    if path.exists():
        with np.load(path) as f:
            if str(f["fingerprint"]) == fingerprint:
                return f["vectors"]
    torch.set_num_threads(min(4, torch.get_num_threads()))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, **model_cache(name))
    encoder = (
        AutoModel.from_pretrained(model_id, revision=rev, add_pooling_layer=False, **model_cache(name))
        .to(device)
        .eval()
    )
    texts = data.text.tolist()
    ids = tok(texts, truncation=True, max_length=128)["input_ids"]
    order = np.argsort([len(t) for t in ids])
    x = np.empty((len(data), encoder.config.hidden_size), dtype=np.float32)
    # Resume an interrupted encoder run only for the exact same ordered input.
    partial = path.with_suffix(".partial.npz")
    start = 0
    if partial.exists():
        with np.load(partial) as f:
            if str(f["fingerprint"]) == fingerprint and np.array_equal(order, f["order"]):
                start = int(f["start"])
                x[order[:start]] = f["completed"]
    with torch.inference_mode():
        for i in range(start, len(order), 32):
            rows = order[i : i + 32]
            batch = tok.pad([{"input_ids": ids[j]} for j in rows], return_tensors="pt").to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            x[rows] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
            if (i + 32) % 1024 == 0:
                end = min(i + 32, len(order))
                tmp = partial.with_suffix(".tmp.npz")
                np.savez(tmp, fingerprint=fingerprint, order=order, start=end, completed=x[order[:end]])
                tmp.replace(partial)
                print(tag, name, end, "of", len(order), flush=True)
    assert np.isfinite(x).all()
    np.savez(path, vectors=x, fingerprint=fingerprint)
    partial.unlink(missing_ok=True)
    return x


def router_fit(x, y):
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced").fit(scaler.transform(x), y)
    assert model.n_iter_.max() < 1000
    w = model.coef_[0] / scaler.scale_
    b = model.intercept_[0] - (w * scaler.mean_).sum()
    return w, b


def route_score(x, head):
    from scipy.special import expit

    w, b = head
    return expit(np.einsum("ij,j->i", x, w) + b)


def run_domain(mode="xlmr"):
    data = frame()
    additional = extra_eval()
    feature = {"xlmr": encode("xlmr")}
    extra = {"xlmr": extra_features("xlmr", additional)}
    if mode == "xlmt":
        feature["xlmt"] = encode("xlmt")
        extra["xlmt"] = extra_features("xlmt", additional)
    original = pd.read_csv(ORIGINAL)
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as f:
        original_x = f["vectors"]
    review, xreview = iitp()
    hi = original[
        original.language.eq("hi") & original.source.eq("IndicSentiment") & original.label_id.notna()
    ]
    train = hi[hi.part.eq("train")]
    val = hi[hi.part.eq("val")]
    rt = review.part.eq("train")
    rv = review.part.eq("valid")
    # Separate the product-review training from the original tweet data.
    review_head = dense_model(
        np.vstack([original_x[train.index], xreview[rt]]),
        np.r_[train.label_id.to_numpy(int), review.loc[rt, "label_id"].to_numpy(int)],
    )
    source_head = dense_model(
        feature["xlmr"][data.part.eq("original_train")],
        data.loc[data.part.eq("original_train"), "label_id"].to_numpy(int),
    )
    compare = []
    for name, head in [("mixed Hindi", source_head), ("review only", review_head)]:
        a = f1_score(
            val.label_id, logits(original_x[val.index], head).argmax(1), labels=[0, 1], average="macro"
        )
        b = macro(review.loc[rv, "label_id"], logits(xreview[rv], head).argmax(1))
        compare.append([name, a, b, (a + b) / 2])
    validation = pd.DataFrame(compare, columns=["model", "IndicSentiment", "IITP", "mean"])
    chosen = review_head if validation.iloc[1]["mean"] > validation.iloc[0]["mean"] else source_head
    validation.to_csv(OUT / "review_validation.csv", index=False)
    print(validation.to_string(index=False), flush=True)
    results, choices = [], []
    for lang in ["hi", "bn", "mr"]:
        social = joblib.load(LOCAL / (lang + "_" + mode + "_head.joblib"))
        social_train = data.index[data.language.eq(lang) & data.part.eq("train")].to_numpy()
        social_val = data.index[data.language.eq(lang) & data.part.eq("val")].to_numpy()
        # Training and validation use domain metadata for reviews and tweets, never target sentiment labels.
        product_train = original.index[
            original.language.eq(lang) & original.source.eq("IndicSentiment") & original.part.eq("train")
        ].to_numpy()
        product_val = original.index[
            original.language.eq(lang) & original.source.eq("IndicSentiment") & original.part.eq("val")
        ].to_numpy()
        xx = np.vstack([original_x[product_train], feature["xlmr"][social_train]])
        yy = np.r_[np.ones(len(product_train)), np.zeros(len(social_train))]
        gate = router_fit(xx, yy)
        valid_x = np.vstack([original_x[product_val], feature["xlmr"][social_val]])
        valid_y = np.r_[np.ones(len(product_val)), np.zeros(len(social_val))]
        pred = route_score(valid_x, gate)
        threshold = max(
            np.linspace(0.1, 0.9, 17), key=lambda t: balanced_accuracy_score(valid_y, pred >= t)
        )
        choices.append(
            [
                lang,
                threshold,
                balanced_accuracy_score(valid_y, pred >= threshold),
                len(product_val),
                len(social_val),
            ]
        )
        joblib.dump(
            {"domain": gate, "threshold": threshold, "review": chosen, "social": social},
            LOCAL / (lang + "_" + mode + "_router.joblib"),
        )
        test = data.index[
            data.language.eq(lang) & (data.part.eq("original_test") | data.part.eq("fresh"))
        ].to_numpy()
        ext = additional.index[additional.language.eq(lang)].to_numpy()
        all_test = pd.concat([data.loc[test], additional.loc[ext]], ignore_index=True)
        feats = {name: np.vstack([feature[name][test], extra[name][ext]]) for name in feature}
        raw = [
            logits(feats["xlmr"], social["source"]),
            logits(feats["xlmr"], social["dense"]),
            sparse_logits(all_test.text.tolist(), social["lexical"]),
        ]
        if mode == "xlmt":
            raw.append(logits(feats["xlmt"], social["tweet"]))
        probs = np.stack([softmax(z / t, axis=1) for z, t in zip(raw, social["scales"])])
        social_p = fuse(probs, social["weights"], social["strength"])
        review_p = softmax(logits(feats["xlmr"], chosen), axis=1)
        route = route_score(feats["xlmr"], gate)
        predictions = {
            "Hindi-only": probs[0].argmax(1),
            "social fusion": social_p.argmax(1),
            "review expert": review_p.argmax(1),
            "domain routed": np.where(route >= threshold, review_p.argmax(1), social_p.argmax(1)),
        }
        for src, group in all_test.groupby("source"):
            # The old original IndicSentiment/UMSAB/etc and fresh corpus rows are distinct.
            for part, g in group.groupby("part"):
                ix = g.index.to_numpy()
                y = g.label_id.to_numpy(int)
                true_review = src in ["IndicSentiment", "IITP"]
                routed_reviews = (route[ix] >= threshold).sum()
                route_acc = np.mean((route[ix] >= threshold) == true_review)
                for name, p in predictions.items():
                    f = f1_score(y, p[ix], labels=[0, 1, 2], average=None, zero_division=0)
                    results.append(
                        [
                            lang,
                            src,
                            part,
                            name,
                            len(ix),
                            accuracy_score(y, p[ix]),
                            f[np.unique(y)].mean(),
                            f[2],
                            int(routed_reviews),
                            route_acc,
                        ]
                    )
        print(lang, "domain validation", round(choices[-1][2], 4), flush=True)
    results = pd.DataFrame(
        results,
        columns=[
            "language",
            "source",
            "part",
            "model",
            "n",
            "accuracy",
            "macro_f1",
            "neutral_f1",
            "routed_reviews",
            "domain_accuracy",
        ],
    )
    results.to_csv(OUT / (mode + "_domain_metrics.csv"), index=False)
    pd.DataFrame(
        choices, columns=["language", "threshold", "balanced_accuracy", "review_val", "social_val"]
    ).to_csv(OUT / (mode + "_domain_validation.csv"), index=False)
    print(results[results.model.eq("domain routed")].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    run_domain(sys.argv[1] if len(sys.argv) > 1 else "xlmr")
