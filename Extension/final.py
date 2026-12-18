import hashlib
import json
from itertools import product

import joblib
import numpy as np
import pandas as pd
from data import LOCAL, ORIGINAL, OUT, ROOT
from domain import extra_eval, extra_features, iitp, route_score
from experiment import (
    dense_model,
    fuse,
    logits,
    macro,
    sparse_logits,
    sparse_model,
    temperature,
)
from features import encode, frame
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from tune import tune_data


def dev_score(y, p, groups):
    return np.mean([macro(y[groups == g], p[groups == g]) for g in np.unique(groups)])


def choose(prob, y, groups, adaptive):
    n = len(prob)
    candidates = [np.array(w) / 4 for w in product(range(5), repeat=n) if sum(w) == 4]
    best = (-1, None, None)
    for strength in [0, 1, 2, 4] if adaptive else [0]:
        for w in candidates:
            result = fuse(prob, w, strength).argmax(1)
            score = dev_score(y, result, groups)
            if score > best[0]:
                best = (score, w, strength)
    return best


def main():
    data = frame()
    native = pd.read_csv(LOCAL / "native.csv")
    additional = extra_eval()
    vectors = {name: encode(name) for name in ["xlmr", "xlmt"]}
    extra = {name: extra_features(name, additional) for name in ["xlmr", "xlmt"]}
    # The last-layer experiment produces logits in its own row order.
    tuned = tune_data()
    with np.load(LOCAL / "social_scores.npz") as z:
        assert (
            str(z["fingerprint"])
            == hashlib.sha256(json.dumps(tuned.text.tolist(), ensure_ascii=False).encode()).hexdigest()
        )
        scores = z["logits"]
        frame_ids = z["frame_index"]
        extra_ids = z["extra_index"]
    assert len(scores) == len(tuned)
    # Restore rows to their original frame and additional-data indices.
    tf = np.full((len(data), 3), np.nan)
    te = np.full((len(additional), 3), np.nan)
    mask = np.isfinite(frame_ids)
    tf[frame_ids[mask].astype(int)] = scores[mask]
    te[extra_ids[~mask].astype(int)] = scores[~mask]
    chosen_review = joblib.load(LOCAL / "parallel_review.joblib")
    review_head = chosen_review["head"]
    oo = pd.read_csv(ORIGINAL)
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as z:
        ox = z["vectors"]
    r, xr = iitp()
    rvalid = oo.part.eq("val") & oo.source.eq("IndicSentiment") & oo.label_id.notna()
    review_temp = temperature(
        np.vstack([logits(ox[rvalid], review_head), logits(xr[r.part.eq("valid")], review_head)]),
        np.r_[
            oo.loc[rvalid, "label_id"].to_numpy(int), r.loc[r.part.eq("valid"), "label_id"].to_numpy(int)
        ],
    )
    records, validation = [], []
    for lang in ["hi", "bn", "mr"]:
        d = data.language.eq(lang)
        tr = data.index[d & data.part.eq("train")].to_numpy()
        va = data.index[d & data.part.eq("val")].to_numpy()
        add_train = data.index[d & data.part.eq("original_train") & data.source.eq("UMSAB")].to_numpy()
        add_val = data.index[d & data.part.eq("original_val") & data.source.eq("UMSAB")].to_numpy()
        train = np.r_[tr, add_train]
        val = np.r_[va, add_val]
        # The sparse model can cheaply use all labelled target tweets. Dense models use the fixed pool.
        sparse = native[native.language.eq(lang) & native.part.eq("train")]
        sparse_text = sparse.text.tolist() + data.loc[add_train, "text"].tolist()
        sparse_y = np.r_[sparse.label_id.to_numpy(int), data.loc[add_train, "label_id"].to_numpy(int)]
        lex = sparse_model(sparse_text, sparse_y)
        dense = dense_model(vectors["xlmr"][train], data.loc[train, "label_id"].to_numpy(int))
        tweet = dense_model(vectors["xlmt"][train], data.loc[train, "label_id"].to_numpy(int))
        old = joblib.load(LOCAL / (lang + "_xlmr_router.joblib"))
        prior = old["social"]["source"]
        # The domain decision uses only source metadata and the earlier validation threshold.
        test = data.index[d & (data.part.eq("original_test") | data.part.eq("fresh"))].to_numpy()
        ext = additional.index[additional.language.eq(lang)].to_numpy()
        ids = np.r_[val, test]
        all_rows = pd.concat([data.loc[ids], additional.loc[ext]], ignore_index=True)
        features = {name: np.vstack([vectors[name][ids], extra[name][ext]]) for name in vectors}
        tuned_logits = np.vstack([tf[ids], te[ext]])
        assert np.isfinite(tuned_logits).all()
        raw = [
            logits(features["xlmr"], prior),
            logits(features["xlmr"], dense),
            sparse_logits(all_rows.text.tolist(), lex),
            logits(features["xlmt"], tweet),
            tuned_logits,
        ]
        nv = len(val)
        y = all_rows.label_id.to_numpy(int)
        groups = all_rows.source.to_numpy()[:nv]
        scales = [temperature(a[:nv], y[:nv]) for a in raw]
        probs = np.stack([softmax(a / t, axis=1) for a, t in zip(raw, scales)])
        models = {}
        for strength_enabled, name in [(False, "static"), (True, "adaptive")]:
            score, w, strength = choose(probs[:, :nv], y[:nv], groups, strength_enabled)
            models[name] = (score, w, strength)
            validation.append([lang, name, score, strength, *w, len(train), len(sparse_y), nv])
        score, w, strength = models["adaptive"]  # the grid includes the static case
        social = fuse(probs, w, strength)
        review = softmax(logits(features["xlmr"], review_head) / review_temp, axis=1)
        route = route_score(features["xlmr"], old["domain"]) >= old["threshold"]
        final = np.where(route[:, None], review, social)
        control = fuse(probs, models["static"][1], models["static"][2])
        all_probs = {
            "Hindi-only": probs[0],
            "dense": probs[1],
            "lexical all": probs[2],
            "XLM-T frozen": probs[3],
            "XLM-T tuned": probs[4],
            "static social fusion": control,
            "adaptive social fusion": social,
            "review expert": review,
            "domain routed": final,
        }
        # Choose confidence cutoffs from the social validation rows; do not remove rows from main metrics.
        cutoff = float(np.quantile(final[:nv].max(1), 0.2))
        joblib.dump(
            {
                "domain": old["domain"],
                "threshold": old["threshold"],
                "review": review_head,
                "review_temp": review_temp,
                "source": prior,
                "dense": dense,
                "lexical": lex,
                "tweet": tweet,
                "weights": w,
                "scales": scales,
                "strength": strength,
                "cutoff": cutoff,
            },
            LOCAL / (lang + "_final.joblib"),
        )
        test_frame = all_rows.iloc[nv:].copy()
        test_groups = [
            (src, part, g.index.to_numpy()) for (src, part), g in test_frame.groupby(["source", "part"])
        ]
        test_groups.append(
            (
                "all original",
                "original_test",
                test_frame.index[test_frame.part.eq("original_test")].to_numpy(),
            )
        )
        for src, part, ii in test_groups:
            if not len(ii):
                continue
            actual = y[ii]
            for name, p in all_probs.items():
                pred = p[ii].argmax(1)
                f = f1_score(actual, pred, labels=[0, 1, 2], average=None, zero_division=0)
                accept = p[ii].max(1) >= cutoff
                accuracy = accuracy_score(actual, pred)
                accepted = accuracy_score(actual[accept], pred[accept]) if accept.any() else np.nan
                records.append(
                    [
                        lang,
                        src,
                        part,
                        name,
                        len(ii),
                        accuracy,
                        f[np.unique(actual)].mean(),
                        f[2],
                        float(accept.mean()),
                        accepted,
                        int(route[ii].sum()),
                    ]
                )
        print(lang, "validation", round(score, 4), "weights", w, "strength", strength, flush=True)
    columns = [
        "language",
        "source",
        "part",
        "model",
        "n",
        "accuracy",
        "macro_f1",
        "neutral_f1",
        "coverage",
        "accepted_accuracy",
        "routed_reviews",
    ]
    result = pd.DataFrame(records, columns=columns)
    result.to_csv(OUT / "final_metrics.csv", index=False)
    pd.DataFrame(
        validation,
        columns=[
            "language",
            "method",
            "validation_macro_f1",
            "entropy_strength",
            "source",
            "dense",
            "lexical",
            "tweet",
            "tuned",
            "dense_train",
            "lexical_train",
            "validation_rows",
        ],
    ).to_csv(OUT / "final_validation.csv", index=False)
    print(result[result.model.eq("domain routed")].round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
