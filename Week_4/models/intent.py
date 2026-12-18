import json
import sys

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from data import LOCAL, ORIGINAL, OUT, ROOT, clean, digest, download, key
from domain import extra_features
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler

BASE = "https://huggingface.co/datasets/AmazonScience/massive/resolve/9973e25f4ea73df08fc7224d84dcfca7236d0765/"
QUERIES = ["datetime_query", "qa_currency", "weather_query", "qa_definition", "qa_maths", "qa_factoid"]
ACTIONS = [
    "alarm_set",
    "alarm_remove",
    "email_sendemail",
    "iot_wemo_on",
    "iot_wemo_off",
    "iot_hue_lightup",
    "iot_hue_lightdim",
    "iot_hue_lighton",
    "iot_hue_lightoff",
    "iot_hue_lightchange",
    "audio_volume_up",
    "audio_volume_down",
    "audio_volume_mute",
    "play_music",
    "play_radio",
    "play_audiobook",
    "play_podcasts",
    "lists_createoradd",
    "lists_remove",
    "calendar_set",
    "calendar_remove",
    "takeaway_order",
    "social_post",
]


def massive_data(matched=False):
    frames, sources = [], {}
    for locale, parts in [
        ("hi-IN", ["train", "validation", "test"]),
        ("bn-BD", ["train", "validation", "test"] if matched else ["test"]),
    ]:
        for part in parts:
            url = BASE + locale + "/massive-" + part + ".parquet"
            path = download(locale + "_" + part + ".parquet", url)
            sources[locale + "_" + part] = {"url": url, "sha256": digest(path)}
            table = pq.read_table(path)
            names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
            df = table.to_pandas()[["id", "utt", "intent"]]
            df["category"] = df.intent.map(dict(enumerate(names)))
            df = df[df.category.isin(QUERIES + ACTIONS)].copy()
            df["label"] = np.where(df.category.isin(QUERIES), 2, 3)  # Inquiry, Action
            df["text"] = df.utt.map(clean)
            df["part"] = "val" if part == "validation" else part
            df["language"] = locale[:2]
            frames.append(df[["id", "text", "part", "language", "label", "category"]])
    df = pd.concat(frames, ignore_index=True)
    df["key"] = df.text.map(key)
    df = df[df.key.ne("") & df.groupby("key").label.transform("nunique").eq(1)]
    df = df[df.groupby("key").part.transform("nunique").eq(1)]
    df = df.drop_duplicates("key").reset_index(drop=True)
    original = pd.read_csv(ORIGINAL)
    # Keep every new held-out utterance separate from the earlier datasets.
    held = set(original.loc[original.part.ne("train"), "text"].map(key))
    train = set(original.loc[original.part.eq("train"), "text"].map(key))
    if matched:
        val = set(original.loc[original.part.eq("val"), "text"].map(key))
        test = set(original.loc[original.part.eq("test"), "text"].map(key))
        keep = (
            (df.part.eq("train") & ~df.key.isin(held))
            | (df.part.eq("val") & ~df.key.isin(train | test))
            | (df.part.eq("test") & ~df.key.isin(train | val | test))
        )
        df = df[keep].reset_index(drop=True)
    else:
        df = df[~df.key.isin(held) & (~df.part.eq("test") | ~df.key.isin(train))].reset_index(drop=True)
    assert df.groupby("key").part.nunique().max() == 1 and df.groupby("id").part.nunique().max() == 1
    (OUT / ("intent_matched_sources.json" if matched else "intent_sources.json")).write_text(
        json.dumps(sources, indent=2) + "\n"
    )
    df.groupby(["language", "part", "label"]).size().rename("rows").to_csv(
        OUT / ("intent_matched_counts.csv" if matched else "intent_counts.csv")
    )
    return df


def linear(x, y, sample_weight=None):
    sc = StandardScaler().fit(x, sample_weight=sample_weight)
    model = LogisticRegression(C=0.01, max_iter=1000, class_weight="balanced")
    model.fit(sc.transform(x), y, sample_weight=sample_weight)
    assert model.n_iter_.max() < 1000
    assert np.isfinite(model.coef_).all() and np.isfinite(model.intercept_).all()
    w = model.coef_ / sc.scale_
    return w, model.intercept_ - (w * sc.mean_).sum(1)


def linear_pred(x, head):
    w, b = head
    score = np.einsum("ij,kj->ik", x, w) + b
    return (score[:, 0] > 0).astype(int) if len(w) == 1 else score.argmax(1)


def main():
    original = pd.read_csv(ORIGINAL)
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as f:
        ox = f["vectors"]
        assert len(ox) == len(original)
    massive = massive_data()
    mx = extra_features("xlmr", massive, tag="massive")
    # The review labels remain silver and translations share their split.
    reviews = original[original.source.eq("IndicSentiment") & original.intent_id.isin([0, 1])]
    assert reviews.groupby("review_id").part.nunique().max() == 1
    rtrain = reviews[reviews.part.eq("train")]
    rdev = reviews[reviews.part.eq("val")]
    queries = massive[massive.part.eq("train") & massive.label.eq(2)]
    actions = massive[massive.part.eq("train") & massive.label.eq(3)]
    candidates = []
    # Match each review's total weight when training on three translations.
    for multilingual in [False, True]:
        tr = rtrain if multilingual else rtrain[rtrain.language.eq("hi")]
        for w in [0, 0.25, 1]:
            use = tr[tr.unsure.ne(1)] if w == 0 else tr
            weight = np.where(use.unsure.eq(1), w, 1.0) / (3 if multilingual else 1)
            head = linear(ox[use.index], use.intent_id.to_numpy(int), weight)
            scores = []
            for _, g in rdev.groupby("language"):
                scores.append(
                    f1_score(
                        g.intent_id,
                        linear_pred(ox[g.index], head),
                        labels=[0, 1],
                        average="macro",
                        zero_division=0,
                    )
                )
            candidates.append([np.mean(scores), multilingual, w, head])
    best = max(candidates, key=lambda item: item[0])
    pd.DataFrame(
        [r[:3] for r in candidates], columns=["val_review_macro_f1", "multilingual", "unsure_weight"]
    ).to_csv(OUT / "intent_validation.csv", index=False)
    review = best[3]
    print("Selected review head", best[:3], flush=True)
    gate_review = rtrain if best[1] else rtrain[rtrain.language.eq("hi")]
    # First decide Review vs Inquiry vs Action. Only then classify a review.
    gx = np.vstack([ox[gate_review.index], mx[queries.index], mx[actions.index]])
    gy = np.r_[np.zeros(len(gate_review)), np.ones(len(queries)), np.full(len(actions), 2)]
    gate = linear(gx, gy.astype(int))
    # A closed-set gate offers a fair control with the same review classifier.
    old = linear(gx[: len(gate_review) + len(queries)], gy[: len(gate_review) + len(queries)].astype(int))

    def classify(x, extended):
        g = linear_pred(x, gate if extended else old)
        review_pred = linear_pred(x, review)
        return np.where(g == 0, review_pred, np.where(g == 1, 2, 3))

    records = []
    for lang in ["hi", "bn", "mr"]:
        rows = original[original.language.eq(lang) & original.part.eq("test") & original.intent_id.notna()]
        y = rows.intent_id.to_numpy(int)
        for ext in [False, True]:
            p = classify(ox[rows.index], ext)
            f = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
            records.append(
                [
                    lang,
                    "original",
                    "four-way" if ext else "closed control",
                    len(y),
                    accuracy_score(y, p),
                    f.mean(),
                    f[1],
                    np.nan,
                    np.nan,
                    int((p == 3).sum()),
                ]
            )
    for lang, rows in massive[massive.part.eq("test")].groupby("language"):
        y = rows.label.to_numpy(int)
        for ext in [False, True]:
            p = classify(mx[rows.index], ext)
            f = f1_score(y, p, labels=[2, 3], average=None, zero_division=0)
            records.append(
                [
                    lang,
                    "MASSIVE challenge",
                    "four-way" if ext else "closed control",
                    len(y),
                    accuracy_score(y, p),
                    f.mean(),
                    np.nan,
                    f[0],
                    f[1],
                    int((p == 3).sum()),
                ]
            )
    result = pd.DataFrame(
        records,
        columns=[
            "language",
            "dataset",
            "model",
            "n",
            "accuracy",
            "macro_f1",
            "factual_f1",
            "inquiry_f1",
            "action_f1",
            "predicted_action",
        ],
    )
    result.to_csv(OUT / "intent_metrics.csv", index=False)
    joblib.dump({"review": review, "gate": gate, "control": old}, LOCAL / "intent_head.joblib")
    print(result.round(4).to_string(index=False), flush=True)


def refined():
    original = pd.read_csv(ORIGINAL)
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as f:
        ox = f["vectors"]
    massive = massive_data(True)
    mx = extra_features("xlmr", massive, tag="massive_matched")
    review = joblib.load(LOCAL / "intent_head.joblib")["review"]
    reviews = original[original.source.eq("IndicSentiment") & original.intent_id.isin([0, 1])]
    rt = reviews[reviews.part.eq("train")]
    # Estimate a language offset from the training translations only.
    ids = rt.pivot(index="review_id", columns="language", values="text").dropna().index
    pair = rt[rt.review_id.isin(ids)].copy()
    pair["row"] = pair.index
    pairs = pair.pivot(index="review_id", columns="language", values="row")
    offsets = {l: (ox[pairs[l].astype(int)] - ox[pairs.hi.astype(int)]).mean(0) for l in ["hi", "bn", "mr"]}

    def adjusted(x, rows, shift):
        return x[rows.index] - np.stack([offsets[l] for l in rows.language]) if shift else x[rows.index]

    records, dev = [], []
    for task in ["closed", "assistant"]:
        candidates = []
        for bilingual in [False, True]:
            langs = ["hi", "bn"] if bilingual else ["hi"]
            for shift in [False, True]:
                m = massive[massive.part.eq("train") & massive.language.isin(langs)]
                if task == "closed":
                    r = rt[rt.language.isin(langs)]
                    m = m[m.label.eq(2)]
                    gx = np.vstack([adjusted(ox, r, shift), adjusted(mx, m, shift)])
                    gy = np.r_[np.zeros(len(r)), np.ones(len(m))]
                else:
                    gx = adjusted(mx, m, shift)
                    gy = m.label.to_numpy(int) - 2
                head = linear(gx, gy.astype(int))
                scores = []
                for l in ["hi", "bn"]:
                    m = massive[massive.part.eq("val") & massive.language.eq(l)]
                    if task == "closed":
                        r = reviews[reviews.part.eq("val") & reviews.language.eq(l)]
                        m = m[m.label.eq(2)]
                        vx = np.vstack([adjusted(ox, r, shift), adjusted(mx, m, shift)])
                        vy = np.r_[np.zeros(len(r)), np.ones(len(m))]
                    else:
                        vx = adjusted(mx, m, shift)
                        vy = m.label.to_numpy(int) - 2
                    scores.append(
                        f1_score(vy, linear_pred(vx, head), average="macro", labels=[0, 1], zero_division=0)
                    )
                candidates.append((np.mean(scores), bilingual, shift, head))
        best = max(candidates, key=lambda c: c[0])
        for score, bilingual, shift, head in candidates:
            selected = (bilingual, shift) == best[1:3]
            dev.append([task, bilingual, shift, score, selected])
            for l in ["hi", "bn", "mr"] if task == "closed" else ["hi", "bn"]:
                if task == "closed":
                    r = original[
                        original.part.eq("test") & original.language.eq(l) & original.intent_id.notna()
                    ]
                    y = r.intent_id.to_numpy(int)
                    gate = linear_pred(adjusted(ox, r, shift), head)
                    p = np.where(gate == 1, 2, linear_pred(ox[r.index], review))
                    labels = [0, 1, 2]
                else:
                    r = massive[massive.part.eq("test") & massive.language.eq(l)]
                    y = r.label.to_numpy(int)
                    p = linear_pred(adjusted(mx, r, shift), head) + 2
                    labels = [2, 3]
                f = f1_score(y, p, labels=labels, average=None, zero_division=0)
                records.append(
                    [
                        task,
                        l,
                        bilingual,
                        shift,
                        selected,
                        len(y),
                        accuracy_score(y, p),
                        f.mean(),
                        f[1] if task == "closed" else np.nan,
                        f[-1] if task == "closed" else f[0],
                        f[1] if task == "assistant" else np.nan,
                    ]
                )
        joblib.dump(
            {"head": best[3], "shift": best[2], "offsets": offsets, "review": review},
            LOCAL / (task + "_matched.joblib"),
        )
        print(task, "selected", best[:3], flush=True)
    result = pd.DataFrame(
        records,
        columns=[
            "task",
            "language",
            "bilingual",
            "shift",
            "selected",
            "n",
            "accuracy",
            "macro_f1",
            "factual_f1",
            "inquiry_f1",
            "action_f1",
        ],
    )
    result.to_csv(OUT / "intent_matched_metrics.csv", index=False)
    pd.DataFrame(dev, columns=["task", "bilingual", "shift", "val_macro_f1", "selected"]).to_csv(
        OUT / "intent_matched_validation.csv", index=False
    )
    print(result[result.selected].round(4).to_string(index=False), flush=True)


def punctuation_probe():
    """Keep the trained gate fixed and alter only question marks at inference."""
    original = pd.read_csv(ORIGINAL)
    rows = original[original.intent_id.notna() & original.part.eq("test")].copy()
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as z:
        x = z["vectors"][rows.index]
    rows = rows.reset_index(drop=True)
    gate = joblib.load(LOCAL / "closed_matched.joblib")
    marks = rows.text.str.contains(r"[?？]")
    changed = rows[marks].copy()
    changed["text"] = changed.text.str.replace(r"[?？]", "", regex=True).str.strip()
    assert changed.text.ne("").all()
    masked = x.copy()
    masked[changed.index] = extra_features("xlmr", changed, tag="question_mask")
    results = []
    for lang, group in rows.groupby("language"):
        ix = group.index
        y = group.intent_id.to_numpy(int)
        for condition, features in [("original", x), ("marks removed", masked)]:
            h = features[ix]
            reviews = linear_pred(h, gate["review"])
            offset = gate["offsets"][lang] if gate["shift"] else 0
            learned = linear_pred(h - offset, gate["head"]) == 1
            punctuation = marks[ix].to_numpy() if condition == "original" else np.zeros(len(ix), bool)
            for method, inquiry in [("learned", learned), ("punctuation only", punctuation)]:
                pred = np.where(inquiry, 2, reviews)
                scores = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
                results.append(
                    [
                        lang,
                        condition,
                        method,
                        len(ix),
                        int(marks[ix].sum()),
                        scores.mean(),
                        scores[1],
                        scores[2],
                        int(((y == 2) & (pred != 2)).sum()),
                    ]
                )
    report = pd.DataFrame(
        results,
        columns=[
            "language",
            "condition",
            "gate",
            "n",
            "original_marked",
            "macro_f1",
            "factual_f1",
            "inquiry_f1",
            "missed_questions",
        ],
    )
    report.to_csv(OUT / "punctuation_probe.csv", index=False)
    print(report.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
        refined()
        punctuation_probe()
    elif sys.argv[1] == "refined":
        refined()
    elif sys.argv[1] == "probe":
        punctuation_probe()
    else:
        raise SystemExit("Use refined or probe, or omit the argument to run all experiments")
