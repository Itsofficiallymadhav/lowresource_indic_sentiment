"""Second-pass training with the original partitions and test rows."""

import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import requests
import torch
from data import LOCAL, ORIGINAL, OUT, ROOT, key
from domain import extra_eval, extra_features, route_score
from experiment import dense_model, logits, temperature
from features import encode, frame
from final import dev_score
from intent import linear, linear_pred, massive_data
from predict import classify_intent, mlp_logits, social_probabilities, updated_social
from scipy.special import softmax
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler
from torch import nn


def remaining(data, lang):
    native = pd.read_csv(LOCAL / "native.csv")
    train = native[native.part.eq("train") & native.language.eq(lang)]
    pool = data[data.part.eq("train") & data.language.eq(lang)]
    rest = train[~train.key.isin(pool.key)].reset_index(drop=True)
    assert len(rest) + len(pool) == len(train)
    return rest


def extra_train(data, lang):
    rest = remaining(data, lang)
    name = "xlmt" if lang == "hi" else "xlmr"
    return rest, extra_features(name, rest, tag="expanded_" + lang)


SQUAD = "https://huggingface.co/datasets/l3cube-pune/indic-squad/resolve/f5973900b6c0e3caf6a1698b49a3309bad3ae849/"


def training_questions(original, massive):
    # Only the first 16 MiB of each pinned training split is needed.
    size = 16 * 1024**2
    manifest = OUT / "question_sources.json"
    checks = json.loads(manifest.read_text()) if manifest.exists() else {}
    blocked = set(original.text.map(key)) | set(massive.key) | set(pd.read_csv(LOCAL / "native.csv").key)
    records = []
    for lang, name in [("hi", "Hindi"), ("bn", "Bengali"), ("mr", "Marathi")]:
        url = SQUAD + name + "/train.json"
        path = LOCAL / (name + "_prefix.bin")
        if not path.exists():
            with requests.get(url, stream=True, timeout=90) as response:
                response.raise_for_status()
                contents = next(response.iter_content(size))
                assert len(contents) == size
                path.write_bytes(contents)
        raw = path.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        if lang in checks:
            assert checks[lang]["sha256"] == sha
        checks[lang] = {"url": url, "bytes": size, "sha256": sha}
        # Discard the final, incomplete JSON record.
        end = raw.rindex(b"\n    },\n    {")
        for row in json.loads(raw[:end] + b"\n    }]"):
            text = " ".join(row["question"].split())
            k = key(text)
            if not k or k in blocked:
                continue
            blocked.add(k)
            # Translations of the same English question always share a partition.
            h = hashlib.sha256(row["id"].encode()).hexdigest()
            part = "train" if int(h[:8], 16) % 10 < 7 else "val" if int(h[:8], 16) % 10 < 9 else "reserve"
            records.append([lang, part, row["id"], text])
    manifest.write_text(json.dumps(checks, indent=2) + "\n")
    pool = pd.DataFrame(records, columns=["language", "part", "id", "text"])
    frames = []
    for part, n in [("train", 1200), ("val", 300), ("reserve", 300)]:
        frames.append(pool[pool.part.eq(part)].groupby("language").sample(n=n, random_state=17))
    qa = pd.concat(frames, ignore_index=True)
    assert qa.groupby("id").part.nunique().max() == 1 and qa.text.map(key).is_unique
    qa["text"] = qa.text.str.replace(r"[?？]", "", regex=True).str.strip()
    assert qa.text.ne("").all()
    return qa


def question_data():
    original = pd.read_csv(ORIGINAL)
    massive = massive_data(True)
    qa = training_questions(original, massive)
    qx = extra_features("xlmr", qa, tag="squad")
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as f:
        ox = f["vectors"]
    mx = extra_features("xlmr", massive, tag="massive_matched")
    return original, ox, massive, mx, qa, qx


def masked_vectors(original, ox):
    # Use the same question-mark removal in training, validation and prediction.
    out = ox.copy()
    for part in ["train", "val", "test"]:
        rows = original[
            original.part.eq(part) & original.intent_id.notna() & original.text.str.contains(r"[?？]")
        ].copy()
        rows["text"] = rows.text.str.replace(r"[?？]", "", regex=True).str.strip()
        if len(rows):
            tag = "question_mask" if part == "test" else "masked_" + part
            out[rows.index] = extra_features("xlmr", rows, tag=tag)
    return out


def fit_questions():
    original, ox, massive, mx, qa, qx = question_data()
    masked = masked_vectors(original, ox)
    reviews = original[original.intent_id.isin([0, 1])]
    rt = reviews[reviews.part.eq("train")]
    rv = reviews[reviews.part.eq("val")]
    requests = massive[massive.label.eq(2)]
    prior = joblib.load(LOCAL / "closed_matched.joblib")
    # Compare settings using held-out reviews, assistant requests and encyclopedic questions.
    # Every language contributes equally within each source.
    candidates = []
    valid = []
    for kind in ["previous", "QA only", "QA and MASSIVE"]:
        if kind == "previous":
            gate = prior["head"]
        else:
            questions = qx[qa.part.eq("train")]
            if kind == "QA and MASSIVE":
                questions = np.vstack([questions, mx[requests[requests.part.eq("train")].index]])
            targets = np.r_[np.zeros(len(rt)), np.ones(len(questions))]
            gate = linear(np.vstack([masked[rt.index], questions]), targets.astype(int))
        scores = []
        for source, df, x in [("IndicSQuAD", qa, qx), ("MASSIVE", requests, mx)]:
            for lang, g in df[df.part.eq("val")].groupby("language"):
                rs = rv[rv.language.eq(lang)]
                y = np.r_[np.zeros(len(rs)), np.ones(len(g))]
                p = linear_pred(np.vstack([masked[rs.index], x[g.index]]), gate)
                f = f1_score(y, p, average="macro")
                scores.append(f)
                valid.append([kind, source, lang, len(y), f])
        candidates.append((np.mean(scores), kind, gate))
    _, best, gate = max(candidates, key=lambda a: a[0])
    v = pd.DataFrame(valid, columns=["training", "validation_questions", "language", "n", "gate_macro_f1"])
    v["selected"] = v.training.eq(best)
    v.to_csv(OUT / "question_validation.csv", index=False)
    print(v.groupby("training").gate_macro_f1.mean(), best, flush=True)
    # One shared review threshold, chosen on the original development reviews only.
    w, b = prior["review"]
    thresholds = []
    for t in [0, 0.5, 1, 1.5, 2, -0.5]:
        scores = []
        for lang, g in rv.groupby("language"):
            p = linear_pred(masked[g.index], (w, b - t))
            scores.append(f1_score(g.intent_id, p, average="macro"))
        thresholds.append((np.mean(scores), t))
    _, t = max(thresholds, key=lambda a: a[0])
    head = {"head": gate, "review": (w, b - t), "shift": False, "training": best, "threshold": t}
    joblib.dump(head, LOCAL / "refined_intent.joblib")
    print("Review threshold", t, "validation", thresholds, flush=True)
    rows = []
    for lang, g in original[original.intent_id.notna() & original.part.eq("test")].groupby("language"):
        y = g.intent_id.to_numpy(int)
        for model, x, h in [
            ("previous", ox, prior),
            ("previous masked", masked, prior),
            ("new gate", masked, {**head, "review": prior["review"]}),
            ("refined", masked, head),
        ]:
            p = classify_intent(x[g.index], h, lang)
            f = f1_score(y, p, labels=[0, 1, 2], average=None, zero_division=0)
            held = qa[qa.part.eq("reserve") & qa.language.eq(lang)]
            recall = linear_pred(qx[held.index], h["head"]).mean()
            rows.append(
                [
                    lang,
                    model,
                    len(y),
                    accuracy_score(y, p),
                    f.mean(),
                    *f,
                    int(((y == 2) & (p != 2)).sum()),
                    recall,
                ]
            )
    result = pd.DataFrame(
        rows,
        columns=[
            "language",
            "model",
            "n",
            "accuracy",
            "macro_f1",
            "opinion_f1",
            "factual_f1",
            "inquiry_f1",
            "missed_questions",
            "reserve_question_recall",
        ],
    )
    result.to_csv(OUT / "refined_intent.csv", index=False)
    print(result.round(4).to_string(index=False), flush=True)


def fit_expanded(x, y):
    # Small networks on frozen vectors keep the extra training feasible on a CPU.
    torch.set_num_threads(2)
    scaler = StandardScaler().fit(x)
    features = torch.tensor(np.clip(scaler.transform(x), -6, 6), dtype=torch.float32)
    labels = torch.tensor(y, dtype=torch.long)
    weights = torch.tensor(len(y) / (3 * np.bincount(y)), dtype=torch.float32)
    models = []
    for seed in [42, 43, 44]:
        torch.manual_seed(seed)
        model = nn.Sequential(
            nn.Dropout(0.25), nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Dropout(0.4), nn.Linear(128, 3)
        )
        opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.02)
        for epoch in range(6):
            for ids in torch.randperm(len(y)).split(128):
                opt.zero_grad(set_to_none=True)
                loss = nn.functional.cross_entropy(model(features[ids]), labels[ids], weight=weights)
                assert torch.isfinite(loss)
                loss.backward()
                opt.step()
        models.append([v.detach().numpy().copy() for v in model.parameters()])
    return {
        "linear": dense_model(x, y),
        "networks": models,
        "mean": scaler.mean_.astype("float32"),
        "scale": scaler.scale_.astype("float32"),
    }


def sentiment(lang):
    data = frame()
    new, new_x = extra_train(data, lang)
    encoder = "xlmt" if lang == "hi" else "xlmr"
    vectors = {name: encode(name) for name in ["xlmr", "xlmt"]}
    old = joblib.load(LOCAL / (lang + "_final.joblib"))
    native = data.language.eq(lang)
    train = data.index[
        native & (data.part.eq("train") | (data.part.eq("original_train") & data.source.eq("UMSAB")))
    ]
    x = np.vstack([vectors[encoder][train], new_x])
    y = np.r_[data.loc[train, "label_id"].to_numpy(int), new.label_id.to_numpy(int)]
    update = fit_expanded(x, y)
    update["encoder"] = encoder
    val = data.index[
        native & (data.part.eq("val") | (data.part.eq("original_val") & data.source.eq("UMSAB")))
    ]
    test = data.index[native & data.part.isin(["original_test", "fresh"])]
    ids = val.append(test)
    additional = extra_eval()
    ext = additional.index[additional.language.eq(lang)]
    rows = pd.concat([data.loc[ids], additional.loc[ext]], ignore_index=True)
    features = {
        name: np.vstack([vectors[name][ids], extra_features(name, additional)[ext]]) for name in vectors
    }
    with np.load(LOCAL / "social_scores.npz") as z:
        a, b = z["frame_index"], z["extra_index"]
        scores = z["logits"]
        main = np.full((len(data), 3), np.nan)
        other = np.full((len(additional), 3), np.nan)
        main[a[np.isfinite(a)].astype(int)] = scores[np.isfinite(a)]
        other[b[np.isfinite(b)].astype(int)] = scores[np.isfinite(b)]
    tuned = np.vstack([main[ids], other[ext]])
    assert np.isfinite(tuned).all()
    xr = features["xlmr"]
    social = social_probabilities(rows.text.tolist(), xr, features["xlmt"], tuned, old)
    review = softmax(logits(xr, old["review"]) / old["review_temp"], axis=1)
    route = route_score(xr, old["domain"]) >= old["threshold"]
    n = len(val)
    target = rows.label_id.to_numpy(int)
    groups = rows.source.to_numpy()[:n]
    full = features[encoder]
    raw1 = logits(full, update["linear"])
    raw2 = mlp_logits(full, update)
    update["t1"] = temperature(raw1[:n], target[:n])
    update["t2"] = temperature(raw2[:n], target[:n])
    # Include the previous mixture at alpha=0. Choose on validation before scoring test rows.
    choices = []
    for alpha in [0, 0.25, 0.5, 0.75, 1]:
        for mix in [0, 0.5, 1] if alpha else [0]:
            p = updated_social(social[:n], full[:n], {**update, "alpha": alpha, "mix": mix})
            pred = np.where(route[:n], review[:n].argmax(1), p.argmax(1))
            choices.append([lang, len(y), alpha, mix, dev_score(target[:n], pred, groups)])
    best = max(choices, key=lambda v: v[-1])
    update["alpha"], update["mix"] = best[2:4]
    joblib.dump(update, LOCAL / (lang + "_expanded.joblib"))
    valid = pd.DataFrame(
        choices, columns=["language", "train", "alpha", "linear_fraction", "validation_macro_f1"]
    )
    valid["selected"] = valid.index == valid.validation_macro_f1.idxmax()
    valid.to_csv(LOCAL / (lang + "_expanded_validation.csv"), index=False)
    refined = updated_social(social, full, update)
    report = []
    test_rows = rows.iloc[n:]
    subsets = [(s, p, g.index) for (s, p), g in test_rows.groupby(["source", "part"])]
    subsets.append(("all original", "original_test", test_rows.index[test_rows.part.eq("original_test")]))
    for name, part, i in subsets:
        for method, probs in [("previous", social), ("refined", refined)]:
            pred = np.where(route[i], review[i].argmax(1), probs[i].argmax(1))
            f = f1_score(target[i], pred, labels=[0, 1, 2], average=None, zero_division=0)
            report.append(
                [
                    lang,
                    name,
                    part,
                    method,
                    len(i),
                    accuracy_score(target[i], pred),
                    f[np.unique(target[i])].mean(),
                    f[2] if 2 in target[i] else np.nan,
                ]
            )
    result = pd.DataFrame(
        report, columns=["language", "source", "part", "model", "n", "accuracy", "macro_f1", "neutral_f1"]
    )
    result.to_csv(LOCAL / (lang + "_expanded_results.csv"), index=False)
    print("Selected", best, flush=True)
    print(result.round(4).to_string(index=False), flush=True)


def combine():
    for name in ["validation", "results"]:
        dfs = [pd.read_csv(LOCAL / (l + "_expanded_" + name + ".csv")) for l in ["hi", "bn", "mr"]]
        pd.concat(dfs, ignore_index=True).to_csv(OUT / ("refined_sentiment_" + name + ".csv"), index=False)


if __name__ == "__main__":
    fit_questions()
    for lang in ["bn", "mr", "hi"]:
        sentiment(lang)
    combine()
