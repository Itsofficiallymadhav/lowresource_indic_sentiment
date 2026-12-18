"""Check the extension against the same held-out rows evaluated in Week 4."""

import joblib
import numpy as np
import pandas as pd
from data import LOCAL, NAMES, ORIGINAL, OUT, ROOT, clean, key
from domain import iitp, route_score
from experiment import logits
from features import encode, frame
from intent import massive_data
from predict import (
    INTENTS,
    IndicClassifier,
    classify_intent,
    social_probabilities,
    updated_social,
)
from refine import masked_vectors
from scipy.special import softmax
from sklearn.metrics import f1_score


def paired_interval(y, before, after, seed=42, draws=5000):
    # Resampling the 27 joint outcomes gives the same distribution as resampling rows.
    joint = np.bincount(9 * y + 3 * before + after, minlength=27)
    rng = np.random.default_rng(seed)
    samples = rng.multinomial(len(y), joint / len(y), size=draws).reshape(-1, 3, 3, 3)

    def macro(cm):
        denominator = cm.sum(1) + cm.sum(2)
        return (2 * cm.diagonal(axis1=1, axis2=2) / np.maximum(denominator, 1)).mean(1)

    delta = macro(samples.sum(2)) - macro(samples.sum(3))
    return np.quantile(delta, [0.025, 0.975])


def main(refined=False):
    original = pd.read_csv(ORIGINAL)
    old = pd.read_csv(ROOT / "Week_4/outputs/local/predictions.csv")
    native = pd.read_csv(LOCAL / "native.csv")
    products, _ = iitp()
    assert native.key.is_unique and native.key.notna().all()
    assert set(native.key).isdisjoint(original.text.map(key))
    assert set(native.key).isdisjoint(original.text.map(clean).map(key))
    assert set(native.key).isdisjoint(products.key)
    keys = original.text.map(key)
    assert original[keys.ne("")].groupby(keys).part.nunique().max() == 1
    assert original.groupby("review_id").part.nunique().max() == 1

    data = frame()
    xr, xt = encode("xlmr"), encode("xlmt")
    with np.load(LOCAL / "social_scores.npz") as z:
        valid = np.isfinite(z["frame_index"])
        tuned = np.full((len(data), 3), np.nan)
        tuned[z["frame_index"][valid].astype(int)] = z["logits"][valid]
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as z:
        ox = z["vectors"]
    intent = joblib.load(LOCAL / "closed_matched.joblib")
    report = pd.read_csv(OUT / "final_metrics.csv")
    matched = pd.read_csv(OUT / "intent_matched_metrics.csv")
    original_x = ox
    if refined:
        ox = masked_vectors(original, ox)
        intent = joblib.load(LOCAL / "refined_intent.joblib")
        report = pd.read_csv(OUT / "refined_sentiment_results.csv")
        questions_report = pd.read_csv(OUT / "refined_intent.csv")
    model = IndicClassifier(refined=refined)
    summary = []
    classes = []
    for lang in ["hi", "bn", "mr"]:
        head = joblib.load(LOCAL / (lang + "_final.joblib"))
        s = data[data.language.eq(lang) & data.part.eq("original_test")]
        ix = s.index
        review = route_score(xr[ix], head["domain"]) >= head["threshold"]
        social = social_probabilities(s.text.tolist(), xr[ix], xt[ix], tuned[ix], head)
        initial = social
        if refined:
            extra = model.load(lang + "_expanded")
            social = updated_social(social, xt[ix] if extra["encoder"] == "xlmt" else xr[ix], extra)
        product = softmax(logits(xr[ix], head["review"]) / head["review_temp"], axis=1)
        final = np.where(review[:, None], product, social)
        assert np.isfinite(final).all() and np.allclose(final.sum(1), 1)
        predictions = pd.Series(final.argmax(1), index=s.original_index.astype(int))
        test = original[original.language.eq(lang) & original.part.eq("test")]
        questions = test[test.intent_id.notna()]
        ip = pd.Series(classify_intent(ox[questions.index], intent, lang), index=questions.index)
        if refined:
            earlier = {
                "sentiment": pd.Series(
                    np.where(review[:, None], product, initial).argmax(1), index=predictions.index
                ),
                "intent": pd.Series(
                    classify_intent(original_x[questions.index], model.load("closed_matched"), lang),
                    index=ip.index,
                ),
            }
        # Run real tokenization and both encoders on an independent sample of each source.
        sample = test.groupby("source").sample(n=12, random_state=42)
        live = model.predict(sample.text.tolist(), lang)
        for idx, output in zip(sample.index, live):
            if idx in predictions:
                assert output["sentiment"] == NAMES[predictions[idx]]
            if idx in ip:
                assert output["intent"] == INTENTS[ip[idx]]

        for task, pred, names in [("sentiment", predictions, NAMES), ("intent", ip, INTENTS[:3])]:
            rows = original.loc[pred.index, ["review_id", "language", "source"]].copy()
            rows["after"] = pred
            if refined:
                rows["earlier"] = earlier[task]
            rows["y"] = original.loc[pred.index, "label_id" if task == "sentiment" else "intent_id"].astype(
                int
            )
            prior = old[(old.task == task) & (old.language == lang)]
            pairs = rows.merge(prior, on=["review_id", "language", "source"], validate="one_to_one")
            assert len(pairs) == len(prior) == len(pred)
            assert (pairs.y == pairs.actual).all()
            y, before, after = (pairs[c].to_numpy(int) for c in ["y", "prediction", "after"])
            f1 = f1_score(y, after, average=None, labels=[0, 1, 2])
            baseline = f1_score(y, before, average="macro")
            lo, hi = paired_interval(y, before, after)
            if refined and task == "sentiment":
                expected = report.query(
                    "language == @lang and model == 'refined' and source == 'all original'"
                )
            elif refined:
                expected = questions_report.query("language == @lang and model == 'refined'")
            elif task == "sentiment":
                expected = report.query(
                    "language == @lang and model == 'domain routed' and source == 'all original'"
                )
            else:
                expected = matched.query("language == @lang and task == 'closed' and selected")
            assert len(expected) == 1 and np.isclose(f1.mean(), expected.macro_f1.iloc[0])
            summary.append([task, lang, len(y), baseline, f1.mean(), f1.mean() - baseline, lo, hi])
            if refined:
                first = pairs.earlier.to_numpy(int)
                a, b = paired_interval(y, first, after)
                previous_f1 = f1_score(y, first, average="macro")
                summary[-1].extend([previous_f1, f1.mean() - previous_f1, a, b])
            for k, label in enumerate(names):
                classes.append([task, lang, label, (y == k).sum(), (after == k).sum(), f1[k]])
        print("Passed", lang, len(sample), "live predictions", flush=True)
    # The assistant mode predicts only Inquiry or Action, never sentiment.
    m = massive_data(matched=True)
    with np.load(LOCAL / "massive_matched_xlmr.npz") as z:
        mx = z["vectors"]
    for lang in ["hi", "bn"]:
        rows = m[m.language.eq(lang) & m.part.eq("test")]
        expected = classify_intent(mx[rows.index], model.load("assistant_matched"), lang, True)
        actual = f1_score(rows.label, expected, labels=[2, 3], average="macro")
        ref = matched.query("language == @lang and task == 'assistant' and selected")
        assert np.isclose(actual, ref.macro_f1.iloc[0])
        live = model.predict(rows.text.iloc[:12].tolist(), lang, assistant=True)
        assert live == [{"intent": INTENTS[k]} for k in expected[:12]]
        print("Passed", lang, "assistant test", len(rows), "rows and 12 live predictions")
    result = pd.DataFrame(
        summary,
        columns=["task", "language", "n", "week4", "extension", "gain", "low95", "high95"]
        + (["first_pass", "delta_first", "low_first", "high_first"] if refined else []),
    )
    prefix = "refined_" if refined else ""
    result.to_csv(OUT / (prefix + "paired_results.csv"), index=False)
    pd.DataFrame(classes, columns=["task", "language", "class", "support", "predicted", "f1"]).to_csv(
        OUT / (prefix + "per_class.csv"), index=False
    )
    print(result.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
    main(refined=True)
