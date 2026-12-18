import joblib
import numpy as np
import pandas as pd
from data import LOCAL, ORIGINAL, OUT, ROOT
from domain import iitp
from experiment import dense_model, logits, macro
from scipy.optimize import minimize
from scipy.special import log_softmax
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import StandardScaler


def fit_consistent(x, y, weight, groups, strength):
    # Each group contains translations of a training review in the three languages.
    sc = StandardScaler().fit(x, sample_weight=weight)
    z = sc.transform(x).astype(np.float64)
    class_weight = weight / (3 * np.bincount(y, weights=weight)[y])
    reg = 1 / (0.01 * weight.sum())
    dif = np.vstack([z[g[1:]] - z[g[0]] for g in groups])
    cov = np.einsum("ni,nj->ij", dif, dif, optimize=True) / len(dif)
    rows = np.arange(len(y))

    def objective(flat):
        w = flat.reshape(-1, 3)
        p = log_softmax(np.einsum("ij,jk->ik", z, w[:-1]) + w[-1], axis=1)
        cw = np.einsum("ij,jk->ik", cov, w[:-1])
        value = (
            -(class_weight * p[rows, y]).sum()
            + reg * (w[:-1] ** 2).sum() / 2
            + strength * (w[:-1] * cw).sum() / 2
        )
        d = np.exp(p)
        d[rows, y] -= 1
        d *= class_weight[:, None]
        grad = np.vstack([np.einsum("ij,ik->jk", z, d) + reg * w[:-1] + strength * cw, d.sum(0)])
        return value, grad.ravel()

    fit = minimize(
        objective,
        np.zeros((x.shape[1] + 1) * 3),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 1000, "gtol": 1e-5, "ftol": 1e-12},
    )
    assert fit.success and np.isfinite(fit.x).all(), fit.message
    w = fit.x.reshape(-1, 3)
    a = w[:-1].T / sc.scale_
    return a, w[-1] - (a * sc.mean_).sum(1)


def main():
    d = pd.read_csv(ORIGINAL)
    with np.load(ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz") as f:
        x = f["vectors"]
    reviews = d[d.source.eq("IndicSentiment") & d.label_id.notna()]
    train = (
        reviews[reviews.part.eq("train")].sort_values(["review_id", "language"]).reset_index(names="row")
    )
    assert train.groupby("review_id").language.nunique().eq(3).all()
    assert train.groupby("review_id").label_id.nunique().eq(1).all()
    groups = [g.index.to_numpy() for _, g in train.groupby("review_id")]
    review, rx = iitp()
    rt = review.part.eq("train")
    rv = review.part.eq("valid")
    hi = d[d.language.eq("hi") & d.part.eq("train") & d.label_id.notna()]
    prior = dense_model(x[hi.index], hi.label_id.to_numpy(int))
    xt = np.vstack([x[train.row], rx[rt]])
    y = np.r_[train.label_id.to_numpy(int), review.loc[rt, "label_id"].to_numpy(int)]
    weight = np.r_[np.full(len(train), 1 / 3), np.full(rt.sum(), 0.25)]
    heads = {"Hindi-only": prior}
    for strength in [0, 0.01, 0.1, 1]:
        heads["lambda=" + str(strength)] = fit_consistent(xt, y, weight, groups, strength)
    validation = []
    for name, head in heads.items():
        row = [name]
        for lang in ["hi", "bn", "mr"]:
            g = reviews[reviews.language.eq(lang) & reviews.part.eq("val")]
            row.append(
                f1_score(g.label_id, logits(x[g.index], head).argmax(1), labels=[0, 1], average="macro")
            )
        row.append(macro(review.loc[rv, "label_id"], logits(rx[rv], head).argmax(1)))
        validation.append(row)
    v = pd.DataFrame(validation, columns=["model", "hi", "bn", "mr", "iitp"])
    v["mean"] = v[["hi", "bn", "mr", "iitp"]].mean(axis=1)
    baseline = v.iloc[0][["hi", "bn", "mr"]].astype(float).to_numpy()
    v["eligible"] = (v[["hi", "bn", "mr"]].to_numpy() >= baseline[None, :] - 0.02).all(axis=1)
    selected = v.loc[v[v.eligible]["mean"].idxmax(), "model"]
    v["selected"] = v.model.eq(selected)
    v.to_csv(OUT / "parallel_validation.csv", index=False)
    print(v.round(4).to_string(index=False), flush=True)
    joblib.dump({"head": heads[selected], "selected": selected}, LOCAL / "parallel_review.joblib")
    result = []
    for name, head in heads.items():
        p = reviews[reviews.part.eq("test")].copy()
        p["pred"] = logits(x[p.index], head).argmax(1)
        aligned = p.pivot(index="review_id", columns="language", values="pred")
        for lang, g in p.groupby("language"):
            f = f1_score(g.label_id, g.pred, labels=[0, 1], average="macro")
            result.append(
                [
                    name,
                    lang,
                    "IndicSentiment",
                    len(g),
                    accuracy_score(g.label_id, g.pred),
                    f,
                    (aligned[lang] == aligned.hi).mean(),
                ]
            )
        test = review.part.eq("test")
        actual = review.loc[test, "label_id"]
        pred = logits(rx[test], head).argmax(1)
        result.append(
            [name, "hi", "IITP", len(actual), accuracy_score(actual, pred), macro(actual, pred), np.nan]
        )
    result = pd.DataFrame(
        result, columns=["model", "language", "source", "n", "accuracy", "macro_f1", "agreement_with_hi"]
    )
    result.to_csv(OUT / "parallel_metrics.csv", index=False)
    print(result.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
