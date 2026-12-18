import hashlib
import json
from copy import deepcopy

import numpy as np
import pandas as pd
import torch
from data import LOCAL, OUT
from domain import extra_eval
from experiment import (
    macro,
)
from features import MODEL, frame, model_cache
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

SEED = 42


def tune_data():
    d = frame()
    # Train the social classifier only on genuine tweet/comment labels.
    keep = d.part.isin(["train", "val", "fresh", "original_test"])
    keep |= d.part.isin(["original_train", "original_val"]) & d.source.eq("UMSAB")
    d = d[keep].copy()
    d["frame_index"] = d.index
    additional = extra_eval()
    additional["extra_index"] = additional.index
    additional["part"] = "extra_test"
    return pd.concat([d, additional], ignore_index=True)


def get_cache(data, encoder, tok, device):
    path = LOCAL / "social_tokens.npz"
    fingerprint = hashlib.sha256(
        json.dumps([MODEL["xlmt"], 128, data.text.tolist()], ensure_ascii=False).encode()
    ).hexdigest()
    if path.exists():
        with np.load(path) as z:
            assert str(z["fingerprint"]) == fingerprint
            return z["tokens"], z["offsets"]
    ids = tok(data.text.tolist(), truncation=True, max_length=128)["input_ids"]
    lengths = np.array(list(map(len, ids)))
    offsets = np.r_[0, lengths.cumsum()]
    values = np.empty((offsets[-1], encoder.config.hidden_size), dtype=np.float16)
    order = np.argsort(lengths)
    layers = encoder.encoder.layer
    encoder.encoder.layer = layers[:11]
    try:
        with torch.inference_mode():
            for i in range(0, len(order), 32):
                ix = order[i : i + 32]
                batch = tok.pad([{"input_ids": ids[k]} for k in ix], return_tensors="pt").to(device)
                hidden = encoder(**batch).last_hidden_state.cpu().numpy()
                for row, h in zip(ix, hidden):
                    values[offsets[row] : offsets[row + 1]] = h[: lengths[row]]
                if i % 2048 == 0:
                    print("Token cache", i, "of", len(order), flush=True)
    finally:
        encoder.encoder.layer = layers
    assert np.isfinite(values).all()
    np.savez(path, tokens=values, offsets=offsets, fingerprint=fingerprint)
    return values, offsets


class SocialModel(nn.Module):
    def __init__(self, layer, dimension):
        super().__init__()
        self.layer = deepcopy(layer)
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(dimension, 3)

    def forward(self, x, mask):
        h = self.layer(x, attention_mask=(~mask[:, None, None, :]).float() * -10000)
        if isinstance(h, tuple):
            h = h[0]
        x = (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
        return self.head(self.dropout(x))


def main():
    d = tune_data()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(min(4, torch.get_num_threads()))
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model_name, rev = MODEL["xlmt"]
    tok = AutoTokenizer.from_pretrained(model_name, revision=rev, **model_cache("xlmt"))
    base = (
        AutoModel.from_pretrained(model_name, revision=rev, add_pooling_layer=False, **model_cache("xlmt"))
        .to(device)
        .eval()
    )
    values, offsets = get_cache(d, base, tok, device)
    m = SocialModel(base.encoder.layer[-1], base.config.hidden_size).to(device)
    del base

    def batch(ix):
        lens = np.diff(offsets)[ix]
        a = np.zeros((len(ix), max(lens), 768), dtype=np.float32)
        for j, row in enumerate(ix):
            a[j, : lens[j]] = values[offsets[row] : offsets[row + 1]]
        mask = np.arange(a.shape[1]) < lens[:, None]
        return torch.from_numpy(a).to(device), torch.from_numpy(mask).to(device)

    def batches(ix, shuffle=False):
        length = np.diff(offsets)[ix]
        if shuffle:
            length = length + rng.uniform(0, 10, len(ix))
        rows = ix[np.argsort(length)]
        parts = [rows[i : i + 32] for i in range(0, len(rows), 32)]
        if shuffle:
            rng.shuffle(parts)
        return parts

    @torch.inference_mode()
    def predict(ix):
        m.eval()
        score = np.empty((len(ix), 3), dtype=np.float32)
        index = pd.Index(ix)
        for part in batches(ix):
            score[index.get_indexer(part)] = m(*batch(part)).cpu().numpy()
        assert np.isfinite(score).all()
        return score

    train = d.index[d.part.isin(["train", "original_train"])].to_numpy()
    val = d.index[d.part.isin(["val", "original_val"])].to_numpy()
    y = d.label_id.to_numpy(int)
    # Equalise the contribution from each language/class, including the extra original Hindi tweets.
    counts = d.loc[train].groupby(["language", "label_id"]).size()
    sample = np.array(
        [len(train) / (len(counts) * counts[lang, k]) for lang, k in zip(d.language[train], y[train])]
    )
    weights = dict(zip(train, sample))
    opt = torch.optim.AdamW(
        [{"params": m.layer.parameters(), "lr": 2e-5}, {"params": m.head.parameters(), "lr": 5e-4}],
        weight_decay=0.01,
    )
    epochs = 4
    updates = len(batches(train)) * epochs
    scheduler = get_linear_schedule_with_warmup(opt, int(0.1 * updates), updates)
    history = []
    best = -1
    for epoch in range(1, epochs + 1):
        m.train()
        total = 0
        for j, ix in enumerate(batches(train, True)):
            opt.zero_grad(set_to_none=True)
            score = m(*batch(ix))
            target = torch.tensor(y[ix], device=device)
            w = torch.tensor([weights[k] for k in ix], dtype=torch.float32, device=device)
            loss = (nn.functional.cross_entropy(score, target, reduction="none") * w).mean()
            assert torch.isfinite(loss)
            loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1, error_if_nonfinite=True)
            opt.step()
            scheduler.step()
            total += float(loss.detach()) * len(ix)
            if j % 100 == 0:
                print(
                    "Epoch",
                    epoch,
                    j,
                    "of",
                    len(batches(train)),
                    "loss",
                    round(float(loss.detach()), 4),
                    flush=True,
                )
        score = predict(val)
        predict_y = score.argmax(1)
        parts = d.loc[val].groupby(["language", "source"]).indices
        scores = {src: macro(y[val][idx], predict_y[idx]) for (lang, src), idx in parts.items()}
        mean = float(np.mean(list(scores.values())))
        history.append({"epoch": epoch, "loss": total / len(train), **scores, "mean": mean})
        print("Validation", epoch, scores, "mean", mean, flush=True)
        pd.DataFrame(history).to_csv(OUT / "social_training.csv", index=False)
        if mean > best:
            best = mean
            torch.save(m.state_dict(), LOCAL / "social_layer.pt")
    m.load_state_dict(torch.load(LOCAL / "social_layer.pt", map_location=device, weights_only=True))
    all_rows = np.arange(len(d))
    score = predict(all_rows)
    np.savez(
        LOCAL / "social_scores.npz",
        logits=score,
        frame_index=d.frame_index.to_numpy(float),
        extra_index=d.extra_index.to_numpy(float),
        fingerprint=hashlib.sha256(json.dumps(d.text.tolist(), ensure_ascii=False).encode()).hexdigest(),
    )
    records = []
    for (lang, source, part), g in d[~d.part.isin(["train", "original_train"])].groupby(
        ["language", "source", "part"]
    ):
        p = score[g.index].argmax(1)
        actual = g.label_id.to_numpy(int)
        f = f1_score(actual, p, labels=[0, 1, 2], average=None, zero_division=0)
        records.append(
            [lang, source, part, len(g), accuracy_score(actual, p), f[np.unique(actual)].mean(), f[2]]
        )
    pd.DataFrame(
        records, columns=["language", "source", "part", "n", "accuracy", "macro_f1", "neutral_f1"]
    ).to_csv(OUT / "social_tuned_metrics.csv", index=False)
    print("Completed XLM-T last layer", flush=True)


if __name__ == "__main__":
    main()
