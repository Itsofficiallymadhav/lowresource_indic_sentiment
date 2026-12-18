import hashlib
import json
import sys

import numpy as np
import pandas as pd
import torch
from data import LOCAL, ORIGINAL, ROOT
from transformers import AutoModel, AutoTokenizer

MODEL = {
    "xlmr": ("xlm-roberta-base", "e73636d4f797dec63c3081bb6ed5c7b0bb3f2089"),
    "xlmt": ("cardiffnlp/twitter-xlm-roberta-base", "4c365f1490cb329b52150ad72f922ea467b5f4e6"),
}


def model_cache(name):
    if name == "xlmt":
        return {"cache_dir": str(LOCAL / "hf" / "hub")}
    return {}


def frame():
    native = pd.read_csv(LOCAL / "native.csv")
    # A common pool for the label-budget experiments, independent of the three draws.
    train = native[native.part.eq("train")].groupby(["language", "label"]).sample(n=900, random_state=2027)
    val = native[native.part.eq("val")].groupby(["language", "label"]).sample(n=150, random_state=2027)
    fresh = native[native.part.eq("fresh")]
    selected = pd.concat([train, val, fresh], ignore_index=True)
    selected["review_id"] = selected.key.map(lambda s: hashlib.sha256(s.encode()).hexdigest())
    original = pd.read_csv(ORIGINAL)
    orig = original[
        original.label_id.notna() & ((original.part == "test") | (original.language == "hi"))
    ].copy()
    orig["part"] = "original_" + orig.part
    orig["original_index"] = orig.index
    selected = pd.concat([selected, orig], ignore_index=True)
    selected["label_id"] = selected.label_id.astype(int)
    return selected


def encode(name):
    model_id, rev = MODEL[name]
    data = frame()
    texts = data.text.tolist()
    fingerprint = hashlib.sha256(
        json.dumps([model_id, rev, 128, texts], ensure_ascii=False).encode()
    ).hexdigest()
    path = LOCAL / f"{name}.npz"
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
    vectors = np.empty((len(data), encoder.config.hidden_size), dtype=np.float32)
    if name == "xlmr":
        cached = ROOT / "Week_2/outputs/three_class/vectors_xlm-roberta-base.npz"
        with np.load(cached) as z:
            orig = pd.read_csv(ORIGINAL)
            key = hashlib.sha256(
                json.dumps(
                    orig[["review_id", "language", "text"]].values.tolist(), ensure_ascii=False
                ).encode()
            ).hexdigest()
            assert str(z["input_sha256"]) == key and str(z["revision"]) == rev
            reuse = data.original_index.notna()
            vectors[reuse] = z["vectors"][data.loc[reuse, "original_index"].astype(int)]
        remaining = np.flatnonzero(~reuse)
    else:
        remaining = np.arange(len(data))
    ids = tok([texts[i] for i in remaining], truncation=True, max_length=128)["input_ids"]
    order = np.argsort([len(t) for t in ids])
    with torch.inference_mode():
        for start in range(0, len(order), 32):
            rows = order[start : start + 32]
            batch = tok.pad([{"input_ids": ids[i]} for i in rows], return_tensors="pt").to(device)
            hidden = encoder(**batch).last_hidden_state
            mask = batch.attention_mask.unsqueeze(-1)
            vectors[remaining[rows]] = ((hidden * mask).sum(1) / mask.sum(1)).cpu().numpy()
            if start % 1024 == 0:
                print(name, start, "of", len(order), flush=True)
    assert np.isfinite(vectors).all()
    np.savez(path, vectors=vectors, fingerprint=fingerprint)
    print("Saved", name, vectors.shape, flush=True)
    return vectors


if __name__ == "__main__":
    encode(sys.argv[1])
