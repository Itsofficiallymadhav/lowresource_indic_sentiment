import hashlib
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "Week_4/outputs/adaptation"
OUT.mkdir(parents=True, exist_ok=True)
LOCAL = ROOT / "Week_4/outputs/local/adaptation"
LOCAL.mkdir(parents=True, exist_ok=True)
ORIGINAL = ROOT / "Week_2/data/week2_dataset_three_class.csv"
SENTNOB = (
    "https://huggingface.co/datasets/khondoker/SentNoB/resolve/7f9ab8ccd02457b79cd15d300fc1f0eece47b81b/"
)
MAHASENT = "https://raw.githubusercontent.com/l3cube-pune/MarathiNLP/8ee29fa1329d6a841030eb46659d3c10614b5e59/L3CubeMahaSent%20Dataset/"
SENTIMIX = "https://huggingface.co/datasets/RTT1/SentiMix/resolve/205f0391fc1f10320ec3c10708eaa27e88db04c7/"
NAMES = ["Negative", "Positive", "Neutral"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def key(text):
    text = unicodedata.normalize("NFKC", str(text)).casefold()
    return "".join(c for c in text if unicodedata.category(c)[0] in "LMN")


def clean(text):
    text = unicodedata.normalize("NFC", str(text))
    text = re.sub(r"https?://\S+|www\.\S+|@[\w_]+", " ", text)
    return " ".join(text.split())


def download(name, url):
    path = LOCAL / name
    if not path.exists():
        response = requests.get(url, timeout=120)
        response.raise_for_status()
        path.write_bytes(response.content)
    # Check cached and downloaded files against the pinned source manifests.
    for manifest in ["sources.json", "intent_matched_sources.json"]:
        if (OUT / manifest).exists():
            for entry in json.loads((OUT / manifest).read_text()).values():
                if entry["url"] == url and digest(path) != entry["sha256"]:
                    raise ValueError(f"Source checksum mismatch for {name}")
    return path


def read_sentimix(path):
    rows = []
    for block in re.split(r"\n\s*\n", path.read_text().strip()):
        lines = block.splitlines()
        meta = lines[0].split("\t")
        if len(meta) != 3 or meta[0] != "meta":
            raise ValueError("Unexpected SentiMix row")
        tokens = [line.split("\t")[0] for line in lines[1:] if line.strip()]
        text = " ".join(tokens)
        text = re.sub(r"(?i)https?\s*(?::\s*)?/??/?\s*(?:t\s*\.\s*co|tco)\s*/\s*\S+", " ", text)
        text = re.sub(r"@\s*\w+", " ", text)
        rows.append([text, meta[2].capitalize()])
    return pd.DataFrame(rows, columns=["text", "label"])


def prepare():
    info = json.loads((ROOT / "Week_4/outputs/settings.json").read_text())
    assert digest(ORIGINAL) == info["dataset_sha256"]
    original = pd.read_csv(ORIGINAL)
    # Reserve all original evaluation and training text, not just labelled sentiment.
    blocked = set(original.text.map(key)) | set(original.text.map(clean).map(key))
    # MUBASE is the previously used external Bengali evaluation. Keep it out of all new training.
    mu = ROOT / "Week_3/outputs/local/transfer"
    mubase_url = "https://raw.githubusercontent.com/AridHasan/MUBASE/f312f8c89f38fa1f5ddc8505f3d0633085d83253/Dataset/"
    hashes = {
        "train": "aea5ec9af5233e56e522d30e87ba8f556370ab4d72bafee9fc9461bb16535f9d",
        "dev": "17118c306cf26f9e9b55dfc02e7e669cbf4e574445bb71069918dc0a71dbd62a",
        "test": "a4a963838e0a3fae0aae1c957a487320f73bf8afab34923903573e03d6782573",
    }
    sources = {}
    for split, expected in hashes.items():
        path = mu / (split + ".tsv")
        url = mubase_url + "MUBASE_" + split + ".tsv"
        if not path.exists():
            path = download("MUBASE_" + split + ".tsv", url)
        assert digest(path) == expected
        sources["MUBASE_" + split] = {"url": url, "sha256": expected, "use": "duplicate exclusion only"}
        texts = pd.read_csv(path, sep="\t").text.dropna()
        blocked.update(texts.map(key))
        blocked.update(texts.map(clean).map(key))
    data = []
    for lang, source, base, files in [
        ("hi", "SentiMix", SENTIMIX, ["train_14k_split_conll.txt", "dev_3k_split_conll.txt"]),
        ("bn", "SentNoB", SENTNOB, ["Train.csv", "Val.csv"]),
        ("mr", "MahaSent", MAHASENT, ["tweets-train.csv", "tweets-valid.csv"]),
    ]:
        parts = []
        for part, filename in zip(["train", "val"], files):
            path = download(lang + "_" + filename, base + filename)
            sources[lang + "_" + part] = {"url": base + filename, "sha256": digest(path)}
            frame = read_sentimix(path) if lang == "hi" else pd.read_csv(path)
            if lang == "hi":
                assert frame.label.isin(NAMES).all()
            elif lang == "bn":
                frame = frame.rename(columns={"Data": "text"})
                frame["label"] = frame.Label.map({0: "Neutral", 1: "Positive", 2: "Negative"})
            elif lang == "mr":
                frame = frame.rename(columns={"tweet": "text"})
                frame["label"] = frame.label.map({-1: "Negative", 0: "Neutral", 1: "Positive"})
            assert frame.label.notna().all()
            frame = frame.dropna(subset=["text"])[["text", "label"]]
            frame["part"] = part
            parts.append(frame)
        frame = pd.concat(parts, ignore_index=True)
        frame["text"] = frame.text.map(clean)
        frame["key"] = frame.text.map(key)
        frame = frame[frame.key.ne("") & ~frame.key.isin(blocked)]
        frame = frame[frame.groupby("key").label.transform("nunique").eq(1)]
        # If a training row repeats in validation, keep it only in validation.
        frame = frame.sort_values("part", ascending=False).drop_duplicates("key")
        blocked.update(frame.key)
        # Create a fresh, fixed holdout from the previously unused native training data.
        reserve = frame[frame.part == "train"].groupby("label").sample(n=200, random_state=2026)
        frame.loc[reserve.index, "part"] = "fresh"
        frame["language"], frame["source"] = lang, source
        data.append(frame)
    native = pd.concat(data, ignore_index=True)
    native["label_id"] = native.label.map({name: i for i, name in enumerate(NAMES)})
    assert native.key.is_unique and set(native.key).isdisjoint(set(original.text.map(key)))
    native.to_csv(LOCAL / "native.csv", index=False)
    (OUT / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    counts = native.groupby(["source", "part", "label"]).size().unstack(fill_value=0)
    counts.to_csv(OUT / "native_counts.csv")
    print(counts.to_string(), flush=True)
    return native


if __name__ == "__main__":
    prepare()
