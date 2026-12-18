"""Load the Week 3 checkpoints once and predict both labels."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from transformers import AutoModel, AutoTokenizer


class IndicClassifier:
    def __init__(self, device=None):
        out = Path(__file__).resolve().parent / "outputs"
        local = out / "local"
        checkpoint = local / "best_layer_and_heads.pt"
        heads = local / "transfer/heads.npz"
        if not checkpoint.exists() or not heads.exists():
            raise FileNotFoundError("Run Week 3 notebooks A through D to create the local models.")
        info = json.loads((out / "settings.json").read_text())
        name, revision = info["model"], info["revision"]
        with np.load(heads) as saved:
            if ("dataset_sha256" not in saved or "intent_sha256" not in saved
                    or str(saved["revision"]) != revision
                    or str(saved["dataset_sha256"]) != info["dataset_sha256"]
                    or str(saved["intent_sha256"]) != hashlib.sha256(checkpoint.read_bytes()).hexdigest()):
                raise ValueError("Week 3 models do not match. Rerun notebooks A through D.")
        self.labels = info["labels"]
        self.max_length = info["max_length"]
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
        self.encoder = AutoModel.from_pretrained(name, revision=revision).to(self.device).eval()

        # Run the first eleven layers once for both tasks.
        self.sent_layer = self.encoder.encoder.layer[-1]
        self.encoder.encoder.layer = self.encoder.encoder.layer[:-1]
        self.intent_layer = deepcopy(self.sent_layer)
        state = torch.load(checkpoint, map_location=self.device, weights_only=True)
        self.intent_layer.load_state_dict({k.removeprefix("layer."): v for k, v in state.items()
                                           if k.startswith("layer.")})
        self.intent = state["intent.weight"], state["intent.bias"]
        with np.load(heads) as saved:
            def tensor(key):
                return torch.tensor(saved[key], device=self.device, dtype=torch.float32)
            self.base = tensor("W"), tensor("bias")
            self.bengali = tensor("bn_w"), tensor("bn_b")
            self.shift = {lang: tensor(lang) for lang in ["bn", "mr"]}

    @torch.inference_mode()
    def predict(self, texts, language="hi", method=None, batch_size=16):
        """Choose hindi for Hindi training, aligned for Samanantar or bn300 for supervised Bengali."""
        if method is None:
            method = "aligned" if language == "bn" else "hindi"
        if language not in ["hi", "bn", "mr"] or method not in ["hindi", "aligned", "bn300"]:
            raise ValueError("Check the language or sentiment method")
        if method == "bn300" and language != "bn":
            raise ValueError("bn300 is for Bengali only")
        if isinstance(texts, str):
            texts = [texts]
        texts = list(texts)
        if not isinstance(batch_size, int) or batch_size < 1 or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Use nonempty texts and a positive batch size")

        w, b = self.bengali if method == "bn300" else self.base
        if method == "aligned" and language in self.shift:
            b = b + self.shift[language]

        # Predict repeated texts once per call and restore the input order.
        unique = sorted(dict.fromkeys(texts), key=len)
        output = {}
        for start in range(0, len(unique), batch_size):
            items = unique[start:start+batch_size]
            batch = self.tokenizer(items, padding=True, truncation=True, max_length=self.max_length,
                                   return_tensors="pt").to(self.device)
            mask = batch.attention_mask.bool()
            hidden = self.encoder(**batch).last_hidden_state
            attention = (~mask[:, None, None, :]).float() * -10000

            def classify(layer, weight, bias):
                values = layer(hidden, attention_mask=attention)
                if isinstance(values, tuple):
                    values = values[0]
                pooled = (values * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
                return torch.nn.functional.linear(pooled, weight, bias).argmax(1).tolist()

            sent_ids = classify(self.sent_layer, w, b)
            intent_ids = classify(self.intent_layer, *self.intent)
            for text, s, i in zip(items, sent_ids, intent_ids):
                output[text] = self.labels["sentiment"][s], self.labels["intent"][i]
        return pd.DataFrame([output[t] for t in texts], columns=["sentiment", "intent"])
