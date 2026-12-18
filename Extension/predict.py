"""Run the supervised extension after fitting its local checkpoints."""

import json
from argparse import ArgumentParser

import joblib
import numpy as np
import torch
from data import LOCAL, NAMES
from domain import route_score
from experiment import fuse, logits, sparse_logits
from features import MODEL, model_cache
from intent import linear_pred
from scipy.special import softmax
from transformers import AutoModel, AutoTokenizer
from tune import SocialModel

INTENTS = ["Opinion", "Factual", "Inquiry", "Action"]


def classify_intent(x, head, language, assistant=False):
    offset = head["offsets"][language] if head["shift"] else 0
    gate = linear_pred(x - offset, head["head"])
    if assistant:
        return gate + 2
    return np.where(gate == 1, 2, linear_pred(x, head["review"]))


def social_probabilities(texts, x, twitter, tuned, head):
    scores = [
        logits(x, head["source"]),
        logits(x, head["dense"]),
        sparse_logits(texts, head["lexical"]),
        logits(twitter, head["tweet"]) if twitter is not None else None,
        tuned,
    ]
    active = np.flatnonzero(head["weights"])
    probs = [softmax(scores[i] / head["scales"][i], axis=1) for i in active]
    return fuse(np.stack(probs), head["weights"][active], head["strength"])


def mlp_logits(x, model):
    z = np.clip((x - model["mean"]) / model["scale"], -6, 6)
    predictions = []
    for w, b, out, bias in model["networks"]:
        hidden = np.maximum(np.einsum("ij,kj->ik", z, w) + b, 0)
        predictions.append(np.einsum("ij,kj->ik", hidden, out) + bias)
    return np.mean(predictions, axis=0)


def updated_social(old, x, model):
    if model["alpha"] == 0:
        return old
    linear = softmax(logits(x, model["linear"]) / model["t1"], axis=1)
    neural = softmax(mlp_logits(x, model) / model["t2"], axis=1)
    expert = model["mix"] * linear + (1 - model["mix"]) * neural
    return (1 - model["alpha"]) * old + model["alpha"] * expert


class IndicClassifier:
    def __init__(self, refined=True):
        self.refined = refined
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.models = {}
        self.heads = {}
        torch.set_num_threads(min(4, torch.get_num_threads()))

    def load(self, name):
        if name not in self.heads:
            self.heads[name] = joblib.load(LOCAL / (name + ".joblib"))
        return self.heads[name]

    def encoder(self, name):
        if name not in self.models:
            model, rev = MODEL[name]
            options = dict(revision=rev, **model_cache(name))
            tok = AutoTokenizer.from_pretrained(model, **options)
            base = AutoModel.from_pretrained(model, add_pooling_layer=False, **options)
            self.models[name] = tok, base.to(self.device).eval()
            if name == "xlmt":
                self.social = SocialModel(base.encoder.layer[-1], base.config.hidden_size)
                state = torch.load(LOCAL / "social_layer.pt", map_location="cpu", weights_only=True)
                self.social.load_state_dict(state)
                self.social.to(self.device).eval()
        return self.models[name]

    @torch.inference_mode()
    def encode(self, texts, name):
        tok, base = self.encoder(name)
        vectors, tuned = [], []
        for i in range(0, len(texts), 32):
            batch = tok(
                texts[i : i + 32], padding=True, truncation=True, max_length=128, return_tensors="pt"
            ).to(self.device)
            result = base(**batch, output_hidden_states=name == "xlmt")
            mask = batch.attention_mask.bool()
            pooled = (result.last_hidden_state * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            vectors.append(pooled.cpu().numpy())
            if name == "xlmt":
                # The training cache stores layer 11 in half precision.
                previous = result.hidden_states[-2].half().float()
                tuned.append(self.social(previous, mask).cpu().numpy())
        return np.vstack(vectors), np.vstack(tuned) if tuned else None

    def predict(self, texts, language="hi", assistant=False):
        """Pass a list of cleaned texts in one language, as in Week 2."""
        if language not in ["hi", "bn", "mr"] or (assistant and language == "mr"):
            raise ValueError("Use hi or bn for assistant mode, hi/bn/mr otherwise")
        if isinstance(texts, str) or any(not isinstance(t, str) or not t.strip() for t in texts):
            raise ValueError("Provide a list of non-empty strings")
        if not texts:
            return []
        x, _ = self.encode(texts, "xlmr")
        intent_x = x
        intent_name = "assistant_matched" if assistant else "closed_matched"
        if self.refined and not assistant:
            intent_name = "refined_intent"
            stripped = [t.replace("?", "").replace("？", "").strip() for t in texts]
            changed = [i for i, t in enumerate(stripped) if t and t != texts[i]]
            if changed:
                intent_x = x.copy()
                intent_x[changed], _ = self.encode([stripped[i] for i in changed], "xlmr")
        intent = classify_intent(intent_x, self.load(intent_name), language, assistant)
        if assistant:
            return [{"intent": INTENTS[k]} for k in intent]

        head = self.load(language + "_final")
        reviews = route_score(x, head["domain"]) >= head["threshold"]
        probs = softmax(logits(x, head["review"]) / head["review_temp"], axis=1)
        ix = np.flatnonzero(~reviews)
        if len(ix):
            social = [texts[i] for i in ix]
            if np.any(head["weights"][3:]):
                twitter, tuned = self.encode(social, "xlmt")
            else:
                twitter, tuned = None, None
            probs[ix] = social_probabilities(social, x[ix], twitter, tuned, head)
            if self.refined:
                update = self.load(language + "_expanded")
                features = twitter if update["encoder"] == "xlmt" else x[ix]
                probs[ix] = updated_social(probs[ix], features, update)
        return [
            {
                "sentiment": NAMES[p.argmax()],
                "confidence": float(p.max()),
                "intent": INTENTS[k],
                "domain": "review" if review else "social",
            }
            for p, k, review in zip(probs, intent, reviews)
        ]


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--language", choices=["hi", "bn", "mr"], default="hi")
    parser.add_argument("--assistant", action="store_true")
    parser.add_argument("text", nargs="+")
    args = parser.parse_args()
    results = IndicClassifier().predict(args.text, args.language, args.assistant)
    print(json.dumps(results, ensure_ascii=False, indent=2))
