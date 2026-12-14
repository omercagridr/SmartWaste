"""Load the model once and run predictions on CPU.

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import time

import torch

from src.model import MODEL_DIR, load_model
from src.preprocessing import build_transform, open_image


class Predictor:
    def __init__(self, model_dir=MODEL_DIR, device="cpu"):
        # Loading takes a moment, so this happens once when the app starts,
        # not on every request.
        self.device = torch.device(device)
        self.model, self.config = load_model(model_dir, self.device)
        self.classes = self.config["classes"]
        self.transform = build_transform(self.config)

    @torch.inference_mode()
    def probabilities(self, image):
        """Softmax probabilities for one PIL image, in classes.json order."""
        x = self.transform(image).unsqueeze(0).to(self.device)  # add batch dimension
        logits = self.model(x)
        return torch.softmax(logits, dim=1)[0].cpu().tolist()

    def predict(self, source, top_k=3):
        """source: a file path or raw bytes. Returns a dict for the template."""
        image = open_image(source)
        start = time.perf_counter()
        probs = self.probabilities(image)
        elapsed_ms = (time.perf_counter() - start) * 1000
        ranked = sorted(zip(self.classes, probs), key=lambda pair: pair[1], reverse=True)
        return {
            "label": ranked[0][0],
            "confidence": ranked[0][1],
            "top_k": [{"label": c, "probability": p} for c, p in ranked[:top_k]],
            "probabilities": dict(zip(self.classes, probs)),
            "inference_ms": elapsed_ms,
        }
