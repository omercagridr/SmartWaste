"""Convert the trained ResNet-18 to Core ML for the iPhone app.

Run from the repository root, in an environment with scripts/requirements-coreml.txt:
    python scripts/export_coreml.py

The weights are not retrained or changed. Normalisation and softmax are put
inside the converted model, so the iPhone app only has to supply a resized
RGB image with values 0-255. Class names and image size are stored in the
model's metadata, so they are not typed into the Swift code either.

AI use: written with help from Claude (Anthropic) for Milestone 4.
"""
import json
import sys
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import load_model  # noqa: E402

OUTPUT = ROOT / "ios" / "SmartWaste" / "Model" / "SmartWaste.mlpackage"


class PhoneModel(nn.Module):
    """ToTensor + Normalize + ResNet-18 + softmax in one module."""

    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        # (x / 255 - mean) / std, with one mean and std per colour channel.
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1) * 255)

    def forward(self, rgb):
        return torch.softmax(self.model((rgb - self.mean) / self.std), dim=1)


def main():
    model, config = load_model()
    phone_model = PhoneModel(model, config["mean"], config["std"]).eval()
    size = config["image_size"]
    example = torch.randint(0, 256, (1, 3, size, size)).float()

    with torch.inference_mode():
        traced = torch.jit.trace(phone_model, example)

    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="rgb", shape=example.shape, dtype=np.float32)],
        outputs=[ct.TensorType(name="probabilities", dtype=np.float32)],
        minimum_deployment_target=ct.target.iOS17,
        # 32-bit keeps the numbers as close as possible to the notebook.
        compute_precision=ct.precision.FLOAT32,
    )
    mlmodel.short_description = "SmartWaste ResNet-18 (partial fine-tuning), 9 RealWaste classes"
    mlmodel.user_defined_metadata["classes"] = json.dumps(config["classes"])
    mlmodel.user_defined_metadata["image_size"] = str(size)
    mlmodel.save(str(OUTPUT))
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
