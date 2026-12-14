"""Build the ResNet-18 classifier and load the weights exported from Colab.

Everything the training notebook decided (architecture, class list, which
checkpoint was selected) is read from model/config.json and
model/classes.json. Nothing here is typed in by hand.

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import json
from pathlib import Path

import torch
from torch import nn
from torchvision import models

MODEL_DIR = Path(__file__).resolve().parent.parent / "model"


def load_config(model_dir=MODEL_DIR):
    """Read config.json and classes.json and check that they agree."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    classes = json.loads((model_dir / "classes.json").read_text(encoding="utf-8"))
    if config.get("classes") != classes:
        raise ValueError("config.json and classes.json list different classes or a different order.")
    if config.get("architecture") != "resnet18":
        raise ValueError(f"Unsupported architecture: {config.get('architecture')}")
    return config


def build_model(num_classes):
    """Same layout as make_resnet() in the training notebook (Section 5).

    weights=None is important: the notebook used ResNet18_Weights.DEFAULT,
    which downloads ImageNet weights from the internet. The app must work
    offline, and the ImageNet weights would be overwritten by our own
    state_dict anyway, so we only build the empty architecture here.
    """
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def load_model(model_dir=MODEL_DIR, device="cpu"):
    """Return (model, config) with the trained weights loaded, in eval mode."""
    model_dir = Path(model_dir)
    config = load_config(model_dir)
    weights_path = model_dir / f"{config['selected_model']}.pth"
    if not weights_path.exists():
        raise FileNotFoundError(
            f"Weights file not found: {weights_path}. See README section 'Model files'."
        )
    model = build_model(len(config["classes"]))
    # weights_only=True only unpickles tensors, which is the safe way to load a .pth file.
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=True)  # strict: every layer must match
    model.to(device).eval()  # eval: BatchNorm uses its stored statistics, no dropout
    return model, config
