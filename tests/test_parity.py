"""Parity: the app gives the same probabilities as the notebook.

tests/parity_images/parity_reference.json is written by
notebook/parity_reference.ipynb on Colab. This test runs the same images
through src/ (the code the Flask app uses) and compares every class
probability. Tolerance 1e-3 means agreement to about three decimal places.

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import json
from pathlib import Path

import pytest

PARITY_DIR = Path(__file__).resolve().parent / "parity_images"
REFERENCE = PARITY_DIR / "parity_reference.json"
TOLERANCE = 1e-3


def load_reference():
    if not REFERENCE.exists():
        pytest.skip("No parity_reference.json yet: run notebook/parity_reference.ipynb on Colab first.")
    return json.loads(REFERENCE.read_text(encoding="utf-8"))


def test_reference_has_three_images():
    reference = load_reference()
    assert len(reference["images"]) >= 3


def test_same_class_order(predictor):
    assert load_reference()["classes"] == predictor.classes


def test_probabilities_match_notebook(predictor):
    reference = load_reference()
    for name, expected in reference["images"].items():
        actual = predictor.predict(PARITY_DIR / name)["probabilities"]
        actual = [actual[c] for c in reference["classes"]]
        worst = max(abs(a - e) for a, e in zip(actual, expected))
        print(f"{name}: largest difference {worst:.2e}")
        assert worst < TOLERANCE, f"{name}: difference {worst:.2e} is above {TOLERANCE}"
