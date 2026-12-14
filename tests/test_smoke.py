"""Smoke tests: the model loads, a prediction has the right shape, the page works.

The synthetic image below only checks that the pipeline runs end to end.
Its prediction means nothing and is not used as a result.

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import io
import math

from PIL import Image

from src.model import load_config


def make_jpeg(size=(320, 240), colour=(120, 110, 90)):
    buffer = io.BytesIO()
    Image.new("RGB", size, colour).save(buffer, format="JPEG")
    return buffer.getvalue()


def test_config_matches_classes():
    config = load_config()
    assert len(config["classes"]) == 9
    assert config["image_size"] == 224


def test_model_is_in_eval_mode_on_cpu(predictor):
    assert not predictor.model.training
    assert next(predictor.model.parameters()).device.type == "cpu"


def test_prediction_probabilities_sum_to_one(predictor):
    result = predictor.predict(make_jpeg())
    probs = list(result["probabilities"].values())
    assert len(probs) == 9
    assert math.isclose(sum(probs), 1.0, abs_tol=1e-5)
    assert result["label"] in predictor.classes
    assert result["confidence"] == max(probs)


def test_png_with_alpha_channel_is_accepted(predictor):
    buffer = io.BytesIO()
    Image.new("RGBA", (100, 100), (10, 200, 10, 128)).save(buffer, format="PNG")
    assert predictor.predict(buffer.getvalue())["label"] in predictor.classes


def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"educational prototype" in response.data


def test_upload_returns_prediction_page(client):
    response = client.post("/predict", data={"image": (io.BytesIO(make_jpeg()), "item.jpg")},
                           content_type="multipart/form-data")
    assert response.status_code == 200
    assert b"Model confidence" in response.data
