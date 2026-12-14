"""Invalid inputs must give a readable message, not a crash (HTTP 500).

AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
"""
import io

import pytest

import app as app_module


def post(client, data):
    return client.post("/predict", data=data, content_type="multipart/form-data")


def test_no_file_field(client):
    response = post(client, {})
    assert response.status_code == 400
    assert b"No file was selected" in response.data


def test_empty_filename(client):
    response = post(client, {"image": (io.BytesIO(b""), "")})
    assert response.status_code == 400
    assert b"No file was selected" in response.data


def test_wrong_extension(client):
    response = post(client, {"image": (io.BytesIO(b"hello"), "notes.txt")})
    assert response.status_code == 400
    assert b"Unsupported file type" in response.data


def test_empty_image_file(client):
    response = post(client, {"image": (io.BytesIO(b""), "empty.jpg")})
    assert response.status_code == 400
    assert b"empty" in response.data


def test_corrupt_image_with_jpg_name(client):
    response = post(client, {"image": (io.BytesIO(b"this is not a jpeg"), "fake.jpg")})
    assert response.status_code == 400
    assert b"could not be read as an image" in response.data


def test_file_too_large(client, monkeypatch):
    client.application.config["MAX_CONTENT_LENGTH"] = 1024
    try:
        response = post(client, {"image": (io.BytesIO(b"0" * 5000), "big.jpg")})
    finally:
        client.application.config["MAX_CONTENT_LENGTH"] = app_module.MAX_UPLOAD_MB * 1024 * 1024
    assert response.status_code == 413
    assert b"larger than" in response.data
