# AI use: written with help from Claude (Anthropic) for Milestone 3; I reviewed, ran and tested it.
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.model import MODEL_DIR, load_config  # noqa: E402


@pytest.fixture(scope="session")
def predictor():
    config = load_config(MODEL_DIR)
    if not (MODEL_DIR / f"{config['selected_model']}.pth").exists():
        pytest.skip("Trained weights are not in model/; see README 'Model files'.")
    from src.inference import Predictor
    return Predictor()


@pytest.fixture(scope="session")
def client(predictor):
    from app import create_app
    app = create_app(predictor)
    app.config["TESTING"] = True
    return app.test_client()
