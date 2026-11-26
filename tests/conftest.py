from pathlib import Path

import pytest

from agentic_rag.config import Settings
from agentic_rag.service import reset_service

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def svc(tmp_path):
    settings = Settings(
        index_path=tmp_path / "index.sqlite",
        sample_dir=ROOT / "data" / "sample",
        eval_path=ROOT / "data" / "eval" / "questions.json",
    )
    return reset_service(settings)
