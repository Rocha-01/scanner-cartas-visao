import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import CATALOG_FILE  # noqa: E402
from src.models.catalog import CardCatalog  # noqa: E402
from src.models.ocr import try_create_ocr  # noqa: E402


@pytest.fixture(scope="session")
def catalog() -> CardCatalog:
    return CardCatalog.load(CATALOG_FILE)


@pytest.fixture(scope="session")
def ocr():
    engine, reason = try_create_ocr()
    if engine is None:
        pytest.skip(f"Tesseract indisponível: {reason}")
    return engine
