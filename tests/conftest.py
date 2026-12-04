from __future__ import annotations

import pytest

from omnilocal.inference.mock import MockTextEmbeddingEngine, MockVisionEmbeddingEngine


@pytest.fixture
def text_engine() -> MockTextEmbeddingEngine:
    return MockTextEmbeddingEngine()


@pytest.fixture
def vision_engine() -> MockVisionEmbeddingEngine:
    return MockVisionEmbeddingEngine()
