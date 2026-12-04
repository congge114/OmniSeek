from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace

from omnilocal.config import AppConfig
from omnilocal.inference import text_onnx, vision_onnx
from omnilocal.inference.engine import FloatMatrix
from omnilocal.inference.hardware import HardwareRouter, RuntimeHardwareProfile
from omnilocal.inference.model_manager import ModelManager
from omnilocal.parsers.base import compute_file_sha256


def _model_files(config: AppConfig, folder: str, models: Sequence[str]) -> Path:
    directory = config.cache_dir / "models" / folder
    directory.mkdir(parents=True, exist_ok=True)
    for model in models:
        (directory / model).write_bytes(b"mock ONNX graph")
    tokenizer = Tokenizer(
        WordLevel(
            {"[PAD]": 0, "[UNK]": 1, "short": 2, "medium": 3, "long": 4, "</s>": 5},
            unk_token="[UNK]",
        )
    )
    tokenizer.pre_tokenizer = Whitespace()
    tokenizer.save(str(directory / "tokenizer.json"))
    return directory


def test_model_manager_reports_paths_and_verifies_optional_checksums(
    tmp_path: Path,
) -> None:
    config = AppConfig(cache_dir=tmp_path)
    manager = ModelManager(config)
    with pytest.raises(
        FileNotFoundError, match=r"model\.onnx, tokenizer\.json.+offline"
    ):
        manager.text_files()

    directory = _model_files(config, "bge-small-zh-v1.5", ("model.onnx",))
    digest = compute_file_sha256(directory / "model.onnx")
    assert (
        manager.text_files({"model.onnx": digest.upper()}).model
        == directory.resolve() / "model.onnx"
    )
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        manager.text_files({"model.onnx": "wrong"})


def test_bge_sorts_by_length_restores_input_order_and_masks_mean(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = AppConfig(cache_dir=tmp_path, text_pooling="mean", embedding_batch_size=2)
    _model_files(config, "bge-small-zh-v1.5", ("model.onnx",))
    calls: list[list[int]] = []

    def run(outputs: Sequence[str], feeds: dict[str, np.ndarray]) -> list[FloatMatrix]:
        assert outputs == ["last_hidden_state"]
        ids = feeds["input_ids"]
        attention = feeds["attention_mask"]
        assert ids.dtype == np.int32
        assert attention.dtype == np.int64
        calls.append(attention.sum(axis=1).tolist())
        rows, width = ids.shape
        result = np.zeros((rows, width, 512), dtype=np.float32)
        result[:, :, 0] = np.where(attention > 0, ids, 500)
        result[:, :, 1] = 1
        return [result]

    session = SimpleNamespace(
        get_inputs=lambda: [
            SimpleNamespace(
                name="input_ids", type="tensor(int32)", shape=["batch", "length"]
            ),
            SimpleNamespace(
                name="attention_mask", type="tensor(int64)", shape=["batch", "length"]
            ),
        ],
        get_providers=lambda: ["CPUExecutionProvider"],
        get_outputs=lambda: [SimpleNamespace(name="last_hidden_state")],
        run=run,
    )
    monkeypatch.setattr(text_onnx, "create_ort_session", lambda path, profile: session)
    profile = HardwareRouter.detect_profile(prefer_gpu=False)
    model = text_onnx.BgeTextOnnxEngine(config, profile)
    result = model.encode_texts(["long long medium", "short", "medium long"])
    expected = np.array([[11 / 3, 1], [2, 1], [3.5, 1]], dtype=np.float32)
    expected /= np.linalg.norm(expected, axis=1, keepdims=True)
    assert calls == [[1, 2], [3]]
    assert result.dtype == np.float32 and result.shape == (3, 512)
    np.testing.assert_allclose(result[:, :2], expected, atol=1e-6)
    np.testing.assert_allclose(np.linalg.norm(result, axis=1), 1, atol=1e-6)
    assert model.encode_texts([]).shape == (0, 512)
    model.close()
    model.close()
    assert model._tower is None
    with pytest.raises(RuntimeError, match="closed"):
        model.encode_texts(["short"])

    cls_config = config.model_copy(update={"text_pooling": "cls"})
    cls = text_onnx.BgeTextOnnxEngine(cls_config, profile)
    np.testing.assert_allclose(
        cls.encode_texts(["medium long"])[0, :2], [3 / np.sqrt(10), 1 / np.sqrt(10)]
    )


@pytest.mark.parametrize(
    ("family", "max_length", "pad_id", "mean", "std"),
    [
        (
            "chinese-clip",
            52,
            0,
            (0.48145466, 0.4578275, 0.40821073),
            (0.26862954, 0.26130258, 0.27577711),
        ),
        ("siglip", 64, 5, (0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ],
)
def test_visual_towers_apply_family_preprocessing_and_share_dimensions(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: str,
    max_length: int,
    pad_id: int,
    mean: tuple[float, ...],
    std: tuple[float, ...],
) -> None:
    config = AppConfig(
        cache_dir=tmp_path,
        vision_model_family=family,
        vision_image_size=8,
        vision_embedding_dim=2,
    )
    _model_files(config, family, ("vision_model.onnx", "text_model.onnx"))
    image_path = tmp_path / "picture.png"
    with Image.new("RGB", (12, 4), (255, 128, 0)) as image:
        image.save(image_path)

    def image_run(
        outputs: Sequence[str], feeds: dict[str, np.ndarray]
    ) -> list[FloatMatrix]:
        assert outputs == ["image_embeds"]
        pixels = feeds["pixel_values"]
        assert pixels.shape == (2, 3, 8, 8)
        expected = (np.array([1, 128 / 255, 0]) - mean) / std
        np.testing.assert_allclose(pixels[0, :, 0, 0], expected, atol=1e-6)
        np.testing.assert_equal(pixels[1], pixels[0])
        return [np.array([[0, 3], [0, 3]], dtype=np.float32)]

    def text_run(
        outputs: Sequence[str], feeds: dict[str, np.ndarray]
    ) -> list[FloatMatrix]:
        assert outputs == ["text_embeds"]
        ids = feeds["input_ids"]
        assert ids.shape == (1, max_length)
        assert ids[0, 0] == 2 and np.all(ids[0, 1:] == pad_id)
        return [np.array([[4, 0]], dtype=np.float32)]

    def session(path: Path, profile: RuntimeHardwareProfile) -> SimpleNamespace:
        if path.name == "vision_model.onnx":
            return SimpleNamespace(
                get_inputs=lambda: [
                    SimpleNamespace(
                        name="pixel_values",
                        type="tensor(float)",
                        shape=[2, 3, "h", "w"],
                    )
                ],
                get_providers=lambda: ["CPUExecutionProvider"],
                get_outputs=lambda: [SimpleNamespace(name="image_embeds")],
                run=image_run,
            )
        return SimpleNamespace(
            get_inputs=lambda: [
                SimpleNamespace(
                    name="input_ids", type="tensor(int64)", shape=["batch", "length"]
                )
            ],
            get_providers=lambda: ["CPUExecutionProvider"],
            get_outputs=lambda: [SimpleNamespace(name="text_embeds")],
            run=text_run,
        )

    monkeypatch.setattr(vision_onnx, "create_ort_session", session)
    model = vision_onnx.ClipVisionOnnxEngine(
        config, HardwareRouter.detect_profile(prefer_gpu=False)
    )
    np.testing.assert_array_equal(model.encode_images([image_path]), [[0, 1]])
    np.testing.assert_array_equal(model.encode_texts(["short"]), [[1, 0]])
    model.close()
    model.close()
    assert model._vision is None and model._text_tower is None
    with pytest.raises(RuntimeError, match="closed"):
        model.encode_images([image_path])
    with pytest.raises(RuntimeError, match="closed"):
        model.encode_texts(["short"])
