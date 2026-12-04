from __future__ import annotations

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest

from omnilocal.inference import engine, hardware
from omnilocal.inference.hardware import (
    COREML_PROVIDER,
    CPU_PROVIDER,
    CUDA_PROVIDER,
    HardwareRouter,
)


@pytest.mark.parametrize(
    ("system", "machine", "available", "cpu_count", "selected", "threads"),
    [
        ("Windows", "AMD64", [CUDA_PROVIDER, CPU_PROVIDER], 36, CUDA_PROVIDER, 8),
        ("Linux", "x86_64", [CUDA_PROVIDER, CPU_PROVIDER], 8, CUDA_PROVIDER, 4),
        ("Darwin", "arm64", [COREML_PROVIDER, CPU_PROVIDER], 10, COREML_PROVIDER, 5),
        ("Darwin", "x86_64", [COREML_PROVIDER, CPU_PROVIDER], 1, CPU_PROVIDER, 1),
        ("Linux", "x86_64", [CPU_PROVIDER], None, CPU_PROVIDER, 2),
    ],
)
def test_hardware_routing(
    monkeypatch: pytest.MonkeyPatch,
    system: str,
    machine: str,
    available: list[str],
    cpu_count: int | None,
    selected: str,
    threads: int,
) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: system)
    monkeypatch.setattr(hardware.platform, "machine", lambda: machine)
    monkeypatch.setattr(hardware.os, "cpu_count", lambda: cpu_count)
    monkeypatch.setattr(hardware.ort, "get_available_providers", lambda: available)
    profile = HardwareRouter.detect_profile()
    assert profile.selected_provider == selected
    assert profile.providers == (
        (CPU_PROVIDER,) if selected == CPU_PROVIDER else (selected, CPU_PROVIDER)
    )
    assert profile.intra_op_num_threads == threads
    assert profile.inter_op_num_threads == 1
    assert profile.provider_options == (
        {"arena_extend_strategy": "kSameAsRequested"}
        if selected == CUDA_PROVIDER
        else {}
    )
    assert (
        HardwareRouter.detect_profile(prefer_gpu=False).selected_provider
        == CPU_PROVIDER
    )


def test_cuda_initialization_failure_retries_cpu(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    monkeypatch.setattr(hardware.platform, "system", lambda: "Windows")
    monkeypatch.setattr(
        hardware.ort, "get_available_providers", lambda: [CUDA_PROVIDER, CPU_PROVIDER]
    )
    profile = HardwareRouter.detect_profile()
    attempts: list[list[str | tuple[str, dict[str, str]]]] = []
    cpu_session = SimpleNamespace(get_providers=lambda: [CPU_PROVIDER])

    def start(
        path: str,
        *,
        sess_options: engine.ort.SessionOptions,
        providers: list[str | tuple[str, dict[str, str]]],
    ) -> object:
        assert Path(path) == tmp_path / "test.onnx"
        assert sess_options.intra_op_num_threads == profile.intra_op_num_threads
        assert sess_options.inter_op_num_threads == 1
        attempts.append(providers)
        if len(attempts) == 1:
            raise RuntimeError("CUDA driver unavailable")
        return cpu_session

    monkeypatch.setattr(engine.ort, "InferenceSession", start)
    with caplog.at_level(logging.WARNING):
        assert engine.create_ort_session(tmp_path / "test.onnx", profile) is cpu_session
    assert attempts == [
        [(CUDA_PROVIDER, {"arena_extend_strategy": "kSameAsRequested"}), CPU_PROVIDER],
        [CPU_PROVIDER],
    ]
    assert "falling back to CPU" in caplog.text
    assert "CUDA driver unavailable" in caplog.text
