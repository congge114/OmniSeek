from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from omnilocal.api.server import create_app
from omnilocal.config import AppConfig
from omnilocal.runtime import LocalRuntime


def _png(path: Path) -> None:
    with Image.new("RGB", (30, 15), "coral") as image:
        image.save(path)


def test_preview_exposes_bilingual_controls_under_existing_csp(tmp_path: Path) -> None:
    with TestClient(create_app(AppConfig(cache_dir=tmp_path / "cache"))) as client:
        home = client.get("/")

    assert home.status_code == 200
    assert '<html lang="zh-CN">' in home.text
    assert 'id="lang-toggle"' in home.text and 'aria-label="切换为英文"' in home.text
    assert "搜索本地文件" in home.text and "Search local files" in home.text
    assert "Omnilocal · Local Search" in home.text and "data-filter" in home.text
    assert "omnilocal.lang" in home.text and "localStorage.setItem" in home.text
    assert "innerHTML" not in home.text and "<script src=" not in home.text
    assert home.headers["content-security-policy"] == (
        "default-src 'none'; img-src 'self'; connect-src 'self'; "
        "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
        "base-uri 'none'; form-action 'self'; frame-ancestors 'none'"
    )


def test_preview_search_and_asset_allowlist(tmp_path: Path) -> None:
    root = tmp_path / "indexed"
    root.mkdir()
    source = root / "inventory.py"
    source.write_text("def inventory():\n    return 7\n", encoding="utf-8")
    image = root / "图 像.png"
    _png(image)
    config = AppConfig(cache_dir=tmp_path / "cache")
    with LocalRuntime(config, mock_embeddings=True) as runtime:
        assert len(runtime.index(root)[0]) == 2

    outside = tmp_path / "indexed-backup"
    outside.mkdir()
    outside_image = outside / "outside.png"
    _png(outside_image)
    text_asset = root / "private.txt"
    text_asset.write_text("not an image", encoding="utf-8")
    with TestClient(create_app(config)) as client:
        home = client.get("/")
        assert home.status_code == 200 and "text/html" in home.headers["content-type"]
        assert "搜索本地文件" in home.text and "data-filter" in home.text
        assert "frame-ancestors 'none'" in home.headers["content-security-policy"]

        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json() == {
            "status": "ok",
            "provider": "MockEmbeddingEngine",
            "stats": {
                "indexed_files": 2,
                "total_chunks": 2,
                "modalities": {
                    "code": 1,
                    "pdf_text": 0,
                    "pdf_page_image": 0,
                    "image": 1,
                },
            },
        }

        response = client.post(
            "/api/search",
            json={"query": "inventory", "limit": 5, "modalities": ["code"]},
        )
        assert response.status_code == 200
        payload = response.json()
        assert payload["latency_ms"] >= 0
        [hit] = payload["hits"]
        assert hit["chunk"]["file_path"] == source.resolve().as_posix()
        assert hit["channel_ranks"] == {"bm25": 1, "text_vectors": 1}

        visual = client.post(
            "/api/search", json={"query": "image", "modalities": ["image"]}
        )
        assert visual.status_code == 200
        [preview] = visual.json()["hits"]
        thumbnail = preview["chunk"]["thumbnail_path"]
        for allowed in (thumbnail, image.resolve().as_posix()):
            asset = client.get("/api/asset", params={"path": allowed})
            assert asset.status_code == 200
            assert asset.headers["content-type"] == "image/png"
            assert asset.headers["x-content-type-options"] == "nosniff"
            assert asset.content.startswith(b"\x89PNG\r\n\x1a\n")

        for denied in (
            "../../etc/passwd",
            r"..\..\Windows\win.ini",
            outside_image.resolve().as_posix(),
            f"{root.resolve().as_posix()}/../indexed-backup/outside.png",
        ):
            assert client.get("/api/asset", params={"path": denied}).status_code == 403
        assert (
            client.get("/api/asset?path=%2e%2e%2f%2e%2e%2fetc%2fpasswd").status_code
            == 403
        )
        assert (
            client.get(
                "/api/asset", params={"path": text_asset.resolve().as_posix()}
            ).status_code
            == 415
        )
        assert (
            client.post("/api/search", json={"query": " ", "limit": 1}).status_code
            == 422
        )


def test_asset_symlink_escape_is_denied(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    root.mkdir()
    image = tmp_path / "outside.png"
    _png(image)
    redirected = root / "preview.png"
    try:
        redirected.symlink_to(image)
    except (NotImplementedError, OSError):
        pytest.skip("symlinks are unavailable in this environment")
    with TestClient(
        create_app(AppConfig(cache_dir=tmp_path / "cache"), indexed_roots=[root])
    ) as client:
        assert (
            client.get(
                "/api/asset", params={"path": redirected.absolute().as_posix()}
            ).status_code
            == 403
        )


def test_empty_service_is_healthy_without_loading_models(tmp_path: Path) -> None:
    with TestClient(create_app(AppConfig(cache_dir=tmp_path / "cache"))) as client:
        assert client.get("/api/health").json()["stats"]["indexed_files"] == 0
        response = client.post("/api/search", json={"query": "nothing"})
        assert response.status_code == 200 and response.json()["hits"] == []
