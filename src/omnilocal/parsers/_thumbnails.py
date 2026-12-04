from __future__ import annotations

from pathlib import Path
from tempfile import NamedTemporaryFile

from PIL import Image


def save_thumbnail(image: Image.Image, directory: Path, key: str, max_dim: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{key}.png"
    temporary_path: Path | None = None
    try:
        with image.convert("RGB") as rgb:
            rgb.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
            with NamedTemporaryFile(
                dir=directory, suffix=".tmp", delete=False
            ) as temporary:
                temporary_path = Path(temporary.name)
                rgb.save(temporary, format="PNG")
        temporary_path.replace(destination)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)
    return destination
