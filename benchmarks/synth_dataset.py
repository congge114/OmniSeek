from __future__ import annotations

from pathlib import Path
from random import Random

import pymupdf as fitz
from PIL import Image, ImageDraw

DEFAULT_SEED = 27027
_TOPICS = (
    "catalog",
    "navigation",
    "calendar",
    "diagram",
    "warehouse",
    "receipt",
    "profile",
)
_EXTENSIONS = (".py", ".cpp", ".ts", ".js", ".pdf", ".png")


def _source(ext: str, topic: str, value: int) -> str:
    identifier = f"find_{topic}"
    match ext:
        case ".py":
            return f"def {identifier}() -> int:\n    return {value}\n"
        case ".cpp":
            return f"int {identifier}() {{\n    return {value};\n}}\n"
        case ".ts":
            return (
                f"export function {identifier}(): number {{\n    return {value};\n}}\n"
            )
        case ".js":
            return f"export function {identifier}() {{\n    return {value};\n}}\n"
        case _:
            raise ValueError(f"Unsupported source format: {ext}")


def _pdf(path: Path, topic: str, value: int) -> None:
    with fitz.open() as document:
        for page_number in (1, 2):
            page = document.new_page(width=480, height=640)
            page.insert_text((42, 65), f"{topic.title()} handbook", fontsize=22)
            page.insert_text(
                (42, 108), f"Record {value} | Section {page_number}", fontsize=14
            )
            page.insert_text(
                (42, 140), f"Search reference for {topic} records.", fontsize=12
            )
        document.save(path, no_new_id=True, deflate=True)


def _png(path: Path, topic: str, rng: Random) -> None:
    with Image.new("RGB", (256, 160), (245, 240, 230)) as image:
        draw = ImageDraw.Draw(image)
        draw.text((20, 12), topic, fill=(30, 34, 48))
        colors = [
            (rng.randrange(30, 180), rng.randrange(30, 180), rng.randrange(30, 180))
            for _ in range(5)
        ]
        for index, color in enumerate(colors):
            left = 24 + index * 42
            draw.rectangle((left, 42 + rng.randrange(80), left + 26, 142), fill=color)
        image.save(path, format="PNG")


def generate_dataset(
    root: Path, num_files: int, *, seed: int = DEFAULT_SEED
) -> tuple[str, ...]:
    """Write exactly num_files documents and return their query topics."""
    if num_files < 1:
        raise ValueError("num_files must be positive")
    root.mkdir(parents=True, exist_ok=True)
    rng = Random(seed)
    topics: list[str] = []
    for index in range(num_files):
        ext = _EXTENSIONS[index % len(_EXTENSIONS)]
        topic = rng.choice(_TOPICS)
        value = rng.randrange(10_000)
        path = root / f"{index:05d}_{topic}{ext}"
        if ext == ".pdf":
            _pdf(path, topic, value)
        elif ext == ".png":
            _png(path, topic, rng)
        else:
            path.write_text(_source(ext, topic, value), encoding="utf-8")
        topics.append(topic)
    return tuple(dict.fromkeys(topics))
