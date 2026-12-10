#!/usr/bin/env python3
"""Download CC0 shogi artwork and render varied CNN cell examples from it."""

from __future__ import annotations

import random
import re
import sys
import urllib.request
import zipfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DATA = ROOT / "data" / "recognition"
SOURCE_DIR = DATA / "public_source"
OUTPUT_DIR = DATA / "public_cells"
SETS = {
    "futamoji": "https://sunfish-shogi.github.io/shogi-images/futamoji.zip",
    "hitomoji": "https://sunfish-shogi.github.io/shogi-images/hitomoji.zip",
    "hitomoji_wood": "https://sunfish-shogi.github.io/shogi-images/hitomoji_wood.zip",
    "hitomoji_gothic": "https://sunfish-shogi.github.io/shogi-images/hitomoji_gothic.zip",
    "hitomoji_dark": "https://sunfish-shogi.github.io/shogi-images/hitomoji_dark.zip",
    "hitomoji_gothic_dark": "https://sunfish-shogi.github.io/shogi-images/hitomoji_gothic_dark.zip",
}
PIECES = {
    "king": "K", "king2": "K", "rook": "R", "dragon": "+R",
    "bishop": "B", "horse": "+B", "gold": "G", "silver": "S",
    "knight": "N", "lance": "L", "pawn": "P",
    "prom_silver": "+S", "prom_knight": "+N", "prom_lance": "+L",
    "prom_pawn": "+P",
}
EXAMPLES_PER_IMAGE = 12


def download_archives() -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in SETS.items():
        archive = SOURCE_DIR / f"{name}.zip"
        if not archive.exists():
            print(f"Downloading {name} ...")
            request = urllib.request.Request(url, headers={"User-Agent": "shogi-camera/1.0"})
            with urllib.request.urlopen(request, timeout=40) as response:
                archive.write_bytes(response.read())


def composite_piece(path: Path, rng: random.Random) -> np.ndarray | None:
    source = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if source is None:
        return None
    if source.ndim == 2:
        color = cv2.cvtColor(source, cv2.COLOR_GRAY2BGR)
        alpha = np.where(source < 248, 255, 0).astype(np.uint8)
    elif source.shape[2] == 4:
        color, alpha = source[:, :, :3], source[:, :, 3]
    else:
        color = source[:, :, :3]
        alpha = np.where(np.min(color, axis=2) < 248, 255, 0).astype(np.uint8)
    points = cv2.findNonZero((alpha > 12).astype(np.uint8))
    if points is None:
        return None
    x, y, width, height = cv2.boundingRect(points)
    color, alpha = color[y:y + height, x:x + width], alpha[y:y + height, x:x + width]

    cell = np.empty((64, 64, 3), dtype=np.float32)
    base = rng.uniform(142, 204)
    yy, xx = np.mgrid[0:64, 0:64]
    grain = 2.0 * np.sin(xx / rng.uniform(7, 15) + rng.uniform(0, 6))
    noise = np.random.default_rng(rng.randrange(2**32)).normal(0, 2.6, (64, 64))
    for channel, offset in enumerate((7, 1, -9)):
        cell[:, :, channel] = base + offset + grain + noise

    max_size = rng.uniform(42, 58)
    scale = max_size / max(width, height)
    new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    color = cv2.resize(color, (new_width, new_height), interpolation=interpolation).astype(np.float32)
    alpha = cv2.resize(alpha, (new_width, new_height), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255
    left = (64 - new_width) // 2 + rng.randint(-4, 4)
    top = (64 - new_height) // 2 + rng.randint(-4, 4)
    left, top = max(0, left), max(0, top)
    right, bottom = min(64, left + new_width), min(64, top + new_height)
    layer = cell[top:bottom, left:right]
    piece = color[:bottom - top, :right - left]
    mask = alpha[:bottom - top, :right - left, None]
    cell[top:bottom, left:right] = layer * (1 - mask) + piece * mask

    image = np.clip(cell, 0, 255).astype(np.uint8)
    angle = rng.uniform(-5, 5)
    transform = cv2.getRotationMatrix2D((31.5, 31.5), angle, rng.uniform(0.95, 1.05))
    image = cv2.warpAffine(image, transform, (64, 64), borderMode=cv2.BORDER_REFLECT_101)
    contrast, brightness = rng.uniform(0.78, 1.22), rng.uniform(-18, 18)
    image = np.clip(image.astype(np.float32) * contrast + brightness, 0, 255).astype(np.uint8)
    if rng.random() < 0.45:
        image = cv2.GaussianBlur(image, (3, 3), rng.uniform(0.2, 0.8))
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def main() -> None:
    download_archives()
    for folder in OUTPUT_DIR.glob("[0-9][0-9]"):
        for image in folder.glob("*.jpg"):
            image.unlink()
    rng = random.Random(20261210)
    written = 0
    missing: list[str] = []
    for set_name in SETS:
        with zipfile.ZipFile(SOURCE_DIR / f"{set_name}.zip") as archive:
            for member in archive.namelist():
                # The hitomoji archives also bundle duplicate copies for their docs site.
                if member.startswith("../docs/"):
                    continue
                match = re.search(r"(?:black|white)_([a-z0-9_]+)\.png$", member)
                if not match:
                    continue
                piece_name = match.group(1)
                label = PIECES.get(piece_name)
                if not label:
                    continue
                owner = "black" if "/black_" in f"/{member}" else "white"
                if owner == "white":
                    label = label.lower()
                class_index = PIECE_LABELS.index(label)
                image_path = SOURCE_DIR / f"{set_name}_{Path(member).name}"
                image_path.write_bytes(archive.read(member))
                OUTPUT_DIR.joinpath(f"{class_index:02d}").mkdir(parents=True, exist_ok=True)
                for variant in range(EXAMPLES_PER_IMAGE):
                    rendered = composite_piece(image_path, rng)
                    if rendered is None:
                        missing.append(str(image_path))
                        break
                    target = OUTPUT_DIR / f"{class_index:02d}" / f"{set_name}_{Path(member).stem}_{variant:02d}.jpg"
                    if cv2.imwrite(str(target), rendered, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                        written += 1
                image_path.unlink(missing_ok=True)
    class_counts = {
        path.name: len(list(path.glob("*.jpg")))
        for path in sorted(OUTPUT_DIR.glob("[0-9][0-9]"))
    }
    print(f"Generated {written} synthetic cell images in {OUTPUT_DIR}")
    print(f"Classes covered: {len(class_counts)}; per-class image counts: {class_counts}")
    if missing:
        print(f"Skipped unreadable assets: {len(missing)}")


from recognition import PIECE_LABELS


if __name__ == "__main__":
    main()
