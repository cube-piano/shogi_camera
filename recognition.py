"""修正済み盤面データの保存と、小型CNNによる駒認識。"""

from __future__ import annotations

import base64
import json
import random
import threading
from pathlib import Path

import cv2
import numpy as np

try:
    import torch
    from torch import nn
except ImportError:  # Dataset collection still works before PyTorch is installed.
    torch = None
    nn = None

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "recognition"
CELL_DIR = DATA_DIR / "cells"
PUBLIC_CELL_DIR = DATA_DIR / "public_cells"
LABELED_FIG_DIR = BASE_DIR / "labeled_fig"
MODEL_PATH = DATA_DIR / "piece_cnn.pt"
STATUS_PATH = DATA_DIR / "training_status.json"
LEGACY_SAMPLE_FILE = DATA_DIR / "samples.jsonl"
LEGACY_MARKER = DATA_DIR / ".legacy-samples-migrated"
BOARD_PIXELS = 900
CELL_SIZE = BOARD_PIXELS // 9
CELL_MARGIN = 9
PIECE_LABELS = [
    "", "K", "R", "B", "G", "S", "N", "L", "P",
    "k", "r", "b", "g", "s", "n", "l", "p",
    "+R", "+B", "+S", "+N", "+L", "+P",
    "+r", "+b", "+s", "+n", "+l", "+p",
]
LABEL_TO_INDEX = {label: index for index, label in enumerate(PIECE_LABELS)}
PIECE_ENGLISH_NAMES = {
    "K": "king", "R": "rook", "B": "bishop", "G": "gold",
    "S": "silver", "N": "knight", "L": "lance", "P": "pawn",
}


def label_folder_name(label: str) -> str:
    """Readable, stable folder name for the standalone photo-labeling tool."""
    if not label:
        return "empty"
    promoted = label.startswith("+")
    piece = label[-1].upper()
    side = "sente" if label[-1].isupper() else "gote"
    if promoted and piece == "R":
        name = "dragon"
    elif promoted and piece == "B":
        name = "horse"
    elif promoted:
        name = f"promoted_{PIECE_ENGLISH_NAMES[piece]}"
    else:
        name = PIECE_ENGLISH_NAMES[piece]
    return f"{side}_{name}"
_MODEL = None
_MODEL_MTIME = 0.0
_TRAIN_LOCK = threading.Lock()
_TRAIN_PENDING = False


if nn is not None:
    class PieceCNN(nn.Module):
        """64x64 grayscale cell classifier; output order is PIECE_LABELS."""

        def __init__(self) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(),
                nn.MaxPool2d(2),
                nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(), nn.Dropout(0.25), nn.Linear(96, 64), nn.ReLU(),
                nn.Linear(64, len(PIECE_LABELS)),
            )

        def forward(self, images):
            return self.classifier(self.features(images))


def extract_cells(board_image: np.ndarray) -> list[np.ndarray]:
    cells = []
    for row in range(9):
        for column in range(9):
            x1 = column * CELL_SIZE + CELL_MARGIN
            y1 = row * CELL_SIZE + CELL_MARGIN
            x2 = (column + 1) * CELL_SIZE - CELL_MARGIN
            y2 = (row + 1) * CELL_SIZE - CELL_MARGIN
            cells.append(board_image[y1:y2, x1:x2])
    return cells


def save_position_cells(board_image: np.ndarray, labels: list[list[str]], sample_id: str) -> int:
    """Corrected 9x9 position into class-indexed image files."""
    flat_labels = [label for rank in labels for label in rank]
    for index, (cell, label) in enumerate(zip(extract_cells(board_image), flat_labels)):
        label = label or ""
        if label not in LABEL_TO_INDEX:
            raise ValueError(f"Unknown piece label: {label!r}")
        class_dir = CELL_DIR / f"{LABEL_TO_INDEX[label]:02d}"
        class_dir.mkdir(parents=True, exist_ok=True)
        row, column = divmod(index, 9)
        image_path = class_dir / f"{sample_id}_r{row + 1}c{column + 1}.jpg"
        if not cv2.imwrite(str(image_path), cell, [cv2.IMWRITE_JPEG_QUALITY, 95]):
            raise OSError("Could not write a labeled board cell")
    return sum(1 for path in CELL_DIR.glob("*/*.jpg"))


def migrate_legacy_samples() -> int:
    """Keep correction examples collected by the previous nearest-neighbor UI."""
    if LEGACY_MARKER.exists() or not LEGACY_SAMPLE_FILE.exists():
        return 0
    migrated = 0
    with LEGACY_SAMPLE_FILE.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source):
            try:
                sample = json.loads(line)
                label = sample.get("label")
                if label not in LABEL_TO_INDEX:
                    continue
                raw = base64.b64decode(sample["image"])
                image = cv2.imdecode(np.frombuffer(
                    raw, np.uint8), cv2.IMREAD_COLOR)
                if image is None:
                    continue
                class_dir = CELL_DIR / f"{LABEL_TO_INDEX[label]:02d}"
                class_dir.mkdir(parents=True, exist_ok=True)
                target = class_dir / f"legacy_{line_number:06d}.jpg"
                if cv2.imwrite(str(target), image, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                    migrated += 1
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                continue
    LEGACY_MARKER.write_text(str(migrated), encoding="utf-8")
    return migrated


def _write_status(status: dict[str, object]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    temporary = STATUS_PATH.with_suffix(".tmp")
    temporary.write_text(json.dumps(
        status, ensure_ascii=False), encoding="utf-8")
    temporary.replace(STATUS_PATH)


def training_status() -> dict[str, object]:
    if STATUS_PATH.exists():
        try:
            saved = json.loads(STATUS_PATH.read_text(encoding="utf-8"))
            if isinstance(saved, dict):
                return saved
        except (OSError, json.JSONDecodeError):
            pass
    return {"state": "ready", "message": "盤面を送信するとCNNを学習します。"}


def _load_dataset() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    images: list[np.ndarray] = []
    targets: list[int] = []
    source_weights: list[float] = []
    counts = np.zeros(len(PIECE_LABELS), dtype=np.int64)
    for class_index in range(len(PIECE_LABELS)):
        label = PIECE_LABELS[class_index]
        sources = (
            (CELL_DIR / f"{class_index:02d}", 1.0),
            (PUBLIC_CELL_DIR / f"{class_index:02d}", 0.35),
            (LABELED_FIG_DIR / label_folder_name(label), 1.0),
        )
        for directory, source_weight in sources:
            for path in sorted(directory.glob("*.jpg")):
                image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    continue
                image = cv2.resize(
                    image, (64, 64), interpolation=cv2.INTER_AREA)
                images.append(image)
                targets.append(class_index)
                source_weights.append(source_weight)
                counts[class_index] += 1
    if not images:
        return (np.empty((0, 64, 64), dtype=np.uint8),
                np.empty((0,), dtype=np.int64), counts,
                np.empty((0,), dtype=np.float32))
    return (np.stack(images), np.asarray(targets, dtype=np.int64), counts,
            np.asarray(source_weights, dtype=np.float32))


def _augment(image: np.ndarray) -> np.ndarray:
    angle = random.uniform(-10.0, 10.0)
    scale = random.uniform(0.90, 1.10)
    transform = cv2.getRotationMatrix2D((31.5, 31.5), angle, scale)
    transformed = cv2.warpAffine(
        image, transform, (64, 64), flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    contrast = random.uniform(0.82, 1.18)
    brightness = random.uniform(-16.0, 16.0)
    transformed = np.clip(transformed.astype(np.float32)
                          * contrast + brightness, 0, 255)
    if random.random() < 0.35:
        noise = np.random.normal(0, 4.0, transformed.shape).astype(np.float32)
        transformed = np.clip(transformed + noise, 0, 255)
    return transformed.astype(np.uint8)


def train_model() -> None:
    """BackgroundTask entry point. Learns from public artwork and corrected board cells."""
    global _MODEL, _MODEL_MTIME, _TRAIN_PENDING
    if torch is None or nn is None:
        _write_status(
            {"state": "error", "message": "PyTorchがありません。requirements.txtをインストールしてください。"})
        return
    if not _TRAIN_LOCK.acquire(blocking=False):
        _TRAIN_PENDING = True
        _write_status(
            {"state": "queued", "message": "学習中です。今回のデータは次の学習に含めます。"})
        return
    try:
        migrate_legacy_samples()
        images, targets, counts, source_weights = _load_dataset()
        present = counts > 0
        if len(images) < 81 or present.sum() < 2:
            _write_status({
                "state": "collecting", "samples": int(len(images)),
                "message": "学習データを保存しました。もう少し盤面を送ると学習を開始します。",
            })
            return

        _write_status({
            "state": "training", "samples": int(len(images)),
            "message": f"{len(images)}マスのデータでCNNを学習しています。",
        })
        torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
        model = PieceCNN().cpu()
        if MODEL_PATH.exists():
            try:
                checkpoint = torch.load(
                    MODEL_PATH, map_location="cpu", weights_only=True)
                model.load_state_dict(checkpoint["state_dict"])
            except (OSError, RuntimeError, KeyError, TypeError):
                pass

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.0015, weight_decay=0.0005)
        class_weights = np.zeros(len(PIECE_LABELS), dtype=np.float32)
        class_weights[present] = len(
            targets) / (int(present.sum()) * counts[present])
        class_weight_tensor = torch.tensor(class_weights, dtype=torch.float32)
        model.train()
        batch_size = 32
        epochs = 14
        for _ in range(epochs):
            order = np.random.permutation(len(images))
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                augmented = np.stack([_augment(images[index])
                                     for index in indices])
                tensor = torch.from_numpy(
                    augmented[:, None].astype(np.float32) / 255.0)
                target = torch.from_numpy(targets[indices]).long()
                optimizer.zero_grad(set_to_none=True)
                losses = nn.functional.cross_entropy(
                    model(tensor), target, weight=class_weight_tensor, reduction="none"
                )
                sample_weight = torch.from_numpy(source_weights[indices])
                loss = (losses * sample_weight).sum() / \
                    sample_weight.sum().clamp_min(1e-6)
                loss.backward()
                optimizer.step()

        temporary = MODEL_PATH.with_suffix(".tmp")
        torch.save({"state_dict": model.state_dict()}, temporary)
        temporary.replace(MODEL_PATH)
        model.eval()
        _MODEL = model
        _MODEL_MTIME = MODEL_PATH.stat().st_mtime
        _write_status({
            "state": "ready", "samples": int(len(images)),
            "classes": int(present.sum()),
            "message": f"CNNの学習が完了しました（{len(images)}マス、{present.sum()}種類）. PCのクリップボードにsfenをコピーしました",
        })
    # Keep the upload request successful if model fitting fails.
    except Exception as error:
        _write_status({"state": "error", "message": f"CNN学習エラー: {error}"})
    finally:
        _TRAIN_LOCK.release()
        if _TRAIN_PENDING:
            _TRAIN_PENDING = False
            train_model()


def _get_model():
    global _MODEL, _MODEL_MTIME
    if torch is None or not MODEL_PATH.exists():
        return None
    modified = MODEL_PATH.stat().st_mtime
    if _MODEL is not None and modified == _MODEL_MTIME:
        return _MODEL
    try:
        model = PieceCNN().cpu()
        checkpoint = torch.load(
            MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"])
        model.eval()
        _MODEL, _MODEL_MTIME = model, modified
        return model
    except (OSError, RuntimeError, KeyError, TypeError):
        return None


def predict_board(board_image: np.ndarray) -> list[dict[str, object]]:
    cells = extract_cells(board_image)
    model = _get_model()
    if model is None:
        results = []
        for cell in cells:
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
            inner = gray[10:-10, 10:-10]
            occupied = bool(inner.size and np.mean(inner < 76) >= 0.018)
            results.append(
                {"piece": None, "confidence": 0.0, "occupied": occupied})
        return results

    tensors = []
    for cell in cells:
        gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)
        tensors.append(gray)
    batch = torch.from_numpy(
        np.stack(tensors)[:, None].astype(np.float32) / 255.0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1).cpu().numpy()
    results = []
    for probability in probabilities:
        index = int(np.argmax(probability))
        confidence = float(probability[index])
        label = PIECE_LABELS[index]
        results.append({
            "piece": label if confidence >= 0.72 else None,
            "suggestion": label,
            "confidence": round(confidence, 4),
            "occupied": label != "",
        })
    return results
