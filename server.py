from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
import uvicorn
import segno
from fastapi import BackgroundTasks, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from recognition import PIECE_LABELS, predict_board, save_position_cells, train_model, training_status
from vision import center_fallback, find_board_corners, rectify_board

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "index.html"
DATA_DIR = BASE_DIR / "data" / "recognition"
PHOTO_DIR = DATA_DIR / "photos"
ANNOTATION_FILE = DATA_DIR / "annotations.jsonl"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
ANNOTATION_LOCK = threading.Lock()
HAND_TYPES = {"R", "B", "G", "S", "N", "L", "P"}
HAND_ORDER = ("R", "B", "G", "S", "N", "L", "P")

app = FastAPI(title="将棋盤カメラ")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def read_uploaded_image(data: bytes) -> np.ndarray:
    if not data:
        raise HTTPException(status_code=400, detail="画像が空です")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="画像は20MB以下にしてください")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="画像を読み込めませんでした")
    return image


def detect_and_rectify(image: np.ndarray) -> tuple[np.ndarray, bool, float]:
    corners, score = find_board_corners(image)
    if corners is None or score < 1.1:
        return center_fallback(image), False, score
    return rectify_board(image, corners), True, score


def encode_jpeg(image: np.ndarray, quality: int = 88) -> str:
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail="盤面画像を作成できませんでした")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def get_lan_ip() -> str:
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            probe.connect(("192.0.2.1", 80))
            return probe.getsockname()[0]
        finally:
            probe.close()
    except OSError:
        return ""


def connection_url(port: int = 8000) -> str:
    lan_ip = get_lan_ip()
    return f"http://{lan_ip or '127.0.0.1'}:{port}"


def position_to_sfen(board: list[list[str | None]], hands: dict[str, dict[str, int]], turn: str) -> str:
    ranks = []
    for rank in board:
        encoded = ""
        empty = 0
        for piece in rank:
            if not piece:
                empty += 1
                continue
            if empty:
                encoded += str(empty)
                empty = 0
            encoded += piece
        if empty:
            encoded += str(empty)
        ranks.append(encoded)

    hand_text = ""
    for side in ("b", "w"):
        for piece in HAND_ORDER:
            count = hands[side].get(piece, 0)
            if count:
                hand_text += f"{count if count > 1 else ''}{piece if side == 'b' else piece.lower()}"
    return f"sfen {'/'.join(ranks)} {turn} {hand_text or '-'} 1"


def copy_to_host_clipboard(text: str) -> bool:
    if sys.platform == "darwin":
        command = ["pbcopy"]
    elif os.name == "nt":
        command = ["clip"]
    elif shutil.which("wl-copy"):
        command = ["wl-copy"]
    elif shutil.which("xclip"):
        command = ["xclip", "-selection", "clipboard"]
    else:
        return False
    try:
        subprocess.run(
            command, input=text, text=True, check=True,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3,
        )
        return True
    except (OSError, subprocess.SubprocessError):
        return False


@app.on_event("startup")
async def show_connection_qr() -> None:
    address = connection_url()
    print("\nスマホを同じWi-Fiに接続し、次のQRコードを読み取ってください。")
    print(f"接続先: {address}")
    segno.make(address).terminal(compact=True)


@app.get("/")
async def index() -> FileResponse:
    if not INDEX_HTML.exists():
        raise HTTPException(status_code=500, detail="static/index.html が見つかりません")
    return FileResponse(INDEX_HTML, media_type="text/html; charset=utf-8")


@app.get("/api/info")
async def info(request: Request) -> dict[str, str]:
    lan_ip = get_lan_ip()
    port = request.url.port or 8000
    return {"lan_ip": lan_ip, "url": f"http://{lan_ip or '127.0.0.1'}:{port}"}


@app.get("/api/qr.svg")
async def connection_qr(request: Request) -> Response:
    address = connection_url(request.url.port or 8000)
    svg = segno.make(address).svg_inline(scale=5, border=4, dark="#172019", light="#ffffff")
    return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.post("/api/recognize")
async def recognize(request: Request) -> dict[str, object]:
    image = read_uploaded_image(await request.body())
    board, detected, grid_score = detect_and_rectify(image)
    preview = encode_jpeg(board)
    return {
        "preview": f"data:image/jpeg;base64,{preview}",
        "detected": detected,
        "grid_score": round(float(grid_score), 3),
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        "cells": predict_board(board),
    }


@app.post("/api/dataset")
async def submit_dataset(request: Request, background_tasks: BackgroundTasks) -> dict[str, object]:
    form = await request.form()
    upload = form.get("image")
    if upload is None or not hasattr(upload, "read"):
        raise HTTPException(status_code=400, detail="撮影画像がありません")
    image = read_uploaded_image(await upload.read())
    try:
        board_labels = json.loads(str(form.get("board", "")))
        hands = json.loads(str(form.get("hands", "{}")))
        turn = str(form.get("turn", ""))
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=400, detail="盤面データの形式が正しくありません") from error

    if (not isinstance(board_labels, list) or len(board_labels) != 9 or
            any(not isinstance(rank, list) or len(rank) != 9 for rank in board_labels)):
        raise HTTPException(status_code=400, detail="盤面は9行×9列で送信してください")
    if turn not in {"b", "w"}:
        raise HTTPException(status_code=400, detail="手番が正しくありません")
    for rank in board_labels:
        for piece in rank:
            if piece is not None and piece not in PIECE_LABELS:
                raise HTTPException(status_code=400, detail="盤面に未確認の駒があります")
    if not isinstance(hands, dict) or any(side not in hands for side in ("b", "w")):
        raise HTTPException(status_code=400, detail="持ち駒データが正しくありません")
    for side in ("b", "w"):
        if not isinstance(hands[side], dict):
            raise HTTPException(status_code=400, detail="持ち駒データが正しくありません")
        for piece, count in hands[side].items():
            if piece not in HAND_TYPES or not isinstance(count, int) or count < 0:
                raise HTTPException(status_code=400, detail="持ち駒データが正しくありません")

    rectified, detected, score = detect_and_rectify(image)
    if not detected:
        raise HTTPException(
            status_code=422,
            detail="盤の四隅を十分に認識できず、学習データを保存できません。盤全体を撮り直してください。",
        )

    sample_id = uuid.uuid4().hex
    PHOTO_DIR.mkdir(parents=True, exist_ok=True)
    photo_path = PHOTO_DIR / f"{sample_id}.jpg"
    if not cv2.imwrite(str(photo_path), image, [cv2.IMWRITE_JPEG_QUALITY, 94]):
        raise HTTPException(status_code=500, detail="撮影画像を保存できませんでした")
    try:
        cell_count = save_position_cells(rectified, board_labels, sample_id)
    except (OSError, ValueError) as error:
        photo_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail="学習用のマス画像を保存できませんでした") from error

    annotation = {
        "id": sample_id,
        "image": str(photo_path.relative_to(BASE_DIR)),
        "board": board_labels,
        "hands": hands,
        "turn": turn,
        "grid_score": round(float(score), 3),
    }
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with ANNOTATION_LOCK, ANNOTATION_FILE.open("a", encoding="utf-8") as output:
        output.write(json.dumps(annotation, ensure_ascii=False) + "\n")

    sfen = position_to_sfen(board_labels, hands, turn)
    clipboard_copied = copy_to_host_clipboard(sfen)
    background_tasks.add_task(train_model)
    return {
        "saved": True,
        "dataset_id": sample_id,
        "saved_cells": cell_count,
        "training": "queued",
        "sfen": sfen,
        "clipboard_copied": clipboard_copied,
    }


@app.get("/api/dataset/status")
async def dataset_status() -> dict[str, object]:
    status = training_status()
    status["saved_positions"] = (
        sum(1 for line in ANNOTATION_FILE.open(encoding="utf-8") if line.strip())
        if ANNOTATION_FILE.exists() else 0
    )
    return status


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
