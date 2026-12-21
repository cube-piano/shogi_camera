from __future__ import annotations

import base64
import json
import os
import shutil
import socket
import subprocess
import sys
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
import torch
import uvicorn
import segno
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from model import INPUT_SIZE, PIECE_LABELS as BEST_MODEL_LABELS, ShogiPieceCNN
from vision import center_fallback, find_board_corners, rectify_board

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
INDEX_HTML = STATIC_DIR / "main_page" / "index.html"
MAX_IMAGE_BYTES = 20 * 1024 * 1024
HAND_TYPES = {"R", "B", "G", "S", "N", "L", "P"}
HAND_ORDER = ("R", "B", "G", "S", "N", "L", "P")
BOARD_PIECES = {"", "K", "R", "B", "G", "S", "N", "L", "P",
                "k", "r", "b", "g", "s", "n", "l", "p",
                "+R", "+B", "+S", "+N", "+L", "+P",
                "+r", "+b", "+s", "+n", "+l", "+p"}
BEST_MODEL_PATH = BASE_DIR / "model" / "best.pt"
_BEST_MODEL = None
_BEST_MODEL_MTIME = 0.0
MODEL_PIECE_CODES = {
    "king": "K", "rook": "R", "bishop": "B", "gold": "G",
    "silver": "S", "knight": "N", "lance": "L", "pawn": "P",
}

app = FastAPI(title="将棋盤カメラ")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class PositionRequest(BaseModel):
    """画面から受け取る盤面、持ち駒、手番の入力形式です。"""

    board: list[list[str | None]]
    hands: dict[str, dict[str, int]]
    turn: Literal["b", "w"]


@app.middleware("http")
async def disable_main_page_asset_cache(request: Request, call_next):
    """画面更新後に古いJS/CSSが残らないよう、main_page資産を毎回再検証します。"""
    response = await call_next(request)
    if request.url.path.startswith("/static/main_page/"):
        response.headers["Cache-Control"] = "no-store"
    return response


def read_uploaded_image(data: bytes) -> np.ndarray:
    """受信した画像を検証し、OpenCVで扱うカラー画像へ変換します。"""
    if not data:
        raise HTTPException(status_code=400, detail="画像が空です")
    if len(data) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=413, detail="画像は20MB以下にしてください")
    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(status_code=400, detail="画像を読み込めませんでした")
    return image


def detect_and_rectify(image: np.ndarray) -> tuple[np.ndarray, bool, float]:
    """盤の四隅を検出し、盤面を正面から見た画像へ補正します。"""
    corners, score = find_board_corners(image)
    if corners is None or score < 1.1:
        return center_fallback(image), False, score
    return rectify_board(image, corners), True, score


def encode_jpeg(image: np.ndarray, quality: int = 88) -> str:
    """画面のプレビューに埋め込めるBase64形式のJPEGを返します。"""
    ok, encoded = cv2.imencode(
        ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise HTTPException(status_code=500, detail="盤面画像を作成できませんでした")
    return base64.b64encode(encoded.tobytes()).decode("ascii")


def get_lan_ip() -> str:
    """PCが通常の通信に使うIPv4アドレスを取得します。"""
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
    """スマホがPCへ接続するためのURLを組み立てます。"""
    lan_ip = get_lan_ip()
    return f"http://{lan_ip or '127.0.0.1'}:{port}"


def position_to_sfen(board: list[list[str | None]], hands: dict[str, dict[str, int]], turn: str) -> str:
    """盤面、持ち駒、手番をSFEN文字列へ変換します。"""
    ranks = []
    for rank in board:
        encoded = ""
        empty = 0
        for piece in rank:
            # 未確定のマスはSFEN上では空きマスとして数えます。
            if not piece or piece == "?":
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
    """PCのOSに応じたコマンドで文字列をクリップボードへコピーします。"""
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
    """起動時にスマホ接続用のQRコードをターミナルへ表示します。"""
    address = connection_url()
    print("\nスマホを同じWi-Fiに接続し、次のQRコードを読み取ってください。")
    print(f"接続先: {address}")
    segno.make(address).terminal(compact=True)


@app.get("/")
async def index() -> FileResponse:
    """将棋盤の編集画面を配信します。"""
    if not INDEX_HTML.exists():
        raise HTTPException(
            status_code=500, detail="static/index.html が見つかりません")
    return FileResponse(
        INDEX_HTML,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


def load_best_model():
    """model/best.ptを読み込み、更新時にはキャッシュを差し替えます。"""
    global _BEST_MODEL, _BEST_MODEL_MTIME
    if not BEST_MODEL_PATH.is_file():
        return None
    modified = BEST_MODEL_PATH.stat().st_mtime
    if _BEST_MODEL is not None and modified == _BEST_MODEL_MTIME:
        return _BEST_MODEL
    checkpoint = torch.load(
        BEST_MODEL_PATH, map_location="cpu", weights_only=True)
    if checkpoint.get("labels") != BEST_MODEL_LABELS:
        raise RuntimeError("best.ptのラベル順がmodel.pyと一致しません")
    model = ShogiPieceCNN()
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    _BEST_MODEL, _BEST_MODEL_MTIME = model, modified
    return model


def predict_board_with_best_model(board_image: np.ndarray) -> list[dict[str, object]]:
    """128角CNNで各マスを推論し、既存画面用のSFEN駒記号に変換します。"""
    model = load_best_model()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="model/best.pt がありません。先に train.py で学習してください。",
        )

    height, width = board_image.shape[:2]
    cell_width, cell_height = width / 9, height / 9
    images = []
    for row in range(9):
        for column in range(9):
            # 罫線を避けるため、各マスの外周を少し除いてCNNへ渡します。
            x1 = int(column * cell_width + cell_width * 0.08)
            x2 = int((column + 1) * cell_width - cell_width * 0.08)
            y1 = int(row * cell_height + cell_height * 0.08)
            y2 = int((row + 1) * cell_height - cell_height * 0.08)
            cell = board_image[y1:y2, x1:x2]
            gray = cv2.cvtColor(cell, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (INPUT_SIZE, INPUT_SIZE),
                              interpolation=cv2.INTER_AREA)
            images.append(gray)

    batch = torch.from_numpy(
        np.stack(images)[:, None].astype(np.float32) / 255.0)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1).cpu().numpy()

    results = []
    for probability in probabilities:
        index = int(np.argmax(probability))
        confidence = float(probability[index])
        label = BEST_MODEL_LABELS[index]
        if label == "empty":
            piece = ""
        else:
            side, *parts = label.split("_")
            name = "_".join(parts)
            promoted = name.startswith("promoted_")
            english_piece = name.removeprefix("promoted_")
            code = MODEL_PIECE_CODES[english_piece]
            piece = ("+" if promoted else "") + \
                (code if side == "self" else code.lower())
        results.append({
            "piece": piece if confidence >= 0.72 else None,
            "suggestion": piece,
            "confidence": round(confidence, 4),
            "occupied": label != "empty",
        })
    return results


@app.get("/api/info")
async def info(request: Request) -> dict[str, str]:
    """接続先のLANアドレスとURLを返します。"""
    lan_ip = get_lan_ip()
    port = request.url.port or 8000
    return {"lan_ip": lan_ip, "url": f"http://{lan_ip or '127.0.0.1'}:{port}"}


@app.get("/api/qr.svg")
async def connection_qr(request: Request) -> Response:
    """接続URLを表すQRコードをSVGとして返します。"""
    address = connection_url(request.url.port or 8000)
    svg = segno.make(address).svg_inline(
        scale=5, border=4, dark="#172019", light="#ffffff")
    return Response(svg, media_type="image/svg+xml", headers={"Cache-Control": "no-store"})


@app.post("/api/recognize")
async def recognize(request: Request) -> dict[str, object]:
    """写真を補正し、bestモデルの駒推論結果を画面へ返します。"""
    image = read_uploaded_image(await request.body())
    board, detected, grid_score = detect_and_rectify(image)
    return recognition_result(image, board, detected, grid_score)


def recognition_result(
    image: np.ndarray, board: np.ndarray, detected: bool, grid_score: float | None
) -> dict[str, object]:
    """自動・手動補正で共通の画像と駒認識結果を作ります。"""
    preview = encode_jpeg(board)
    return {
        "preview": f"data:image/jpeg;base64,{preview}",
        "detected": detected,
        "grid_score": round(float(grid_score), 3) if grid_score is not None else None,
        "width": int(image.shape[1]),
        "height": int(image.shape[0]),
        # 自動検出に失敗した仮画像からは駒を推論しません。
        "cells": predict_board_with_best_model(board) if detected else [],
    }


def parse_manual_corners(value: str, image: np.ndarray) -> np.ndarray:
    """左上、右上、右下、左下の正規化座標を画像の座標へ変換します。"""
    try:
        points = np.asarray(json.loads(value), dtype=np.float32)
    except (ValueError, TypeError) as error:
        raise HTTPException(status_code=400, detail="四隅の座標が正しくありません。") from error
    if (points.shape != (4, 2) or not np.isfinite(points).all()
            or np.any(points < 0) or np.any(points > 1)):
        raise HTTPException(status_code=400, detail="四隅の座標が正しくありません。")

    height, width = image.shape[:2]
    points = points * np.array([width - 1, height - 1], dtype=np.float32)
    edges = np.linalg.norm(np.roll(points, -1, axis=0) - points, axis=1)
    # 交差や重複があると透視補正できないため、クリックし直してもらいます。
    if (not cv2.isContourConvex(points.reshape(-1, 1, 2))
            or cv2.contourArea(points, oriented=True) < max(64, width * height * 0.0001)
            or np.min(edges) < 4):
        raise HTTPException(
            status_code=400,
            detail="左上から時計回りに、重ならない四隅を指定してください。",
        )
    return points.astype(np.float32)


@app.post("/api/recognize/manual")
async def recognize_manual(request: Request, corners: str) -> dict[str, object]:
    """指定された四隅で写真を正方形に補正し、駒を推論します。"""
    image = read_uploaded_image(await request.body())
    points = parse_manual_corners(corners, image)
    board = rectify_board(image, points)
    return recognition_result(image, board, True, None)


def validate_position(position: PositionRequest) -> None:
    """SFENに変換できる盤面と持ち駒かを確認します。"""
    if len(position.board) != 9 or any(len(rank) != 9 for rank in position.board):
        raise HTTPException(status_code=400, detail="盤面は9行×9列で指定してください")
    if any(piece is not None and piece != "?" and piece not in BOARD_PIECES
           for rank in position.board for piece in rank):
        raise HTTPException(status_code=400, detail="盤面の駒記号が正しくありません")
    if set(position.hands) != {"b", "w"}:
        raise HTTPException(status_code=400, detail="持ち駒データが正しくありません")
    for hand in position.hands.values():
        if any(piece not in HAND_TYPES or count < 0 for piece, count in hand.items()):
            raise HTTPException(status_code=400, detail="持ち駒データが正しくありません")


@app.post("/api/position")
async def submit_position(position: PositionRequest) -> dict[str, object]:
    """編集済みの盤面をSFENへ変換し、PCのクリップボードへコピーします。"""
    validate_position(position)
    sfen = position_to_sfen(position.board, position.hands, position.turn)
    return {"sfen": sfen, "clipboard_copied": copy_to_host_clipboard(sfen)}


if __name__ == "__main__":
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=False)
