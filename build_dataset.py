"""ブラウザで将棋の駒画像をラベル付けするローカルサーバです。"""

import argparse
import base64
import shutil
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_from_directory, send_file


# 入出力フォルダと対応する画像拡張子を定義します。
ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "dataset/source_fig"
PROCESSED = ROOT / "dataset/processed_source_fig"
OUTPUT = ROOT / "dataset/labeled_fig"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# 学習時にそのままクラス名として使える英語名と画面表示名です。
PIECES = [
    ("king", "玉将"), ("rook", "飛車"), ("bishop", "角行"),
    ("gold", "金将"), ("silver", "銀将"), ("knight", "桂馬"),
    ("lance", "香車"), ("pawn", "歩兵"),
    ("promoted_rook", "龍王"), ("promoted_bishop", "龍馬"),
    ("promoted_silver", "成銀"), ("promoted_knight", "成桂"),
    ("promoted_lance", "成香"), ("promoted_pawn", "と金"),
]
LABELS = [
    (f"{side}_{piece}", f"{owner}・{name}")
    for side, owner in (("self", "自分"), ("opponent", "相手"))
    for piece, name in PIECES
] + [("empty", "空マス")]

# 現在処理中の画像と整形画像をサーバ内で一時的に保持します。
app = Flask(__name__)
output_size = 128
pending_files = []
current_file = None
current_warped_image = None
initial_file_count = 0


@app.get("/")
def home():
    """分割されたHTML画面を返します。"""
    return send_from_directory(ROOT / "static" / "dataset_creation_page", "index.html")


@app.get("/dataset/<path:filename>")
def dataset_static(filename):
    """画面で使うCSSとJavaScriptを配信します。"""
    return send_from_directory(ROOT / "static" / "dataset_creation_page", filename)


@app.get("/labels")
def get_labels():
    """画面へ利用可能な全ラベルを返します。"""
    return jsonify(LABELS)


@app.get("/next")
def next_photo():
    """次の写真を選び、処理状態を初期化します。"""
    global current_file, current_warped_image

    current_file = pending_files.pop(0) if pending_files else None
    current_warped_image = None
    if current_file:
        display_name = current_file.name
        index = initial_file_count - len(pending_files)
    else:
        display_name = "完了: 未処理写真はありません"
        index = initial_file_count
    return jsonify({"name": display_name, "index": index, "total": initial_file_count})


@app.get("/image")
def get_photo():
    """現在の写真だけを返し、任意パスへのアクセスを防ぎます。"""
    if not current_file or not current_file.is_file():
        return "写真が見つかりません", 404
    return send_file(current_file)


@app.post("/rectify")
def rectify_photo():
    """画面上の四隅を元画像座標へ戻して正方形に補正します。"""
    global current_warped_image

    if not current_file:
        return "処理中の写真がありません", 400
    image = cv2.imread(str(current_file))
    if image is None:
        return "写真を読み込めません", 400

    payload = request.get_json(force=True)
    points = np.float32(payload["points"])
    # ブラウザ表示用に縮小されたクリック座標を元画像の座標へ変換します。
    points[:, 0] *= image.shape[1] / float(payload["canvas_width"])
    points[:, 1] *= image.shape[0] / float(payload["canvas_height"])
    target = np.float32([
        [0, 0], [output_size - 1, 0],
        [output_size - 1, output_size - 1], [0, output_size - 1],
    ])
    transform = cv2.getPerspectiveTransform(points, target)
    current_warped_image = cv2.warpPerspective(
        image, transform, (output_size, output_size)
    )
    success, encoded = cv2.imencode(".png", current_warped_image)
    if not success:
        return "整形画像を作成できません", 500
    return jsonify({"image": base64.b64encode(encoded).decode("ascii")})


def move_current_photo():
    """処理済み写真を名前の衝突を避けて移動します。"""
    destination = PROCESSED / current_file.name
    suffix = 1
    while destination.exists():
        destination = PROCESSED / \
            f"{current_file.stem}_{suffix}{current_file.suffix}"
        suffix += 1
    shutil.move(str(current_file), str(destination))


@app.post("/label")
def save_labeled_photo():
    """確認済みの整形画像をラベル専用フォルダへ保存します。"""
    payload = request.get_json(force=True)
    label = payload.get("label")
    if current_warped_image is None or label not in dict(LABELS):
        return "整形画像かラベルがありません", 400

    class_directory = OUTPUT / label
    class_directory.mkdir(parents=True, exist_ok=True)
    destination = class_directory / f"{current_file.stem}_{label}.png"
    suffix = 1
    while destination.exists():
        destination = class_directory / \
            f"{current_file.stem}_{label}_{suffix:03}.png"
        suffix += 1

    if not cv2.imwrite(str(destination), current_warped_image):
        return "ラベル画像を保存できません", 500
    move_current_photo()
    return jsonify({"ok": True})


@app.post("/skip")
def skip_photo():
    """ラベル付けしない写真を処理済みフォルダへ移動します。"""
    if current_file:
        move_current_photo()
    return jsonify({"ok": True})


def main():
    """引数を読み取り、写真フォルダを準備して画面サーバを起動します。"""
    global output_size, pending_files, initial_file_count

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=128,
                        help="出力画像の一辺 (pixel)")
    parser.add_argument("--port", type=int, default=8765, help="ブラウザ画面のポート番号")
    args = parser.parse_args()
    if args.size < 16:
        parser.error("--size は16以上にしてください")

    output_size = args.size
    SOURCE.mkdir(exist_ok=True)
    PROCESSED.mkdir(exist_ok=True)
    for label, _ in LABELS:
        (OUTPUT / label).mkdir(parents=True, exist_ok=True)
    pending_files = sorted(
        path for path in SOURCE.iterdir()
        if path.suffix.lower() in IMAGE_EXTENSIONS
    )
    initial_file_count = len(pending_files)

    print(f"ブラウザで開いてください: http://127.0.0.1:{args.port}")
    if not pending_files:
        print("source_fig/ に写真がありません")
    app.run(host="127.0.0.1", port=args.port, debug=False)


if __name__ == "__main__":
    main()
