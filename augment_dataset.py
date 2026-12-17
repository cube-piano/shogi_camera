"""ラベル付き将棋画像をグレースケール化してデータ拡張するスクリプト。

実行例: python augment_dataset.py --input labeled_fig --output dataset/augmented
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """画像を8bitグレースケールへ変換します。"""
    if image.ndim == 2:
        gray = image
    elif image.shape[2] == 4:
        gray = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
    else:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return np.clip(gray, 0, 255).astype(np.uint8)


def change_brightness(image: np.ndarray, offset: int) -> np.ndarray:
    """輝度を一定量だけ変えます。正の値は明るく、負の値は暗くします。"""
    adjusted = image.astype(np.int16) + offset
    return np.clip(adjusted, 0, 255).astype(np.uint8)


def make_brightness_variants(
    image: np.ndarray, amount: int = 32
) -> list[tuple[str, np.ndarray]]:
    """元の明るさに加えて、明るい画像2枚と暗い画像2枚を返します。"""
    return [
        ("bright_mild", change_brightness(image, amount)),
        ("bright_strong", change_brightness(image, amount * 1.5)),
        ("dark_mild", change_brightness(image, -amount)),
        ("dark_strong", change_brightness(image, -amount * 1.5)),
    ]


def translate_image(
    image: np.ndarray, dx: int, dy: int, fill_value: float | None = None
) -> np.ndarray:
    """画像を(dx, dy)だけ平行移動し、空白を画像平均輝度で埋めます。"""
    height, width = image.shape[:2]
    if fill_value is None:
        fill_value = float(np.mean(image))
    matrix = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_value,
    )


def make_translation_variants(
    image: np.ndarray, fraction: float = 0.2
) -> list[tuple[str, np.ndarray]]:
    """上下左右と4方向の斜めへ、辺の0.2倍程度ずつ移動した画像を作ります。"""
    height, width = image.shape[:2]
    dx = max(1, round(width * fraction))
    dy = max(1, round(height * fraction))
    directions = {
        "left": (-dx, 0), "right": (dx, 0),
        "up": (0, -dy), "down": (0, dy),
        "up_left": (-dx, -dy), "up_right": (dx, -dy),
        "down_left": (-dx, dy), "down_right": (dx, dy),
    }
    mean = float(np.mean(image))
    return [
        (name, translate_image(image, x, y, mean))
        for name, (x, y) in directions.items()
    ]


def rotate_image(
    image: np.ndarray, angle_degrees: float, fill_value: float | None = None
) -> np.ndarray:
    """画像中心を軸に回転し、回転後の空白を画像平均輝度で埋めます。"""
    height, width = image.shape[:2]
    if fill_value is None:
        fill_value = float(np.mean(image))
    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2), angle_degrees, 1.0)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_value,
    )


def make_rotation_variants(
    image: np.ndarray, angles: tuple[int, ...] = (10, 20, 30)
) -> list[tuple[str, np.ndarray]]:
    """左右それぞれ10度、20度、30度回転した画像を作ります。"""
    mean = float(np.mean(image))
    return [
        (f"rotate_{angle:+d}", rotate_image(image, angle, mean))
        for angle in (*angles, *(-angle for angle in angles))
    ]


def scale_image(image: np.ndarray, factor: float, fill_value: float | None = None) -> np.ndarray:
    """画像中央を基準に拡大・縮小し、空白を画像平均輝度で埋めます。"""
    height, width = image.shape[:2]
    if fill_value is None:
        fill_value = float(np.mean(image))
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), 0, factor)
    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=fill_value,
    )


def make_scale_variants(
    image: np.ndarray, factors: tuple[float, ...] = (0.9, 1.1)
) -> list[tuple[str, np.ndarray]]:
    """指定倍率で画像を縮小・拡大します。"""
    mean = float(np.mean(image))
    return [
        (f"scale_{factor:.1f}", scale_image(image, factor, mean))
        for factor in factors
    ]


def build_variants(image: np.ndarray, brightness: int) -> list[tuple[str, np.ndarray]]:
    """元画像と全変換画像それぞれに5段階の明るさを適用します。"""
    transformations = [
        ("original", image),
        *make_translation_variants(image),
        *make_rotation_variants(image),
        *make_scale_variants(image),
    ]
    variants = []
    for transform_name, transformed in transformations:
        variants.append((transform_name, transformed))
        variants.extend(
            (f"{transform_name}_{light_name}", light_image)
            for light_name, light_image in make_brightness_variants(transformed, brightness)
        )
    return variants


def augment_dataset(input_dir: Path, output_dir: Path, brightness: int) -> int:
    """クラス別フォルダを保ちながら画像を拡張して保存します。"""
    total_saved = 0
    for class_dir in sorted(path for path in input_dir.iterdir() if path.is_dir()):
        output_class_dir = output_dir / class_dir.name
        output_class_dir.mkdir(parents=True, exist_ok=True)
        for source_path in sorted(class_dir.iterdir()):
            if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            source_image = cv2.imread(str(source_path), cv2.IMREAD_UNCHANGED)
            if source_image is None:
                print(f"読み込めないためスキップ: {source_path}")
                continue

            gray_image = to_grayscale(source_image)
            for variant_name, variant in build_variants(gray_image, brightness):
                output_path = output_class_dir / \
                    f"{source_path.stem}__{variant_name}.png"
                if not cv2.imwrite(str(output_path), variant):
                    raise OSError(f"画像を保存できません: {output_path}")
                total_saved += 1
    return total_saved


def main() -> None:
    """コマンドライン引数を読み取り、拡張データを生成します。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path,
                        default=Path("dataset/labeled_fig"))
    parser.add_argument("--output", type=Path,
                        default=Path("dataset/augmented"))
    parser.add_argument("--brightness", type=int, default=32,
                        help="明るさ変化の基本量。強い変化はこの2倍")
    args = parser.parse_args()

    if not args.input.is_dir():
        parser.error(f"入力ディレクトリがありません: {args.input}")
    if args.brightness < 1:
        parser.error("--brightness は1以上にしてください")

    args.output.mkdir(parents=True, exist_ok=True)
    count = augment_dataset(args.input, args.output, args.brightness)
    print(f"完了: {count}枚を {args.output} に保存しました")


if __name__ == "__main__":
    main()
