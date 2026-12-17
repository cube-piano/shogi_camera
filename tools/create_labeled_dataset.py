"""写真を四角形補正し，将棋駒の29クラスに分類するデスクトップUI。"""

from __future__ import annotations

import argparse
import base64
import json
import shutil
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))
from recognition import PIECE_LABELS, label_folder_name  # noqa: E402

SOURCE_DIR = BASE_DIR / "source_fig"
PROCESSED_DIR = BASE_DIR / "processed_source_fig"
SKIPPED_DIR = BASE_DIR / "skipped_source_fig"
OUTPUT_DIR = BASE_DIR / "labeled_fig"
MANIFEST_PATH = OUTPUT_DIR / "labels.jsonl"
MAPPING_PATH = OUTPUT_DIR / "class_mapping.json"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
PIECE_JAPANESE = {
    "K": "王", "R": "飛", "B": "角", "G": "金",
    "S": "銀", "N": "桂", "L": "香", "P": "歩",
}
PROMOTED_JAPANESE = {
    "R": "龍", "B": "馬", "S": "成銀", "N": "成桂",
    "L": "成香", "P": "と",
}


def label_title(label: str) -> str:
    if not label:
        return "空きマス  (empty)"
    side = "先手" if label[-1].isupper() else "後手"
    piece = label[-1].upper()
    name = PROMOTED_JAPANESE[piece] if label.startswith("+") else PIECE_JAPANESE[piece]
    return f"{side} {name}  ({label})"


def unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for number in range(2, 10000):
        candidate = path.with_name(f"{path.stem}__{number:02d}{path.suffix}")
        if not candidate.exists():
            return candidate
    raise OSError(f"保存先に同名ファイルが多すぎます: {path.parent}")


def write_class_mapping(output_dir: Path) -> None:
    classes = []
    for index, label in enumerate(PIECE_LABELS):
        folder = label_folder_name(label)
        classes.append({
            "index": index,
            "sfen_label": label,
            "directory": folder,
            "display_name": label_title(label),
        })
        (output_dir / folder).mkdir(parents=True, exist_ok=True)
    mapping_path_for(output_dir).write_text(
        json.dumps({"classes": classes}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def mapping_path_for(output_dir: Path) -> Path:
    return output_dir / "class_mapping.json"


class DatasetLabeler:
    def __init__(self, source_dir: Path, processed_dir: Path,
                 skipped_dir: Path, output_dir: Path, output_size: int) -> None:
        self.source_dir = source_dir
        self.processed_dir = processed_dir
        self.skipped_dir = skipped_dir
        self.output_dir = output_dir
        self.output_size = output_size
        self.files: list[Path] = []
        self.current_path: Path | None = None
        self.original: np.ndarray | None = None
        self.rectified: np.ndarray | None = None
        self.points: list[tuple[float, float]] = []
        self.mode = "crop"
        self.display_scale = 1.0
        self.display_offset = (0, 0)
        self.photo_ref: tk.PhotoImage | None = None

        self.source_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        write_class_mapping(self.output_dir)

        self.root = tk.Tk()
        self.root.title("将棋駒 学習データ作成")
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        self.root.geometry(f"{min(1420, screen_width - 40)}x{min(900, screen_height - 80)}")
        self.root.minsize(1100, 680)

        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)
        self.canvas = tk.Canvas(self.root, background="#202421", highlightthickness=0,
                                width=900, height=740, cursor="crosshair")
        self.canvas.grid(row=0, column=0, sticky="nsew", padx=(10, 5), pady=10)
        self.canvas.bind("<Button-1>", self.on_canvas_click)
        self.canvas.bind("<Configure>", self.on_canvas_resize)

        controls = ttk.Frame(self.root, padding=(8, 10, 12, 10), width=445)
        controls.grid(row=0, column=1, sticky="nsew")
        controls.grid_propagate(False)
        controls.columnconfigure(0, weight=1)
        controls.columnconfigure(1, weight=1)

        self.progress_var = tk.StringVar()
        ttk.Label(controls, textvariable=self.progress_var,
                  font=("TkDefaultFont", 12, "bold")).grid(
                      row=0, column=0, columnspan=2, sticky="w", pady=(0, 8))
        self.help_var = tk.StringVar()
        ttk.Label(controls, textvariable=self.help_var, wraplength=410,
                  justify="left").grid(row=1, column=0, columnspan=2,
                                       sticky="ew", pady=(0, 8))

        toolbar = ttk.Frame(controls)
        toolbar.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        toolbar.columnconfigure((0, 1, 2), weight=1)
        self.redo_button = ttk.Button(toolbar, text="四隅をリセット", command=self.reset_points)
        self.redo_button.grid(row=0, column=0, sticky="ew", padx=(0, 4))
        self.transform_button = ttk.Button(toolbar, text="切り出して確認", command=self.rectify)
        self.transform_button.grid(row=0, column=1, sticky="ew", padx=4)
        self.skip_button = ttk.Button(toolbar, text="今回はスキップ", command=self.skip_current)
        self.skip_button.grid(row=0, column=2, sticky="ew", padx=(4, 0))

        ttk.Separator(controls).grid(row=3, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(controls, text="ラベルを選択して保存", font=("TkDefaultFont", 11, "bold")).grid(
            row=4, column=0, columnspan=2, sticky="w", pady=(0, 6))

        self.label_buttons: list[ttk.Button] = []
        for index, label in enumerate(PIECE_LABELS):
            button = ttk.Button(controls, text=label_title(label),
                                command=lambda selected=label: self.save_label(selected))
            button.grid(row=5 + index // 2, column=index % 2,
                        sticky="ew", padx=(0, 4) if index % 2 == 0 else (4, 0), pady=2)
            button.state(["disabled"])
            self.label_buttons.append(button)

        bottom_row = 5 + (len(PIECE_LABELS) + 1) // 2
        ttk.Separator(controls).grid(row=bottom_row, column=0, columnspan=2,
                                      sticky="ew", pady=(8, 6))
        ttk.Label(controls,
                  text=f"出力サイズ: {output_size}×{output_size}px\n"
                       f"保存先: {output_dir}\n"
                       "四隅は左上→右上→右下→左下の順にクリックします。",
                  wraplength=410, justify="left").grid(
                      row=bottom_row + 1, column=0, columnspan=2, sticky="w")

        self.refresh_files()
        self.root.protocol("WM_DELETE_WINDOW", self.root.destroy)

    def refresh_files(self) -> None:
        self.files = sorted(
            (path for path in self.source_dir.iterdir()
             if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            key=lambda path: path.name.casefold(),
        )
        if not self.files:
            self.current_path = None
            self.original = None
            self.rectified = None
            self.progress_var.set("未処理の写真はありません")
            self.help_var.set("source_fig に写真を追加してから再実行してください。")
            self.render()
            self.set_label_buttons(False)
            self.transform_button.state(["disabled"])
            self.skip_button.state(["disabled"])
            return
        self.open_file(self.files[0])

    def open_file(self, path: Path) -> None:
        self.current_path = path
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            self.original = None
            self.progress_var.set(f"読み込めません: {path.name}")
            self.help_var.set("このファイルは「今回はスキップ」で隔離できます。")
            self.set_label_buttons(False)
            self.transform_button.state(["disabled"])
            self.render()
            return
        self.original = image
        self.rectified = None
        self.points = []
        self.mode = "crop"
        self.progress_var.set(f"残り {len(self.files)} 枚　|　{path.name}")
        self.help_var.set(
            "写真上で対象を囲む四隅を、左上→右上→右下→左下の順にクリックしてください。"
            "4点を指定すると正方形に補正して確認できます。"
        )
        self.set_label_buttons(False)
        self.transform_button.state(["disabled"])
        self.skip_button.state(["!disabled"])
        self.render()

    def set_label_buttons(self, enabled: bool) -> None:
        for button in self.label_buttons:
            button.state(["!disabled"] if enabled else ["disabled"])

    def on_canvas_resize(self, _event: tk.Event) -> None:
        self.render()

    def render(self) -> None:
        self.canvas.delete("all")
        if self.current_path is None or self.original is None:
            width, height = max(self.canvas.winfo_width(), 300), max(self.canvas.winfo_height(), 200)
            self.canvas.create_text(width // 2, height // 2,
                                    text="source_fig に写真がありません",
                                    fill="white", font=("TkDefaultFont", 18))
            return

        image = self.rectified if self.mode == "review" else self.original
        if image is None:
            return
        canvas_width = max(self.canvas.winfo_width(), 300)
        canvas_height = max(self.canvas.winfo_height(), 200)
        scale = min((canvas_width - 24) / image.shape[1],
                    (canvas_height - 24) / image.shape[0])
        display_width = max(1, round(image.shape[1] * scale))
        display_height = max(1, round(image.shape[0] * scale))
        resized = cv2.resize(image, (display_width, display_height), interpolation=cv2.INTER_AREA)
        self.display_scale = scale
        self.display_offset = ((canvas_width - display_width) // 2,
                               (canvas_height - display_height) // 2)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        ok, encoded = cv2.imencode(".png", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        if not ok:
            return
        png_data = base64.b64encode(encoded.tobytes()).decode("ascii")
        self.photo_ref = tk.PhotoImage(data=png_data)
        offset_x, offset_y = self.display_offset
        self.canvas.create_image(offset_x, offset_y, image=self.photo_ref, anchor="nw")

        if self.mode == "crop":
            displayed_points = [
                (offset_x + point[0] * scale, offset_y + point[1] * scale)
                for point in self.points
            ]
            if len(displayed_points) > 1:
                line_points = [coordinate for point in displayed_points for coordinate in point]
                if len(displayed_points) == 4:
                    line_points.extend(displayed_points[0])
                self.canvas.create_line(*line_points, fill="#ff4747", width=3)
            for index, (x, y) in enumerate(displayed_points, start=1):
                radius = 13
                self.canvas.create_oval(x - radius, y - radius, x + radius, y + radius,
                                         fill="#e13d35", outline="white", width=2)
                self.canvas.create_text(x, y, text=str(index), fill="white",
                                        font=("TkDefaultFont", 11, "bold"))
        elif self.mode == "review":
            self.canvas.create_rectangle(
                offset_x, offset_y, offset_x + display_width, offset_y + display_height,
                outline="#7fd39a", width=3,
            )

    def on_canvas_click(self, event: tk.Event) -> None:
        if self.mode != "crop" or self.original is None or len(self.points) >= 4:
            return
        offset_x, offset_y = self.display_offset
        x = (event.x - offset_x) / self.display_scale
        y = (event.y - offset_y) / self.display_scale
        height, width = self.original.shape[:2]
        if x < 0 or y < 0 or x >= width or y >= height:
            return
        self.points.append((x, y))
        self.transform_button.state(["!disabled"] if len(self.points) == 4 else ["disabled"])
        self.help_var.set(f"四隅を {len(self.points)}/4 点指定しました。順序は左上→右上→右下→左下です。")
        self.render()

    def reset_points(self) -> None:
        if self.original is None:
            return
        self.points = []
        self.rectified = None
        self.mode = "crop"
        self.set_label_buttons(False)
        self.transform_button.state(["disabled"])
        self.help_var.set("四隅を左上→右上→右下→左下の順にクリックしてください。")
        self.render()

    def rectify(self) -> None:
        if self.original is None or len(self.points) != 4:
            return
        destination = np.float32([
            [0, 0], [self.output_size - 1, 0],
            [self.output_size - 1, self.output_size - 1], [0, self.output_size - 1],
        ])
        transform = cv2.getPerspectiveTransform(np.float32(self.points), destination)
        self.rectified = cv2.warpPerspective(
            self.original, transform, (self.output_size, self.output_size),
            flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE,
        )
        self.mode = "review"
        self.progress_var.set(f"補正結果を確認　|　{self.current_path.name if self.current_path else ''}")
        self.help_var.set(
            "補正後の画像です。問題なければ右側の駒ラベルを選んで保存してください。"
            "うまく切れていない場合は「四隅をリセット」で指定し直せます。"
        )
        self.set_label_buttons(True)
        self.transform_button.state(["disabled"])
        self.render()

    def save_label(self, label: str) -> None:
        if self.current_path is None or self.rectified is None:
            return
        class_dir = self.output_dir / label_folder_name(label)
        class_dir.mkdir(parents=True, exist_ok=True)
        output_path = unique_path(class_dir / f"{self.current_path.stem}_crop.jpg")
        if not cv2.imwrite(str(output_path), self.rectified,
                           [cv2.IMWRITE_JPEG_QUALITY, 96]):
            messagebox.showerror("保存できません", f"画像を保存できませんでした:\n{output_path}")
            return

        record = {
            "image": output_path.relative_to(self.output_dir).as_posix(),
            "source": self.current_path.name,
            "class_index": PIECE_LABELS.index(label),
            "sfen_label": label,
            "class_name": label_folder_name(label),
            "size": self.output_size,
            "corners_xy": [[round(x, 2), round(y, 2)] for x, y in self.points],
            "saved_at": int(time.time()),
        }
        try:
            with manifest_path_for(self.output_dir).open("a", encoding="utf-8") as manifest:
                manifest.write(json.dumps(record, ensure_ascii=False) + "\n")
            self.move_current(self.processed_dir)
        except OSError as error:
            messagebox.showerror("処理を完了できません", str(error))
            return
        self.refresh_files()

    def skip_current(self) -> None:
        if self.current_path is None:
            return
        if not messagebox.askyesno(
                "写真をスキップ", "この写真を学習データにせず、スキップ用フォルダへ移動しますか？"):
            return
        try:
            self.move_current(self.skipped_dir)
        except OSError as error:
            messagebox.showerror("移動できません", str(error))
            return
        self.refresh_files()

    def move_current(self, destination_dir: Path) -> None:
        if self.current_path is None:
            return
        destination_dir.mkdir(parents=True, exist_ok=True)
        target = unique_path(destination_dir / self.current_path.name)
        shutil.move(str(self.current_path), str(target))

    def run(self) -> None:
        self.root.mainloop()


def positive_size(value: str) -> int:
    try:
        size = int(value)
    except ValueError as error:
        raise argparse.ArgumentTypeError("整数で指定してください") from error
    if not 16 <= size <= 2048:
        raise argparse.ArgumentTypeError("サイズは16〜2048ピクセルで指定してください")
    return size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="写真の四隅を指定し、将棋駒の画像を29クラスに分類します。"
    )
    parser.add_argument("--size", type=positive_size, default=64,
                        help="補正後の正方形画像の一辺。既定値: 64")
    parser.add_argument("--source-dir", type=Path, default=SOURCE_DIR,
                        help="元写真のフォルダ。既定値: source_fig")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR,
                        help="ラベル付け済み写真の移動先。既定値: processed_source_fig")
    parser.add_argument("--skipped-dir", type=Path, default=SKIPPED_DIR,
                        help="スキップした写真の移動先。既定値: skipped_source_fig")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR,
                        help="ラベル別画像の出力先。既定値: labeled_fig")
    return parser.parse_args()


def manifest_path_for(output_dir: Path) -> Path:
    return output_dir / "labels.jsonl"


def main() -> None:
    args = parse_args()
    if len(PIECE_LABELS) != 29:
        raise RuntimeError(f"既存の学習ラベルは29個ではありません: {len(PIECE_LABELS)}")
    DatasetLabeler(args.source_dir, args.processed_dir,
                   args.skipped_dir, args.output_dir, args.size).run()


if __name__ == "__main__":
    main()
