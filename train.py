"""dataset/augmentedのグレースケール画像でShogiPieceCNNを学習します。"""

import argparse
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import INPUT_SIZE, PIECE_LABELS, ShogiPieceCNN

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


class ShogiDataset(Dataset):
    """画像を読み込み、128x128の正規化Tensorとラベル番号を返します。"""

    def __init__(self, samples):
        self.samples = samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label_id = self.samples[index]
        # 入力画像をグレースケールで読み、指定サイズに揃えます。
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise OSError(f"画像を読み込めません: {path}")
        image = cv2.resize(image, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(image.copy()).float().unsqueeze(0).div_(255.0)
        return tensor, label_id


def collect_groups(data_dir):
    """ラベルフォルダから集め、同じ元画像の拡張版をグループ化します。"""
    groups = defaultdict(list)
    for folder in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        if folder.name not in PIECE_LABELS:
            print(f"未知のラベルフォルダを無視: {folder.name}")
            continue
        label_id = PIECE_LABELS.index(folder.name)
        for image_path in sorted(folder.iterdir()):
            if image_path.suffix.lower() in IMAGE_SUFFIXES:
                # __より後ろは拡張名なので、元ファイル名部分で分割します。
                source_name = image_path.stem.split("__", maxsplit=1)[0]
                groups[(folder.name, source_name)].append((image_path, label_id))
    return groups


def split_groups(groups, test_fraction, seed):
    """元写真単位で分割し、同じ写真由来の画像が両側へ漏れるのを防ぎます。"""
    randomizer = random.Random(seed)
    by_class = defaultdict(list)
    for (label, _source), samples in groups.items():
        by_class[label].append(samples)
    training, testing = [], []
    for class_groups in by_class.values():
        randomizer.shuffle(class_groups)
        # クラスに元画像が複数ある場合、最低1グループをテストに回します。
        test_count = max(1, round(len(class_groups) * test_fraction)) if len(class_groups) > 1 else 0
        test_count = min(test_count, len(class_groups) - 1)
        for group in class_groups[:test_count]:
            testing.extend(group)
        for group in class_groups[test_count:]:
            training.extend(group)
    return training, testing


def evaluate(model, loader, device, loss_fn):
    """勾配を計算せずにテスト損失と正答率を評価します。"""
    model.eval()
    loss_sum = 0.0
    correct = 0
    count = 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss_sum += loss_fn(logits, labels).item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return loss_sum / max(count, 1), correct / max(count, 1)


def save_model(path, model, epoch, accuracy):
    """モデル重み、ラベル順、入力寸法をチェックポイントへ保存します。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                "test_accuracy": accuracy, "labels": PIECE_LABELS,
                "input_size": INPUT_SIZE}, temporary)
    temporary.replace(path)


def main():
    """データを分割して学習し、途中モデルと最高正答率モデルを保存します。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("dataset/augmented"))
    parser.add_argument("--model-dir", type=Path, default=Path("model"))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not args.data.is_dir():
        parser.error(f"学習データがありません: {args.data}")
    if args.epochs < 1 or args.batch_size < 1 or args.checkpoint_every < 1:
        parser.error("epochs、batch-size、checkpoint-every は1以上にしてください")
    if not 0 < args.test_fraction < 1:
        parser.error("test-fraction は0と1の間で指定してください")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    groups = collect_groups(args.data)
    train_samples, test_samples = split_groups(groups, args.test_fraction, args.seed)
    if not train_samples or not test_samples:
        parser.error("訓練用とテスト用の両方に画像が必要です")

    # 利用可能ならGPUを使い、なければ一般的なCPUで実行します。
    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"訓練画像 {len(train_samples)}、テスト画像 {len(test_samples)}、装置 {device}")
    train_loader = DataLoader(ShogiDataset(train_samples), batch_size=args.batch_size,
                              shuffle=True, num_workers=0)
    test_loader = DataLoader(ShogiDataset(test_samples), batch_size=args.batch_size,
                             shuffle=False, num_workers=0)
    model = ShogiPieceCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0005)
    loss_fn = nn.CrossEntropyLoss()
    best_accuracy = -1.0

    for epoch in range(1, args.epochs + 1):
        # 訓練データだけで勾配を計算し、重みを更新します。
        model.train()
        total_loss = 0.0
        total = 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * labels.size(0)
            total += labels.size(0)

        # 各epochの終わりに勾配なし評価を行い、bestを更新します。
        test_loss, accuracy = evaluate(model, test_loader, device, loss_fn)
        print(f"Epoch {epoch:03d}/{args.epochs}: train_loss={total_loss/max(total,1):.4f}, "
              f"test_loss={test_loss:.4f}, test_accuracy={accuracy:.2%}")
        if epoch % args.checkpoint_every == 0 or epoch == args.epochs:
            save_model(args.model_dir / f"epoch_{epoch:03d}.pt", model, epoch, accuracy)
        if accuracy > best_accuracy:
            best_accuracy = accuracy
            save_model(args.model_dir / "best.pt", model, epoch, accuracy)

    print(f"最高テスト正答率: {best_accuracy:.2%}")
    print(f"最良モデル: {args.model_dir / 'best.pt'}")


if __name__ == "__main__":
    main()
