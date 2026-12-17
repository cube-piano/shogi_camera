"""将棋駒分類CNNの構造とforward計算を定義します。

入力: (batch, 1, 128, 128) のグレースケール画像を0〜1に正規化したTensor。
出力: PIECE_LABELS順の29クラス分の未正規化スコア (logits)。
"""

import torch
from torch import nn


# 学習ラベルと recognition.py の既存CNNで使う並びを合わせています。
PIECE_LABELS = [
    "empty", "self_king", "self_rook", "self_bishop", "self_gold",
    "self_silver", "self_knight", "self_lance", "self_pawn",
    "opponent_king", "opponent_rook", "opponent_bishop", "opponent_gold",
    "opponent_silver", "opponent_knight", "opponent_lance", "opponent_pawn",
    "self_promoted_rook", "self_promoted_bishop", "self_promoted_silver",
    "self_promoted_knight", "self_promoted_lance", "self_promoted_pawn",
    "opponent_promoted_rook", "opponent_promoted_bishop",
    "opponent_promoted_silver", "opponent_promoted_knight",
    "opponent_promoted_lance", "opponent_promoted_pawn",
]
INPUT_SIZE = 128
NUM_CLASSES = len(PIECE_LABELS)


class ShogiPieceCNN(nn.Module):
    """4層畳み込みCNN。空間サイズを段階的に縮小し、29クラスへ分類します。"""

    def __init__(self, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        # 各畳み込み層で特徴を抽出し、BatchNormとReLUで学習を安定させます。
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 96, kernel_size=3, padding=1),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            # 入力サイズによらず、特徴マップをチャンネルごとに1値へ集約します。
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        # 集約した96特徴から全結合層でクラスごとのスコアを計算します。
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.25),
            nn.Linear(96, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """画像を特徴抽出器と分類器へ通し、クラスlogitsを返します。"""
        return self.classifier(self.features(images))
