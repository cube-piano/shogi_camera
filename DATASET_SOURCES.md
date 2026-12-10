# 公開画像の学習利用

## Shogi Images

- 配布元: https://sunfish-shogi.github.io/shogi-images/
- ソースとライセンス: https://github.com/sunfish-shogi/shogi-images
- ライセンス: CC0 1.0 Universal
- 利用セット: futamoji, hitomoji, hitomoji_wood, hitomoji_gothic, hitomoji_dark, hitomoji_gothic_dark
- 取得先: 配布元ページに掲載された各 ZIP

これらの駒画像を背景色、位置、拡大縮小、角度、明るさを変えた64×64画素の合成マス画像にし、CNNの公開画像データとして使用します。元のZIPと生成した画像は `data/recognition/` 以下に保存されます。このディレクトリは `.gitignore` 対象です。

公開画像は図案の種類を広げるための事前学習データです。実物の木製駒、撮影距離、反射や影の違いはスマホから送信された修正データで追加学習します。

再取得・再生成:

```bash
python tools/build_public_piece_dataset.py
```
