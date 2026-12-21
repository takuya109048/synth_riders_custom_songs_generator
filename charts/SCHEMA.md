# AI 譜面 JSON スキーマ（`charts/*.chart.json`）

`scripts/build_synth.py` は以下の形式の JSON を受け取り、バリデーションしたうえで `.synth` ファイルを親ディレクトリ（`CustomSongs/` 直下）に出力します。

```json
{
  "name": "曲名",
  "artist": "アーティスト名",
  "mapper": "AI Mapper",
  "bpm": 128.0,
  "offset_ms": 0,
  "audio_path": "sources/artist - title.mp3",
  "cover_path": "covers/artist - title.webp",
  "bookmarks": [
    { "beat": 0, "name": "Intro" },
    { "beat": 32, "name": "Chorus" }
  ],
  "difficulties": {
    "Hard": {
      "notes": [
        { "type": "right", "beat": 4.0, "x": 2.0, "y": 1.0 },
        { "type": "left", "beat": 5.0, "x": -2.0, "y": 1.0 },
        { "type": "single", "beat": 8.0, "x": 0.0, "y": 1.5 },
        { "type": "both", "beat": 12.0, "x": 0.0, "y": 2.0 },
        {
          "type": "right",
          "beat": 16.0,
          "x": 2.0,
          "y": 0.0,
          "rail": [
            [2.5, 1.0, 16.5],
            [1.5, 2.0, 17.5],
            [0.5, 1.0, 18.0]
          ]
        }
      ],
      "walls": [
        { "type": "crouch", "beat": 24.0, "x": 0.0, "y": 0.0, "angle": 0.0 }
      ]
    }
  }
}
```

## 主な制約・ルール

- `beat`: BPM 基準の拍（例：`1.0` = 1拍、`0.5` = 8分音符、`0.25` = 16分音符）。
- `x, y`: Synth Riders のグリッド座標（1 グリッド = `13.65 cm`）。
  - SMH 公式安全範囲（`spiral_distortion == 0` / `head_area == 0` 保証）：`|x| <= 4.54`・ニュートラル半径 `<= 4.52`・`y ∈ [-2.6, +3.3]`、顔面 `(0.0, +2.0)` 半径 `1.75` 回避（ビルド硬上限：`x` ±9.0, `y` ±6.0）。
- `type` (notes): `"right"` / `"left"` / `"single"` / `"both"`
- `rail`: 任意。`[x, y, beat]` の配列。`beat` は親ノートの `beat` より厳密に大きく単調増加であること。
- `type` (walls): `"wall_right"` / `"wall_left"` / `"angle_right"` / `"center"` / `"angle_left"` / `"crouch"` / `"square"` / `"triangle"`
  - 壁の `x, y` は **公式エディタ標準位置からの相対オフセット**（既定 `0.0, 0.0` で安全に回避できる公式標準位置に配置される）。通常は `0.0, 0.0` を指定すること。
- `difficulties` キー: `"Easy"` / `"Normal"` / `"Hard"` / `"Expert"` / `"Master"` / `"Custom"`
