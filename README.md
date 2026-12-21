# Synth Riders カスタム曲自動生成リポジトリ

YouTube の動画から高音質 MP3 をダウンロードし、音源を解析したうえで AI に譜面を書かせ、Synth Riders 用のカスタム曲（`.synth`）をこのフォルダ（`CustomSongs/`）に生成するためのリポジトリです。

## ディレクトリ構成

- `sources/` : ダウンロードした高音質 MP3 や元データ（Git 管理外）
- `analysis/` : BPM・ビート・オンセット・エネルギー推移などの解析結果 JSON
- `charts/` : AI が生成・編集する譜面データ JSON
- `covers/` : ジャケット画像（任意）
- `scripts/` : ダウンロード・音源解析・`.synth` パッケージ化スクリプト
- `../*.synth` : 完成したカスタム曲（1つ上の `CustomSongs/` 直下に出力され、そのまま Synth Riders で認識されます）

## ワークフロー

### 1. YouTube から高音質 MP3 をダウンロード

```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```

- `sources/<タイトル>.mp3` に最高音質（320kbps）の MP3 を保存します。
- サムネイル画像が取得できる場合は `covers/` にも保存します。

### 2. 音源を解析して AI 用データを作成

```powershell
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3"
```

- `analysis/<曲名>.analysis.json` に BPM、ビート時刻、オンセット（打撃・強拍）、エネルギー推移、周波数帯域バランス、推定セクション（Aメロ/サビ等）を出力します。

### 3. 音楽主導の譜面生成・定量監査・`.synth` ビルド

```powershell
# 1) HPSS解析データから音楽連動・フルボディ運動譜面を生成
uv run python scripts/generate_chart.py "analysis/<曲名>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "sources/<ファイル名>.mp3"

# 2) 音楽一致度・実質ストローク距離(cm)・脱交互打ち・安全性を厳格監査
uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<アーティスト> - <曲名>.chart.json" --analysis "analysis/<曲名>.analysis.json"

# 3) 無音カット・Offset=0統一・7項目OGG実波形検証付きで .synth をビルド
uv run python scripts/build_synth.py "charts/<アーティスト> - <曲名>.chart.json"
```

## 環境要件

- Python（`uv` により `.venv` で自動管理）
- FFmpeg（`winget install Gyan.FFmpeg` で導入済み）
- 主要パッケージ：`yt-dlp`, `librosa`, `soundfile`, `numpy`, `scipy`, `pillow`, `mutagen`, `synth-mapping-helper`
