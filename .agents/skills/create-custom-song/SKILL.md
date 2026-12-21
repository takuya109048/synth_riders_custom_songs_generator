---
name: create-custom-song
description: >-
  YouTube URL から Synth Riders のカスタム曲（.synth）を自動生成するエンドツーエンド制作ワークフロー。
  ユーザーが YouTube リンクを渡して「カスタム曲を作って」「譜面を作って」と依頼したときに必ず読み込んで使用する。
---

# Create Custom Song Workflow

YouTube 動画の音源から、音ズレなし・無音カット済み・ダイナミックなエクササイズ譜面を備えた `.synth` カスタム曲を一貫生成するための標準手順。

---

## Step 1: YouTube から高音質 MP3 (320kbps) を取得

```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```

- 出力 JSON から `mp3_path`, `cover_path`, `title`, `artist`, `slug` を取得する。
- `title` / `artist` にチャンネル名や【Official Music Video】などの装飾が含まれる場合は、譜面 JSON の `name` / `artist` へ綺麗な曲名・アーティスト名に整形して記載する。

---

## Step 2: 音源解析（高精度 BPM・オフセット・セクション抽出）

```powershell
uv run python scripts/analyze_audio.py "<mp3_path>"
```

- `analysis/<slug>.analysis.json` の出力サマリーから `bpm`, `offset_ms`, `first_sound_sec`, `grid_hit_pct`, `sections` を確認する。
- `grid_hit_pct` が低い場合（例：`< 45%`）や生演奏の揺れが疑われる場合は、区間別テンポを確認してから譜面設計に進む。

---

## Step 3: 音楽主導・フルボディ運動譜面を生成＆厳格監査

1. **`dynamic-exercise-choreography` スキル**（`.agents/skills/dynamic-exercise-choreography/SKILL.md`）を読み込む。
2. `scripts/generate_chart.py` を使って HPSS 解析データ（`beat_features` / `sections`）から音楽表現に忠実なベース譜面（`Normal` / `Hard` / `Expert` / `Master`）を生成し、必要に応じて曲固有の演出を調整する：
   ```powershell
   uv run python scripts/generate_chart.py "analysis/<slug>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "<mp3_path>" --cover "<cover_path>"
   ```
3. 以下の厳格監査を実行し、**音楽エネルギー相関・実オンセット一致率・1ストローク距離(cm)・脱交互打ち率・可動域・安全性の全項目で `passed: true` になるまで改善する**：

```powershell
uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"
```

---

## Step 4: 無音カット付き `.synth` ビルド＆7項目 OGG 実波形検証

```powershell
uv run python scripts/build_synth.py "charts/<artist> - <title>.chart.json"
```

- 出力先は親ディレクトリ（`CustomSongs/<artist> - <title>.synth`）。
- ビルド直後に `scripts/verify_synth.py` が自動実行され、以下を全検証する：
  - `SynthFile.from_synth()` 往復読み込みエラー 0 件
  - `beatmap.meta.bin` の `Offset == 0`
  - 同梱 OGG 実波形の冒頭無音（`<= 2.5s`）・末尾無音
  - 先頭ノーツと実音立ち上がりの一致（`<= 0.15s`）
  - 全ノーツ・全壁の `key` / `Position[2]` 一致（`0.0ms`）
  - 全曲 4 区間の OGG 実オンセットドリフト（中央値 `<= ±25ms`）
- `passed: true` を確認するまで完了としない。

---

## Step 5: 成果物レポート

ユーザーへ以下を簡潔に報告する：
- 出力 `.synth` パス、BPM、音声長、冒頭無音長
- 難易度別の主要統計（ノーツ数・レール数・壁数・壁種類・平均 NPS・可動域・運動量スコア）
- 2 つの自動検査（`audit_choreography.py` および `verify_synth.py`）の合格結果
