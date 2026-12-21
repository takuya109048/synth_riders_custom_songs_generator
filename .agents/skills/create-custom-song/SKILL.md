---
name: create-custom-song
description: >-
  YouTube URL から Synth Riders カスタム曲（.synth）を自動生成、または既存譜面を改修・監査するエンドツーエンド制作スキル。
  「カスタム曲を作って」「譜面を作って・改善して」「難易度を追加・調整して」と依頼されたときに必ず読み込んで使用する。
---

# Create & Choreograph Synth Riders Custom Song

YouTube 動画の高音質 MP3 取得から HPSS＋16分サブビート解析、4 色（青・ピンク・緑・黄）× 16 大コレオグラフィ譜面生成、厳格監査、無音カット付き `.synth` ビルド＆7 項目実波形検証までを一貫実行する標準手順。

詳細な物理定数・16 パターン語彙・難易度別合格基準は [choreography-spec.md](./references/choreography-spec.md) を参照する。

---

## 制作・改修ワークフロー（全 5 ステップ）

### Step 1: YouTube から高音質 MP3 (320kbps) とカバー画像を取得
```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```
- 出力 JSON から `mp3_path`, `cover_path`, `title`, `artist`, `slug` を取得する。
- `title` / `artist` に【Official Music Video】等の装飾がある場合は、譜面 JSON へ綺麗な曲名・アーティスト名に整形して渡す。

### Step 2: HPSS＋16分サブビート音源解析
```powershell
uv run python scripts/analyze_audio.py "<mp3_path>"
```
- `analysis/<slug>.analysis.json` に高精度 BPM・オフセット・セクション役割・`rhythm_profile`（`has_32nd_notes` 判定含む）・16 分単位の `sub_events`（`kick`/`snare`/`hat`/`melody`/`pitch`）・`fill_score` を出力する。
- `grid_hit_pct < 45%` やテンポ揺れが疑われる場合は区間別テンポを確認してから次へ進む。

### Step 3: トップダウン 4 色 16 パターン譜面の生成
```powershell
uv run python scripts/generate_chart.py "analysis/<slug>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "<mp3_path>" --cover "<cover_path>"
```
- 設計原則（詳細は [choreography-spec.md](./references/choreography-spec.md)）：
  - **トップダウン難易度階段**: 実質アクション頻度 `effective_gesture_eps` が `Normal < Hard < Expert < Master`（`Expert / Normal >= 1.45`）。
  - **テンポ完全同期**: `has_32nd_notes == False` の曲では 32 分音符禁止（`0%`）、4 分／8 分／16 分の実音へ同期。
  - **連打スパム禁止**: 16 分 4〜5 連バーストは `fill_score` 上位の実ドラムフィル・サビ突入のみに厳選。
  - **4 色フル活用**: 緑（`single`: 5 種・Hand-Commit Rule 厳守）と黄色（`both`: 5 種・ど真ん中 1 点禁止・左右大振り）を青／ピンクと混在衝突 0 件で展開。
  - **SMH 物理安全**: `|x| <= 4.54`・ニュートラル半径 `<= 4.52`・顔面 `(0, +2.0)` 回避・4 色速度超過 0 件・壁快適マージン。

### Step 4: 9 大カテゴリ厳格コレオグラフィ監査
```powershell
uv run python scripts/audit_choreography.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"
```
- **全難易度 `passed: true`（`EXIT=0`）かつクロス難易度階段チェック通過** を確認するまでビルドへ進まない。

### Step 5: 無音カット付き `.synth` ビルド＆7 項目 OGG 実波形検証
```powershell
uv run python scripts/build_synth.py "charts/<artist> - <title>.chart.json"
```
- 親ディレクトリ（`CustomSongs/<artist> - <title>.synth`）へ出力し、直後に `scripts/verify_synth.py` を自動実行する。
- `SynthFile.from_synth()` 往復読み込みエラー 0 件・`Offset == 0`・冒頭無音 `<= 2.5s`・先頭ノーツと実音一致 `<= 0.15s`・`key/Position[2]` 誤差 `0.0ms`・SMH 公式警告 0 件・4 区間 OGG 実オンセットドリフト `<= ±25ms` の全合格（`passed: true`）を確認して完了とする。
