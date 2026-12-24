---
name: create-custom-song
description: >-
  YouTube URL から Synth Riders カスタム曲（.synth）を自動生成、または既存譜面を改修・監査するエンドツーエンド制作スキル。
  「カスタム曲を作って」「譜面を作って・改善して」「難易度を追加・調整して」と依頼されたときに必ず読み込んで使用する。
---

# Create & Choreograph Synth Riders Custom Song

YouTube 動画の高音質 MP3 取得から、実楽曲構造セグメンテーション＋曲調プロファイル解析、**InfernoSaber 深層楽曲解析 × AIST++ プロダンサー 3D モーション学習済み `DanceFlowDiT`（v11: Deep Dance-to-Synth）** による独創的・非ワンパターンな全身ダンス譜面生成、非上下振動・全種重なりゼロ・構造追従の厳格監査、無音カット付き `.synth` ビルド＆7 項目実波形検証までを一貫実行する標準手順。

詳細な物理定数・v11 ニューラルダンス設計アーキテクチャ・4 大曲調プロファイル・厳格難易度別合格基準は [choreography-spec.md](./references/choreography-spec.md) を参照する。

---

## 制作・改修ワークフロー（全 5 ステップ）

### Step 1: YouTube から高音質 MP3 (320kbps) とカバー画像を取得
```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```
- 出力 JSON から `mp3_path`, `cover_path`, `title`, `artist`, `slug` を取得する。
- `title` / `artist` に【Official Music Video】等の装飾がある場合は、譜面 JSON へ綺麗な曲名・アーティスト名に整形して渡す。

### Step 2: 実楽曲構造・曲調プロファイル・16分サブビート音源解析 (v10)
```powershell
uv run python scripts/analyze_audio.py "<mp3_path>"
```
- `analysis/<slug>.analysis.json` に以下を出力する：
  - 高精度 BPM・オフセット・倍テン自動判定（130〜210 BPM。手動指定は `--bpm` / `--double-time` / `--half-time`）。
  - **実楽曲構造セグメンテーション**: 小節単位クロマ＋ログメル自己類似行列（SSM）とチェッカーボード・ノベルティにより、曲固有のセクション境界と役割（`intro`, `verse`, `pre_chorus`, `chorus`, `drop_chorus`, `break`, `solo`, `outro`）、溜め/解放フラグ（`starts_with_drop`, `ends_with_buildup`, `outro_intensity`, `is_final_chorus`）を抽出。
  - **4 大曲調プロファイル (`mood_profile`)**: `driving_rock` / `groove_pop` / `four_on_floor` / `emotional_ballad` と音響特徴（`percussiveness`, `brightness`, `vocal_prominence`, `bass_presence`, `sustain_ratio`, `groove_syncopation`）。
  - **16 分サブビート＆拍単位カーブ (`beat_features`)**: `sub_events`（`kick`/`snare`/`hat`/`melody`/`pitch`）、帯域アクティビティ（`bass`/`vocal`/`brightness`/`drum_active`）、`tension` / `release` / `is_break` / `fill_score`。
- `grid_hit_pct < 45%` やテンポ揺れが疑われる場合は区間別テンポを確認してから次へ進む。

### Step 3: InfernoSaber × AIST++ ニューラル 4 色ダンス譜面の生成 (v11)
```powershell
uv run python scripts/generate_dance_chart.py "analysis/<slug>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "<mp3_path>" --cover "<cover_path>"
```
- 学習済み重み（`models/infernosaber_v2/`・`models/aist_dance_dit.pt`）が未配置の環境では、フォールバックとして Body-First ルールベース版 `scripts/generate_chart.py` を使用する。
- 設計原則（詳細は [choreography-spec.md](./references/choreography-spec.md)）：
  - **InfernoSaber 深層楽曲特徴抽出（63 次元）**: `scripts/inferno_audio.py` が学習済み `Audio Encoder (16d)`・`Intensity ResTCN (1Hz)`・`Timing ResTCN (100Hz)` と 4 帯域オンセット／サステイン／12 音クロマ／反復類似度を 16 分拍同期で抽出し、音色・質感・人間マッパーの打点感覚・溜め/解放を直接捉える。
  - **AIST++ プロダンサー 3D モーション学習済み `DanceFlowDiT`（固定楕円テンプレートゼロ）**: `MusicGenreStyleNet` と `mood_profile` の融合で 4 小節ごとにプロダンス 10 ジャンル（Middle Hip-Hop / Street Jazz / Ballet Jazz / House / Waack / Lock / Krump 等）の混合比率を推定し、`DanceFlowDiT`（8.14M params, Rectified Flow Matching + CFG + 音楽自己類似によるサビモチーフ共有）で曲固有の 10 次元 3D プロダンス連続軌道 `[rx, ry, lx, ly, v, body_x, head_dy]` を生成する。
  - **Dance Flow Arc Smoother ＆身体連動壁**: プロダンサー自身の回転向き・体幹左右ステップ・しゃがみ/伸び上がりを継承しつつ、鋭角折り返しや高周波上下バウンスだけを自然な外弧ターンへ丸め、棒立ちゼロ・上下振動ゼロ・高いフレーズ多様性を両立する。
  - **曲の溜め・ブレイク・盛り上がりと実機基準 4 段階難易度**:
    - **Normal**（初級・快適導入）：`NPS 1.7〜3.2` / `EPS >= 1.45` / `p90V >= 6.5` / クロスなし・広い大曲線。
    - **Hard**（中級・ダンス基礎）：`NPS 2.85〜4.9` / `EPS >= 2.35` / `p90V >= 10.0` / 8分主体＋片手連続グルーヴ・滑らかクロス・5〜6連弧フィル。
    - **Expert**（上級）：`NPS 4.35〜7.2` / `EPS >= 3.45` / `p90V >= 14.5` / 途切れない8分＋16分シンコペ＋プロダンス3Dレール・両手独立リレー・多彩な壁。
    - **Master**（最上級）：`NPS 5.8〜14.5`（サビ瞬間 `Peak 4s >= 9.5`）/ `EPS >= 4.65` / `p90V >= 19.0, max <= 50 sq/s` / 12連高速交互ストリーム＋前後ダブルインパクト・両手独立・連続壁・4 色フル活用・爆音アウトロ全力完走。
  - **全種「重なりゼロ」最小介入物理ガード**: SMH 公式安全（`|x| <= 4.52`, ニュートラル半径 `<= 4.50`, 顔面回避, `end_padding == 0`）に加え、空間衝突（全ヘッド＋全レール節 `±100ms, dist < 1.45sq`）0 件・同手極短重複 0 件・壁安全終端による速度超過 0 件を収束ループで保証する。

### Step 4: 厳格コレオグラフィ監査 (v10/v11 共通基準)
```powershell
uv run python scripts/audit_choreography.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"
```
- **全難易度 `passed: true`（`EXIT=0`）かつクロス難易度階段チェック通過**（急折り返し率・高速上下振動率・中央棒立ち率・左右重心移動・姿勢高低変化・全種重なりゼロ・構造コントラスト・爆音アウトロ完走を含む全ゲート合格）を確認するまでビルドへ進まない。

### Step 5: 無音カット付き `.synth` ビルド＆7 項目 OGG 実波形検証
```powershell
uv run python scripts/build_synth.py "charts/<artist> - <title>.chart.json"
```
- 親ディレクトリ（`CustomSongs/<artist> - <title>.synth`）へ出力し、直後に `scripts/verify_synth.py` を自動実行する。
- `SynthFile.from_synth()` 往復読み込みエラー 0 件・`Offset == 0`・冒頭無音 `<= 2.5s`・先頭ノーツと実音一致 `<= 0.15s`・`key/Position[2]` 誤差 `0.0ms`・SMH 公式警告 0 件・4 区間 OGG 実オンセットドリフト `<= ±25ms` の全合格（`passed: true`）を確認して完了とする。
