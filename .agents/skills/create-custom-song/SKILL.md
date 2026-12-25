---
name: create-custom-song
description: >-
  YouTube URL から Synth Riders カスタム曲（.synth）を自動生成、または既存譜面を改修・監査するエンドツーエンド制作スキル。
  「カスタム曲を作って」「譜面を作って・改善して」「難易度を追加・調整して」と依頼されたときに必ず読み込んで使用する。
---

# Create & Choreograph Synth Riders Custom Song

YouTube 動画の高音質 MP3 取得から、実楽曲構造セグメンテーション＋モチーフ反復グループ解析＋曲調プロファイル解析、**InfernoSaber 深層楽曲解析 × AIST++ プロダンサー 3D モーション学習済み `DanceFlowDiT` × 王道ダンスパターン語彙・ライン主軸＆Note-on-Rail・実機プレイアビリティ自動修正ループ（v12）** による高精度音楽同期ダンス譜面生成、厳格監査、無音カット付き `.synth` ビルド＆7 項目実波形検証までを一貫実行する標準手順。

詳細な物理定数・v12 アーキテクチャ（6 本柱）・4 大曲調プロファイル・厳格難易度別合格基準は [choreography-spec.md](./references/choreography-spec.md) を参照する。

---

## 制作・改修ワークフロー（全 5 ステップ）

### Step 1: YouTube から高音質 MP3 (320kbps) とカバー画像を取得
```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```
- 出力 JSON から `mp3_path`, `cover_path`, `title`, `artist`, `slug` を取得する。
- `title` / `artist` に【Official Music Video】等の装飾がある場合は、譜面 JSON へ綺麗な曲名・アーティスト名に整形して渡す。

### Step 2: 実楽曲構造・モチーフ反復・曲調・16分サブビート音源解析 (v12)
```powershell
uv run python scripts/analyze_audio.py "<mp3_path>"
```
- `analysis/<slug>.analysis.json` に以下を出力する：
  - 高精度 BPM・オフセット・倍テン自動判定（130〜210 BPM。手動指定は `--bpm` / `--double-time` / `--half-time`）。
  - **実楽曲構造セグメンテーション＆モチーフ反復グループ**: 小節単位クロマ＋ログメル自己類似行列（SSM）とチェッカーボード・ノベルティにより、曲固有のセクション境界・役割（`intro`, `verse`, `pre_chorus`, `chorus`, `drop_chorus`, `break`, `solo`, `outro`）・溜め/解放フラグに加え、反復セクションの継承情報（`motif_group`, `motif_occurrence`, `motif_anchor_beat`, `motif_sim_to_anchor`, `motif_variation`）を抽出。
  - **4 大曲調プロファイル (`mood_profile`)**: `driving_rock` / `groove_pop` / `four_on_floor` / `emotional_ballad` と音響特徴。
  - **16 分サブビート＆高精度同期カーブ (`beat_features`)**: `sub_events`（`kick`/`snare`/`hat`/`melody`/`pitch`）、帯域アクティビティ、`tension` / `release` / `is_break` / `fill_score` に加え、休符・無音判定（`is_musical_rest`）・同期アクセント強度（`sync_accent`）・メロディ持続長（`melody_sustain_run`）を出力。
- `grid_hit_pct < 45%` やテンポ揺れが疑われる場合は区間別テンポを確認してから次へ進む。

### Step 3: v12 高精度同期・ライン主軸・王道パターン×AIST++ 4 色ダンス譜面生成＋自動修正ループ
```powershell
uv run python scripts/generate_dance_chart.py "analysis/<slug>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "<mp3_path>" --cover "<cover_path>"
```
- 学習済み重み（`models/infernosaber_v2/`・`models/aist_dance_dit.pt`）が未配置の環境では、フォールバックとして Body-First ルールベース版 `scripts/generate_chart.py` を使用する。
- 既存 `.chart.json` 単体へ実機プレイアビリティ自動修正のみを適用する場合は `uv run python scripts/playability_repair.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"` を使用する。
- v12 設計の 6 本柱（詳細は [choreography-spec.md](./references/choreography-spec.md)）：
  1. **高精度な音楽同期**: 実音 `sub_events`・`is_musical_rest`（休符抜き）・`melody_sustain_run`・相対エネルギー `e_norm` に InfernoSaber 63 次元深層特徴を融合し、「鳴っている拍を叩き、休符や溜めは抜く」高い一体感を実現。
  2. **ライン（レール）主軸化 ＆ ライン上テンポ同期プロット（Note-on-Rail）**: ドット偏重を排し、メロディ持続やサビのうねりを 2〜4 拍の滑らかなラインで表現。`synth_mapping_helper.rails.interpolate_spline` により軌道上ぴったりにテンポ同期オーブをプロット（軌道ズレ 0 件）。
  3. **9 種王道ダンスパターン語彙 × AIST++ 全身グルーヴ**: `DanceFlowDiT` から体幹左右ステップ（`body_x`）・姿勢高低（`head_dy`）・抑揚を抽出し、不自然な長時間交差をアンラップした上で 9 種の王道パターン（`MELODY_DUAL_RIBBON`, `RAIL_BEAT_RELAY`, `SYMMETRIC_BLOOM_SWAY`, `GROOVE_SYNC_DOTS`, `CLIMAX_ARC_STREAM`, `BUILDUP_LOW_RAIL`, `YELLOW_RIBBON_SPECIAL`, `GREEN_RIBBON_SPECIAL`, 2 種アクセントクロス）へ融合。
  4. **クロスのアクセント限定＆持続クロス完全禁止**: 持続クロス追従（2 打点以上連続または `> 0.65s`）を全難易度 **0 件** に禁止。クロスは「ライン追従中の瞬間すれ違い（`LINE_ACCENT_CROSS`）」と「近接両手スウィング反復内の単発キメ（`CLOSE_SWING_ACCENT_CROSS`）」のアクセント限定とする。
  5. **現実的な壁配置＆壁前予兆誘導（Lead-in）**: 壁オフセットを正規キー `x`/`y` で出力し、セクション節目・スウェイ峰に厳選配置。壁通過前後 `±0.72s` の回避逆側ノーツ・しゃがみ高位置ノーツ・壁回避中の交差・短時間左右反転壁・連続しゃがみ壁をすべて **0 件** 保証し、直前 `0.72〜1.25s` に滑らかな予兆シフトを加える。
  6. **構造的モチーフ再現（Theme & Variation）＆プレイアビリティ自動修正ループ**: `motif_group` ブループリントにより 1 番→2 番→ラスサビの振り付け骨格を再現・発展（A メロ左右ミラー・ラスサビ強化）し、`scripts/playability_repair.py` のクローズドループ（監査→修正→再監査）で違反 0 件まで自動収束する。

### Step 4: 厳格コレオグラフィ＆実機プレイアビリティ監査 (v12)
```powershell
uv run python scripts/audit_choreography.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"
```
- **全難易度 `passed: true`（`EXIT=0`）かつクロス難易度階段チェック通過**（ライン時間カバー率・長尺ライン上テンポ点率・軌道ズレ 0・持続クロス 0・壁物理リアリズム違反 0・モチーフ再現度・急折り返し率・高速上下振動率・左右重心移動・姿勢高低変化・全種重なり 0・構造コントラスト・爆音アウトロ完走を含む全ゲート合格）を確認するまでビルドへ進まない。

### Step 5: 無音カット付き `.synth` ビルド＆7 項目 OGG 実波形検証
```powershell
uv run python scripts/build_synth.py "charts/<artist> - <title>.chart.json"
```
- 親ディレクトリ（`CustomSongs/<artist> - <title>.synth`）へ出力し、直後に `scripts/verify_synth.py` を自動実行する。
- `SynthFile.from_synth()` 往復読み込みエラー 0 件・`Offset == 0`・冒頭無音 `<= 2.5s`・先頭ノーツと実音一致 `<= 0.15s`・`key/Position[2]` 誤差 `0.0ms`・SMH 公式警告 0 件・4 区間 OGG 実オンセットドリフト `<= ±25ms` の全合格（`passed: true`）を確認して完了とする。
