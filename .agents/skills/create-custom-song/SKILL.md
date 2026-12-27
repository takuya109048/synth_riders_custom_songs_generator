---
name: create-custom-song
description: >-
  YouTube URL から Synth Riders カスタム曲（.synth）を自動生成、または既存譜面を改修・監査するエンドツーエンド制作スキル。
  「カスタム曲を作って」「譜面を作って・改善して」「難易度を追加・調整して」と依頼されたときに必ず読み込んで使用する。
---

# Create & Choreograph Synth Riders Custom Song

YouTube 動画の高音質 MP3 取得から、**6 ステム音源分離（`htdemucs_6s` ＋上モノ統合 `lead_inst`）＆2 層主役度（Saliency）解析（`scripts/stem_saliency.py`）**＋実楽曲構造セグメンテーション＋モチーフ反復グループ解析＋曲調プロファイル解析＋**13 種編曲（アレンジ）技法ハイブリッド検出（`scripts/detect_arrangement.py`）**、**6 ステム主役発音駆動（ボーカル語頭・食い・ロングトーン優先＋間奏/隙間でのドラム・ギター・リード・ベース自動バトンタッチ）× InfernoSaber 深層楽曲解析 × AIST++ プロダンサー 3D モーション学習済み `DanceFlowDiT`（完全決定論化）× 王道ダンスパターン語彙・ライン主軸＆Note-on-Rail・13 種イベント駆動コレオグラフィ演出・実機プレイアビリティ自動修正ループ（v14）** による高精度音楽同期ダンス譜面生成、厳格監査（主役発音一致率＋編曲同期率ゲート込み）、無音カット付き `.synth` ビルド＆7 項目実波形検証までを一貫実行する標準手順。

詳細な物理定数・v14 アーキテクチャ（8 本柱）・6 ステム主役度設計・13 種編曲技法マッピング・4 大曲調プロファイル・厳格難易度別合格基準は [choreography-spec.md](./references/choreography-spec.md) を参照する。

---

## 制作・改修ワークフロー（全 5 ステップ）

### Step 1: YouTube から高音質 MP3 (320kbps) とカバー画像を取得
```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```
- 出力 JSON から `mp3_path`, `cover_path`, `title`, `artist`, `slug` を取得する。
- `title` / `artist` に【Official Music Video】等の装飾がある場合は、譜面 JSON へ綺麗な曲名・アーティスト名に整形して渡す。

### Step 2: 6 ステム分離・主役度（Saliency）・実楽曲構造・モチーフ反復・13 種編曲技法・16 分サブビート音源解析 (v14)
```powershell
# 既定: htdemucs_6s による 6 ステム分離＋上モノ統合 (sources/.stems_cache/ へ自動キャッシュ)
uv run python scripts/analyze_audio.py "<mp3_path>"

# 音源分離をスキップして高速 HPSS フォールバックで解析する場合
uv run python scripts/analyze_audio.py "<mp3_path>" --no-stems

# モデル・デバイス・キャッシュ制御
uv run python scripts/analyze_audio.py "<mp3_path>" --stem-model htdemucs_6s --stem-device auto [--no-stem-cache]
```
- `analysis/<slug>.analysis.json` に以下を出力する：
  - 高精度 BPM・オフセット・倍テン自動判定（130〜210 BPM。手動指定は `--bpm` / `--double-time` / `--half-time`）。
  - **6 ステム音源分離＆2 層主役度（Saliency）解析 (`stem_analysis` / `phrase_focus` / `vocal_sustain_spans` / `salient_events`)**: `scripts/stem_saliency.py` が `demucs-infer` の `htdemucs_6s` で 6 パート（`vocals`, `drums`, `bass`, `guitar`, `piano`, `other`）を分離し、`lead_inst = guitar + piano + other` の上モノ統合で楽器間リーク滲みを吸収。ミックス基準存在ゲート・ボーカル VAD＆YIN 音程抽出・非対称子音スナップ窓により、**Layer 1（小節単位 `phrase_focus`）** と **Layer 2（16 分スロット単位 `salient_events`・ボーカルロングトーン区間 `vocal_sustain_spans`・マルチステム全員キメ `is_unison`）** を抽出する。`--no-stems` 時や旧 `analysis.json` は完全同一スキーマの HPSS フォールバックで後方互換動作する。
  - **実楽曲構造セグメンテーション＆モチーフ反復グループ**: 小節単位クロマ＋ログメル自己類似行列（SSM）とチェッカーボード・ノベルティにより、曲固有のセクション境界・役割（`intro`, `verse`, `pre_chorus`, `chorus`, `drop_chorus`, `break`, `solo`, `outro`, 各セクションの `primary_stem` / `vocal_ratio` 付き）・溜め/解放フラグに加え、反復セクションの継承情報（`motif_group`, `motif_occurrence`, `motif_anchor_beat`, `motif_sim_to_anchor`, `motif_variation`）を抽出。転調したラスサビも自動で同一サビモチーフへ紐づける。
  - **13 種編曲（アレンジ）技法ハイブリッド検出 (`arrangement_events` / `arrangement_summary`)**: `scripts/detect_arrangement.py` により音響物理・音楽理論解析 × InfernoSaber 深層特徴で 4 カテゴリ・全 13 技法（リズム・音数: `kime` / `fill_in` / `buildup` / `crescendo`、引き算・間: `break_stop` / `drop_chorus` / `cut_in`、音程・和声: `dominant_motion` / `key_change` / `pedal_point`、音響効果・処理: `riser_sweep` / `reverse_cymbal` / `filter_sweep`）を区間・解決拍・信頼度・役割（`primary`/`modifier`）付きで抽出。
  - **4 大曲調プロファイル (`mood_profile`)**: `driving_rock` / `groove_pop` / `four_on_floor` / `emotional_ballad` と音響特徴。
  - **16 分サブビート＆高精度同期カーブ (`beat_features`)**: `sub_events`（純粋ステム由来の `vocal`/`bass`/`kick`/`snare`/`hat`/`guitar`/`lead`/`vocal_vad`/`dominant_stem`/`salience`/`sustain_beats`/`is_unison`/`pitch`）、帯域アクティビティ、`tension` / `release` / `is_break` / `fill_score` に加え、休符・無音判定（`is_musical_rest`）・同期アクセント強度（`sync_accent`）・メロディ持続長（`melody_sustain_run`）を出力。
- `grid_hit_pct < 45%` やテンポ揺れが疑われる場合は区間別テンポを確認してから次へ進む。

### Step 3: v14 6 ステム主役発音駆動×編曲イベント駆動・ライン主軸・王道パターン×AIST++ 4 色ダンス譜面生成＋自動修正ループ
```powershell
uv run python scripts/generate_dance_chart.py "analysis/<slug>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "<mp3_path>" --cover "<cover_path>"
```
- 学習済み重み（`models/infernosaber_v2/`・`models/aist_dance_dit.pt`）が未配置の環境では、フォールバックとして Body-First ルールベース版 `scripts/generate_chart.py`（v14 主役度スコア対応済み）を使用する。
- 既存 `.chart.json` 単体へ実機プレイアビリティ自動修正のみを適用する場合は `uv run python scripts/playability_repair.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"` を使用する。
- v14 設計の 8 本柱（詳細は [choreography-spec.md](./references/choreography-spec.md)）：
  1. **6 ステム主役発音駆動（ボーカル優先＋自動パート・バトンタッチ）**: 歌が鳴っている区間はボーカルの音節アタック・シンコペーション（食い）・YIN 音程輪郭・ロングトーンのレール化（`_resolve_salient_rail_window`）を最優先し、歌の隙間・イントロ・間奏・ベース/ドラムの見せ場ではドラム・ギター・リード・ベースの実発音（`_select_salient_beats_in_window`）へシームレスに切り替え、複数パート同時強打（`is_unison`）では両手インパクト強調を自動発動する。
  2. **高精度な音楽同期**: 純粋ステム `salience`・`sub_events`・`is_musical_rest`（休符抜き）・`vocal_sustain_spans`・相対エネルギー `e_norm` に InfernoSaber 63 次元深層特徴を融合し、「今一番目立つパートが鳴っている拍を叩き、休符や溜めは抜く」高い一体感を実現。
  3. **13 種編曲（アレンジ）技法イベント駆動コレオグラフィ演出**: `arrangement_events` に応じて、キメ・フィルイン・ビルドアップ・クレッシェンド・ブレイク・落ちサビ・カットイン・ドミナント・転調・ペダルポイント・ライザー・リバースシンバル・フィルター開閉の 13 技法を楽曲展開そのままに自動演出する。
  4. **ライン（レール）主軸化 ＆ 主役同期 Note-on-Rail**: ドット偏重を排し、ボーカル/リードのロングトーンやサビのうねりを滑らかなラインで表現。`synth_mapping_helper.rails.interpolate_spline` により軌道上ぴったりに主役発音・テンポ同期オーブをプロット（軌道ズレ 0 件）。128 BPM 中速 EDM〜166 BPM〜180 BPM 高速ロックまでテンポ帯適応を行う。
  5. **9 種王道ダンスパターン語彙 × AIST++ 全身グルーヴ（完全決定論化）**: シード完全固定化した `DanceFlowDiT` から体幹左右ステップ（`body_x`）・姿勢高低（`head_dy`）・抑揚を抽出し、不自然な長時間交差をアンラップした上で 9 種の王道パターンへ融合（実行ごと 100% 再現）。
  6. **クロスのアクセント限定＆持続クロス完全禁止**: 持続クロス追従（2 打点以上連続または `> 0.65s`）を全難易度 **0 件** に禁止。クロスは `LINE_ACCENT_CROSS` と `CLOSE_SWING_ACCENT_CROSS` のアクセント限定とする。
  7. **現実的な壁配置＆壁前予兆誘導（Lead-in）**: 壁オフセットを正規キー `x`/`y` で出力し、セクション節目・スウェイ峰に厳選配置。壁通過前後 `±0.72s` の回避逆側ノーツ・しゃがみ高位置ノーツ・壁回避中の交差・短時間左右反転壁・連続しゃがみ壁をすべて **0 件** 保証し、直前 `0.72〜1.25s` に滑らかな予兆シフトを加える。
  8. **構造的モチーフ再現（Theme & Variation）＆プレイアビリティ自動修正ループ**: `motif_group` ブループリントにより 1 番→2 番→転調ラスサビの振り付け骨格を再現・発展し、`scripts/playability_repair.py` のクローズドループ（監査→修正→再監査、最終同手極短重複 0 保証込み）で違反 0 件まで自動収束する。

### Step 4: 厳格コレオグラフィ＆主役同期・編曲同期・実機プレイアビリティ監査 (v14)
```powershell
uv run python scripts/audit_choreography.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"
```
- **全難易度 `passed: true`（`EXIT=0`）かつクロス難易度階段チェック通過**（**6 ステム解析時の主役発音一致率 `salient_note_prec_pct >= 55.0%`**・主役ピーク回収率 `salient_peak_recall_pct`・ボーカルロングトーンレール化率 `vocal_sustain_rail_pct`・パート別打点内訳 `stem_hit_share_pct`・**編曲イベント同期率 `arrangement_sync_pct >= 65%`**・ライン時間カバー率・長尺ライン上テンポ点率・軌道ズレ 0・持続クロス 0・壁物理リアリズム違反 0・モチーフ再現度・急折り返し率・高速上下振動率・左右重心移動・姿勢高低変化・全種重なり 0・構造コントラスト・爆音アウトロ完走を含む全ゲート合格）を確認するまでビルドへ進まない。

### Step 5: 無音カット付き `.synth` ビルド＆7 項目 OGG 実波形検証
```powershell
uv run python scripts/build_synth.py "charts/<artist> - <title>.chart.json"
```
- 親ディレクトリ（`CustomSongs/<artist> - <title>.synth`）へ出力し、直後に `scripts/verify_synth.py` を自動実行する。
- `SynthFile.from_synth()` 往復読み込みエラー 0 件・`Offset == 0`・冒頭無音 `<= 2.5s`・先頭ノーツと実音一致 `<= 0.15s`・`key/Position[2]` 誤差 `0.0ms`・SMH 公式警告 0 件・4 区間 OGG 実オンセットドリフト `<= ±25ms` の全合格（`passed: true`）を確認して完了とする。
