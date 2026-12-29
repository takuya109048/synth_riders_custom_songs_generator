---
name: create-custom-song
description: >-
  YouTube URL から Synth Riders カスタム曲（.synth）を自動生成、または既存譜面を改修・監査するエンドツーエンド制作スキル。
  「カスタム曲を作って」「譜面を作って・改善して」「難易度を追加・調整して」と依頼されたときに必ず読み込んで使用する。
---

# Create & Choreograph Synth Riders Custom Song

YouTube 動画の高音質 MP3 取得から、**6 ステム音源分離（`htdemucs_6s` ＋上モノ統合 `lead_inst`）・拍基準 `offset_ms` 知覚アタック校正（`analyze_audio.py`）・ボーカル母音 RMS 50% 知覚アタック＆曲別レイドバック補正付き音楽グリッド解析（4分/8分/厳選16分、32分・3連撤廃、`scripts/vocal_analyzer.py`）・滲みゼロ離散楽器アタック抽出（`scripts/stem_saliency.py`）**＋実楽曲構造セグメンテーション＋モチーフ反復グループ解析＋曲調プロファイル解析＋**エンディング構造自動判定（`ending_profile`: `power_sustain` / `hard_stop` / `fade_out`）**＋**13 種編曲（アレンジ）技法ハイブリッド検出（`scripts/detect_arrangement.py`）**、**v18 フルダンス振り付け（点線連拍廃止・強弱ダイナミクス・専用フィニッシュ・9 種パターン・13 種編曲演出・AIST++ `DanceFlowDiT`）× v20 音楽グリッド同期（32 分/3 連撤廃・レイドバック補正・本命音節押し出し防止・サブアンカーモチーフ再現・整数拍リードイン）× 実機プレイアビリティ自動修正ループ** による高精度音楽同期ダンス譜面生成、厳格監査（±40ms ボーカル音節適合率/再現率/強拍ヒット率/無音空打ち率・実物理アタック一致率 `>= 86%`・32 分 0%・強弱ダイナミクス比・フィニッシュ品質・点線レール禁止・明確な間・大空間切替・主役発音一致率・編曲同期率ゲート込み）、無音カット＋整数拍リードイン付き `.synth` ビルド＆OGG 実音検証までを一貫実行する標準手順。

詳細な物理定数・v20 アーキテクチャ（レイドバック補正音楽グリッド解析・統一実音スコア・3 層クリーン生成エンジン含む全柱）・ボーカル強弱ダイナミクス＆専用フィニッシュ設計・点線レール廃止と大空間切り替え設計・6 ステム主役度設計・13 種編曲技法マッピング・4 大曲調プロファイル・厳格難易度別合格基準は [choreography-spec.md](./references/choreography-spec.md) を参照する。

---

## 制作・改修ワークフロー（全 5 ステップ）

### Step 1: YouTube から高音質 MP3 (320kbps) とカバー画像を取得
```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```
- 出力 JSON から `mp3_path`, `cover_path`, `title`, `artist`, `slug` を取得する。
- `title` / `artist` に【Official Music Video】等の装飾がある場合は、譜面 JSON へ綺麗な曲名・アーティスト名に整形して渡す。

### Step 2: 6 ステム分離・知覚アタック校正・音楽グリッドボーカル解析・離散楽器アタック・エンディング構造・13 種編曲技法解析 (v20)
```powershell
# 既定: htdemucs_6s による 6 ステム分離 + offset 知覚アタック校正 + vocal_musical_grid_v20 解析 (sources/.stems_cache/ へ自動キャッシュ)
uv run python scripts/analyze_audio.py "<mp3_path>"

# 音源分離をスキップして高速 HPSS フォールバックで解析する場合
uv run python scripts/analyze_audio.py "<mp3_path>" --no-stems

# モデル・デバイス・キャッシュ制御
uv run python scripts/analyze_audio.py "<mp3_path>" --stem-model htdemucs_6s --stem-device auto [--no-stem-cache]
```
- `analysis/<slug>.analysis.json` に以下を出力する：
  - 高精度 BPM・倍テン自動判定（130〜210 BPM。手動指定は `--bpm` / `--double-time` / `--half-time`）および **拍基準 `offset_ms` のミリ秒物理アタック 0ms 校正**（`_refine_offset_to_physical_attack()`: 分離ドラムの `hop=128` 検出＋`hop=64 (2.9ms)` RMS 25% 立ち上がりにより従来の `onset_detect(backtrack=False)` 由来 `+28ms` 系統遅延を完全ゼロ化）。
  - **ボーカル音楽グリッド解析 (`vocal_notes` / `vocal_phrases` / `vocal_summary`, `mode="vocal_musical_grid_v20"`)**: `scripts/vocal_analyzer.py` が分離ボーカル波形のフォルマント帯域（240〜3600Hz）母音 RMS 50% 知覚アタックを抽出し、曲全体のボーカル後ろノリ（レイドバック）を中央値で自動推定・補正したうえで **4 分 / 8 分 / 厳選 16 分の音楽グリッドのみ** へ量子化する（v18 の 32 分・3 連マルチグリッドは自然なレイドバックを 32 分ヨレと誤認したため完全撤廃。全イベント `k/4.0` 拍）。
  - **6 ステム分離＆滲みゼロ離散楽器アタック・2 層主役度解析 (`stem_analysis` / `phrase_focus` / `vocal_sustain_spans` / `salient_events` / `has_real_attack`)**: `scripts/stem_saliency.py` が `demucs-infer` の `htdemucs_6s` で 6 パートを分離し、`lead_inst = guitar + piano + other` 統合の上、楽器 4 パートの旧 `±50ms` `_w_max` 滲み窓を撤廃した `_extract_discrete_band_attacks()`（`hop=128` 帯域 SuperFlux＋`hop=64` RMS 25% 立ち上がり＋RMS 比ゲート `>= 1.25〜1.28`、1 物理アタック＝1 スロット厳守）により各スロットの `has_real_attack` を厳密判定する。`--no-stems` 時や旧 `analysis.json` は HPSS フォールバックで後方互換動作する。
  - **実楽曲構造セグメンテーション＆モチーフ反復グループ**: 小節単位クロマ＋ログメル自己類似行列（SSM）とチェッカーボード・ノベルティにより、曲固有のセクション境界・役割（`intro`, `verse`, `pre_chorus`, `chorus`, `drop_chorus`, `break`, `solo`, `outro`, 各セクションの `primary_stem` / `vocal_ratio` 付き）・溜め/解放フラグに加え、反復セクションの継承情報（`motif_group`, `motif_occurrence`, `motif_anchor_beat`, `motif_sim_to_anchor`, `motif_variation`）を抽出。転調したラスサビも自動で同一サビモチーフへ紐づける。
  - **13 種編曲（アレンジ）技法ハイブリッド検出 (`arrangement_events` / `arrangement_summary`)**: `scripts/detect_arrangement.py` により音響物理・音楽理論解析 × InfernoSaber 深層特徴で 4 カテゴリ・全 13 技法（リズム・音数: `kime` / `fill_in` / `buildup` / `crescendo`、引き算・間: `break_stop` / `drop_chorus` / `cut_in`、音程・和声: `dominant_motion` / `key_change` / `pedal_point`、音響効果・処理: `riser_sweep` / `reverse_cymbal` / `filter_sweep`）を区間・解決拍・信頼度・役割（`primary`/`modifier`）付きで抽出。
  - **4 大曲調プロファイル (`mood_profile`) ＆ エンディング構造プロファイル (`ending_profile`)**: `driving_rock` / `groove_pop` / `four_on_floor` / `emotional_ballad` と音響特徴に加え、`analyze_ending_profile()` が終盤の実音・ドラム最終打点・残響長から `power_sustain`（爆音キメ＋残響伸ばし型）・`hard_stop`（ビタ止め型）・`fade_out`（静かな余韻フェード型）および `finish_start_beat` / `finish_end_beat` / `fade_start_beat` を自動抽出する。
  - **16 分サブビート＆高精度同期カーブ (`beat_features`)**: `sub_events`（`vocal` / `vocal_loudness` / `vocal_intensity` / `vocal_sounding` / `vocal_is_strong` および純粋楽器ステムの `bass`/`kick`/`snare`/`hat`/`guitar`/`lead`/`dominant_stem`/`salience`/`sustain_beats`/`is_unison`/`pitch`）、帯域アクティビティ、`tension` / `release` / `is_break` / `fill_score` に加え、休符・無音判定（`is_musical_rest`）・同期アクセント強度（`sync_accent`）・メロディ持続長（`melody_sustain_run`）を出力。
- `grid_hit_pct < 45%` やテンポ揺れが疑われる場合は区間別テンポを確認してから次へ進む。

### Step 3: v18 フルダンス振り付け × v20 音楽グリッド同期譜面生成＋自動修正ループ
```powershell
uv run python scripts/generate_dance_chart.py "analysis/<slug>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "<mp3_path>" --cover "<cover_path>"
```
- 学習済み重み（`models/infernosaber_v2/`・`models/aist_dance_dit.pt`）が未配置の環境では、フォールバックとして Body-First ルールベース版 `scripts/generate_chart.py` を使用する。
- 既存 `.chart.json` 単体へ実機プレイアビリティ自動修正のみを適用する場合は `uv run python scripts/playability_repair.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"` を使用する。
- 現行設計の主要柱（詳細は [choreography-spec.md](./references/choreography-spec.md)）：
  0. **v18 フルダンス振り付け維持 × v20 音楽グリッド完全同期**:
     - v18 の 5,689 行ダンスエンジン（点線連拍廃止・動的 6 種決めポーズ・6 頂点ダイヤモンド対角スラッシュ・左右独立・9 種ダンスパターン・13 種編曲演出・AIST++ 全身スウェイ・専用フィニッシュ）をそのまま維持しつつ、v20 の音楽グリッド解析（`vocal_musical_grid_v20`: 曲別レイドバック補正＋4 分/8 分/厳選 16 分のみ、32 分・3 連 0 件）で駆動する。
     - ロングトーン中の反対手スラッシュ（`rail_plus_hits`）や息継ぎ裏バンドバトンタッチ（`V4`）は実物理アタック拍のみかつ **次の本命ボーカル音節の `0.50` 拍手前で厳格停止** し、裏割り込みによる歌頭消滅を根絶する。
     - 同一 `motif_group` 内に別メロディサビ（例: 英語ラップ部 vs 日本語サビ）が混在する場合は、冒頭 16 拍のボーカル音節リズム類似度 `>= 0.50` ごとにサブアンカーを分離し、同メロディサビ同士の振り付け軌道を忠実再現する。
  1. **真の知覚声量強弱ダイナミクス連動 ＆ 2〜3 音語感刻み**: `vocal_notes` の知覚 dB 強弱（`intensity` / `is_strong`）に直結し、弱拍（`intensity < 0.44` 非ユニゾン）は両手同時押しを禁止して体幹近くのコンパクト 4 頂点で軽快に刻み、強拍・張り上げ・ユニゾンで外周フル大空間の 6 種決めポーズ＆対角スラッシュへ解放する。2〜3 音語感バースト（タ・タ・ターン！）を許可しつつ 4 音以上の長尺点線連打は `_enforce_no_dotted_rails()` で厳格禁止する。
  2. **曲の終わり方タイプ別・専用フィニッシュ演出（Ending-Craft）**: 通常ループを `finish_start_beat` 直前で綺麗に区切り、`ending_profile` に応じて全難易度へ専用フィニッシュ（`_ending_lock` 保護付き）を自動生成する（`power_sustain` 両手大開放残響ロングレール、`hard_stop` 両手頭上ワイドビタ止め、`fade_out` 静謐な包み込み収束ロングリボン）。
  3. **6 ステム主役発音駆動・13 種編曲イベント演出・AIST++ 全身ステップ融合**: InfernoSaber 63 次元深層特徴と 6 ステム離散実アタック・13 種編曲技法を融合し、完全決定論化 `DanceFlowDiT` の体幹スウェイ＋4 小節周期の左右ステップ波・高速上下振動ダンパ・アクセント限定クロス・安全壁配置・サビ冒頭 16 拍のモチーフ座標直接継承（同一メロディ反復ペア `voc_rhy_sim >= 0.50` 対応）・`scripts/playability_repair.py` 自動修正クローズドループで物理違反 0 件へ収束させる。

### Step 4: 厳格コレオグラフィ＆v20 ±40ms ボーカル音節同期・実物理アタック一致・フィニッシュ品質監査 (v20)
```powershell
uv run python scripts/audit_choreography.py "charts/<artist> - <title>.chart.json" --analysis "analysis/<slug>.analysis.json"
```
- **全難易度 `passed: true`（`EXIT=0`）かつクロス難易度階段チェック通過**（**±40ms ボーカル音節同期適合率 `>= 76〜80%`・音節再現率 `>= 38/54/66/76%`・本命強拍音節ヒット率 `>= 45/64/76/84%`・無音空打ち率 `<= 4.5%`・全ノーツ実物理アタック一致率 `real_attack_hit_pct >= 86%`・32 分 0%（16 分音楽グリッド準拠）・声量強弱ダイナミクス比 `>= 1.12/1.18/1.20/1.22`・専用フィニッシュ品質（片手ポツン終了禁止・実音終端差 `<= 1.8s`・余韻型レール必須）・点線レール禁止・明確な間・大空間切替**・6 ステム主役発音一致率 `>= 55.0%`・編曲同期率 `>= 65%`・軌道ズレ 0・持続クロス 0・壁違反 0・モチーフ再現度・急折り返し率・高速上下振動率・全身ダンス性・全種重なり 0 を含む全ゲート合格）を確認するまでビルドへ進まない。
- タイミングやボーカル同期を大きく改修した場合は、完成 `.synth` の **同梱 OGG そのもの（分離ボーカル等の加工ゼロの 100% 生音源）** へ `beatmap.meta.bin` ノーツクリック＆レール音を重ねた音声クリップ（イントロ・サビ・アウトロ等）をレンダリングし、実際に耳で確認してから納品する（分離ステムでの試聴は実機と聴こえ方が異なるため不可）。

### Step 5: 無音カット＋整数拍リードイン付き `.synth` ビルド＆OGG 実音検証 (v20)
```powershell
uv run python scripts/build_synth.py "charts/<artist> - <title>.chart.json"
```
- 親ディレクトリ（`CustomSongs/<artist> - <title>.synth`）へ出力し、直後に `scripts/verify_synth.py` を自動実行する。
- リードインは固定秒ではなく **整数 4 拍（tick 256）** で付与し、174 BPM 等でも `Track` キーが小数化しないようにする。
- `SynthFile.from_synth()` 往復読み込みエラー 0 件・`Offset == 0`・冒頭無音 `<= 2.5s`・先頭ノーツと実音一致 `<= 0.15s`・**`non_int_track_keys == 0`・16 分グリッド外ノーツ `off_16th_grid_notes == 0`**・`key/Position[2]` 誤差 `0.0ms`・SMH 公式警告 `0` 件・**RMS 50% 知覚アタック全体バイアス `<= ±15ms` かつ 4 区間ドリフト `<= ±18ms`** の全合格（`passed: true`）を確認して完了とする。
