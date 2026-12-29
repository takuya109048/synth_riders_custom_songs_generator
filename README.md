# Synth Riders カスタム曲自動生成リポジトリ

YouTube の動画から高音質 MP3 をダウンロードし、**6 ステム音源分離（`htdemucs_6s` ＋上モノ統合 `lead_inst`）・拍基準 `offset_ms` のミリ秒物理アタック 0ms 校正（`analyze_audio.py`）・高分解能ボーカル母音立ち上がり＆マルチグリッド解析（16分 / 3連・6連 / 32分、`vocal_analyzer.py`）・滲みゼロ離散楽器アタック抽出（`stem_saliency.py`）**・**エンディング構造自動判定（`ending_profile`）**・**13 種編曲（アレンジ）技法ハイブリッド検出エンジン（`detect_arrangement.py`）**・**InfernoSaber 学習済み深層楽曲解析モデル**・**AIST++ プロダンサー 3D モーション学習済み拡散モデル（完全決定論化 `DanceFlowDiT`）**・**v18 フルダンス振り付け（点線連拍廃止・強弱ダイナミクス・専用フィニッシュ・9 種ダンスパターン・6 ステム主役度・13 種編曲演出・AIST++ 全身スウェイ）× v20 音楽グリッド同期（ボーカルレイドバック補正＋4分/8分/厳選16分の音楽グリッド厳守・32分/3連撤廃・本命音節押し出し防止・整数拍リードイン・RMS 50% 知覚アタック校正）× 実機プレイアビリティ自動修正ループ** を組み合わせて高品質な全身ダンス譜面を自動生成し、Synth Riders 用のカスタム曲（`.synth`）を親フォルダ（`CustomSongs/`）に出力するためのリポジトリです。

## ディレクトリ構成

- `sources/` : ダウンロードした高音質 MP3 や元データ、分離ステムキャッシュ `sources/.stems_cache/`（いずれも Git 管理外）
- `analysis/` : BPM・**物理アタック 0ms 校正済み `offset_ms`**・実楽曲構造セグメント・モチーフ反復グループ（`motif_group`, 転調ラスサビ紐づけ込み）・**専用ボーカル音節楽譜（`vocal_notes` / `vocal_phrases` / `vocal_summary`, `mode="vocal_musical_grid_v20"`: 母音 RMS 50% 知覚アタック芯・曲別レイドバック自動補正・4分/8分/厳選16分の音楽グリッド開始拍（32分/3連 0 件）・実伸び長・知覚声量 dB 強弱・音程輪郭・息継ぎ休符）**・**6 ステム離散物理アタック＆主役度解析結果（`stem_analysis` / `phrase_focus` / `vocal_sustain_spans` / `salient_events` / `has_real_attack`）**・**エンディング構造プロファイル（`ending_profile`: `power_sustain` / `hard_stop` / `fade_out`）**・**13 種編曲イベント（`arrangement_events` / `arrangement_summary`）**・4 大曲調プロファイル・16 分サブビート・休符/メロディ持続長・溜め/解放カーブの解析 JSON
- `charts/` : 生成・編集する譜面データ JSON
- `covers/` : ジャケット画像（任意・Git 管理外）
- `models/` : InfernoSaber 学習済み重み（`infernosaber_v2/`）および学習済み `DanceFlowDiT` EMA 重み（`aist_dance_dit.pt`）（Git 管理外）
- `ml_data/` / `third_party/` : AIST++ プロダンサー 3D 学習データおよび InfernoSaber 参照コード（Git 管理外）
- `scripts/` : 取得・**高分解能ボーカル音節＆マルチグリッド解析（`vocal_analyzer.py`）**・**6 ステム分離＆滲みゼロ離散アタック主役度抽出（`stem_saliency.py`）**・物理アタック 0ms 校正解析＆エンディング構造判定（`analyze_audio.py`）・13 技法ハイブリッド検出（`detect_arrangement.py`）・深層特徴抽出・AIST++ 学習・**v18 ミリ秒同期・空振り根絶＆ボーカル音節楽譜駆動譜面生成（`generate_dance_chart.py`）**・プレイアビリティ自動修正ループ（`playability_repair.py`）・ルールベースフォールバック・厳格監査（±40ms ボーカル音節適合率/再現率/強拍ヒット率/無音空打ち率・実物理アタック一致率 `>= 82%`・強弱ダイナミクス比・フィニッシュ品質・点線レール禁止・明確な間・大空間切替・編曲同期率・主役発音一致率ゲート込み）・`.synth` ビルド＆7 項目 OGG 高分解能物理アタック検証スクリプト
- `../*.synth` : 完成したカスタム曲（1つ上の `CustomSongs/` 直下に出力され、そのまま Synth Riders で認識されます）

## ワークフロー

### 1. YouTube から高音質 MP3 をダウンロード

```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```

- `sources/<タイトル>.mp3` に最高音質（320kbps）の MP3 を保存します。
- サムネイル画像が取得できる場合は `covers/` にも保存します。

### 2. 音源を 6 ステム分離＆知覚アタック校正・音楽グリッドボーカル解析 (v20)

```powershell
# 既定: htdemucs_6s による 6 ステム分離 + offset 知覚アタック校正 + vocal_musical_grid_v20 解析
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3"

# 高速 HPSS フォールバック（音源分離スキップ）またはモデル切替
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3" --no-stems
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3" --stem-model htdemucs_6s --stem-device auto
```

- `analysis/<曲名>.analysis.json` に高精度 BPM（倍テン自動判定付き）および**ドラム物理立ち上がり（`hop=64 ≈ 2.9ms` RMS 25% 到達点）による `offset_ms` 0ms 校正値**、**ボーカル音節解析（`vocal_analyzer.py`, `mode="vocal_musical_grid_v20"`：フォルマント帯域 240〜3600Hz 母音 RMS 50% 知覚アタック芯＋曲別レイドバック自動補正（例: STONE OCEAN `-2.9ms` / SAKURA `+13.0ms`）＋4 分 / 8 分 / 厳選 16 分の音楽グリッド量子化（自然な後ろノリを 32 分と誤認しない）＋知覚 dB 強弱校正）**、**滲みゼロ離散アタック抽出に基づく 6 ステム主役度タイムライン（`has_real_attack`・小節単位 `phrase_focus`・16 分スロット単位 `salient_events`・`vocal_sustain_spans`・`is_unison`）**、自己類似行列による実楽曲構造セクションおよび反復モチーフ情報、**13 種編曲技法ハイブリッド検出結果**、4 大曲調プロファイル、エンディング構造プロファイル（`ending_profile`）、休符・16 分サブビート特徴を出力します。
- 分離済みステム波形は `sources/.stems_cache/` に自動キャッシュされるため、2 回目以降の再解析は高速に完了します（再分離したい場合は `--no-stem-cache`）。

### 3. v18 フルダンス振り付け × v20 音楽グリッド同期譜面生成・厳格監査・`.synth` ビルド

```powershell
# 1) v18 フルダンス振り付け（点線連拍廃止・強弱・専用フィニッシュ・9種パターン・13種編曲演出・AIST++）× v20 音楽グリッド同期（32分/3連0件・本命音節押し出し防止・サブアンカーモチーフ再現）× 自動修正ループ
uv run python scripts/generate_dance_chart.py "analysis/<曲名>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "sources/<ファイル名>.mp3" --cover "covers/<カバー画像>"

# （※学習済みモデル未配置環境用の Body-First ルールベースフォールバック: scripts/generate_chart.py）
# （※既存 .chart.json 単体へ自動修正ループを適用する場合: scripts/playability_repair.py）

# 2) ±40ms ボーカル音節適合率/再現率/強拍ヒット率/無音空打ち率・実物理アタック一致率(>=86%)・32分0%・強弱ダイナミクス比・フィニッシュ品質・点線レール禁止・明確な間・大空間切替・主役発音一致率・編曲同期率・Note-on-Rail・持続クロス0・壁リアリズム・モチーフ再現・重なり0・難易度階段・SMH物理安全を厳格監査
uv run python scripts/audit_choreography.py "charts/<アーティスト> - <曲名>.chart.json" --analysis "analysis/<曲名>.analysis.json"

# 3) 無音カット・Offset=0統一・整数4拍リードイン・OGG実音検証 (non_int_track_keys=0・16分グリッド外0・先頭実音差<=150ms・RMS50%全体バイアス<=±15ms・4区間ドリフト<=±18ms) 付きで .synth をビルド
uv run python scripts/build_synth.py "charts/<アーティスト> - <曲名>.chart.json"
```

### 4. 既存曲を一括で v20 再解析・再生成・監査・`.synth` ビルドする

`charts/*.chart.json` に登録済みの既存曲（`STONE OCEAN` / `SAKURA` 等）をまとめて v20 パイプラインで再出力できます：

```powershell
# 依存同期のうえ、既存全曲を v20 解析 → v20 3 層譜面生成 → 厳格監査 → .synth ビルドまで一括実行
uv sync
uv run python scripts/rebuild_charts.py

# 実行予定コマンドだけ事前確認 / 特定の曲だけ絞り込み
uv run python scripts/rebuild_charts.py --dry-run
uv run python scripts/rebuild_charts.py --filter STONE --filter SAKURA
```

### （参考）AIST++ プロダンスモデルの再構築・再学習パイプライン

```powershell
uv run python scripts/download_aist.py
uv run python scripts/prepare_aist_dataset.py
uv run python scripts/train_dance_diffusion.py --epochs 160
```

## 環境要件

- Python（`uv` により `.venv` で自動管理）
- NVIDIA GPU + CUDA（PyTorch CUDA 12.8 ビルド導入済み。CPU フォールバック可）
- FFmpeg（`winget install Gyan.FFmpeg` で導入済み）
- 主要パッケージ：`torch`, `demucs-infer`, `h5py`, `yt-dlp`, `librosa`, `soundfile`, `numpy`, `scipy`, `pillow`, `mutagen`, `synth-mapping-helper`
