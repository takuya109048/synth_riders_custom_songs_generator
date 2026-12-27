# Synth Riders カスタム曲自動生成リポジトリ

YouTube の動画から高音質 MP3 をダウンロードし、**6 ステム音源分離（`htdemucs_6s` ＋上モノ統合 `lead_inst`）＆2 層主役度（Saliency）解析エンジン（`stem_saliency.py`）**・**13 種編曲（アレンジ）技法ハイブリッド検出エンジン（`detect_arrangement.py`）**・**InfernoSaber 学習済み深層楽曲解析モデル**・**AIST++ プロダンサー 3D モーション学習済み拡散モデル（完全決定論化 `DanceFlowDiT`）**・**Synth Riders 王道ダンスパターン語彙＆ボーカル優先主役同期・ライン主軸（Note-on-Rail）・モチーフ再現・実機プレイアビリティ自動修正ループ（v14）** を組み合わせて高品質な全身ダンス譜面を自動生成し、Synth Riders 用のカスタム曲（`.synth`）を親フォルダ（`CustomSongs/`）に出力するためのリポジトリです。

## ディレクトリ構成

- `sources/` : ダウンロードした高音質 MP3 や元データ、分離ステムキャッシュ `sources/.stems_cache/`（いずれも Git 管理外）
- `analysis/` : BPM・実楽曲構造セグメント・モチーフ反復グループ（`motif_group`, 転調ラスサビ紐づけ込み）・**6 ステム主役度解析結果（`stem_analysis` / `phrase_focus` / `vocal_sustain_spans` / `salient_events`）**・**13 種編曲イベント（`arrangement_events` / `arrangement_summary`）**・4 大曲調プロファイル・16 分サブビート・休符/メロディ持続長・溜め/解放カーブの解析 JSON
- `charts/` : 生成・編集する譜面データ JSON
- `covers/` : ジャケット画像（任意・Git 管理外）
- `models/` : InfernoSaber 学習済み重み（`infernosaber_v2/`）および学習済み `DanceFlowDiT` EMA 重み（`aist_dance_dit.pt`）（Git 管理外）
- `ml_data/` / `third_party/` : AIST++ プロダンサー 3D 学習データおよび InfernoSaber 参照コード（Git 管理外）
- `scripts/` : 取得・**6 ステム分離＆主役度抽出（`stem_saliency.py`）**・解析・13 技法ハイブリッド検出（`detect_arrangement.py`）・深層特徴抽出・AIST++ 学習・v14 譜面生成・プレイアビリティ自動修正ループ（`playability_repair.py`）・ルールベースフォールバック・厳格監査（編曲同期率＋主役発音一致率ゲート込み）・`.synth` ビルド＆7 項目 OGG 実波形検証スクリプト
- `../*.synth` : 完成したカスタム曲（1つ上の `CustomSongs/` 直下に出力され、そのまま Synth Riders で認識されます）

## ワークフロー

### 1. YouTube から高音質 MP3 をダウンロード

```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```

- `sources/<タイトル>.mp3` に最高音質（320kbps）の MP3 を保存します。
- サムネイル画像が取得できる場合は `covers/` にも保存します。

### 2. 音源を 6 ステム分離＆解析して主役度・構造・モチーフ反復・13 種編曲技法・ビート特徴を抽出 (v14)

```powershell
# 既定: htdemucs_6s による 6 ステム分離 (vocals/drums/bass/guitar/piano/other + lead_inst統合)
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3"

# 高速 HPSS フォールバック（音源分離スキップ）またはモデル切替
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3" --no-stems
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3" --stem-model htdemucs_6s --stem-device auto
```

- `analysis/<曲名>.analysis.json` に高精度 BPM（倍テン自動判定付き）、**6 ステム分離に基づくパート別主役度タイムライン（小節単位 `phrase_focus`・16 分スロット単位 `salient_events`・ボーカル YIN 音程輪郭とロングトーン区間 `vocal_sustain_spans`・マルチステム全員キメ `is_unison`）**、自己類似行列による実楽曲構造セクション（`intro`/`verse`/`pre_chorus`/`chorus`/`drop_chorus`/`break`/`solo`/`outro`, 各セクションの `primary_stem` / `vocal_ratio` 付き）および反復モチーフ情報（`motif_group` / `motif_occurrence` / `motif_variation`, 転調サビ紐づけ込み）、**13 種編曲技法ハイブリッド検出結果（`kime`, `fill_in`, `buildup`, `crescendo`, `break_stop`, `drop_chorus`, `cut_in`, `dominant_motion`, `key_change`, `pedal_point`, `riser_sweep`, `reverse_cymbal`, `filter_sweep`）**、4 大曲調プロファイル、拍単位の休符判定（`is_musical_rest`）・メロディ持続長・溜め/解放カーブと 16 分サブビート特徴を出力します。
- 分離済みステム波形は `sources/.stems_cache/` に自動キャッシュされるため、2 回目以降の再解析は高速に完了します（再分離したい場合は `--no-stem-cache`）。

### 3. v14 主役発音駆動×編曲イベント駆動・ライン主軸ダンス譜面生成・厳格監査・`.synth` ビルド

```powershell
# 1) 6ステム主役度 × 13種編曲イベント駆動 × InfernoSaber 63次元深層解析 × 完全決定論AIST++ DanceFlowDiT × 王道パターン語彙 × 自動修正ループ (v14)
uv run python scripts/generate_dance_chart.py "analysis/<曲名>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "sources/<ファイル名>.mp3" --cover "covers/<カバー画像>"

# （※学習済みモデル未配置環境用の Body-First ルールベースフォールバック: scripts/generate_chart.py）
# （※既存 .chart.json 単体へ自動修正ループを適用する場合: scripts/playability_repair.py）

# 2) 主役発音一致率(demucs_6stem時 >=55%)・ボーカルロングトーンレール化率・編曲イベント同期率(>=65%)・Note-on-Rail・持続クロス0・壁リアリズム・モチーフ再現・全身ダンス性・重なり0・難易度階段・SMH物理安全を厳格監査
uv run python scripts/audit_choreography.py "charts/<アーティスト> - <曲名>.chart.json" --analysis "analysis/<曲名>.analysis.json"

# 3) 無音カット・Offset=0統一・7項目OGG実波形検証付きで .synth をビルド
uv run python scripts/build_synth.py "charts/<アーティスト> - <曲名>.chart.json"
```

### 4. 既存曲を一括で v14 再解析・再生成・監査・`.synth` ビルドする

`charts/*.chart.json` に登録済みの既存曲（`STONE OCEAN` / `SAKURA` / `Clarity` / `アイドル` 等）をまとめて v14 パイプラインで再出力できます：

```powershell
# 依存同期のうえ、既存全曲を 6ステム分離解析 → v14譜面生成 → 厳格監査 → .synth ビルドまで一括実行
uv sync
uv run python scripts/rebuild_charts.py

# 実行予定コマンドだけ事前確認 / 特定の曲だけ絞り込み
uv run python scripts/rebuild_charts.py --dry-run
uv run python scripts/rebuild_charts.py --filter アイドル --filter Clarity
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
