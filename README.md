# Synth Riders カスタム曲自動生成リポジトリ

YouTube の動画から高音質 MP3 をダウンロードし、**13 種編曲（アレンジ）技法ハイブリッド検出エンジン（`detect_arrangement.py`）**・**InfernoSaber 学習済み深層楽曲解析モデル**・**AIST++ プロダンサー 3D モーション学習済み拡散モデル（完全決定論化 `DanceFlowDiT`）**・**Synth Riders 王道ダンスパターン語彙＆ライン主軸（Note-on-Rail）・モチーフ再現・実機プレイアビリティ自動修正ループ（v13）** を組み合わせて高品質な全身ダンス譜面を自動生成し、Synth Riders 用のカスタム曲（`.synth`）を親フォルダ（`CustomSongs/`）に出力するためのリポジトリです。

## ディレクトリ構成

- `sources/` : ダウンロードした高音質 MP3 や元データ（Git 管理外）
- `analysis/` : BPM・実楽曲構造セグメント・モチーフ反復グループ（`motif_group`, 転調ラスサビ紐づけ込み）・**13 種編曲イベント（`arrangement_events` / `arrangement_summary`）**・4 大曲調プロファイル・16 分サブビート・休符/メロディ持続長・溜め/解放カーブの解析 JSON
- `charts/` : 生成・編集する譜面データ JSON
- `covers/` : ジャケット画像（任意・Git 管理外）
- `models/` : InfernoSaber 学習済み重み（`infernosaber_v2/`）および学習済み `DanceFlowDiT` EMA 重み（`aist_dance_dit.pt`）（Git 管理外）
- `ml_data/` / `third_party/` : AIST++ プロダンサー 3D 学習データおよび InfernoSaber 参照コード（Git 管理外）
- `scripts/` : 取得・解析・13 技法ハイブリッド検出（`detect_arrangement.py`）・深層特徴抽出・AIST++ 学習・v13 譜面生成・プレイアビリティ自動修正ループ（`playability_repair.py`）・ルールベースフォールバック・厳格監査（編曲同期率ゲート込み）・`.synth` ビルド＆7 項目 OGG 実波形検証スクリプト
- `../*.synth` : 完成したカスタム曲（1つ上の `CustomSongs/` 直下に出力され、そのまま Synth Riders で認識されます）

## ワークフロー

### 1. YouTube から高音質 MP3 をダウンロード

```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```

- `sources/<タイトル>.mp3` に最高音質（320kbps）の MP3 を保存します。
- サムネイル画像が取得できる場合は `covers/` にも保存します。

### 2. 音源を解析して構造・モチーフ反復・13 種編曲技法・曲調・ビート特徴を抽出 (v13)

```powershell
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3"
```

- `analysis/<曲名>.analysis.json` に高精度 BPM（倍テン自動判定付き）、自己類似行列による実楽曲構造セクション（`intro`/`verse`/`pre_chorus`/`chorus`/`drop_chorus`/`break`/`solo`/`outro`）および反復モチーフ情報（`motif_group` / `motif_occurrence` / `motif_variation`, 転調サビ紐づけ込み）、**13 種編曲技法ハイブリッド検出結果（`kime`, `fill_in`, `buildup`, `crescendo`, `break_stop`, `drop_chorus`, `cut_in`, `dominant_motion`, `key_change`, `pedal_point`, `riser_sweep`, `reverse_cymbal`, `filter_sweep`）**、4 大曲調プロファイル、拍単位の休符判定（`is_musical_rest`）・メロディ持続長（`melody_sustain_run`）・溜め/解放カーブと 16 分サブビート特徴を出力します。

### 3. v13 編曲イベント駆動・高精度同期・ライン主軸ダンス譜面生成・厳格監査・`.synth` ビルド

```powershell
# 1) 13種編曲イベント駆動 × InfernoSaber 63次元深層解析 × 完全決定論AIST++ DanceFlowDiT × 王道パターン語彙 × 自動修正ループ (v13)
uv run python scripts/generate_dance_chart.py "analysis/<曲名>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "sources/<ファイル名>.mp3" --cover "covers/<カバー画像>"

# （※学習済みモデル未配置環境用の Body-First ルールベースフォールバック: scripts/generate_chart.py）
# （※既存 .chart.json 単体へ自動修正ループを適用する場合: scripts/playability_repair.py）

# 2) 編曲イベント同期率(>=65%)・ライン主軸・Note-on-Rail・持続クロス0・壁リアリズム・モチーフ再現・全身ダンス性・重なり0・難易度階段・SMH物理安全を厳格監査
uv run python scripts/audit_choreography.py "charts/<アーティスト> - <曲名>.chart.json" --analysis "analysis/<曲名>.analysis.json"

# 3) 無音カット・Offset=0統一・7項目OGG実波形検証付きで .synth をビルド
uv run python scripts/build_synth.py "charts/<アーティスト> - <曲名>.chart.json"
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
- 主要パッケージ：`torch`, `h5py`, `yt-dlp`, `librosa`, `soundfile`, `numpy`, `scipy`, `pillow`, `mutagen`, `synth-mapping-helper`
