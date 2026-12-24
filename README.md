# Synth Riders カスタム曲自動生成リポジトリ

YouTube の動画から高音質 MP3 をダウンロードし、**InfernoSaber 学習済み深層楽曲解析モデル** と **AIST++ プロダンサー 3D モーション学習済み拡散モデル（`DanceFlowDiT`, v11）** を組み合わせて独創的な全身ダンス譜面を自動生成し、Synth Riders 用のカスタム曲（`.synth`）を親フォルダ（`CustomSongs/`）に出力するためのリポジトリです。

## ディレクトリ構成

- `sources/` : ダウンロードした高音質 MP3 や元データ（Git 管理外）
- `analysis/` : BPM・実楽曲構造セグメント・4 大曲調プロファイル・16 分サブビート・溜め/解放カーブの解析 JSON
- `charts/` : 生成・編集する譜面データ JSON
- `covers/` : ジャケット画像（任意）
- `models/` : InfernoSaber 学習済み重み（`infernosaber_v2/`）および学習済み `DanceFlowDiT` EMA 重み（`aist_dance_dit.pt`）（Git 管理外）
- `ml_data/` / `third_party/` : AIST++ プロダンサー 3D 学習データおよび InfernoSaber 参照コード（Git 管理外）
- `scripts/` : 取得・解析・深層特徴抽出・AIST++ 学習・v11 ニューラルダンス譜面生成・v10 ルールベースフォールバック・厳格監査・`.synth` ビルド＆検証スクリプト
- `../*.synth` : 完成したカスタム曲（1つ上の `CustomSongs/` 直下に出力され、そのまま Synth Riders で認識されます）

## ワークフロー

### 1. YouTube から高音質 MP3 をダウンロード

```powershell
uv run python scripts/download_audio.py "<YouTube URL>"
```

- `sources/<タイトル>.mp3` に最高音質（320kbps）の MP3 を保存します。
- サムネイル画像が取得できる場合は `covers/` にも保存します。

### 2. 音源を解析して構造・曲調・ビート特徴を抽出 (v10)

```powershell
uv run python scripts/analyze_audio.py "sources/<ファイル名>.mp3"
```

- `analysis/<曲名>.analysis.json` に高精度 BPM（倍テン自動判定付き）、自己類似行列による実楽曲構造セクション（`intro`/`verse`/`pre_chorus`/`chorus`/`break`/`solo`/`outro`）、4 大曲調プロファイル（`driving_rock`/`groove_pop`/`four_on_floor`/`emotional_ballad`）、拍単位の溜め/解放カーブと 16 分サブビート特徴を出力します。

### 3. InfernoSaber × AIST++ ニューラルダンス譜面生成 (v11)・厳格監査・`.synth` ビルド

```powershell
# 1) InfernoSaber 63次元深層解析 × AIST++ DanceFlowDiT による 4 難易度プロダンス譜面生成 (v11)
uv run python scripts/generate_dance_chart.py "analysis/<曲名>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "sources/<ファイル名>.mp3" --cover "covers/<カバー画像>"

# （※学習済みモデル未配置環境用の Body-First ルールベースフォールバック: scripts/generate_chart.py）

# 2) 非上下振動・非棒立ち・全種重なりゼロ・構造コントラスト・実機難易度階段・SMH物理安全を厳格監査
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
