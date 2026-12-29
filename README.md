# Synth Riders カスタム曲自動生成リポジトリ

音源を解析し、歌や楽器の発音に合わせた Synth Riders のカスタム譜面を生成します。v21 では v20 の音楽グリッドを維持し、黄色の両手ノートへの移行・復帰、レール補間後の速度、腕の急反転を検査・補正します。

[監査報告と4曲16譜面の検証結果](docs/audit-v21.md) に、過去の修正履歴、補正前後の比較、実機で確認したい点をまとめました。

既存の解析・譜面やゲーム内の曲を維持して試すには `uv run python scripts/rebuild_charts.py --preview trial` を使います。結果を Git 管理外の `previews/trial/` に保存します。回帰テストは `uv run python -m unittest discover -s tests -v` で実行できます。

## ディレクトリ構成

- `sources/` : ダウンロードした高音質 MP3 や元データ、分離ステムキャッシュ `sources/.stems_cache/`（いずれも Git 管理外）
- `analysis/` : BPM・**物理アタック 0ms 校正済み `offset_ms`**・実楽曲構造セグメント・モチーフ反復グループ（`motif_group`, 転調ラスサビ紐づけ込み）・**専用ボーカル音節楽譜（`vocal_notes` / `vocal_phrases` / `vocal_summary`, `mode="vocal_musical_grid_v20"`: 母音 RMS 50% 知覚アタック芯・曲別レイドバック自動補正・4分/8分/厳選16分の音楽グリッド開始拍（32分/3連 0 件）・実伸び長・知覚声量 dB 強弱・音程輪郭・息継ぎ休符）**・**6 ステム離散物理アタック＆主役度解析結果（`stem_analysis` / `phrase_focus` / `vocal_sustain_spans` / `salient_events` / `has_real_attack`）**・**エンディング構造プロファイル（`ending_profile`: `power_sustain` / `hard_stop` / `fade_out`）**・**13 種編曲イベント（`arrangement_events` / `arrangement_summary`）**・4 大曲調プロファイル・16 分サブビート・休符/メロディ持続長・溜め/解放カーブの解析 JSON
- `charts/` : 生成・編集する譜面データ JSON
- `covers/` : ジャケット画像（任意・Git 管理外）
- `models/` : InfernoSaber 学習済み重み（`infernosaber_v2/`）および学習済み `DanceFlowDiT` EMA 重み（`aist_dance_dit.pt`）（Git 管理外）
- `ml_data/` / `third_party/` : AIST++ プロダンサー 3D 学習データおよび InfernoSaber 参照コード（Git 管理外）
- `scripts/` には取得・解析・譜面生成・両手の軌道補正・監査・ビルド・再読込検証の CLI と補助モジュールを収録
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

### 3. v21 ダンス譜面の生成・監査・ビルド

```powershell
# 1) 実発音・フレーズの反復・曲調に基づく振付と手の軌道の自動補正
uv run python scripts/generate_dance_chart.py "analysis/<曲名>.analysis.json" --name "<曲名>" --artist "<アーティスト>" --audio "sources/<ファイル名>.mp3" --cover "covers/<カバー画像>"

# （※学習済みモデル未配置環境用の Body-First ルールベースフォールバック: scripts/generate_chart.py）
# （※既存 .chart.json 単体へ自動修正ループを適用する場合: scripts/playability_repair.py）

# 2) ±40ms ボーカル音節適合率/再現率/強拍ヒット率/無音空打ち率・実物理アタック一致率(>=86%)・32分0%・強弱ダイナミクス比・フィニッシュ品質・点線レール禁止・明確な間・大空間切替・主役発音一致率・編曲同期率・Note-on-Rail・持続クロス0・壁リアリズム・モチーフ再現・重なり0・難易度階段・SMH物理安全を厳格監査
uv run python scripts/audit_choreography.py "charts/<アーティスト> - <曲名>.chart.json" --analysis "analysis/<曲名>.analysis.json"
if ($LASTEXITCODE -ne 0) { throw '監査が不合格のためビルドを中止しました' }
# 3) 無音カット・Offset=0統一・整数4拍リードイン・OGG実音検証 (non_int_track_keys=0・16分グリッド外0・先頭実音差<=150ms・RMS50%全体バイアス<=±15ms・4区間ドリフト<=±18ms) 付きで .synth をビルド
uv run python scripts/build_synth.py "charts/<アーティスト> - <曲名>.chart.json"
```

### 4. 既存曲を一括で再解析・再生成・監査・ビルドする

`charts/*.chart.json` の登録曲を対象とします。比較には `--preview` と未使用のフォルダ名を指定してください。省略すると既存曲のファイルを同じ場所に再出力します。

```powershell
# 依存同期後にプレビューを生成
uv sync
uv run python scripts/rebuild_charts.py --preview first-pass

# 実行予定コマンドだけ事前確認 / 特定の曲だけ絞り込み
uv run python scripts/rebuild_charts.py --dry-run
uv run python scripts/rebuild_charts.py --preview second-pass --filter STONE --filter SAKURA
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
