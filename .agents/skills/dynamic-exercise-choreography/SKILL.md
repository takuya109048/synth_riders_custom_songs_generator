---
name: dynamic-exercise-choreography
description: >-
  Synth Riders カスタム譜面を「音楽表現への完全追従（HPSSメロディ/ドラム連動）」と「全身を大きく振り切る本格エクササイズ」の両立で設計・自動生成するための専門スキル。
  新規譜面生成（charts/*.chart.json 作成）、既存譜面の全面改修、単調さや運動不足の改善、難易度追加を行うときに必ず読み込んで使用する。
---

# Dynamic Exercise & Music-First Choreography Skill

「曲と無関係に左右交互の小さなノーツを並べるだけ」の退屈な譜面を根絶し、**実音源の HPSS 解析（ドラム打撃・ボーカル/メロディ高低・伸びる音・静寂ブレイク）に直接連動した音楽表現**と、**1 ストローク 45〜90cm・横幅 160cm × 縦幅 100cm 級の全身ダイナミック運動**を両立させるための手順書。

詳細リファレンス：
- 音楽主導の振付語彙・身体設計・難易度目標: [choreography-patterns.md](./references/choreography-patterns.md)
- HPSS 解析 (`beat_features`) → 動き変換ルール: [audio-to-motion-mapping.md](./references/audio-to-motion-mapping.md)
- 譜面 JSON スキーマ: `charts/SCHEMA.md`

---

## 絶対に破ってはならない 6 原則（Music-First & Full-Body）

1. **「固定マクロのベタ貼り」禁止 — 必ず `beat_features`（実音）から駆動する**
   - `analysis/*.analysis.json` の `beat_features`（拍ごとの `energy` / `kick` / `snare` / `melody_h` / `sustain` / `is_quiet` / `onsets`）と `sections`（`role`: `intro`/`verse`/`pre_chorus`/`chorus`/`break`/`outro`）を直接読み取って配置を決定する。
   - **鳴っていない拍への空打ちを極力減らし（`onset_precision >= 52〜55%`）**、静かなブレイクでは思い切ってノーツを抜き、サビのエネルギー爆発と譜面運動量を強く同期させる（**`energy_corr >= +0.45`**）。
2. **「手首のチョンチョン移動」禁止 — 1 振り 45〜90 cm のフルレンジ大運動にする**
   - 1 グリッド = `13.65 cm`。`±4.0` の狭い箱に閉じこもらず、**フルグリッド（`x ∈ [-6.2, +6.2]` ≒ 170cm、`y ∈ [-3.3, +4.0]` ≒ 100cm）** を使い切る。
   - 16 分の細かい点々で移動距離を 10cm に刻むのではなく、**1 ストローク中央値 `>= 44〜50 cm`（3.2〜3.8 グリッド以上）** を肩・背中・体幹から大きく振り抜く（20cm 未満の小刻み移動は `<= 22%` に制限）。
3. **「右・左・右・左の単調な交互打ち」禁止（`alt_rl_ratio <= 66〜70%`）**
   - ボーカルが歌う A メロは **片手連続フレーズ（右手 4〜8 拍でメロディを歌い切る → 左手 4〜8 拍で応答）** にし、サビでは **両手同時大振り（パラレル・ワイパー／大開きウィング／上下段差 X 字大クロス）** や **片手ロングレール＋片手強打** を主体にして手運びの単調さを完全打破する。
4. **音色と空間の 1 対 1 表現（メロディ＝高さ＆レール、ドラム＝大振り＆壁）**
   - `melody_h`（メロディ高低）の上下をノーツ・レールの `y` 座標へ直接反映する。
   - `sustain`（伸びる音）が高い拍は必ず **滑らかな大曲線ロングレール** にする。
   - `kick` が強いダウンビートで足腰（壁・低段パンチ）、`snare` が強い拍で高段スイング／クロス解放／`both` クラッシュを合わせる。
5. **1/4 拍（16 分音符）グリッド厳守 & 美しい幾何学ライン**
   - すべてのノーツは `0.25 拍` の厳密な整数倍に配置する（浮動小数分割は永久禁止）。
   - ノーツ列は直線・楕円アーチ・大ワイパー・X 字交差として一目で軌道が読める美しさを保つ（急角度ジグザグ率上限遵守）。
6. **壁は「余裕マージン＋事前誘導」で気持ちよく避けられる設計にする**
   - 快適マージン：`crouch` (`y=+1.0`)、`wall_left` (`x=-1.4`)、`wall_right` (`x=+1.4`)、`angle_left/right` (`x=∓1.8, y=+0.5`)。
   - 壁間隔は **最低 `3.0 秒` 以上**、必ず壁の `1.5〜2.0 拍` 前から回避側へノーツで誘導し、通過中に干渉ノーツを置かない。

---

## 生成＆監査ワークフロー

1. `scripts/analyze_audio.py` で最新の HPSS 解析 JSON（`beat_features` 付き）を生成する。
2. `beat_features` と `sections` を読み取り、各セクションの音楽的役割と実オンセット・メロディ高低・サステインに直結させた譜面 JSON（`charts/<artist> - <title>.chart.json`）を設計する（最低 `Normal` / `Hard` / `Expert` の 3 難易度、必要に応じ `Master` も追加）。
3. 以下の厳格監査を実行し、**音楽相関・オンセット精度・実質ストローク距離(cm)・脱交互率・可動域・安全性すべてが `passed: true` になるまで改善ループを回す**：
   ```powershell
   uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<曲名>.chart.json" --analysis "analysis/<解析JSON>.analysis.json"
   ```
4. 合格後、`scripts/build_synth.py` で無音カット＋`Offset=0`＋OGG 実波形 7 項目検証を通して完了とする。
