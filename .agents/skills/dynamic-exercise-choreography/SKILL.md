---
name: dynamic-exercise-choreography
description: >-
  Synth Riders カスタム譜面を「synth_mapping_helper 公式物理基準（不可能配置ゼロ）」「滑らかなスプライン連打ストリーム」「音楽表現への完全追従（HPSS解析）」「全身エクササイズ」の両立で設計・自動生成するための専門スキル。
  新規譜面生成（charts/*.chart.json 作成）、既存譜面の改修、難易度追加を行うときに必ず読み込んで使用する。
---

# Dynamic Exercise & Stream-Flow Choreography Skill

`synth_mapping_helper`（SMH）の公式物理限界・コミュニティ定番技法（`rails.interpolate_nodes` によるスプライン連打ストリーム、`sine_sway`、SMH `analysis.warnings`）と、HPSS 音源解析（`beat_features`）を融合して、**「絶対に不可能にならず、等間隔すぎず、気持ちいい連打の連なりと全身運動がある、音楽に忠実な譜面」** を生成する手順書。

必読リファレンス：
- SMH 公式物理限界・速度上限・連打技法: [smh-community-reference.md](./references/smh-community-reference.md)
- コレオグラフィ語彙・身体設計: [choreography-patterns.md](./references/choreography-patterns.md)
- HPSS 解析 (`beat_features`) → 動き変換: [audio-to-motion-mapping.md](./references/audio-to-motion-mapping.md)

---

## 6 大鉄則（コミュニティ標準 × 音楽主導）

1. **SMH 公式物理限界を 100% 厳守する（不可能な譜面をゼロにする）**
   - 右手 `x ∈ [-2.8, +5.2]`、左手 `x ∈ [-5.2, +2.8]`、`y ∈ [-2.6, +3.4]` に収め、`smh_analysis.warnings()` の **`spiral_breakdown == 0`、`spiral_distortion == 0`、`head_area == 0`、`straight_rail == 0`、`end_padding == 0`** を厳守する。
   - 同一手の最大速度を制限する（Normal `<= 18` / Hard `<= 22` / Expert `<= 26` / Master `<= 30 sq/s`）。
2. **「連打の連なり（Spline Notestack Streams）」を音楽のキメに組み込む**
   - `rails.interpolate_nodes(pts, mode="spline", interval=0.25 or 0.125)` を使い、**4〜7 ノーツが滑らかな大弧（60〜90cm）上にギュッと連なるスワイプ連打**を、ドラムフィル・サビ突入・ギターキメ・強スネア連打に配置する。
   - 速い連打では 1 音間を `10〜22cm` にして無理なく振り抜かせ、**フレーズ全体で `60〜90cm` 大きく肩・背中を使う**ことで「物理的快適さ」と「エクササイズ性」を両立する。
3. **リズムの疎密（クラスタリング）で「等間隔すぎ」を根絶する**
   - 一定間隔の機械的な打ち続けを禁止する。
   - 「32分/16分の密連打スタック」＋「1.5〜3拍の滑らかロングレール」＋「0.5〜1.5拍の意図的な休符」＋「8分/4分の大振りワイパー＆X字クロス」を混在させ、`ioi_entropy_bits >= 1.5` を保つ。
4. **HPSS 解析 (`beat_features`) に忠実な音楽表現**
   - 静かなイントロ・ブレイクは思い切って抜き、サビのエネルギー爆発で連打・ワイパー・X 字クロス・両手スイングを解放して **`energy_corr >= +0.42`** を達成する。
   - メロディの高低 (`melody_h`) を高さへ、伸びる音 (`sustain`) を滑らかレールへ、強ドラム (`kick`/`snare`) を連打・クロス・壁へ対応付ける。
5. **脱・単調な左右交互打ち（`alt_rl_ratio <= 65%`）**
   - 片手スプライン連打・片手メロディ歌い切り・両手パラレルワイパー・安全 X 字クロス（`|Δy| >= 1.6`）を組み合わせる。
6. **壁は「余裕マージン＋事前誘導＋連打非干渉」で気持ちよく避けられる設計**
   - `crouch (y=+1.2)`、`wall_left/right (x=∓1.6)`、`angle_left/right (x=∓2.0, y=+0.6)`、壁間隔 `>= 3.2 秒`、壁前後 `±1.0 拍` には連打を置かない。

---

## 実行＆二重厳格検証フロー

1. `scripts/analyze_audio.py` で HPSS 解析 JSON を生成する。
2. `scripts/generate_chart.py`（SMH スプライン連打＋物理速度制限＋音楽連動）で `charts/<artist> - <title>.chart.json` を生成する。
3. `audit_choreography.py`（SMH 公式警告・実測手速度・連打ストリーム数・リズム多様性・フレーズ運動幅・音楽相関）で **全難易度 `passed: true`** を確認する。
   ```powershell
   uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<曲名>.chart.json" --analysis "analysis/<解析JSON>.analysis.json"
   ```
4. `scripts/build_synth.py` で無音カット＋`Offset=0`＋OGG 実波形＆SMH 公式警告 0 件検証（`verify_synth.py`）を通して完了とする。
