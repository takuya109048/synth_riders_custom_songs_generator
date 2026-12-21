---
name: dynamic-exercise-choreography
description: >-
  Synth Riders カスタム譜面を「トップダウン難易度設計（Master→Expert→Hard→Normal）」「外部コミュニティ標準の10種コレオグラフィ語彙」「曲固有テンポ・実ドラム・実メロディへの完全同期」「SMH公式物理安全」で設計・自動生成するための専門スキル。
  新規譜面生成（charts/*.chart.json 作成）、既存譜面の改修、難易度追加を行うときに必ず読み込んで使用する。
---

# Dynamic Exercise & Musical Choreography Skill

Synth Riders 公式マッピング思想（**トップダウン難易度設計**・**Flow / Crossover / Spiral / Wave / Split / Hand Independence / Drum-Fill Stream**）と `synth_mapping_helper`（SMH）の公式物理基準、および HPSS＋サブビート音響解析（`beat_features[].sub_events` / `fill_score` / `rhythm_profile`）を融合して、**「曲調・固有テンポ・ドラム・メロディにピタッと同期し、Expert/Master が本物の高難度＆多彩な振付を持つ、物理的に 100% 快適な全身エクササイズ譜面」** を設計・自動生成する手順書。

必読リファレンス：
- SMH 公式物理限界・速度上限・連打バランス指針: [smh-community-reference.md](./references/smh-community-reference.md)
- トップダウン難易度設計 & 外部準拠 10 大パターン語彙: [choreography-patterns.md](./references/choreography-patterns.md)
- HPSS＋16分サブビート解析 (`beat_features`) → 動き変換: [audio-to-motion-mapping.md](./references/audio-to-motion-mapping.md)

---

## 7 大鉄則（外部リファレンス準拠 × 音楽完全同期）

1. **トップダウン難易度設計（Master → Expert → Hard → Normal）で難易度逆転を永久に防ぐ**
   - まず曲のドラム・メロディ・シンコペーションを最も忠実に表現する **Master / Expert** の振付骨格を設計し、そこから **Hard → Normal** へ段階的に間引く。
   - **スワイプ連打で NPS を水増しすることを厳禁** とする。実質ジェスチャー頻度 **`effective_gesture_eps`** が `Normal < Hard < Expert < Master` の厳格な階段構造（かつ `Expert / Normal >= 1.45`）を満たすこと。
2. **曲固有のテンポとリズム解像度（`rhythm_profile`）を 100% 厳守する**
   - `rhythm_profile.has_32nd_notes == False` の通常曲（ポップス・ロック等）では、**曲に存在しない 32 分音符（`0.125拍`）の乱用を厳禁（`<= 4%`、原則 `0%`）** とする。
   - 曲本来の **4 分 / 8 分 / 16 分（`0.0, 0.25, 0.5, 0.75`）** の実ドラム（キック／スネア）と実メロディ発音に 100% ピタリと同期させ、**正直な全ノーツ実音一致率 `honest_onset_prec_pct >= 58〜65%`** を満たすこと。
3. **連打（16分 4〜6 連バースト）は「ここぞのスパイス」に厳選する（連打スパム厳禁！）**
   - 連打バーストは、**実音源のドラムフィル（`fill_score` 高）・サビ突入直前のビルドアップ・セクション区切りのキメ** にのみ配置する。
   - 1 曲あたりの連打バースト回数・ノーツ占有率に上限を設ける（Expert: `7〜20回`・全ノーツの `30%以下`、Master: `9〜26回`・`34%以下`）。連打ばかりにして音楽の表情を潰さないこと。
4. **外部リファレンス準拠の 10 大パターン語彙で曲展開を踊り切る**
   - 単一のパターンを繰り返さず、①片手ボーカル＆掛け合い、②**両手独立（片手ロングレール＋反対手 8/16 分ドラム打ち）**、③**16分シンコペーション・バウンス**、④**ステイ・クロスオーバー＆大解放**、⑤**スパイラル／風車**、⑥**正弦波ウェーブ＆パラレル・ワイパー**、⑦**ワイド・スプリット＆ウィング**、⑧**ダイアモンド／V字シェブロン**、⑨**実フィル限定 16 分バースト**、⑩**壁連動スクワット＆ステップ回避** をセクション性格と音色に連動させる（7 カテゴリ中 Expert/Master は `7/7` 網羅）。
5. **SMH 公式物理限界と人間速度上限を 100% 厳守する（不可能配置ゼロ）**
   - 右手 `x ∈ [-2.8, +5.2]`、左手 `x ∈ [-5.2, +2.8]`、`y ∈ [-2.6, +3.4]`、顔面 `(0.0, +2.0)` 半径 `1.72` 回避。
   - `smh_analysis.warnings()` の **`spiral_breakdown == 0`、`spiral_distortion == 0`、`head_area == 0`、`straight_rail == 0`** および **手速度上限超過 `0 件`**、**Rail-Overlap ゼロ** を厳守。
6. **脱・単調な左右交互打ち & ダイナミックな全身エクササイズ**
   - `alt_rl_ratio <= 65%`、`med_phrase_span_cm >= 58〜74cm`、`motion_m_per_min >= 38〜88 m/分`、音楽エネルギー相関 **`energy_corr >= +0.42`** を満たす。
7. **壁は「余裕マージン＋事前誘導＋連打非干渉」で気持ちよく避けられる設計**
   - `crouch (y=+1.2)`、`wall_left/right (x=∓1.6)`、`angle_left/right (x=∓2.0, y=+0.6)`、壁間隔 `>= 3.2 秒`、壁前後 `±1.0 拍` には連打を置かない。

---

## 実行＆二重厳格検証フロー

1. `scripts/analyze_audio.py` で HPSS＋16分サブビート解析 JSON（`sub_events`, `fill_score`, `rhythm_profile` 含む）を生成する。
2. `scripts/generate_chart.py`（トップダウン設計 × 10 大パターン × 音楽完全同期 × SMH 物理安全保証）で `charts/<artist> - <title>.chart.json` を生成する。
3. `audit_choreography.py` で **全難易度 `passed: true` かつクロス難易度階段チェック通過** を確認する：
   ```powershell
   uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<曲名>.chart.json" --analysis "analysis/<解析JSON>.analysis.json"
   ```
4. `scripts/build_synth.py` で無音カット＋`Offset=0`＋OGG 実波形＆SMH 公式警告 0 件検証（`verify_synth.py`）を通して完了とする。
