---
name: dynamic-exercise-choreography
description: >-
  Synth Riders カスタム譜面を「ダイナミックな全身エクササイズ」と「完成度の高い音ゲー」の両立で設計・自動生成するための専門スキル。
  新規の譜面生成（charts/*.chart.json 作成）、既存譜面のブラッシュアップ、単調さや運動不足の改善、難易度追加（Normal / Hard / Expert）を行うときに必ず読み込んで使用する。
---

# Dynamic Exercise & Rhythm Choreography Skill

単調な4分打ちや狭い可動域の譜面を避け、**全身有酸素エクササイズとしての爽快感**と**音ゲーとしての音ハメ・展開の面白さ**を兼ね備えた `charts/*.chart.json` を生成するための手順書。

詳細なパターン座標・難易度目標・音響マッピングは以下のリファレンスを参照すること：
- ムーブメント語彙・身体設計・難易度目標: [choreography-patterns.md](./references/choreography-patterns.md)
- 音響特徴量から動きへの変換ルール: [audio-to-motion-mapping.md](./references/audio-to-motion-mapping.md)
- 譜面 JSON スキーマ: `charts/SCHEMA.md`

---

## 設計の 6 大原則（必ず守る）

1. **「点」ではなく「美しい幾何学ライン」で描く（ランダム感・煩雑さの禁止）**
   - `sin` の無意味な上下左右散らしやランダム配置を禁止する。
   - すべてのフレーズを、見た瞬間に軌道が読める **直線スラッシュ・滑らかな円弧・U字／逆U字アーチ・ダイヤ型（◇）・階段・V字シェブロン** として構成する。
2. **全身 5 軸＋パラレル・ワイパー＋安全な左右クロスを組み合わせる**
   - **パラレル・ワイパー（両手同方向スイング）**：両手を揃えて「右へ！左へ！」と大きく振るダンス＆体幹スウェイを必ず入れる。
   - **意図的な左右クロス（交差ポイント）**：上下段差（`|yR - yL| >= 1.8`）をつけた X 字クロスレールや上下段差クロスヒットを入れ、音ゲーの面白さと体幹回旋を両立する。
   - **下半身・体幹**：壁（`x=0, y=0` の公式標準位置）と低段ノーツ／サイドステップを連動させる。
3. **心拍インターバル（緩急コントラスト）を曲構造に同期させる**
   - `analysis/*.analysis.json` の `sections` と `energy_curve` をもとに、**Warmup → Active Groove → Build → Peak Cardio（サビ） → Active Recovery（間奏/落ちサビ） → Climax HIIT（ラスサビ） → Cooldown** の波を作る。
   - サビの密度（NPS）は A メロ／ブレイク比 **1.35 倍以上** の明確な段差をつける。
4. **14 種のムーブメント語彙をローテーションし、同じ 4 小節パターンを連続させない**
   - 1サビ・2サビ・ラスサビで必ず振付を進化させる（例：1サビ＝直線スラッシュ＆ワイパー → 2サビ＝X字クロスレール＆独立コンボ → ラスサビ＝フルレンジ幾何学連打＆連続 `both`）。
5. **マルチレイヤー音取り（音色 × 空間 × 動作の対応）**
   - `low`（キック/ベース）→ 壁・低段ヒット・足腰の動き
   - `mid`（ボーカル/ギター）→ メロディの抑揚に沿う滑らかな直線／曲線レール
   - `high`（スネア/シンバル/フィル）→ 上段ヒット・直線駆け上がり連打・`both` クラッシュ
6. **壁は必ず公式標準位置（`x=0.0, y=0.0`）を基準にし、回避可能性と視認性を厳守する**
   - `chart.json` の壁 `x, y` は公式エディタ標準位置からの相対オフセットである（`0.0, 0.0` で回避可能な標準位置）。
   - 壁の直前・通過中に回避不能な座標へノーツを置かず、視界中央の連続遮蔽を避ける。

---

## 生成ワークフロー

### Step 1: 音源解析データの構造化読み解き
`analysis/<slug>.analysis.json` から以下を抽出する：
- `bpm`、`offset_ms`、`duration_sec`
- `sections` のエネルギー推移から曲の展開（Intro / Verse / Pre-Chorus / Chorus / Bridge / Break / Final Chorus / Outro）をラベリング
- 各拍・8分・16分グリッド上の `onsets` 強度マップと `energy_curve` の `low` / `mid` / `high` 比率

### Step 2: セクション別コレオグラフィ設計表を作る
[choreography-patterns.md](./references/choreography-patterns.md) の **12 種のムーブメント語彙** と [audio-to-motion-mapping.md](./references/audio-to-motion-mapping.md) を参照し、各セクションに異なる主役ムーブと壁ギミックを割り当てる。
- **最低 2 難易度（例：`Normal` + `Hard`、または `Hard` + `Expert`）** を設計し、単なる間引きではなく難易度ごとに運動強度・レンジ・複合パターンを変化させる。
- 冒頭 1〜2 小節は視認しやすい導入、終盤は余韻レールで締める。

### Step 3: 譜面 JSON 生成（再現可能なジェネレータまたは直接記述）
- `charts/<artist> - <title>.chart.json` を出力する。
- **必須の空間・運動ルール**：
  - 有効可動域を広く使う（Hard 以上で `x` は `[-4.8, +4.8]`、`y` は `[-2.6, +3.4]` まで展開）。
  - **スクワット誘導**：`crouch` 壁の直下／直後（+0.5〜1.0 拍）に低座標ノーツ（`y <= -1.2`）を置き、確実に膝を曲げさせる。
  - **サイドランジ誘導**：`wall_left` / `wall_right` / `center` 壁の回避側に外側ノーツ（`|x| >= 3.2`）を置く。
  - **ウィービング**：`angle_left` ↔ `angle_right` を 2〜4 拍間隔で組み、体幹を左右に振る。
  - **リズム多様性**：4 分打ち一辺倒を避け、強オンセットに合わせて 8 分裏拍・付点・2〜4 連打（16 分フィル含む）・片手レール＋片手パンチ（ポリリズム的独立動作）を織り交ぜる。

### Step 4: 定量品質監査（必須ゲート）
生成した `charts/*.chart.json` に対して、同梱の自動監査スクリプトを実行する：

```powershell
uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<曲名>.chart.json" --analysis "analysis/<解析JSON>.analysis.json"
```

### Step 5: 監査不合格時の改善ループ
`passed: false` となった場合は、指摘された全項目（可動域不足、運動量不足、壁の種類・頻度不足、単調なリズム間隔、サビの緩急不足、安全違反など）を修正して Step 4 を再実行し、**全難易度が `passed: true` になるまで完了としない**。

合格後、`scripts/build_synth.py` で `.synth` をビルドし、OGG 実波形との 7 項目厳密検証まで通して完了とする。
