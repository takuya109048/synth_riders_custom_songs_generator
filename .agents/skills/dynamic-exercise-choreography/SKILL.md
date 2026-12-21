---
name: dynamic-exercise-choreography
description: >-
  Synth Riders カスタム譜面を「トップダウン難易度設計（Master→Expert→Hard→Normal）」「外部リファレンス準拠16パターン（青/ピンク＋緑One-Handスペシャル＋黄色Two-Handダイナミック演出）」「曲固有テンポ・実ドラム・実メロディ完全同期」「SMH公式物理安全」で設計・自動生成するための専門スキル。
  新規譜面生成（charts/*.chart.json 作成）、既存譜面の改修、難易度追加を行うときに必ず読み込んで使用する。
---

# Dynamic Exercise & Musical Choreography Skill

Synth Riders 公式マッピング思想（**トップダウン難易度設計**・**Special Section 設計**・**Figure-8 / Infinity / Triangle / Box / Helix Spiral / Wave / Crossover / Split / Hand Independence / Drum-Fill Stream**）と `synth_mapping_helper`（SMH）の公式物理・パターン生成関数（`rails.interpolate_nodes`, `pattern_generation.add_spiral`）、および HPSS＋16分サブビート解析（`beat_features[].sub_events` / `fill_score` / `rhythm_profile`）を融合して、**「曲調・固有テンポ・ドラム・メロディにピタッと同期し、4色（青・ピンク・緑・黄）すべてが多彩に躍動する高品質な譜面」** を生成する手順書。

必読リファレンス：
- SMH 公式物理限界・速度上限・連打＆スペシャル安全基準: [smh-community-reference.md](./references/smh-community-reference.md)
- トップダウン難易度設計 & 外部準拠 16 パターン語彙（緑・黄色スペシャル含む）: [choreography-patterns.md](./references/choreography-patterns.md)
- HPSS＋16分サブビート解析 (`beat_features`) → 動き変換: [audio-to-motion-mapping.md](./references/audio-to-motion-mapping.md)

---

## 8 大鉄則（外部リファレンス準拠 × 4色フル活用 × 音楽完全同期）

1. **トップダウン難易度設計（Master → Expert → Hard → Normal）で難易度逆転を永久に防ぐ**
   - まず **Master / Expert** の本物の高難度リズム＆空間振付を作り、そこから **Hard → Normal** へ段階的に間引く。
   - 実質ジェスチャー頻度 **`effective_gesture_eps`** が `Normal < Hard < Expert < Master`（かつ `Expert / Normal >= 1.45`）を満たすこと。
2. **曲固有のテンポとリズム解像度（`rhythm_profile`）を 100% 厳守する**
   - `rhythm_profile.has_32nd_notes == False` の曲では **32 分音符（`0.125拍`）を使わず（`<= 4%`、原則 `0%`）**、4 分 / 8 分 / 16 分の実ドラム・実メロディに同期する（`honest_onset_prec_pct >= 58〜65%`）。
3. **連打（16分 4〜5 連バースト）は「実ドラムフィル・サビ突入」に厳選する**
   - 1 曲あたりの連打バースト回数・占有率を上限内に抑え（Expert `7〜20回 / <= 30%`, Master `9〜26回 / <= 34%`）、連打スパムを禁止する。
4. **黄色（`both`：両手スペシャル）を「ど真ん中 1 点」に閉じ込めず空間全体でダイナミックに展開する**
   - ど真ん中単発 1 点の比率は **`<= 30〜35%`** に抑え、左右スイング幅 **`>= 55〜68 cm`**・黄色レール **`>= 4〜5 本`** を確保する。
   - **レインボー大弧レール・8 の字インフィニティレール・斜め大斬り 3〜4 連チェーン・左右振り子ボックスタップ・螺旋スパイラルレール** の 5 種バリエーションを曲のクライマックスやキメに使い分ける。
5. **緑（`single`：片手自由スペシャル）を全難易度で多彩に活躍させる（Hand-Commit Rule 厳守）**
   - 最初に取った片手で一気に描き切る Synth Riders 固有の快感（Special Section）を、イントロ・A/B メロ歌い出し・ギターソロ・間奏・サビ折り返しに組み込む（`>= 14〜26 件`、緑レール `>= 3〜5 本`）。
   - **リボン 8 の字インフィニティ・ボーカルソロ 3〜6 連チェーン・トライアングル／ボックス幾何学トレース・SMH `add_spiral` らせんレール・S 字ウェーブスライダー** の 5 種を展開し、緑・黄色と青/ピンクの同時混在衝突を **`0 件`** に保つ。
6. **外部リファレンス準拠の 16 パターン語彙で 9 大カテゴリを網羅する（Expert/Master `9/9`）**
   - 曲線系（ウェーブ・ワイパー・風車・インフィニティ・らせん）と直線幾何学系（トライアングル・ボックス・ダイアモンド・ワイドスプリット）、技巧系（両手独立・ステイクロス・16分シンコペーション・厳選16分フィル）、スペシャル系（緑 5 種・黄 5 種）、壁連動フローを組み合わせる。
7. **SMH 公式物理限界と人間速度上限を 100% 厳守する**
   - `|x| <= 4.54`・ニュートラル半径 `<= 4.52`・顔面 `(0, +2.0)` 半径 `1.75` 回避、`smh_analysis.warnings()` すべて **`0 件`**、4 色すべての軌道で速度上限超過 **`0 件`**。
8. **壁は「余裕マージン＋事前誘導＋連打非干渉」＋脱・単調交互打ち & 高い音楽エネルギー相関**
   - `alt_rl_ratio <= 65%`、`energy_corr >= +0.42`、`med_phrase_span_cm >= 58〜74cm`、`motion_m_per_min >= 38〜88 m/分`、壁間隔 `>= 3.2 秒`。

---

## 実行＆二重厳格検証フロー

1. `scripts/analyze_audio.py` で HPSS＋16分サブビート解析 JSON（`sub_events`, `fill_score`, `rhythm_profile`）を生成する。
2. `scripts/generate_chart.py` で `charts/<artist> - <title>.chart.json` を生成する。
3. `audit_choreography.py` で **全難易度 `passed: true`（9/9 パターン網羅・黄色/緑ゲート・クロス難易度階段テスト含む）** を確認する：
   ```powershell
   uv run python .agents/skills/dynamic-exercise-choreography/scripts/audit_choreography.py "charts/<曲名>.chart.json" --analysis "analysis/<解析JSON>.analysis.json"
   ```
4. `scripts/build_synth.py` で無音カット＋`Offset=0`＋OGG 実波形＆SMH 公式警告 0 件検証（`verify_synth.py`）を通して完了とする。
