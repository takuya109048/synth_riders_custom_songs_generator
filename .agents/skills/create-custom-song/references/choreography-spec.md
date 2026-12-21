# Synth Riders コレオグラフィ＆物理安全設計仕様（統合リファレンス）

Synth Riders 公式マッピング思想（トップダウン難易度設計・Special Section・Hand-Commit Rule）と `synth_mapping_helper`（SMH）公式物理定数、および HPSS 16 分サブビート解析の対応を 1 本に集約した設計基準。

---

## 1. SMH 公式物理限界・安全エリア・手速度上限（1 グリッド = 13.65 cm）

| 項目 | 公式値 / 安全ルール |
| :--- | :--- |
| **顔面回避 (`HEAD_POSITION / RADIUS`)** | `(0.0, +2.0)` 半径 `1.5` 以内は `head_area` 警告。安全半径 `1.75` 以上を全ノーツ・全レール補間曲線で回避。 |
| **到達・歪み限界 (`SPIRAL_APEX / FLIP`)** | `SPIRAL_APEX = 4.76`（`SPIRAL_FLIP = 5.86` は到達不能）。SMH 内部検査（`|x - nx|` および `|x|`）に備え、**`|x| <= 4.54`・ニュートラル半径 `<= 4.52`・`y ∈ [-2.6, +3.3]`** を厳守。 |
| **ニュートラル基準点** | `right: (+1.5, 0)`, `left: (-1.5, 0)`, `single / both: (0.0, 0)`。 |
| **レール補間 (`RAIL_NODE_DIST = 2.0`)** | `smh_rails.interpolate_nodes(..., mode="spline", interval=0.5)` で全レールを 0.5 拍刻み補間（`straight_rail == 0`）。終端余白 `>= 1.0s`。 |
| **手速度上限（全 4 色共通で超過 0 件）** | Normal `<= 18.5` / Hard `<= 22.5` / Expert `<= 26.5` / Master `<= 30.5 sq/s`。 |
| **避けやすい壁マージン（公式標準からの相対値）** | `crouch (0, +1.2)`、`wall_left/right (∓1.6, 0)`、`angle_left/right (∓2.0, +0.6)`、`center (0, 0)`（Expert/Master のみ）。壁間隔 `>= 3.2s`、壁前後 `±1.0拍` は連打禁止。 |

---

## 2. 4 色 × 外部リファレンス準拠 16 大パターン語彙

### 青 (`right`) / ピンク (`left`)・壁・フィル（12 種）
1. **Solo-Hand Vocal & Call-Response**: 4〜8 拍交代で歌メロ音程 (`pitch`) と実音に追従（脱・単調交互打ち）。
2. **Lead Rail + Independent Percussion（両手独立）**: 片手カーブレール中に反対手が実音の 8/16 分キック・スネアを独立打撃。
3. **Syncopated 16th Groove Bounce**: 4 連打にせず `0.25/0.75` 裏拍の跳ねを斜め対角バウンスで表現。
4. **Stay-Crossover & Uncross Release**: 交差姿勢（上下差 `>= 2.0`）で反対側を 1〜3 拍刻んでから両翼へ解放。
5. **Windmill / Spiral Flow**: 両手が位相差 180° で安全円周上を大回転。
6. **Sine Wave & Parallel Wiper**: 両手幅 `2.6` のまま下弧（顔面回避）で体幹ごと左右大スウェイ。
7. **Wide Split & Diagonal Wing**: フルワイド上外 ↔ 中央下スクワット絞り ↔ 対角スプリット。
8. **Diamond / V-Chevron Frame**: 対称のひし形・V 字上昇ラインでビルドアップ。
9. **Dual-Color Inverted Triangles**: 青・ピンクが鋭角 3 頂点をシャープに打ち分ける幾何学コントラスト。
10. **Box Frame / Corner Hits**: 4 隅をエッジの効いたリズムでステップ打ち。
11. **True Drum-Fill 16th Burst**: `fill_score` 上位の実ドラムフィル・サビ突入にのみ 16 分 4〜5 連の大弧スラッシュを厳選配置。
12. **Dynamic Squat & Side-Dodge Flow**: 1.5 拍前から回避方向へ誘導 → 快適壁回避 → 立ち上がり解放。

### 緑 (`single`: One-Hand Special / Hand-Commit Rule 厳守・青ピンク非混在)
13. **Figure-8 / Infinity Ribbon Rail**（片手リボン 8 の字レール）
14. **Vocal Solo Chain & S-Wave**（3〜6 連スペシャルチェーン＋締めレール／S 字大波スライダー）
15. **Triangle / Box Trace & SMH Helix Spiral**（幾何学トレース／`smh_pat.add_spiral()` らせんレール）

### 黄色 (`both`: Two-Hand Special / ど真ん中 1 点禁止・左右 80cm 超大振り)
16. **Dynamic Two-Hand 5 Variations**:
    - **Rainbow Arc Rail**（幅 90cm 下弧レインボーレール＋ステップ解放）
    - **Infinity (∞) Rail**（両手 8 の字レール）
    - **Diagonal Sword Slash Chain**（対角大斬り 3〜6 連スペシャル）
    - **Side-to-Side Box Pendulum**（幅 85cm 左右振り子ボックス）
    - **Helix Vortex Rail**（`smh_pat.add_spiral()` 両手らせん渦レール）

---

## 3. `beat_features` → 動き変換ルール

- `rhythm_profile.has_32nd_notes == False`: 32 分音符を一切使わず 16 分 (`0.25拍`) を最小単位に統一。
- `sub_events[].kick / snare / melody / pitch`: キック強→低段・壁基準、スネア強→上段・クロス・スプリット、メロディ＆音程→`y ≈ 0.2 + 2.15 * pitch`。
- `sustain >= 0.36`: 滑らかロングレール（Expert/Master は反対手で両手独立）。
- `fill_score` 上位・`pre_chorus` 終端: 厳選 16 分バースト解禁（通常小節は `Non-Fill Burst Guard` で偶発 4 連打防止）。
- `energy / is_quiet`: 静かなイントロ・A メロ・ブレイク・アウトロで余白を作り、サビ爆発とのエネルギー相関 `energy_corr >= +0.42` を確保。

---

## 4. 難易度別 厳格合格基準（`scripts/audit_choreography.py` 同期）

| 指標 | Normal | Hard | Expert (`1.25x`) | Master (`1.5x`) |
| :--- | :---: | :---: | :---: | :---: |
| **実質ジェスチャー `EPS`**（階段単調増加必須） | `>= 1.25` | `>= 1.85` | **`>= 2.55`** | **`>= 3.15`** |
| **平均 NPS** | `>= 1.50` | `>= 2.30` | `>= 3.20` | `>= 4.00` |
| **32 分比率 / 連打回数 / 連打占有率** | `0%` / `3〜12` / `<=22%` | `0%` / `5〜16` / `<=26%` | `0%` / `7〜20` / `<=30%` | `0%` / `9〜26` / `<=34%` |
| **緑 (`single`) 件数 / レール** | `>= 14 / >= 3` | `>= 18 / >= 4` | `>= 22 / >= 4` | `>= 26 / >= 5` |
| **黄色 (`both`) 件数 / レール** | `>= 10 / >= 4` | `>= 14 / >= 4` | `>= 18 / >= 5` | `>= 22 / >= 5` |
| **黄色ど真ん中 1 点率 / 左右スイング幅** | `<= 35%` / `>= 55cm` | `<= 35%` / `>= 60cm` | **`<= 30%` / `>= 65cm`** | **`<= 30%` / `>= 68cm`** |
| **両手独立 / 9 大パターン多様性** | `>= 2` / `>= 8/9` | `>= 6` / `9/9` | **`>= 14` / `9/9`** | **`>= 20` / `9/9`** |
| **正直な実音一致率 / エネルギー相関 `r`** | `>= 65%` / `>= +0.40` | `>= 62%` / `>= +0.42` | `>= 58%` / `>= +0.42` | `>= 55%` / `>= +0.42` |
| **SMH 警告 / 速度超過 / 混在衝突 / 壁干渉** | **すべて `0`** | **すべて `0`** | **すべて `0`** | **すべて `0`** |
