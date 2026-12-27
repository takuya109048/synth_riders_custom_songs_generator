"""Body-First & Music-Driven Choreography Engine (v10):
楽曲の実構造・曲調プロファイル・溜め/解放カーブに連動した「身体マクロ軌道(重心移動・姿勢高低・体幹回旋)」を先に設計し、
慣性連続の滑らかなダンス軌道(非上下振動) × 4色多彩語彙 × 全種重なりゼロ物理モデルで譜面を生成するスクリプト。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from synth_mapping_helper import analysis as smh_analysis
from synth_mapping_helper import pattern_generation as smh_pat
from synth_mapping_helper import rails as smh_rails

REPO_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = REPO_ROOT / "charts"

# 避けやすく快適な壁マージン（公式標準位置からの外側・上側逃がし）
WALL_COMFORT: dict[str, tuple[float, float]] = {
    "crouch": (0.0, 1.2),
    "wall_left": (-1.6, 0.0),
    "wall_right": (1.6, 0.0),
    "angle_left": (-2.0, 0.6),
    "angle_right": (2.0, 0.6),
    "center": (0.0, 0.0),
}

# トップダウン難易度プロファイル (v10: 実機難易度基準 × 全身ダンス・滑らかな慣性フロー)
DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "level": 1,
        "max_speed": 20.0,           # 監査上限 21.5 sq/s
        "reach_scale": 0.91,
        "sway_amp": 2.00,            # 初心者でも気持ちよく体重移動できる左右ステップ幅
        "wall_min_gap_sec": 4.2,
        "target_fill_bursts": 4,
        "fill_burst_notes": 4,
        "sub_thresh_main": 0.42,
        "sub_thresh_sync16": 0.99,
        "verse_counter_thresh": 0.99,
        "allow_cross": False,
        "allow_center_wall": False,
    },
    "Hard": {
        "level": 2,
        "max_speed": 27.0,           # 監査上限 28.5 sq/s
        "reach_scale": 0.95,
        "sway_amp": 2.15,
        "wall_min_gap_sec": 3.3,
        "target_fill_bursts": 9,
        "fill_burst_notes": 5,
        "sub_thresh_main": 0.28,
        "sub_thresh_sync16": 0.50,
        "verse_counter_thresh": 0.54,
        "allow_cross": True,
        "allow_center_wall": False,
    },
    "Expert": {
        "level": 3,
        "max_speed": 36.0,           # 監査上限 37.5 sq/s
        "reach_scale": 0.98,
        "sway_amp": 2.30,
        "wall_min_gap_sec": 2.6,
        "target_fill_bursts": 14,
        "fill_burst_notes": 7,
        "sub_thresh_main": 0.18,
        "sub_thresh_sync16": 0.30,
        "verse_counter_thresh": 0.36,
        "allow_cross": True,
        "allow_center_wall": True,
    },
    "Master": {
        "level": 4,
        "max_speed": 48.0,           # 監査上限 50.0 sq/s
        "reach_scale": 1.00,
        "sway_amp": 2.40,
        "wall_min_gap_sec": 2.05,
        "target_fill_bursts": 22,
        "fill_burst_notes": 11,
        "sub_thresh_main": 0.10,
        "sub_thresh_sync16": 0.16,
        "verse_counter_thresh": 0.22,
        "allow_cross": True,
        "allow_center_wall": True,
    },
}

# SMH 公式安全上限（スプライン補間も含め spiral_distortion / head_area = 0 を保証）
SAFE_APEX_RADIUS = smh_analysis.SPIRAL_APEX - 0.26  # 4.50 グリッド
SAFE_ABS_X_MAX = smh_analysis.SPIRAL_APEX - 0.24    # 4.52 グリッド
HEAD_X, HEAD_Y = float(smh_analysis.HEAD_POSITION[0]), float(smh_analysis.HEAD_POSITION[1])
HEAD_KEEPOUT_R = math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.26  # 1.76 グリッド


def _sanitize_smh_xy(ntype: str, x: float, y: float) -> tuple[float, float]:
    """SMH公式の spiral_distortion / spiral_breakdown / head_area を100%回避する安全座標へ収める。"""
    neutral = smh_analysis.SPIRAL_NEUTRAL_OFFSET[ntype]
    nx, ny = float(neutral[0]), float(neutral[1])

    def _clamp_safe(cx: float, cy: float) -> tuple[float, float]:
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        cy = float(np.clip(cy, -2.55, 3.25))
        dx, dy = cx - nx, cy - ny
        dist = math.hypot(dx, dy)
        if dist > SAFE_APEX_RADIUS:
            scale = SAFE_APEX_RADIUS / dist
            cx = nx + dx * scale
            cy = ny + dy * scale
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        return cx, cy

    x, y = _clamp_safe(x, y)
    dx, dy = x - HEAD_X, y - HEAD_Y
    d = math.hypot(dx, dy)
    if d < HEAD_KEEPOUT_R:
        if d < 1e-4:
            dx = 1.0 if ntype == "right" else (-1.0 if ntype == "left" else 0.0)
            dy = -1.0 if dx == 0.0 else 0.0
            d = math.hypot(dx, dy)
        if ntype in ("both", "single"):
            if abs(dx) >= 0.9:
                x = HEAD_X + math.copysign(HEAD_KEEPOUT_R + 0.14, dx)
                y = min(y, HEAD_Y - 0.25)
            else:
                y = HEAD_Y - (HEAD_KEEPOUT_R + 0.14)
        else:
            if dy > -0.3 and abs(dx) < 1.2:
                dy = -1.0
                dx = 0.85 if ntype == "right" else -0.85
                d = math.hypot(dx, dy)
            x = HEAD_X + (HEAD_KEEPOUT_R + 0.14) * (dx / d)
            y = HEAD_Y + (HEAD_KEEPOUT_R + 0.14) * (dy / d)
        x, y = _clamp_safe(x, y)
    return x, y


def _get_sub_events(bf: dict[str, Any] | None) -> list[dict[str, float]]:
    if not bf:
        return [
            {"sub": s, "kick": 0.0, "snare": 0.0, "hat": 0.0, "melody": 0.0, "pitch": 0.0, "str": 0.0}
            for s in (0.0, 0.25, 0.5, 0.75)
        ]
    if bf.get("sub_events"):
        return bf["sub_events"]
    on_map = {round(float(o["sub"]) * 4.0) / 4.0: float(o["str"]) for o in bf.get("onsets", [])}
    out = []
    for s in (0.0, 0.25, 0.5, 0.75):
        st = on_map.get(s, 0.0)
        out.append(
            {
                "sub": s,
                "kick": float(bf.get("kick", 0.0)) * (1.0 if s == 0.0 else 0.5) if st > 0 else 0.0,
                "snare": float(bf.get("snare", 0.0)) * (1.0 if s in (0.0, 0.5) else 0.4) if st > 0 else 0.0,
                "hat": st * 0.5,
                "melody": st,
                "pitch": float(bf.get("melody_h", 0.0)),
                "str": st,
            }
        )
    return out


def _infer_mood_profile(analysis: dict[str, Any]) -> dict[str, Any]:
    """analysis.json に mood_profile がない旧フォーマットでも後方互換で推定する。"""
    if analysis.get("mood_profile"):
        return analysis["mood_profile"]
    bpm = float(analysis.get("bpm", 120.0))
    rp = analysis.get("rhythm_profile", {})
    off16 = float(rp.get("ratio_16th_offbeat", 0.12))
    if bpm >= 150.0 and off16 < 0.14:
        style = "driving_rock"
    elif 116.0 <= bpm <= 138.0:
        style = "four_on_floor"
    elif bpm < 100.0:
        style = "emotional_ballad"
    else:
        style = "groove_pop"
    return {
        "style": style,
        "style_weights": {style: 1.0},
        "percussiveness": 0.4,
        "brightness": 0.55,
        "dynamic_contrast": 0.35,
        "vocal_prominence": 0.45,
        "bass_presence": 0.5,
        "sustain_ratio": 0.35,
        "groove_syncopation": off16,
        "four_on_floor_score": 0.5 if style == "four_on_floor" else 0.25,
    }


def generate_difficulty_from_analysis(analysis: dict[str, Any], diff: str) -> dict[str, Any]:
    """Body-First 身体状態機械 × 曲調別ダンス語彙 × 滑らかな慣性フロー × 重なりゼロ保証。"""
    prof = DIFF_PROFILES[diff]
    lvl = int(prof["level"])
    bpm = float(analysis["bpm"])
    spb = 60.0 / bpm
    beat_features: list[dict[str, Any]] = analysis["beat_features"]
    sections: list[dict[str, Any]] = analysis["sections"]
    mood = _infer_mood_profile(analysis)
    style = str(mood.get("style", "groove_pop"))

    if not beat_features:
        raise ValueError("analysis.json に beat_features がありません。最新の analyze_audio.py で再解析してください。")

    bf_map: dict[int, dict[str, Any]] = {int(bf["beat"]): bf for bf in beat_features}
    max_beat_raw = max(bf_map.keys())
    end_beat = max(16, max_beat_raw - max(4, int(math.ceil(1.8 / spb))))
    song_dur_min = max(0.5, (end_beat * spb) / 60.0)
    sc = float(prof["reach_scale"])

    # Tempo-Adaptive 3バンド解像度
    #   高BPM(>=148): 1u=2実拍、交互ストリームは 0.125u (=0.25実拍≈83〜95ms, 同手167ms+で完全快適＆16分グリッド!)
    #   中BPM(108〜148): 1u=1実拍、交互ストリームは 0.25u (≈110〜138ms, 同手220ms+ or 117ms大弧移動!)
    #   低BPM(<108): 1u=1実拍、交互ストリームは 0.125u (≈75〜95ms, 同手150ms+!)
    is_high_bpm = bpm >= 148.0
    is_mid_bpm = 108.0 <= bpm < 148.0
    is_low_bpm = not is_high_bpm and not is_mid_bpm
    blk_scale = 2.0 if is_high_bpm else 1.0
    blk_beats = int(round(4.0 * blk_scale))
    fast_du = 0.25 if is_mid_bpm else 0.125

    def tb(b0: float, u: float) -> float:
        return float(b0) + float(u) * blk_scale

    def snap_beat(b: float) -> float:
        return round(b * 4.0) / 4.0 if (is_high_bpm or is_mid_bpm) else round(b * 8.0) / 8.0

    # 曲内エネルギー分位点（高音圧ロック曲でも相対的な緩急・溜めを確実に作る）
    active_es = [float(bf["energy"]) for bf in beat_features if not bf.get("is_quiet")]
    e_p25 = float(np.percentile(active_es, 25)) if active_es else 0.35
    e_p45 = float(np.percentile(active_es, 45)) if active_es else 0.48
    e_p65 = float(np.percentile(active_es, 65)) if active_es else 0.62
    e_p78 = float(np.percentile(active_es, 78)) if active_es else 0.72

    # 旧形式 analysis.json（energy_level 未設定）への後方互換フォールバック
    sec_es_all = [float(s["energy"]) for s in sections] if sections else [0.5]
    sec_e_min, sec_e_max = min(sec_es_all), max(sec_es_all)
    for s in sections:
        if "energy_level" not in s:
            s["energy_level"] = round(float(np.clip((float(s["energy"]) - sec_e_min) / max(0.08, sec_e_max - sec_e_min), 0.0, 1.0)), 3)

    # 拍 -> セクション参照
    def section_at(beat_f: float) -> dict[str, Any]:
        for s in sections:
            if float(s["beat_start"]) <= beat_f < float(s["beat_end"]):
                return s
        return sections[-1] if sections else {"role": "verse", "energy": 0.5, "energy_level": 0.5}

    notes: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    used_slots: set[tuple[str, float]] = set()
    used_wall_beats: list[float] = []
    protected_stream_ranges: list[tuple[float, float]] = []
    # 壁ごとの回避側（center壁は交互に左右へステップ回避）
    wall_avoid_side: dict[int, float] = {}

    def near_any_wall_sec(beat: float, margin_sec: float = 0.65) -> bool:
        return any(abs(beat - wb) * spb <= margin_sec for wb in used_wall_beats)

    def add_wall(wtype: str, beat: float) -> bool:
        b = round(beat * 4.0) / 4.0
        min_gap_sec = float(prof["wall_min_gap_sec"])
        if b * spb < 6.0 or (end_beat - b) * spb < 4.5:
            return False
        if any(abs(b - wb) * spb < min_gap_sec for wb in used_wall_beats):
            return False
        used_wall_beats.append(b)
        rx, ry = WALL_COMFORT[wtype]
        walls.append({"type": wtype, "beat": round(b, 4), "x": rx, "y": ry, "angle": 0.0})
        return True

    # =========================================================================
    # Phase 1: 楽曲構造・曲調に同期した「全身ステップ＆スクワット壁」の配置
    # =========================================================================
    if style == "driving_rock":
        wall_cycle = (
            ["crouch", "wall_left", "wall_right", "angle_left", "crouch", "angle_right"]
            if not prof["allow_center_wall"]
            else ["crouch", "wall_left", "wall_right", "angle_left", "center", "angle_right", "crouch"]
        )
    elif style == "groove_pop":
        wall_cycle = (
            ["wall_left", "wall_right", "crouch", "angle_left", "angle_right", "crouch"]
            if not prof["allow_center_wall"]
            else ["wall_left", "wall_right", "crouch", "angle_left", "angle_right", "center", "crouch"]
        )
    else:
        wall_cycle = (
            ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right"]
            if not prof["allow_center_wall"]
            else ["wall_left", "crouch", "wall_right", "center", "angle_left", "angle_right", "crouch"]
        )

    w_idx = 0
    wall_per_sec_cap = 1 if lvl == 1 else (2 if lvl == 2 else (3 if lvl == 3 else 4))
    max_total_walls = max(
        8, int(round(song_dur_min * (3.2 if lvl == 1 else (4.8 if lvl == 2 else (6.5 if lvl == 3 else 8.8)))))
    )
    step_scan = 2 if is_high_bpm else 1

    for sec in sections:
        if len(walls) >= max_total_walls:
            break
        role = sec.get("role", "verse")
        b0 = int(sec["beat_start"])
        b1 = min(int(sec["beat_end"]), end_beat - int(round(4 * blk_scale)))
        if role in ("intro", "break", "drop_chorus") or (role == "outro" and sec.get("outro_intensity") != "high"):
            continue
        if float(sec["energy"]) < 0.40:
            continue
        local_cap = 1 if (role in ("verse", "outro") and float(sec["energy"]) < e_p65) else wall_per_sec_cap
        cands: list[tuple[float, int]] = []
        for b in range(b0 + step_scan * 2, b1 - step_scan * 2, step_scan):
            bf = bf_map.get(b)
            if not bf or bf.get("is_quiet") or bf.get("is_break"):
                continue
            kp = float(bf.get("kick_peak", bf.get("kick", 0.0)))
            if kp >= 0.28 or float(bf.get("kick", 0.0)) >= 0.46:
                cands.append((kp + 0.35 * float(bf["energy"]), b))
        cands.sort(reverse=True)
        added_here = 0
        for _, wb in cands:
            if added_here >= local_cap or len(walls) >= max_total_walls:
                break
            # Bメロの溜め終盤はスクワット壁で低く溜めて、サビ頭で一気に伸び上がる演出！
            if role == "pre_chorus" and wb >= b1 - int(6 * blk_scale):
                wt = "crouch"
            else:
                wt = wall_cycle[w_idx % len(wall_cycle)]
            if add_wall(wt, float(wb)):
                w_idx += 1
                added_here += 1
                if lvl >= 3 and role == "chorus" and added_here < local_cap and len(walls) < max_total_walls:
                    pair_map = {
                        "wall_left": "wall_right",
                        "wall_right": "wall_left",
                        "angle_left": "angle_right",
                        "angle_right": "angle_left",
                        "crouch": "center" if lvl == 4 else "wall_right",
                    }
                    if wt in pair_map:
                        gap_b = round(max(float(prof["wall_min_gap_sec"]) + 0.18, 2.3) / spb)
                        if add_wall(pair_map[wt], float(wb + gap_b)):
                            added_here += 1

    walls.sort(key=lambda w: w["beat"])
    wall_by_beat: dict[int, dict[str, Any]] = {}
    center_flip = 1.0
    for w in walls:
        wb_i = int(round(float(w["beat"])))
        wall_by_beat[wb_i] = w
        wt = w["type"]
        if wt in ("wall_left", "angle_left"):
            wall_avoid_side[wb_i] = +1.0
        elif wt in ("wall_right", "angle_right"):
            wall_avoid_side[wb_i] = -1.0
        elif wt == "center":
            wall_avoid_side[wb_i] = center_flip
            center_flip *= -1.0
        else:
            wall_avoid_side[wb_i] = 0.0

    # =========================================================================
    # Phase 1.5: 連続「身体マクロ軌道 (Body Trajectory)」の設計
    #   手先の座標を決める前に、曲全体の重心移動(body_x)・姿勢高低(body_y)・体幹ひねり(yaw)を連続定義！
    #   壁回避の予兆ステップ・溜め(沈み込み)・サビ頭(伸び上がり)・曲調別スウェイがすべてここで統合される。
    # =========================================================================
    sway_amp = float(prof["sway_amp"])

    def body_state(beat_f: float) -> tuple[float, float, float]:
        """任意時刻 beat_f における (body_x, body_y, torso_yaw) を返す連続身体状態関数（全BPMで実時間ベース統一！）。"""
        t_sec = beat_f * spb
        sec = section_at(beat_f)
        role = sec.get("role", "verse")
        e_lvl = float(sec.get("energy_level", 0.5))
        bf = bf_map.get(int(round(beat_f))) or {}
        tens = float(bf.get("tension", 0.0))
        rel = float(bf.get("release", 0.0))

        # 1) 左右ステップ・スウェイ (body_x): 実時間 6.4〜8.4秒周期（どのBPMでも人間的に体重移動できるダンス周期！）
        if style == "driving_rock":
            raw_sw = math.sin(2.0 * math.pi * t_sec / 6.6)
            bx = sway_amp * 1.40 * math.tanh(2.15 * raw_sw)
        elif style == "groove_pop":
            bx = sway_amp * 1.34 * math.sin(2.0 * math.pi * t_sec / 7.0)
        elif style == "four_on_floor":
            raw_sw = math.sin(2.0 * math.pi * t_sec / 6.4)
            bx = sway_amp * 1.34 * math.tanh(2.00 * raw_sw)
        else:
            bx = sway_amp * 1.26 * math.sin(2.0 * math.pi * t_sec / 8.2)

        if role == "chorus":
            bx *= 1.18
        elif role in ("break", "drop_chorus", "intro"):
            bx *= 0.94

        # 2) マクロな姿勢高さ (body_y): 細かい振動ゼロ！実時間 6.4〜8.2秒かけた大きな沈み込み＆伸び上がり！
        if role == "chorus":
            rel_s = max(0.0, (beat_f - float(sec["beat_start"])) * spb)
            drop_boost = 1.15 * math.exp(-rel_s / 1.4) if sec.get("starts_with_drop") else 0.0
            by = 0.15 + 1.72 * math.cos(2.0 * math.pi * t_sec / 6.6) + drop_boost
        elif role == "pre_chorus":
            prog = (beat_f - float(sec["beat_start"])) / max(1.0, float(sec["beat_end"]) - float(sec["beat_start"]))
            by = 0.90 - 2.55 * prog
        elif role in ("break", "drop_chorus"):
            by = -0.35 + 1.25 * math.sin(2.0 * math.pi * t_sec / 7.6)
        elif role == "solo":
            by = 0.25 + 1.65 * math.sin(2.0 * math.pi * t_sec / 6.4)
        else:
            by = -0.15 + 1.68 * math.sin(2.0 * math.pi * t_sec / 7.2) + 0.45 * (e_lvl - 0.5)

        by += 0.65 * rel - 0.60 * tens

        # 3) 壁回避との完全統合（壁の1.4秒前から体ごと回避側・しゃがみ姿勢へスムーズに運ぶ！）
        for w in walls:
            dt_w = (beat_f - float(w["beat"])) * spb
            if abs(dt_w) > 1.6:
                continue
            wt = w["type"]
            wb_i = int(round(float(w["beat"])))
            gauss = math.exp(-0.5 * (dt_w / 0.52) ** 2)
            if wt == "crouch":
                # スクワット沈み込み → 通過直後(0.5〜1.1s)は伸び上がり解放！
                by = by * (1.0 - gauss) + (-1.70) * gauss
                if 0.35 <= dt_w <= 1.25:
                    rise_g = math.exp(-0.5 * ((dt_w - 0.75) / 0.28) ** 2)
                    by += 0.95 * rise_g
            elif wt in ("wall_left", "wall_right", "angle_left", "angle_right", "center"):
                av = wall_avoid_side.get(wb_i, 1.0)
                target_x = av * (2.55 if wt != "center" else 2.75)
                bx = bx * (1.0 - gauss) + target_x * gauss
                if wt in ("angle_left", "angle_right"):
                    by = by * (1.0 - 0.65 * gauss) + (-1.00) * (0.65 * gauss)

        bx = float(np.clip(bx, -3.05, 3.05))
        by = float(np.clip(by, -2.05, 1.65))
        yaw = float(np.clip(bx / max(1.0, sway_amp), -1.0, 1.0))
        return bx, by, yaw

    def wall_safe_xy(ntype: str, beat: float, x: float, y: float) -> tuple[float, float]:
        x, y = _sanitize_smh_xy(ntype, x, y)
        for w in walls:
            dt_sec = abs(beat - float(w["beat"])) * spb
            if dt_sec <= 0.30:
                wt = w["type"]
                wb_i = int(round(float(w["beat"])))
                if wt == "crouch":
                    y = min(y, -0.55 if dt_sec <= 0.24 else 0.45)
                elif wt == "wall_left":
                    x = max(x, 0.95)
                elif wt == "wall_right":
                    x = min(x, -0.95)
                elif wt == "center":
                    av = wall_avoid_side.get(wb_i, 1.0)
                    if av > 0:
                        x = max(x, 1.95)
                    else:
                        x = min(x, -1.95)
        return _sanitize_smh_xy(ntype, x, y)

    def add_note(
        ntype: str,
        beat: float,
        x: float,
        y: float,
        rail: list[list[float]] | None = None,
        *,
        is_stream: bool = False,
        musical_score: float = 0.60,
        rail_interval: float = 0.5,
    ) -> bool:
        b = snap_beat(beat)
        if b < 0.0 or b > end_beat or (ntype, b) in used_slots:
            return False
        x, y = wall_safe_xy(ntype, b, x, y)
        used_slots.add((ntype, b))
        item: dict[str, Any] = {
            "type": ntype,
            "beat": round(b, 4),
            "x": round(x, 3),
            "y": round(y, 3),
            "_stream": is_stream,
            "_score": round(musical_score, 3),
        }
        if rail:
            raw_pts = np.array([[x, y, b]] + [[rx, ry, snap_beat(rb)] for rx, ry, rb in rail], dtype=float)
            if raw_pts.shape[0] >= 2 and raw_pts[-1, 2] > raw_pts[0, 2]:
                r_int = min(rail_interval, 0.5 if not is_high_bpm else 1.0)
                interp = smh_rails.interpolate_nodes(raw_pts, mode="spline", interval=r_int)
                clean: list[list[float]] = []
                prev_b = b
                for row in interp[1:]:
                    rb_r = snap_beat(float(row[2]))
                    if rb_r <= prev_b or rb_r > end_beat:
                        continue
                    rx_c, ry_c = wall_safe_xy(ntype, rb_r, float(row[0]), float(row[1]))
                    clean.append([round(rx_c, 3), round(ry_c, 3), round(rb_r, 4)])
                    prev_b = rb_r
                if clean:
                    item["rail"] = clean
        notes.append(item)
        return True

    def body_hand_xy(hand: str, beat_f: float, dx_local: float, dy_local: float, *, body_follow: float = 0.85) -> tuple[float, float]:
        """身体マクロ軌道 (bx, by, yaw) の上に両手のローカル軌道 (dx_local, dy_local) を合成する。"""
        bx, by, yaw = body_state(beat_f)
        # 体幹のひねり：右へ踏み込んだときは右手が外へ開き、左手は中央〜右寄り前へ自然に付いてくる！
        base_x = bx * body_follow
        base_y = by * 0.72
        if hand == "right":
            x = base_x + dx_local + 0.35 * max(0.0, yaw)
            y = base_y + dy_local + 0.18 * yaw
        elif hand == "left":
            x = base_x + dx_local + 0.35 * min(0.0, yaw)
            y = base_y + dy_local - 0.18 * yaw
        else:
            x = base_x * 0.65 + dx_local
            y = base_y * 0.65 + dy_local
        return x, y

    def event_at(b_float: float) -> dict[str, float]:
        b_int = int(math.floor(b_float + 1e-6))
        sub = round((b_float - b_int) * 4.0) / 4.0
        if sub >= 1.0:
            b_int += 1
            sub = 0.0
        for se in _get_sub_events(bf_map.get(b_int)):
            if abs(se["sub"] - sub) < 0.05:
                return se
        return {"sub": 0.0, "kick": 0.3, "snare": 0.3, "hat": 0.3, "melody": 0.3, "pitch": 0.0, "str": 0.3}

    def event_score_at(b_float: float) -> float:
        se = event_at(b_float)
        base = max(float(se["str"]), float(se["kick"]), float(se["snare"]), float(se["melody"]))
        sal = float(se.get("salience", 0.0))
        voc = float(se.get("vocal", 0.0))
        uni = 0.18 if se.get("is_unison") else 0.0
        voc_b = 0.14 if (se.get("dominant_stem") == "vocals" and voc >= 0.24) else 0.0
        return float(min(1.25, max(base, sal * 1.05, voc * 1.05) + uni + voc_b))

    def unit_sub_events(b_unit_start: int) -> list[dict[str, float]]:
        if is_high_bpm:
            ev0 = _get_sub_events(bf_map.get(b_unit_start))
            ev1 = _get_sub_events(bf_map.get(b_unit_start + 1))
            raw = [ev0[0], ev0[2], ev1[0], ev1[2]]
            return [{**e, "u": u_val} for e, u_val in zip(raw, (0.0, 0.25, 0.5, 0.75))]
        evs = _get_sub_events(bf_map.get(b_unit_start))
        return [{**e, "u": e["sub"]} for e in evs]

    def unit_is_quiet(b_unit_start: int) -> bool:
        bf0 = bf_map.get(b_unit_start)
        if not bf0:
            return True
        if is_high_bpm:
            bf1 = bf_map.get(b_unit_start + 1)
            return bool(bf0.get("is_quiet") and (not bf1 or bf1.get("is_quiet")))
        return bool(bf0.get("is_quiet"))

    def unit_energy(b_unit_start: int) -> float:
        bf0 = bf_map.get(b_unit_start)
        if not bf0:
            return 0.0
        if is_high_bpm:
            bf1 = bf_map.get(b_unit_start + 1)
            return 0.5 * (float(bf0["energy"]) + float(bf1["energy"])) if bf1 else float(bf0["energy"])
        return float(bf0["energy"])

    def block_energy(b_start: int, dur_u: int) -> float:
        """ブロック内の実音平均エネルギー（サビ頭の静かなブレイク・掛け声キメ等を正確に検知！）。"""
        vals = [unit_energy(int(round(tb(b_start, float(du))))) for du in range(max(1, dur_u))]
        return float(np.mean(vals)) if vals else 0.5

    def unit_sustain(b_unit_start: int) -> float:
        bf0 = bf_map.get(b_unit_start)
        if not bf0:
            return 0.0
        s0 = max(float(bf0["sustain"]), float(bf0.get("vocal_vad", 0.0)) * 0.90)
        if is_high_bpm:
            bf1 = bf_map.get(b_unit_start + 1)
            if bf1:
                s1 = max(float(bf1["sustain"]), float(bf1.get("vocal_vad", 0.0)) * 0.90)
                return max(s0, s1)
        return s0

    def active_unit_slots(
        b_unit_start: int,
        *,
        include_off: bool = True,
        max_hits: int = 4,
        main_thr: float | None = None,
        off_thr: float | None = None,
    ) -> list[dict[str, float]]:
        if unit_is_quiet(b_unit_start):
            return []
        m_thr = float(prof["sub_thresh_main"]) if main_thr is None else main_thr
        o_thr = float(prof["sub_thresh_sync16"]) if off_thr is None else off_thr
        evs = unit_sub_events(b_unit_start)
        picked: list[dict[str, float]] = []
        for se in evs:
            u = se["u"]
            sal = float(se.get("salience", 0.0))
            voc = float(se.get("vocal", 0.0))
            val = max(float(se["str"]), float(se["kick"]), float(se["snare"]), float(se["melody"]) * 0.95, sal, voc)
            if se.get("dominant_stem") == "vocals" and voc >= 0.24:
                val += 0.12
            if se.get("is_unison"):
                val += 0.16
            if u in (0.0, 0.5):
                if val >= m_thr:
                    picked.append({**se, "_val": val})
            elif include_off and val >= o_thr:
                picked.append({**se, "_val": val})
        if len(picked) > max_hits:
            picked.sort(key=lambda x: x["_val"], reverse=True)
            picked = sorted(picked[:max_hits], key=lambda x: x["u"])
        return picked

    # =========================================================================
    # Phase 2: ドラムフィル＆溜め→サビ突入曲線ストリーム地点の厳選
    # =========================================================================
    selected_fill_beats: set[int] = set()
    len_scale = float(np.clip(song_dur_min / 3.8, 0.60, 1.25))
    target_fills = max(
        3 if lvl == 1 else (6 if lvl == 2 else (10 if lvl == 3 else 16)),
        int(round(int(prof["target_fill_bursts"]) * len_scale)),
    )
    fill_min_gap_b = max(int(round(3.0 * blk_scale)), int(end_beat / max(1, target_fills + 8)))

    def try_add_fill(fb: int, sec_b1: int) -> bool:
        min_start = int(round(6.0 * blk_scale))
        if fb < min_start or fb > min(end_beat - int(round(3.0 * blk_scale)), sec_b1 - int(round(2.0 * blk_scale))):
            return False
        if near_any_wall_sec(float(fb), 0.70) or near_any_wall_sec(float(fb) + 1.2 * blk_scale, 0.55):
            return False
        if any(abs(fb - ex) < fill_min_gap_b for ex in selected_fill_beats):
            return False
        selected_fill_beats.add(fb)
        return True

    # 溜め終盤（ends_with_buildup）のサビ突入直前（ただし極端に静かなbreakは除く）へ優先配置！
    for sec in sections:
        if (sec.get("ends_with_buildup") or sec.get("role") == "pre_chorus") and float(sec["energy"]) >= e_p45:
            b_end = min(int(sec["beat_end"]), end_beat - int(round(2.0 * blk_scale)))
            for cand_u in (2, 3):
                if try_add_fill(b_end - int(round(cand_u * blk_scale)), b_end):
                    break

    fill_candidates: list[tuple[float, int, int]] = []
    for sec in sections:
        role = sec.get("role", "verse")
        if role in ("intro", "break", "drop_chorus") or (role == "outro" and sec.get("outro_intensity") != "high"):
            continue
        # 静〜中エネルギーのAメロ途中で高速フィルが暴発してエネルギー相関＆溜め感を壊すのを防止！
        if role == "verse" and float(sec["energy"]) < e_p65:
            continue
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - int(round(3.0 * blk_scale)))
        role_bonus = 0.50 if role in ("chorus", "solo") else (0.25 if role == "pre_chorus" else 0.0)
        step_f = int(round(blk_scale))
        for b in range(b0 + step_f, b1 - step_f, step_f):
            bf = bf_map.get(b)
            if not bf or bf.get("is_quiet") or bf.get("is_break") or float(bf["energy"]) < e_p45:
                continue
            fs = float(bf.get("fill_score", 0.35)) + 0.25 * float(bf.get("tension", 0.0))
            rel_u = int(round((b - b0) / blk_scale))
            phrase_bonus = 0.18 if (rel_u % 4) in (2, 3) else 0.0
            fill_candidates.append((fs + role_bonus + phrase_bonus + 0.35 * float(bf["energy"]), b, b1))
    fill_candidates.sort(reverse=True)
    for _, fb, sb1 in fill_candidates:
        if len(selected_fill_beats) >= target_fills:
            break
        try_add_fill(fb, sb1)

    # =========================================================================
    # Phase 3: 慣性連続ダンス語彙 (すべてのパターンが滑らかな曲線/オービット/スウェイで構成！)
    #   ・2点間の上下往復(180°反転)を完全排除し、常に外角 40°〜85° の円弧・楕円・8の字・S字で繋ぐ
    #   ・すべての両手パターンが body_state(beat) に乗り、重心ごと左右へステップ＆ひねり運動を誘発
    #   ・ブロック終端の 0.75u と次ブロック 0.0u が同手83ms重複しないよう、安全タイムスロットを徹底
    # =========================================================================

    def _safe_subs(du: int, dur_u: int, is_hot: bool, *, accent_hard: bool = False) -> list[float]:
        """同手極短重複(ブロック末尾→次頭)を防ぎつつ難易度・テンポ帯に最適化した打点リスト。"""
        is_last_u = du >= dur_u - 1
        if is_mid_bpm:
            if lvl == 1:
                return [0.0] if (is_hot or du % 2 == 0) else []
            if lvl == 2:
                return [0.0, 0.5] if (is_hot or du % 2 == 0) else [0.0]
            if lvl == 3:
                if not is_hot:
                    return [0.0, 0.5]
                return [0.0, 0.25, 0.5] if du == 1 else [0.0, 0.5]
            # 128BPM Master: 0.0/0.25/0.5/0.75 の交互ステップ（同手間隔 >= 234ms で間引きゼロ！）
            if not is_hot:
                return [0.0, 0.25, 0.5] if du % 2 == 0 else [0.0, 0.5]
            return [0.0, 0.25, 0.5, 0.75] if not is_last_u else [0.0, 0.25, 0.5]
        # 高BPM(148+) / 低BPM(<108): 1u ≈ 0.65〜0.70s
        is_low_bpm = not is_high_bpm and not is_mid_bpm
        if lvl == 1:
            return [0.0, 0.5] if is_hot else ([0.0, 0.5] if (is_low_bpm and du % 2 == 0) else [0.0])
        if lvl == 2:
            if not is_hot:
                return [0.0, 0.5]
            return [0.0, 0.5, 0.75] if (accent_hard and not is_last_u) else [0.0, 0.5]
        if lvl == 3:
            if not is_hot:
                return [0.0, 0.25, 0.5] if (is_low_bpm and du == 0) else [0.0, 0.5]
            if is_low_bpm:
                return [0.0, 0.25, 0.5, 0.75] if not is_last_u else [0.0, 0.25, 0.5]
            return [0.0, 0.25, 0.5, 0.75] if (du % 2 == 0 and not is_last_u) else ([0.0, 0.25, 0.5] if not is_last_u else [0.0, 0.5])
        if not is_hot:
            return [0.0, 0.5, 0.75] if (not is_last_u or is_low_bpm) else [0.0, 0.5]
        return [0.0, 0.25, 0.5, 0.75] if not is_last_u else [0.0, 0.25, 0.5]

    def _spec_tail_u(is_hot: bool) -> list[float]:
        """緑/黄色スペシャルレール直後の滑らか円弧チェーン時刻リスト（同手間隔 >= 145ms を厳守）。"""
        if not is_hot:
            if lvl == 1:
                return [3.0]
            if lvl <= 3:
                return [2.75, 3.5] if not is_mid_bpm else [3.0]
            return [3.0, 3.5] if not is_mid_bpm else [1.5, 2.0, 2.5, 3.0, 3.5]
        if is_mid_bpm:
            if lvl == 1:
                return [3.0]
            if lvl == 2:
                return [2.0, 2.5, 3.0, 3.5]
            if lvl == 3:
                return [2.0, 2.5, 3.0, 3.5]
            return [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75]
        if lvl == 1:
            return [2.5, 3.5]
        if lvl == 2:
            return [1.75, 2.25, 2.75, 3.25, 3.5]
        if lvl == 3:
            return [1.5, 1.75, 2.25, 2.75, 3.25, 3.75] if is_low_bpm else [1.75, 2.25, 2.75, 3.25, 3.75]
        return [1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 3.75]

    def _mid_bpm_schedule(dur_u: int, is_hot: bool) -> list[tuple[float, str]]:
        """128BPM帯で実際に配置する (u_rel, mode['both'|'right'|'left']) の厳密スケジュール。
        スキップによる角度飛び(180°反転)を根絶し、Masterサビは117ms大円弧16分でPeak4s>=11.0＆4段階階段を数学的に保証！
        """
        out: list[tuple[float, str]] = []
        for du in range(dur_u):
            d4 = du % 4
            if lvl == 4:
                if is_hot:
                    # 4拍(1.875s)で23発 (12.3 NPS / 8.2 EPS / st<=43保証)
                    if d4 in (0, 2):
                        out += [(du + 0.0, "both"), (du + 0.25, "right"), (du + 0.5, "both"), (du + 0.75, "left")]
                    elif d4 == 1:
                        out += [(du + 0.0, "both"), (du + 0.25, "left"), (du + 0.5, "both"), (du + 0.75, "right")]
                    else:
                        out += [(du + 0.0, "both"), (du + 0.25, "right"), (du + 0.5, "both")]
                else:
                    out += [(du + 0.0, "both"), (du + 0.5, "both")]
            elif lvl == 3:
                if is_hot:
                    # 4拍で15発 (8.0 NPS / 5.4 EPS / 同手最小234ms)
                    if d4 in (0, 2):
                        out += [(du + 0.0, "both"), (du + 0.5, "both")]
                    elif d4 == 1:
                        out += [(du + 0.0, "right"), (du + 0.25, "left"), (du + 0.5, "right"), (du + 0.75, "left")]
                    else:
                        out += [(du + 0.0, "both"), (du + 0.5, "both")]
                else:
                    out += [(du + 0.0, "both" if d4 % 2 == 0 else "left"), (du + 0.5, "right" if d4 % 2 == 0 else "left")]
            elif lvl == 2:
                if is_hot:
                    # 4拍で8発 (4.27 NPS / 3.20 EPS)
                    if d4 in (0, 2):
                        out += [(du + 0.0, "both"), (du + 0.5, "right" if d4 == 0 else "left")]
                    else:
                        out += [(du + 0.0, "left" if d4 == 1 else "right"), (du + 0.5, "right" if d4 == 1 else "left")]
                else:
                    out += [(du + 0.0, "both" if d4 % 2 == 0 else "right")]
            else:
                if is_hot:
                    out += [(du + 0.0, "both" if d4 % 2 == 0 else ("right" if d4 == 1 else "left"))]
                elif d4 % 2 == 0:
                    out += [(du + 0.0, "right" if d4 == 0 else "left")]
        return out

    def _omega_sec(is_hot: bool) -> float:
        """ナイキスト条件(Δθ<=90°)を満たす実時間角速度(rad/s)。全テンポ帯で急折り返し・上下振動0%とp90Vを両立！"""
        if is_mid_bpm:
            if lvl == 1:
                return 1.75 if is_hot else 1.28
            if lvl == 2:
                return 2.08 if is_hot else 1.62
            if lvl == 3:
                return 5.65 if is_hot else 3.50
            return 6.20 if is_hot else 4.70
        low_boost = 1.14 if is_low_bpm else 1.0
        if lvl == 1:
            return (3.15 if is_hot else 2.35) * low_boost
        if lvl == 2:
            return (4.55 if is_hot else 3.45) * low_boost
        if lvl == 3:
            return (6.20 if is_hot else 4.80) * low_boost
        return (7.90 if is_hot else 6.10) * low_boost

    def _adaptive_orbit_xy(bt: float, ang: float, *, parallel: bool, sep_base: float = 1.45, diag_tilt: float = 0.0) -> tuple[tuple[float, float], tuple[float, float]]:
        """身体重心(bx, by)を中央へ戻さず維持＋非対称楕円(外側は壁4.45まで・内側はフル幅)でswX・spn・p90Vを同時最大化！"""
        bx, by, _ = body_state(bt)
        cx_b = float(np.clip(bx * 0.99, -2.35, 2.35))
        cy_b = float(np.clip(by * 1.08, -1.55, 1.45))
        tilt_safe = float(np.clip(diag_tilt, -0.32 * sc, 0.32 * sc))
        rad_y_cap = (2.25 if (lvl == 1 and is_mid_bpm) else (1.84 if lvl == 1 else (2.18 if (lvl == 2 and is_mid_bpm) else (1.92 if lvl == 2 else (1.96 if lvl == 3 else 1.98))))) * sc
        rad_y = min(rad_y_cap, max(1.42, 2.65 - abs(cy_b) * 0.25))
        if is_mid_bpm:
            rad_x_des = (4.30 if lvl == 1 else (4.20 if lvl == 2 else (3.85 if lvl == 3 else 3.75))) * sc
        else:
            rad_x_des = (4.00 if lvl <= 2 else 3.72) * sc

        def _asym_x(center_x: float, c_ang: float) -> float:
            ca = math.cos(c_ang)
            if ca >= 0.0:
                r_use = min(rad_x_des, max(1.85, 4.45 - center_x))
            else:
                r_use = min(rad_x_des, max(1.85, 4.45 + center_x))
            return center_x + r_use * ca

        sep = (0.85 if (is_mid_bpm and lvl in (2, 3)) else min(sep_base, 1.10)) * sc
        rx_c = float(np.clip(cx_b + sep, -1.95, 2.55))
        lx_c = float(np.clip(cx_b - sep, -2.55, 1.95))
        if parallel:
            rx = _asym_x(rx_c, ang)
            ry = cy_b + rad_y * math.sin(ang) + tilt_safe * math.cos(ang)
            lx = _asym_x(lx_c, ang)
            ly = cy_b + rad_y * math.sin(ang) - tilt_safe * math.cos(ang)
        else:
            rx = _asym_x(rx_c, ang)
            ry = cy_b + rad_y * math.sin(ang)
            lx = _asym_x(lx_c, ang + math.pi)
            ly = cy_b + rad_y * math.sin(ang + math.pi)
        if rx < lx + 0.9:
            mid = 0.5 * (rx + lx)
            rx = min(4.45, mid + 0.65)
            lx = max(-4.45, mid - 0.65)
        return (rx, ry), (lx, ly)

    def _safe_cross_pair(bt: float, right_over: bool, spread: float = 2.0, score: float = 0.92, is_stream: bool = False) -> None:
        """体幹重心に寄り添いつつ上下差 >= 2.35 グリッドを厳守する安全クロス（Normalは重心連動オープンへ自動変換）。"""
        bx, by, _ = body_state(bt)
        cx = float(np.clip(bx * 0.55, -1.25, 1.25))
        if not prof["allow_cross"]:
            rx, ry = body_hand_xy("right", bt, 2.35 * sc, (1.15 if right_over else -0.85) * sc)
            lx, ly = body_hand_xy("left", bt, -2.35 * sc, (-0.85 if right_over else 1.15) * sc)
            add_note("right", bt, rx, ry, is_stream=is_stream, musical_score=score)
            add_note("left", bt, lx, ly, is_stream=is_stream, musical_score=score)
            return
        y_hi = float(np.clip(by * 0.35 + 0.72, 0.35, 1.25))
        y_lo = float(np.clip(y_hi - 2.45, -2.30, -1.35))
        if right_over:
            add_note("right", bt, cx - spread * sc, y_hi, is_stream=is_stream, musical_score=score)
            add_note("left", bt, cx + spread * sc, y_lo, is_stream=is_stream, musical_score=score)
        else:
            add_note("right", bt, cx - spread * sc, y_lo, is_stream=is_stream, musical_score=score)
            add_note("left", bt, cx + spread * sc, y_hi, is_stream=is_stream, musical_score=score)

    # -------------------------------------------------------------------------
    # [A] 緑 (single = One-Hand Special) 5種：すべて滑らかな円弧・8の字・スパイラル（急反転ゼロ！）
    # -------------------------------------------------------------------------
    def place_green_figure8_rail(b0: int, dur_u: int = 4, start_left: bool = True, is_hot: bool = False) -> None:
        s = -1.0 if start_left else 1.0
        dur_r = (1.25 if (is_mid_bpm and lvl == 4) else 2.5) if (lvl == 1 or not is_hot) else (1.5 if lvl == 2 else (1.25 if lvl == 3 else 0.75))
        ctrl = [
            [s * 3.95 * sc, 1.55 * sc, tb(b0, 0.0)],
            [s * 2.85 * sc, -2.05 * sc, tb(b0, dur_r * 0.25)],
            [0.0, -0.5 * sc, tb(b0, dur_r * 0.5)],
            [-s * 3.15 * sc, 1.65 * sc, tb(b0, dur_r * 0.75)],
            [-s * 3.95 * sc, -1.95 * sc, tb(b0, dur_r)],
        ]
        add_note("single", tb(b0, 0.0), ctrl[0][0], ctrl[0][1], ctrl[1:], musical_score=0.95)
        if dur_u >= 4:
            u_pts = _spec_tail_u(is_hot)
            if is_hot and lvl >= 3:
                protected_stream_ranges.append((tb(b0, u_pts[0]), tb(b0, 3.85)))
            base_ang = math.atan2(-1.75, -s * 3.55)
            for idx_p, u in enumerate(u_pts):
                bt_p = tb(b0, u)
                bx_p, by_p, _ = body_state(bt_p)
                ang = base_ang + (idx_p + 1) * 0.72 * (-s)
                hx = bx_p * 0.40 + 3.45 * sc * math.cos(ang)
                hy = by_p * 0.55 + 1.58 * sc * math.sin(ang)
                add_note("single", bt_p, hx, hy, is_stream=(is_hot and lvl >= 3), musical_score=0.88)

    def place_green_vocal_ribbon(b0: int, dur_u: int = 4, start_left: bool = True, is_hot: bool = False) -> None:
        """[G2] ボーカルに寄り添う滑らかな片手リボン大弧チェーン＋締めカーブレール"""
        s = -1.0 if start_left else 1.0
        chain_u = max(1, dur_u - 1) if dur_u >= 4 else dur_u
        if lvl >= 3 and is_hot:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(chain_u))))
        pts_t: list[float] = []
        for du in range(chain_u):
            for us in _safe_subs(du, chain_u, is_hot, accent_hard=True):
                pts_t.append(tb(b0, du + us))
        n_pts = max(1, len(pts_t))
        last_ang = 0.0
        for idx_p, bt in enumerate(pts_t):
            # 1周〜1.5周の滑らかな楕円軌道（連続角 35°〜65°で急反転 0%）
            ang = (-math.pi * 0.75 if start_left else -math.pi * 0.25) + s * (2.0 * math.pi * 1.15 * idx_p / max(1, n_pts))
            last_ang = ang
            bx, by, _ = body_state(bt)
            se = event_at(bt)
            ax = bx * 0.50 + 3.15 * sc * math.cos(ang)
            ay = by * 0.60 + 1.58 * sc * math.sin(ang) + 0.25 * se["pitch"]
            add_note("single", bt, ax, ay, is_stream=(lvl >= 3 and is_hot), musical_score=max(0.65, se["str"]))
        if dur_u >= 4:
            a0 = last_ang + s * 0.65
            a1 = a0 + s * 0.85
            a2 = a1 + s * 0.85
            r_end_u = 3.30 if (is_hot and (lvl == 4 or (lvl == 3 and is_low_bpm))) else 3.70
            add_note(
                "single",
                tb(b0, 3.0),
                3.0 * sc * math.cos(a0),
                -0.25 + 2.0 * sc * math.sin(a0),
                [
                    [3.0 * sc * math.cos(a1), -0.25 + 2.0 * sc * math.sin(a1), tb(b0, 3.0 + (r_end_u - 3.0) * 0.5)],
                    [3.0 * sc * math.cos(a2), -0.25 + 2.0 * sc * math.sin(a2), tb(b0, r_end_u)],
                ],
                musical_score=0.92,
            )
            if is_hot and lvl == 4:
                add_note("single", tb(b0, 3.50), 3.35 * sc * math.cos(a2 + s * 0.55), -0.20 + 1.65 * sc * math.sin(a2 + s * 0.55), is_stream=True, musical_score=0.95)
                add_note("single", tb(b0, 3.75), 3.35 * sc * math.cos(a2 + s * 1.10), -0.20 + 1.65 * sc * math.sin(a2 + s * 1.10), is_stream=True, musical_score=0.96)
            elif is_hot and lvl == 3 and is_low_bpm:
                add_note("single", tb(b0, 3.75), 3.35 * sc * math.cos(a2 + s * 0.7), -0.20 + 1.65 * sc * math.sin(a2 + s * 0.7), is_stream=True, musical_score=0.94)

    def place_green_orbit_pentagon(b0: int, dur_u: int = 4, clockwise: bool = True, is_hot: bool = True) -> None:
        """[G3] 片手滑らか五角形/六角形オービット（外角 60〜72° で幾何学感と曲線フローを両立！）"""
        d = -1.0 if clockwise else 1.0
        n_sides = 6
        verts = [(3.45 * sc * math.cos(2.0 * math.pi * k / n_sides * d), 1.58 * sc * math.sin(2.0 * math.pi * k / n_sides * d)) for k in range(n_sides)]
        v_i = 0
        if lvl >= 3 and is_hot:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, 3.0)))
        for du in range(min(dur_u, 3)):
            for us in _safe_subs(du, 3, is_hot):
                bt = tb(b0, du + us)
                bx_v, by_v, _ = body_state(bt)
                vx, vy = verts[v_i % n_sides]
                add_note("single", bt, bx_v * 0.40 + vx, by_v * 0.55 + vy, is_stream=(lvl >= 3 and is_hot), musical_score=max(0.65, event_score_at(bt)))
                v_i += 1
        if dur_u >= 4:
            x0, y0 = verts[v_i % n_sides]
            x1, y1 = verts[(v_i + 1) % n_sides]
            x2, y2 = verts[(v_i + 2) % n_sides]
            r_end_u = 3.30 if (is_hot and (lvl == 4 or (lvl == 3 and is_low_bpm))) else 3.70
            add_note("single", tb(b0, 3.0), x0, y0, [[x1, y1, tb(b0, 3.0 + (r_end_u - 3.0) * 0.5)], [x2, y2, tb(b0, r_end_u)]], musical_score=0.92)
            if is_hot and lvl == 4:
                x3, y3 = verts[(v_i + 3) % n_sides]
                x4, y4 = verts[(v_i + 4) % n_sides]
                add_note("single", tb(b0, 3.50), x3, y3, is_stream=True, musical_score=0.95)
                add_note("single", tb(b0, 3.75), x4, y4, is_stream=True, musical_score=0.96)
            elif is_hot and lvl == 3 and is_low_bpm:
                x3, y3 = verts[(v_i + 3) % n_sides]
                add_note("single", tb(b0, 3.75), x3, y3, is_stream=True, musical_score=0.96)

    def place_green_helix_spiral_rail(b0: int, dur_u: int = 4, direction: int = 1, is_hot: bool = True) -> None:
        dur_r = (1.25 if (is_mid_bpm and lvl == 4) else 2.5) if (lvl == 1 or not is_hot) else (1.5 if lvl == 2 else (1.25 if lvl == 3 else 0.75))
        n_nodes = 6 if (lvl <= 2 or not is_hot) else 5
        z_arr = np.linspace(tb(b0, 0.0), tb(b0, dur_r), n_nodes)
        x_axis = np.linspace(-2.0 * direction * sc, 2.0 * direction * sc, n_nodes)
        y_axis = np.full(n_nodes, -0.70 * sc)
        base = np.column_stack([x_axis, y_axis, z_arr])
        sp_nodes = smh_pat.add_spiral(base, fidelity=float(n_nodes - 1), radius=1.35 * sc, start_angle=180.0, direction=direction)
        rail_pts = [[float(r[0]), float(r[1]), float(r[2])] for r in sp_nodes[1:]]
        add_note("single", float(sp_nodes[0, 2]), float(sp_nodes[0, 0]), float(sp_nodes[0, 1]), rail_pts, musical_score=0.95)
        if dur_u >= 4:
            u_seq = _spec_tail_u(is_hot)
            if is_hot and lvl >= 3:
                protected_stream_ranges.append((tb(b0, u_seq[0]), tb(b0, 3.85)))
            end_x, end_y = float(sp_nodes[-1, 0]), float(sp_nodes[-1, 1])
            base_ang = math.atan2(end_y + 0.25, end_x)
            for idx_p, u in enumerate(u_seq):
                bt_p = tb(b0, u)
                bx_p, by_p, _ = body_state(bt_p)
                ang = base_ang + (idx_p + 1) * 0.65 * direction
                add_note("single", bt_p, bx_p * 0.40 + 3.35 * sc * math.cos(ang), by_p * 0.55 + 1.58 * sc * math.sin(ang), is_stream=(is_hot and lvl >= 3), musical_score=0.90)

    def place_green_s_wave_accent(b0: int, dur_u: int = 4, start_right: bool = True, is_hot: bool = True) -> None:
        s = 1.0 if start_right else -1.0
        dur_r = (1.25 if (is_mid_bpm and lvl == 4) else 2.5) if not is_hot else (1.5 if lvl <= 2 else (1.25 if lvl == 3 else 0.75))
        add_note(
            "single",
            tb(b0, 0.0),
            s * 3.25 * sc,
            2.05 * sc,
            [
                [s * 2.3 * sc, -1.6 * sc, tb(b0, dur_r * 0.35)],
                [-s * 1.4 * sc, -0.35 * sc, tb(b0, dur_r * 0.7)],
                [-s * 3.25 * sc, -1.9 * sc, tb(b0, dur_r)],
            ],
            musical_score=0.95,
        )
        if dur_u >= 4:
            u_list = _spec_tail_u(is_hot)
            if is_hot and lvl >= 3:
                protected_stream_ranges.append((tb(b0, u_list[0]), tb(b0, 3.85)))
            base_ang = math.atan2(-1.9, -s * 3.25)
            for i_u, u in enumerate(u_list):
                bt_p = tb(b0, u)
                bx_p, by_p, _ = body_state(bt_p)
                ang = base_ang + (i_u + 1) * 0.64 * s
                hx = bx_p * 0.40 + 3.40 * sc * math.cos(ang)
                hy = by_p * 0.55 + 1.58 * sc * math.sin(ang)
                add_note("single", bt_p, hx, hy, is_stream=(lvl >= 3 and is_hot), musical_score=max(0.7, event_score_at(bt_p)))

    # -------------------------------------------------------------------------
    # [B] 黄色 (both = Two-Hand Special) 5種：体幹ごと大きく振る滑らか大弧＆インフィニティ（ど真ん中1点ゼロ！）
    # -------------------------------------------------------------------------
    def place_yellow_rainbow_arc_rail(b0: int, dur_u: int = 4, left_to_right: bool = True, is_hot: bool = True) -> None:
        s = -1.0 if left_to_right else 1.0
        dur_r = (1.25 if (is_mid_bpm and lvl == 4) else 2.5) if not is_hot else (1.5 if lvl <= 2 else (1.25 if lvl == 3 else 0.75))
        add_note(
            "both",
            tb(b0, 0.0),
            s * 3.85 * sc,
            1.85 * sc,
            [[0.0, -2.25 * sc, tb(b0, dur_r * 0.5)], [-s * 3.85 * sc, 1.95 * sc, tb(b0, dur_r)]],
            musical_score=1.0,
        )
        if dur_u >= 4:
            u_seq = _spec_tail_u(is_hot)
            if is_hot and lvl >= 3:
                protected_stream_ranges.append((tb(b0, u_seq[0]), tb(b0, 3.85)))
            # レール終端 (-s*3.35, +1.85) から下弧〜反対側へ大円運動（急反転 0%）
            base_ang = math.atan2(1.85, -s * 3.35)
            for i_u, u in enumerate(u_seq):
                bt_p = tb(b0, u)
                bx_p, by_p, _ = body_state(bt_p)
                ang = base_ang + (i_u + 1) * 0.68 * s
                add_note("both", bt_p, bx_p * 0.42 + 3.45 * sc * math.cos(ang), by_p * 0.55 + 1.58 * sc * math.sin(ang), is_stream=(lvl >= 3 and is_hot), musical_score=0.92)

    def place_yellow_infinity_rail(b0: int, dur_u: int = 4, start_left: bool = True, is_finale: bool = False, is_hot: bool = True) -> None:
        s = -1.0 if start_left else 1.0
        dur_r = 3.0 if (is_finale or lvl == 1 or not is_hot) else (1.5 if lvl == 2 else (1.25 if lvl == 3 else 0.75))
        add_note(
            "both",
            tb(b0, 0.0),
            s * 3.25 * sc,
            1.2 * sc,
            [
                [s * 2.2 * sc, -2.1 * sc, tb(b0, dur_r * 0.25)],
                [0.0, -0.5 * sc, tb(b0, dur_r * 0.5)],
                [-s * 2.6 * sc, 1.35 * sc, tb(b0, dur_r * 0.75)],
                [-s * 3.2 * sc, -1.8 * sc, tb(b0, dur_r)],
            ],
            musical_score=1.0,
        )
        if dur_u >= 4 and not is_finale and is_hot and dur_r <= 2.0:
            u_seq = _spec_tail_u(True)
            if lvl >= 3:
                protected_stream_ranges.append((tb(b0, u_seq[0]), tb(b0, 3.85)))
            base_ang = math.atan2(-1.8, -s * 3.2)
            for i_u, u in enumerate(u_seq):
                bt_p = tb(b0, u)
                bx_p, by_p, _ = body_state(bt_p)
                ang = base_ang + (i_u + 1) * 0.68 * (-s)
                add_note("both", bt_p, bx_p * 0.42 + 3.40 * sc * math.cos(ang), by_p * 0.55 + 1.58 * sc * math.sin(ang), is_stream=(lvl >= 3), musical_score=0.92)

    def place_yellow_great_arc_chain(b0: int, dur_u: int = 4, clockwise: bool = True, is_hot: bool = True) -> None:
        """[Y3] 両手巨大オービット連続スイング＋締めスウィープレール（体幹ごと大きく円を描く爽快スペシャル！）"""
        d = -1.0 if clockwise else 1.0
        chain_u = max(1, dur_u - 1) if dur_u >= 4 else dur_u
        if lvl >= 3 and is_hot:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(chain_u))))
        pts_t: list[float] = []
        for du in range(chain_u):
            subs_y = ([0.0, 0.25, 0.5, 0.75] if (lvl == 4 and is_hot) else [0.0, 0.5]) if is_mid_bpm else _safe_subs(du, chain_u, is_hot)
            for us in subs_y:
                pts_t.append(tb(b0, du + us))
        n_pts = max(1, len(pts_t))
        last_ang = math.pi * 0.25
        for idx, bt in enumerate(pts_t):
            ang = math.pi * 0.25 + d * (2.0 * math.pi * 1.25 * idx / max(1, n_pts))
            last_ang = ang
            bx, by, _ = body_state(bt)
            sx = bx * 0.45 + 3.45 * sc * math.cos(ang)
            sy = by * 0.58 + 1.60 * sc * math.sin(ang)
            add_note("both", bt, sx, sy, is_stream=(lvl >= 3 and is_hot), musical_score=max(0.75, event_score_at(bt)))
        if dur_u >= 4:
            a0 = last_ang + d * 0.65
            a1 = a0 + d * 0.80
            a2 = a1 + d * 0.80
            r_end_u = 3.30 if (is_hot and lvl >= 3) else 3.70
            add_note(
                "both",
                tb(b0, 3.0),
                3.25 * sc * math.cos(a0),
                -0.20 + 2.2 * sc * math.sin(a0),
                [
                    [3.25 * sc * math.cos(a1), -0.20 + 2.2 * sc * math.sin(a1), tb(b0, 3.0 + (r_end_u - 3.0) * 0.5)],
                    [3.25 * sc * math.cos(a2), -0.20 + 2.2 * sc * math.sin(a2), tb(b0, r_end_u)],
                ],
                musical_score=0.95,
            )
            if is_hot and lvl == 4:
                add_note("both", tb(b0, 3.50), 3.45 * sc * math.cos(a2 + d * 0.55), -0.20 + 1.65 * sc * math.sin(a2 + d * 0.55), is_stream=True, musical_score=0.97)
                add_note("both", tb(b0, 3.75), 3.45 * sc * math.cos(a2 + d * 1.10), -0.20 + 1.65 * sc * math.sin(a2 + d * 1.10), is_stream=True, musical_score=0.98)
            elif is_hot and lvl == 3:
                add_note("both", tb(b0, 3.75), 3.45 * sc * math.cos(a2 + d * 0.7), -0.20 + 1.65 * sc * math.sin(a2 + d * 0.7), is_stream=True, musical_score=0.98)

    def place_yellow_orbit_box(b0: int, dur_u: int = 4, clockwise: bool = False, is_hot: bool = True) -> None:
        """[Y4] 両手六角スウェイステップ＋締め大スイングレール（外角60°で完全滑らか！）"""
        d = -1.0 if clockwise else 1.0
        n_s = 6
        pts = [(3.45 * sc * math.cos(2.0 * math.pi * k / n_s * d + 0.3), 1.60 * sc * math.sin(2.0 * math.pi * k / n_s * d + 0.3)) for k in range(n_s)]
        if lvl >= 3 and is_hot:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, 3.0)))
        idx = 0
        for du in range(min(dur_u, 3)):
            subs_y = ([0.0, 0.25, 0.5, 0.75] if (lvl == 4 and is_hot) else [0.0, 0.5]) if is_mid_bpm else _safe_subs(du, 3, is_hot)
            for us in subs_y:
                bt = tb(b0, du + us)
                bx_y, by_y, _ = body_state(bt)
                px, py = pts[idx % n_s]
                add_note("both", bt, bx_y * 0.42 + px, by_y * 0.55 + py, is_stream=(lvl >= 3 and is_hot), musical_score=max(0.75, event_score_at(bt)))
                idx += 1
        if dur_u >= 4:
            x0, y0 = pts[idx % n_s]
            x1, y1 = pts[(idx + 1) % n_s]
            x2, y2 = pts[(idx + 2) % n_s]
            r_end_u = 3.30 if (is_hot and lvl >= 3) else 3.70
            add_note("both", tb(b0, 3.0), x0, y0, [[x1, y1, tb(b0, 3.0 + (r_end_u - 3.0) * 0.5)], [x2, y2, tb(b0, r_end_u)]], musical_score=0.95)
            if is_hot and lvl == 4:
                x3, y3 = pts[(idx + 3) % n_s]
                x4, y4 = pts[(idx + 4) % n_s]
                add_note("both", tb(b0, 3.50), x3, y3, is_stream=True, musical_score=0.97)
                add_note("both", tb(b0, 3.75), x4, y4, is_stream=True, musical_score=0.98)
            elif is_hot and lvl == 3:
                x3, y3 = pts[(idx + 3) % n_s]
                add_note("both", tb(b0, 3.75), x3, y3, is_stream=True, musical_score=0.98)

    def place_yellow_helix_vortex_rail(b0: int, dur_u: int = 4, direction: int = 1, is_hot: bool = True) -> None:
        dur_r = (1.25 if (is_mid_bpm and lvl == 4) else 2.5) if not is_hot else (1.5 if lvl <= 2 else (1.25 if lvl == 3 else 0.75))
        n_nodes = 5
        z_arr = np.linspace(tb(b0, 0.0), tb(b0, dur_r), n_nodes)
        x_axis = np.linspace(-1.8 * direction * sc, 1.8 * direction * sc, n_nodes)
        y_axis = np.full(n_nodes, -0.70 * sc)
        base = np.column_stack([x_axis, y_axis, z_arr])
        sp_nodes = smh_pat.add_spiral(base, fidelity=float(n_nodes - 1), radius=1.32 * sc, start_angle=0.0, direction=direction)
        rail_pts = [[float(r[0]), float(r[1]), float(r[2])] for r in sp_nodes[1:]]
        add_note("both", float(sp_nodes[0, 2]), float(sp_nodes[0, 0]), float(sp_nodes[0, 1]), rail_pts, musical_score=1.0)
        if dur_u >= 4:
            u_seq = _spec_tail_u(is_hot)
            if is_hot and lvl >= 3:
                protected_stream_ranges.append((tb(b0, u_seq[0]), tb(b0, 3.85)))
            end_x, end_y = float(sp_nodes[-1, 0]), float(sp_nodes[-1, 1])
            base_ang = math.atan2(end_y + 0.25, end_x)
            for i_u, u in enumerate(u_seq):
                bt_p = tb(b0, u)
                bx_p, by_p, _ = body_state(bt_p)
                ang = base_ang + (i_u + 1) * 0.65 * direction
                add_note("both", bt_p, bx_p * 0.42 + 3.40 * sc * math.cos(ang), by_p * 0.55 + 1.58 * sc * math.sin(ang), is_stream=(lvl >= 3 and is_hot), musical_score=0.92)

    # -------------------------------------------------------------------------
    # [C] 青・ピンク 全身ダンス・ボディファースト語彙 10種（急反転ゼロ・棒立ちゼロ！）
    # -------------------------------------------------------------------------
    def place_squat_dance_sequence(wb: float) -> None:
        """[D-Wall1] 壁一体型スクワット＆伸び上がり解放ダンス（大きな沈み込み→立ち上がり大弧＋重心シフト！）"""
        bxw, _, _ = body_state(wb)
        sx_w = float(np.clip(bxw * 0.65, -1.35, 1.35))
        rx0, ry0 = body_hand_xy("right", wb - 0.5 * blk_scale, 2.5 * sc, 1.1 * sc)
        lx0, ly0 = body_hand_xy("left", wb - 0.5 * blk_scale, -2.5 * sc, 1.1 * sc)
        add_note("right", wb - 0.5 * blk_scale, rx0, ry0, musical_score=0.9)
        add_note("left", wb - 0.5 * blk_scale, lx0, ly0, musical_score=0.9)
        add_note("right", wb, sx_w + 3.0 * sc, -1.85 * sc, [[sx_w + 3.4 * sc, -1.55 * sc, wb + 0.35 * blk_scale]], musical_score=0.95)
        add_note("left", wb, sx_w - 3.0 * sc, -1.85 * sc, [[sx_w - 3.4 * sc, -1.55 * sc, wb + 0.35 * blk_scale]], musical_score=0.95)
        if lvl >= 3:
            add_note("right", wb + 0.75 * blk_scale, sx_w + 3.45 * sc, 0.55 * sc, is_stream=True, musical_score=0.9)
            add_note("left", wb + 0.75 * blk_scale, sx_w - 3.45 * sc, 0.55 * sc, is_stream=True, musical_score=0.9)
        rx2, ry2 = body_hand_xy("right", wb + 1.25 * blk_scale, 2.75 * sc, 1.95 * sc)
        lx2, ly2 = body_hand_xy("left", wb + 1.25 * blk_scale, -2.75 * sc, 1.95 * sc)
        add_note("right", wb + 1.25 * blk_scale, rx2, ry2, musical_score=0.98)
        add_note("left", wb + 1.25 * blk_scale, lx2, ly2, musical_score=0.98)
        if lvl == 4 and is_mid_bpm:
            add_note("right", wb + 1.75 * blk_scale, sx_w + 3.45 * sc, 2.05 * sc, is_stream=True, musical_score=0.94)
            add_note("left", wb + 1.75 * blk_scale, sx_w - 3.45 * sc, 0.85 * sc, is_stream=True, musical_score=0.94)

    def place_side_dodge_dance(wtype: str, wb: float) -> None:
        """[D-Wall2] サイド・センター壁回避の踏み込みダンス（回避側へ大きくステップ＋反対手弧スイング！）"""
        wb_i = int(round(wb))
        side = wall_avoid_side.get(wb_i, 1.0 if wtype in ("wall_left", "angle_left", "center") else -1.0)
        hand = "right" if side > 0 else "left"
        other = "left" if hand == "right" else "right"
        # 回避側の手で大きく外弧レール（下から外を通って上へ伸び上がる！）
        add_note(
            hand,
            wb - 0.25 * blk_scale,
            side * 3.1 * sc,
            -1.75 * sc,
            [
                [side * 4.35 * sc, -0.35 * sc, wb + 0.35 * blk_scale],
                [side * 3.4 * sc, 2.35 * sc, wb + 1.0 * blk_scale],
            ],
            musical_score=0.95,
        )
        # 反対手も回避側へ体ごとひねり込んで滑らかな弧で追従！（棒立ち防止＋体幹回旋！）
        arc_pts = [
            (side * 1.35 * sc, -1.55 * sc),
            (side * 2.15 * sc, -0.45 * sc),
            (side * 2.35 * sc, 0.95 * sc),
            (side * 1.45 * sc, 2.05 * sc),
        ]
        u_steps = [0.25, 0.75] if lvl == 2 else ([0.0, 0.375, 0.75, 1.125] if lvl >= 3 else [0.5])
        for idx_s, du_s in enumerate(u_steps):
            ox, oy = arc_pts[idx_s % len(arc_pts)]
            add_note(other, wb + du_s * blk_scale, ox, oy, is_stream=(lvl >= 3), musical_score=0.88)

    def place_drum_fill_arc_stream(b0: float, lead_hand: str, rising: bool = True, cross_end: bool = False) -> None:
        """[D1] ドラムフィル＆サビ突入の滑らか両手交互カーブ・ストリーム（各手常に一方向弧＝急反転0%！）"""
        n_hits = int(prof["fill_burst_notes"])
        step_u = fast_du if lvl >= 3 else 0.25
        step_b = step_u * blk_scale
        dur_b = (n_hits - 1) * step_b
        protected_stream_ranges.append((b0 - 0.12, b0 + dur_b + 0.20))

        s = 1.0 if lead_hand == "right" else -1.0
        other = "left" if lead_hand == "right" else "right"

        if lvl >= 3 or (lvl == 2 and is_mid_bpm):
            # 両手交互で下→外→上（または上→外→下）へ滑らかに駆け上がる立体アーク！
            # 同手間隔は 2*step_b (>= 167〜234ms) で同手重複ゼロ＆各手一方向弧＝急反転ゼロ！
            for i in range(n_hits):
                bt = b0 + i * step_b
                u = i / max(1, n_hits - 1)
                prog = u if rising else (1.0 - u)
                h = lead_hand if (i % 2 == 0) else other
                sh = 1.0 if h == "right" else -1.0
                if cross_end and i == n_hits - 1 and prof["allow_cross"] and lvl >= 3:
                    _safe_cross_pair(bt, right_over=(s > 0), is_stream=True)
                    continue
                bx, _, _ = body_state(bt)
                x = bx * 0.65 + sh * (1.75 + 2.45 * math.sin(math.pi * prog)) * sc
                y = (-2.15 + 4.75 * prog) * sc
                add_note(h, bt, x, y, is_stream=True, musical_score=1.0)
            # 締め解放ダブル（弧の終端の先へ自然に開く！）
            end_bt = b0 + (n_hits + 1) * step_b
            if end_bt <= end_beat:
                rx, ry = body_hand_xy("right", end_bt, 2.75 * sc, (1.95 if rising else -1.55) * sc)
                lx, ly = body_hand_xy("left", end_bt, -2.75 * sc, (1.95 if rising else -1.55) * sc)
                add_note("right", end_bt, rx, ry, is_stream=True, musical_score=1.0)
                add_note("left", end_bt, lx, ly, is_stream=True, musical_score=1.0)
        else:
            # Normal / Hard(非中BPM): 片手スプライン大弧バースト（外弧を描いて駆け上がる）
            ctrl = (
                [(s * 1.65 * sc, -2.15 * sc, b0), (s * 4.35 * sc, 0.25 * sc, b0 + dur_b * 0.5), (s * 2.2 * sc, 2.65 * sc, b0 + dur_b)]
                if rising
                else [(s * 2.2 * sc, 2.65 * sc, b0), (s * 4.35 * sc, 0.25 * sc, b0 + dur_b * 0.5), (s * 1.65 * sc, -2.15 * sc, b0 + dur_b)]
            )
            arr = np.array(ctrl, dtype=float)
            interp = smh_rails.interpolate_nodes(arr, mode="spline", interval=step_b)
            for row in interp:
                add_note(lead_hand, float(row[2]), float(row[0]), float(row[1]), is_stream=True, musical_score=1.0)

    def place_body_sway_orbit(b0: int, dur_u: int = 4, clockwise: bool = True, is_hot: bool = True, parallel: bool = True) -> None:
        """[D2] 全身スウェイ・ダンスオービット（実時間ナイキスト角速度×横広縦安全楕円で急折り返し・上下振動0%！）"""
        d = -1.0 if clockwise else 1.0
        if lvl >= 3 and is_hot:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(dur_u))))

        omega_s = _omega_sec(is_hot)

        if is_mid_bpm:
            sched = _mid_bpm_schedule(dur_u, is_hot)
            for u_rel, mode in sched:
                bt = tb(b0, u_rel)
                if lvl == 4 and mode == "both" and ((is_hot and (abs(u_rel - 1.0) < 0.05 or abs(u_rel - 2.0) < 0.05 or abs(u_rel - 3.0) < 0.05)) or (not is_hot and abs(u_rel - 2.0) < 0.05)) and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=(clockwise if int(round(u_rel)) % 2 == 1 else not clockwise), spread=2.25, is_stream=True)
                    continue
                if lvl == 3 and is_hot and mode == "both" and abs(u_rel - 2.0) < 0.05 and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=clockwise, spread=2.25, is_stream=True)
                    continue
                ang = (bt * spb) * omega_s * d
                (rx, ry), (lx, ly) = _adaptive_orbit_xy(bt, ang, parallel=parallel, sep_base=1.55 if is_hot else 1.45)
                if mode == "both":
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3 and is_hot), musical_score=0.92)
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.92)
                elif mode == "right":
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3 and is_hot), musical_score=0.90)
                else:
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.90)
            return

        blk_p = int(round(b0 / blk_beats)) % 2
        use_tail_stream = is_hot and dur_u >= 4 and ((lvl == 4 and blk_p == 0) or (lvl == 3))
        main_dur_u = 3 if use_tail_stream else dur_u
        times_u: list[float] = []
        for du in range(main_dur_u):
            subs_here = _safe_subs(du, dur_u, is_hot, accent_hard=True)
            if use_tail_stream and du == 2:
                subs_here = [u_s for u_s in subs_here if u_s <= 0.5]
            elif (not use_tail_stream) and lvl == 4 and is_hot and du == dur_u - 1:
                subs_here = [0.0, 0.25, 0.5, 0.75]
            for us in subs_here:
                times_u.append(du + us)

        for idx, u_rel in enumerate(times_u):
            bt = tb(b0, u_rel)
            if lvl == 4 and is_hot and abs(u_rel - 1.0) < 0.05 and prof["allow_cross"]:
                _safe_cross_pair(bt, right_over=clockwise, spread=2.25, is_stream=True)
                continue
            if lvl == 3 and is_hot and abs(u_rel - 2.0) < 0.05 and prof["allow_cross"]:
                _safe_cross_pair(bt, right_over=clockwise, spread=2.25, is_stream=True)
                continue
            ang = (bt * spb) * omega_s * d
            (rx, ry), (lx, ly) = _adaptive_orbit_xy(bt, ang, parallel=parallel, sep_base=1.55 if is_hot else 1.45)

            u_frac = round((u_rel % 1.0) * 4.0) / 4.0
            both_hands = (
                lvl == 4
                or (lvl == 3 and (u_frac in (0.0, 0.5) or (is_hot and (is_low_bpm or int(u_rel) % 2 == 0))))
                or (lvl == 2 and (u_frac == 0.0 or (is_hot and (u_frac == 0.5 or (is_low_bpm and u_frac == 0.75 and int(u_rel) == 0)))))
                or (lvl == 1 and is_hot and (u_frac == 0.0 or (is_low_bpm and u_frac == 0.5 and int(u_rel) % 2 == 0)))
            )
            if both_hands:
                add_note("right", bt, rx, ry, is_stream=(lvl >= 3 and is_hot), musical_score=0.90)
                add_note("left", bt, lx, ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.90)
            else:
                h = "right" if (idx % 2 == 0) else "left"
                add_note(h, bt, rx if h == "right" else lx, ry if h == "right" else ly, musical_score=0.80)

        if use_tail_stream:
            # 2.5u両手打撃の直後(167ms空けて2.75uから!)に純粋な7連L-R-L-R交互ラン → 3.75uに両手フィニッシュダブル(両手とも>=167msで100%成立！)
            run_us = (2.75, 2.875, 3.0, 3.125, 3.25, 3.375, 3.5)
            for k_r, u_r in enumerate(run_us):
                bt_r = tb(b0, u_r)
                h_r = "left" if (k_r % 2 == 0 and lvl == 4) else ("right" if k_r % 2 == 0 else "left")
                if lvl == 4 and k_r % 2 == 1:
                    h_r = "right"
                ang_r = (bt_r * spb) * omega_s * d
                (rx_r, ry_r), (lx_r, ly_r) = _adaptive_orbit_xy(bt_r, ang_r, parallel=parallel, sep_base=1.55)
                add_note(h_r, bt_r, rx_r if h_r == "right" else lx_r, ry_r if h_r == "right" else ly_r, is_stream=True, musical_score=0.95)
            bt_f = tb(b0, 3.75)
            ang_f = (bt_f * spb) * omega_s * d
            (rx_f, ry_f), (lx_f, ly_f) = _adaptive_orbit_xy(bt_f, ang_f, parallel=parallel, sep_base=1.60)
            add_note("right", bt_f, rx_f, ry_f, is_stream=True, musical_score=0.98)
            add_note("left", bt_f, lx_f, ly_f, is_stream=True, musical_score=0.98)

    def place_torso_twist_sweep(b0: int, dur_u: int = 4, start_left: bool = True, is_hot: bool = True, with_rail_half: bool = False) -> None:
        """[D3] 体幹ひねり・ステップ＆スウィープ（実時間ナイキスト角速度＋横広大弧＋サビ高速交互ラン！）"""
        s = -1.0 if start_left else 1.0
        if lvl >= 3 and is_hot:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(dur_u))))
        omega_s = _omega_sec(is_hot)

        def _twist_pose_ang(ang: float, bt: float) -> tuple[tuple[float, float], tuple[float, float]]:
            return _adaptive_orbit_xy(bt, ang, parallel=True, sep_base=1.50, diag_tilt=0.35 * sc)

        first_u = 2 if (with_rail_half and dur_u >= 4) else dur_u
        last_ang = (tb(b0, float(first_u)) * spb) * omega_s * (-s)
        if is_mid_bpm:
            sched = _mid_bpm_schedule(first_u, is_hot)
            for u_rel, mode in sched:
                bt = tb(b0, u_rel)
                if lvl == 4 and is_hot and not with_rail_half and mode == "both" and (abs(u_rel - 1.0) < 0.05 or abs(u_rel - 2.0) < 0.05 or abs(u_rel - 3.0) < 0.05) and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=(start_left if int(round(u_rel)) % 2 == 1 else not start_left), spread=2.25, is_stream=True)
                    continue
                if lvl == 3 and is_hot and not with_rail_half and mode == "both" and abs(u_rel - 2.0) < 0.05 and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=start_left, spread=2.25, is_stream=True)
                    continue
                ang = (bt * spb) * omega_s * (-s)
                last_ang = ang
                (rx, ry), (lx, ly) = _twist_pose_ang(ang, bt)
                if mode == "both":
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3 and is_hot), musical_score=0.92)
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.92)
                elif mode == "right":
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3 and is_hot), musical_score=0.88)
                else:
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.88)
        else:
            blk_p = int(round(b0 / blk_beats)) % 2
            use_tail_stream = (not with_rail_half) and dur_u >= 4 and is_hot and ((lvl == 4 and blk_p == 0) or (lvl == 3))
            main_u = 3 if use_tail_stream else first_u
            times_u: list[float] = []
            for du in range(main_u):
                subs_h = _safe_subs(du, first_u, is_hot, accent_hard=True)
                if use_tail_stream and du == 2:
                    subs_h = [u_s for u_s in subs_h if u_s <= 0.5]
                elif (not use_tail_stream) and lvl == 4 and is_hot and du == first_u - 1:
                    subs_h = [0.0, 0.25, 0.5, 0.75]
                for us in subs_h:
                    times_u.append(du + us)
            for idx, u_rel in enumerate(times_u):
                bt = tb(b0, u_rel)
                if lvl >= 3 and is_hot and not with_rail_half and abs(u_rel - 1.5) < 0.05 and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=start_left, spread=2.25, is_stream=True)
                    continue
                ang = (bt * spb) * omega_s * (-s)
                last_ang = ang
                (rx, ry), (lx, ly) = _twist_pose_ang(ang, bt)
                u_frac = round((u_rel % 1.0) * 4.0) / 4.0
                if (lvl == 1 and u_frac != 0.0) or (lvl == 3 and (not is_low_bpm) and blk_p == 1 and u_frac == 0.25 and int(u_rel) % 2 == 1):
                    h = "right" if idx % 2 == 0 else "left"
                    add_note(h, bt, rx if h == "right" else lx, ry if h == "right" else ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.84)
                else:
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3 and is_hot), musical_score=0.90)
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3 and is_hot), musical_score=0.90)
            if use_tail_stream:
                run_us = (2.75, 2.875, 3.0, 3.125, 3.25, 3.375, 3.5)
                for k_r, u_r in enumerate(run_us):
                    bt_r = tb(b0, u_r)
                    h_r = "left" if (k_r % 2 == 0 and lvl == 4) else ("right" if k_r % 2 == 0 else "left")
                    if lvl == 4 and k_r % 2 == 1:
                        h_r = "right"
                    ang_r = (bt_r * spb) * omega_s * (-s)
                    (rx_r, ry_r), (lx_r, ly_r) = _twist_pose_ang(ang_r, bt_r)
                    add_note(h_r, bt_r, rx_r if h_r == "right" else lx_r, ry_r if h_r == "right" else ly_r, is_stream=True, musical_score=0.95)
                bt_f = tb(b0, 3.75)
                ang_f = (bt_f * spb) * omega_s * (-s)
                (rx_f, ry_f), (lx_f, ly_f) = _twist_pose_ang(ang_f, bt_f)
                add_note("right", bt_f, rx_f, ry_f, is_stream=True, musical_score=0.98)
                add_note("left", bt_f, lx_f, ly_f, is_stream=True, musical_score=0.98)

        if with_rail_half and dur_u >= 4:
            a0 = last_ang - s * 0.85
            a1 = a0 - s * 1.10
            a2 = a1 - s * 1.10
            (rx0, ry0), (lx0, ly0) = _twist_pose_ang(a0, tb(b0, 2.0))
            (rx1, ry1), (lx1, ly1) = _twist_pose_ang(a1, tb(b0, 2.85))
            (rx2, ry2), (lx2, ly2) = _twist_pose_ang(a2, tb(b0, 3.65))
            add_note("right", tb(b0, 2.0), rx0, ry0, [[rx1, ry1, tb(b0, 2.85)], [rx2, ry2, tb(b0, 3.65)]], musical_score=0.94)
            add_note("left", tb(b0, 2.0), lx0, ly0, [[lx1, ly1, tb(b0, 2.85)], [lx2, ly2, tb(b0, 3.65)]], musical_score=0.94)

    def place_figure8_cross_flow(b0: int, dur_u: int = 4, right_over: bool = True, is_hot: bool = True) -> None:
        """[D4] 滑らか大楕円クロスオーバー（純粋円弧1.25〜1.75周で全転換角45°〜72°：急折り返し0%＆クロス＆p90V強化！）"""
        if lvl == 1:
            place_torso_twist_sweep(b0, dur_u, start_left=right_over, is_hot=is_hot, with_rail_half=True)
            return
        protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(dur_u))))

        sy = 1.0 if right_over else -1.0
        use_fast_tail = (not is_mid_bpm) and lvl == 4 and is_hot and dur_u >= 4
        max_u_loop = 2.75 if use_fast_tail else (dur_u - 0.25)
        if lvl == 4 and is_hot:
            u_grid = [i * 0.25 for i in range(int(dur_u * 4)) if i * 0.25 <= max_u_loop]
        elif (not is_mid_bpm) and lvl == 3 and is_hot:
            u_grid = [i * 0.25 for i in range(int(dur_u * 4)) if i * 0.25 <= max_u_loop] if is_low_bpm else [0.0, 0.5, 0.75, 1.0, 1.5, 1.75, 2.0, 2.5, 2.75, 3.0, 3.5]
        else:
            u_grid = [i * 0.5 for i in range(int(dur_u * 2)) if i * 0.5 <= max_u_loop]

        turns = (1.00 if lvl == 2 else (1.25 if lvl == 3 else 1.75)) if is_mid_bpm else (1.25 if lvl == 2 else (1.50 if lvl == 3 else 1.75))
        for idx_c, u_rel in enumerate(u_grid):
            bt = tb(b0, u_rel)
            bx, by, _ = body_state(bt)
            cx = float(np.clip(bx * 0.96, -2.15, 2.15))
            cy = float(np.clip(by * 0.96, -1.25, 1.20))
            theta = (u_rel / max(1.0, float(dur_u))) * (2.0 * math.pi * turns)
            rx = cx + 0.55 * sc + 3.25 * sc * math.cos(theta)
            ry = cy + sy * 1.90 * sc * math.sin(theta)
            lx = cx - 0.55 * sc - 3.25 * sc * math.cos(theta)
            ly = cy - sy * 1.90 * sc * math.sin(theta)
            if rx < lx - 0.3 and abs(ry - ly) < 2.25:
                mid_y = 0.5 * (ry + ly)
                ry = mid_y + sy * 1.18
                ly = mid_y - sy * 1.18

            is_off_q = abs((u_rel * 4.0) % 2.0 - 1.0) < 0.05
            if is_off_q and ((lvl == 3 and not (is_low_bpm and idx_c % 2 == 0)) or (is_mid_bpm and lvl == 4 and idx_c % 2 == 1)):
                h = "right" if (idx_c % 2 == 0) else "left"
                add_note(h, bt, rx if h == "right" else lx, ry if h == "right" else ly, is_stream=True, musical_score=0.92)
            else:
                add_note("right", bt, rx, ry, is_stream=(lvl >= 3), musical_score=0.94)
                add_note("left", bt, lx, ly, is_stream=(lvl >= 3), musical_score=0.94)

        if use_fast_tail:
            for k_t, u_t in enumerate((3.0, 3.125, 3.25, 3.375, 3.5)):
                bt_t = tb(b0, u_t)
                bx, by, _ = body_state(bt_t)
                cx = float(np.clip(bx * 0.96, -2.15, 2.15))
                cy = float(np.clip(by * 0.96, -1.25, 1.20))
                theta = (u_t / float(dur_u)) * (2.0 * math.pi * turns)
                h = "right" if k_t % 2 == 0 else "left"
                if h == "right":
                    add_note("right", bt_t, cx + 0.55 * sc + 3.25 * sc * math.cos(theta), cy + sy * 1.90 * sc * math.sin(theta), is_stream=True, musical_score=0.96)
                else:
                    add_note("left", bt_t, cx - 0.55 * sc - 3.25 * sc * math.cos(theta), cy - sy * 1.90 * sc * math.sin(theta), is_stream=True, musical_score=0.96)
            bt_f = tb(b0, 3.75)
            bx, by, _ = body_state(bt_f)
            cx = float(np.clip(bx * 0.96, -2.15, 2.15))
            cy = float(np.clip(by * 0.96, -1.25, 1.20))
            theta_f = (3.75 / float(dur_u)) * (2.0 * math.pi * turns)
            add_note("right", bt_f, cx + 0.55 * sc + 3.25 * sc * math.cos(theta_f), cy + sy * 1.90 * sc * math.sin(theta_f), is_stream=True, musical_score=0.98)
            add_note("left", bt_f, cx - 0.55 * sc - 3.25 * sc * math.cos(theta_f), cy - sy * 1.90 * sc * math.sin(theta_f), is_stream=True, musical_score=0.98)

    def place_weave_arc_stream(b0: int, dur_u: int = 4, start_right: bool = True, is_hot: bool = True) -> None:
        """[D5] 高速両手交互・大曲線ウィーブストリーム（Master/Expertの華！各手一方向円弧で超滑らか！）"""
        if lvl == 1:
            place_body_sway_orbit(b0, dur_u, clockwise=start_right, is_hot=is_hot, parallel=True)
            return
        if lvl == 2:
            place_torso_twist_sweep(b0, dur_u, start_left=not start_right, is_hot=is_hot, with_rail_half=False)
            return

        step_u = fast_du if (lvl == 4 or is_hot) else 0.25
        n_steps = min(
            (8 if is_mid_bpm else (16 if is_hot else 12)) if lvl == 4 else (9 if is_hot else 7),
            int(round((dur_u - 0.5) / step_u)),
        )
        protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(dur_u))))

        # 冒頭ワイド解放ダブル（重心シフト付き！）
        rx0, ry0 = body_hand_xy("right", tb(b0, 0.0), 2.75 * sc, 1.85 * sc)
        lx0, ly0 = body_hand_xy("left", tb(b0, 0.0), -2.75 * sc, 0.35 * sc)
        add_note("right", tb(b0, 0.0), rx0, ry0, is_stream=True, musical_score=1.0)
        add_note("left", tb(b0, 0.0), lx0, ly0, is_stream=True, musical_score=1.0)

        # 両手交互（R-L-R-L）で大きな円弧を回る！
        # 高BPM(180)は step_u=0.125 (=83ms<=155ms) かつ同手 167ms >= 132ms で超快適本物ストリーム！
        r_idx, l_idx = 1, 1
        for i in range(1, n_steps):
            u = i * step_u
            if u >= dur_u - 0.45:
                break
            bt = tb(b0, u)
            if is_mid_bpm and lvl == 4 and is_hot and abs(u - 1.5) < 0.05 and prof["allow_cross"]:
                _safe_cross_pair(bt, right_over=start_right, spread=2.25, is_stream=True)
                continue
            bx, by, _ = body_state(bt)
            cx_w = float(np.clip(bx * 0.98, -2.15, 2.15))
            cy_w = float(np.clip(by * 0.98, -1.35, 1.25))
            h = "right" if ((i % 2 == 0) == start_right) else "left"
            if h == "right":
                ang = 0.35 - r_idx * 0.92
                rx_c = float(np.clip(cx_w + 1.50 * sc, -1.9, 2.3))
                r_rad = min(2.45 * sc, max(1.65, 4.45 - abs(rx_c)))
                x = rx_c + r_rad * math.cos(ang)
                y = cy_w + 1.60 * sc * math.sin(ang)
                add_note("right", bt, x, y, is_stream=True, musical_score=0.92)
                # Master サビの強拍(0.5uごと)は全BPM帯で反対手も滑らかに同時差し込みして迫力とEPS/NPSを最大化！
                if lvl == 4 and is_hot and abs(u % 0.5) < 1e-3 and u >= 0.5:
                    lx_c = float(np.clip(cx_w - 1.50 * sc, -2.3, 1.9))
                    add_note("left", bt, lx_c - 2.10 * sc * math.cos(ang), cy_w - 1.55 * sc * math.sin(ang), is_stream=True, musical_score=0.95)
                r_idx += 1
            else:
                ang = math.pi - 0.35 + l_idx * 0.92
                lx_c = float(np.clip(cx_w - 1.50 * sc, -2.3, 1.9))
                l_rad = min(2.45 * sc, max(1.65, 4.45 - abs(lx_c)))
                x = lx_c + l_rad * math.cos(ang)
                y = cy_w + 1.60 * sc * math.sin(ang)
                add_note("left", bt, x, y, is_stream=True, musical_score=0.92)
                if lvl == 4 and is_hot and abs(u % 0.5) < 1e-3 and u >= 0.5:
                    rx_c = float(np.clip(cx_w + 1.50 * sc, -1.9, 2.3))
                    add_note("right", bt, rx_c - 2.10 * sc * math.cos(ang), cy_w - 1.55 * sc * math.sin(ang), is_stream=True, musical_score=0.95)
                l_idx += 1

        # 後半に余白があれば、同じ回転方向のまま滑らかな両手ステップへ接続
        last_u = n_steps * step_u
        fill_step = 0.5 if is_mid_bpm else 0.25
        u_fill = math.ceil((last_u if is_mid_bpm else last_u + 0.125) / fill_step) * fill_step
        f_idx = 0
        while u_fill <= dur_u - (0.75 if is_mid_bpm else (0.50 if lvl == 4 else 0.75)):
            bt = tb(b0, u_fill)
            bx, by, _ = body_state(bt)
            ang = (r_idx + f_idx) * 0.76
            if lvl == 4 or (lvl == 3 and abs(u_fill % 0.5) < 1e-3):
                add_note("right", bt, bx * 0.80 + 1.85 * sc + 2.25 * sc * math.cos(ang), by * 0.80 + 1.58 * sc * math.sin(ang), is_stream=True, musical_score=0.94)
                add_note("left", bt, bx * 0.80 - 1.85 * sc - 2.25 * sc * math.cos(ang), by * 0.80 - 1.58 * sc * math.sin(ang), is_stream=True, musical_score=0.94)
            else:
                h = "right" if f_idx % 2 == 0 else "left"
                sh = 1.0 if h == "right" else -1.0
                add_note(h, bt, bx * 0.80 + sh * (2.05 * sc + 2.05 * sc * math.cos(ang)), by * 0.80 + 1.58 * sc * math.sin(ang), is_stream=True, musical_score=0.88)
            u_fill += fill_step
            f_idx += 1

        # フィニッシュ：安全なクロス or ワイド伸び上がり解放（Master非中BPMは3.75uへ寄せてu_fillと非重複！）
        fin_u = (dur_u - 0.25) if (lvl == 4 and not is_mid_bpm) else (dur_u - 0.5)
        if fin_u > last_u - 0.05 and fin_u < dur_u:
            if lvl >= 3 and is_hot and prof["allow_cross"]:
                _safe_cross_pair(tb(b0, fin_u), right_over=start_right, is_stream=True)
            else:
                rxf, ryf = body_hand_xy("right", tb(b0, fin_u), 2.75 * sc, 1.95 * sc)
                lxf, lyf = body_hand_xy("left", tb(b0, fin_u), -2.75 * sc, 1.95 * sc)
                add_note("right", tb(b0, fin_u), rxf, ryf, is_stream=True, musical_score=0.98)
                add_note("left", tb(b0, fin_u), lxf, lyf, is_stream=True, musical_score=0.98)

    def place_rail_orbit_independence(b0: int, dur_u: int = 4, start_rail_hand: str = "right", is_hot: bool = True, relay: bool = True) -> None:
        """[D6] 両手独立レール＆滑らか円弧オービット（片手が長いダンスレールを滑る間、反対手が円運動で刻む！）"""
        parts = 2 if (relay and dur_u >= 4 and lvl >= 3) else 1
        half_u = dur_u // parts
        hands_order = [start_rail_hand, "left" if start_rail_hand == "right" else "right"][:parts]

        for part_i, r_hand in enumerate(hands_order):
            p_b0 = tb(b0, float(part_i * half_u))
            p_dur = half_u if part_i < parts - 1 else (dur_u - part_i * half_u)
            if p_dur <= 0:
                continue
            s_r = 1.0 if r_hand == "right" else -1.0
            h_hand = "left" if r_hand == "right" else "right"
            s_h = -s_r
            going_up = (part_i % 2 == 0)

            # Masterサビの両手独立リレー：非中BPMは前半0.75uレール＋後半1.0〜1.75で両手爆発解放、中BPMは全拍独立！
            hot_master_relay = (not is_mid_bpm) and (lvl == 4 and is_hot and p_dur == 2)
            rail_len = 0.75 if hot_master_relay else (p_dur - 0.25)
            bx0, by0, _ = body_state(p_b0)
            bxm, bym, _ = body_state(p_b0 + (rail_len * 0.5) * blk_scale)
            bx1, by1, _ = body_state(p_b0 + rail_len * blk_scale)
            y0 = float(np.clip(by0 * 0.55 + (-2.30 if going_up else 2.55) * sc, -2.45, 2.95))
            y1 = float(np.clip(by1 * 0.55 + (2.55 if going_up else -2.30) * sc, -2.45, 2.95))
            x0 = float(np.clip(bx0 * 0.58 + s_r * 1.15 * sc, -4.3, 4.3))
            xm = float(np.clip(bxm * 0.58 + s_r * 4.40 * sc, -4.45, 4.45))
            x1 = float(np.clip(bx1 * 0.58 + s_r * 1.25 * sc, -4.3, 4.3))
            add_note(
                r_hand,
                p_b0,
                x0,
                y0,
                [
                    [xm, float(np.clip(bym * 0.55 + 0.15 * sc, -1.8, 2.0)), p_b0 + (rail_len * 0.5) * blk_scale],
                    [x1, y1, p_b0 + rail_len * blk_scale],
                ],
                musical_score=0.95,
            )

            # 反対手：滑らか大弧でリズムを刻む（Master/低BPM Expertは0.0スタートアクセント付きで密度強化！）
            if hot_master_relay:
                u_hits = [0.0, 0.5, 0.75] if is_mid_bpm else [0.0, 0.25, 0.5, 0.75]
            elif is_mid_bpm:
                u_hits = (
                    [0.5] if lvl == 1
                    else ([0.5, 1.0, 1.5] if lvl <= 3 else [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75])
                )
            else:
                if lvl == 1:
                    u_hits = [0.5, 1.5] if is_hot else [0.5]
                elif lvl == 2:
                    u_hits = [0.25, 0.75, 1.25, 1.75] if is_hot else [0.5, 1.0, 1.5]
                elif lvl == 3:
                    u_hits = ([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75] if is_low_bpm else [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]) if is_hot else [0.25, 0.75, 1.25, 1.5]
                else:
                    u_hits = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75]
                    if p_dur >= 4:
                        u_hits = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5]

            if lvl >= 3 and is_hot:
                protected_stream_ranges.append((p_b0, p_b0 + p_dur * blk_scale))

            valid_hits = [uh for uh in u_hits if uh <= p_dur - 0.25]
            start_ang_h = (-math.pi * 0.5) if going_up else (math.pi * 0.5)
            arc_dir_h = s_h if going_up else -s_h
            for idx_h, uh in enumerate(valid_hits):
                bt = p_b0 + uh * blk_scale
                bxh, byh, _ = body_state(bt)
                if lvl <= 2:
                    ang = (bt * spb) * 2.35 * s_h
                    cx_h = float(np.clip(bxh * 0.52 + s_h * 2.82 * sc, -3.15, 3.15))
                    rx_h = (1.58 if (is_mid_bpm and lvl == 2) else 1.48) * sc
                    ry_h = (1.94 if (is_mid_bpm and lvl == 2) else 1.80) * sc
                    hx = float(np.clip(cx_h + rx_h * math.cos(ang), -4.38, 4.38))
                    hy = float(np.clip(byh * 0.78, -0.95, 0.85)) + ry_h * math.sin(ang)
                else:
                    ang = start_ang_h + arc_dir_h * (idx_h * 0.84)
                    cx_h = float(np.clip(bxh * 0.22 + s_h * 2.88 * sc, -3.10, 3.10))
                    hx = float(np.clip(cx_h + 1.28 * sc * math.cos(ang), -4.38, 4.38))
                    hy = float(np.clip(byh * 0.62, -0.75, 0.70)) + 1.82 * sc * math.sin(ang)
                if s_h > 0:
                    hx = max(hx, 1.50 * sc)
                else:
                    hx = min(hx, -1.50 * sc)
                add_note(h_hand, bt, hx, hy, is_stream=(lvl >= 3 and is_hot), musical_score=max(0.7, event_score_at(bt)))

            if hot_master_relay:
                tail_rel_us = (1.5,) if is_mid_bpm else (1.0, 1.25, 1.5, 1.75)
                omega_rel = _omega_sec(True)
                for u_tr in tail_rel_us:
                    bt_tr = p_b0 + u_tr * blk_scale
                    ang_tr = (bt_tr * spb) * omega_rel * s_r
                    (rx_tr, ry_tr), (lx_tr, ly_tr) = _adaptive_orbit_xy(bt_tr, ang_tr, parallel=True, sep_base=1.50)
                    add_note("right", bt_tr, rx_tr, ry_tr, is_stream=True, musical_score=0.96)
                    add_note("left", bt_tr, lx_tr, ly_tr, is_stream=True, musical_score=0.96)

    def place_rock_drive_slash(b0: int, dur_u: int = 4, clockwise: bool = True, is_hot: bool = True) -> None:
        """[D7] 疾走ロック専用：実時間ナイキスト角速度＋踏み込みステップ＋横広楕円スラッシュ（サビ・ギターソロの主役！）"""
        d = -1.0 if clockwise else 1.0
        if lvl >= 3:
            protected_stream_ranges.append((tb(b0, 0.0), tb(b0, float(dur_u))))
        omega_s = _omega_sec(is_hot)
        if is_mid_bpm:
            sched = _mid_bpm_schedule(dur_u, is_hot)
            for u_rel, mode in sched:
                bt = tb(b0, u_rel)
                if lvl == 4 and is_hot and mode == "both" and (abs(u_rel - 1.0) < 0.05 or abs(u_rel - 2.0) < 0.05 or abs(u_rel - 3.0) < 0.05) and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=(clockwise if int(round(u_rel)) % 2 == 1 else not clockwise), is_stream=True)
                    continue
                if lvl == 3 and is_hot and mode == "both" and abs(u_rel - 2.0) < 0.05 and prof["allow_cross"]:
                    _safe_cross_pair(bt, right_over=clockwise, is_stream=True)
                    continue
                ang = (bt * spb) * omega_s * d
                (rx, ry), (lx, ly) = _adaptive_orbit_xy(bt, ang, parallel=True, sep_base=1.55, diag_tilt=0.35 * sc)
                if mode == "both":
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3), musical_score=0.92)
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3), musical_score=0.92)
                elif mode == "right":
                    add_note("right", bt, rx, ry, is_stream=(lvl >= 3), musical_score=0.90)
                else:
                    add_note("left", bt, lx, ly, is_stream=(lvl >= 3), musical_score=0.90)
            return

        blk_p = int(round(b0 / blk_beats)) % 2
        use_tail_stream = is_hot and dur_u >= 4 and ((lvl == 4 and blk_p == 0) or (lvl == 3))
        main_dur_u = 3 if use_tail_stream else dur_u
        times_u: list[float] = []
        for du in range(main_dur_u):
            subs_here = _safe_subs(du, dur_u, is_hot, accent_hard=True)
            if use_tail_stream and du == 2:
                subs_here = [u_s for u_s in subs_here if u_s <= 0.5]
            elif (not use_tail_stream) and lvl == 4 and is_hot and du == dur_u - 1:
                subs_here = [0.0, 0.25, 0.5, 0.75]
            for us in subs_here:
                times_u.append(du + us)

        for idx, u_rel in enumerate(times_u):
            bt = tb(b0, u_rel)
            if lvl >= 3 and is_hot and abs(u_rel - 1.5) < 0.05 and prof["allow_cross"]:
                _safe_cross_pair(bt, right_over=clockwise, is_stream=True)
                continue
            ang = (bt * spb) * omega_s * d
            (rx, ry), (lx, ly) = _adaptive_orbit_xy(bt, ang, parallel=True, sep_base=1.55, diag_tilt=0.35 * sc)
            u_frac = round((u_rel % 1.0) * 4.0) / 4.0
            if (lvl == 1 and u_frac != 0.0) or (lvl == 2 and u_frac == 0.75):
                h = "right" if idx % 2 == 0 else "left"
                add_note(h, bt, rx if h == "right" else lx, ry if h == "right" else ly, is_stream=(lvl >= 3), musical_score=0.86)
            else:
                add_note("right", bt, rx, ry, is_stream=(lvl >= 3), musical_score=0.92)
                add_note("left", bt, lx, ly, is_stream=(lvl >= 3), musical_score=0.92)

        if use_tail_stream:
            run_us = (2.75, 2.875, 3.0, 3.125, 3.25, 3.375, 3.5) if (lvl == 4 or is_low_bpm) else (3.0, 3.125, 3.25, 3.375, 3.5, 3.625)
            for k_r, u_r in enumerate(run_us):
                bt_r = tb(b0, u_r)
                h_r = "left" if (k_r % 2 == 0 and lvl == 4) else ("right" if k_r % 2 == 0 else "left")
                if lvl == 4 and k_r % 2 == 1:
                    h_r = "right"
                ang_r = (bt_r * spb) * omega_s * d
                (rx_r, ry_r), (lx_r, ly_r) = _adaptive_orbit_xy(bt_r, ang_r, parallel=True, sep_base=1.60, diag_tilt=0.35 * sc)
                add_note(h_r, bt_r, rx_r if h_r == "right" else lx_r, ry_r if h_r == "right" else ly_r, is_stream=True, musical_score=0.95)
            if lvl == 4 or (lvl == 3 and is_low_bpm):
                bt_f = tb(b0, 3.75)
                ang_f = (bt_f * spb) * omega_s * d
                (rx_f, ry_f), (lx_f, ly_f) = _adaptive_orbit_xy(bt_f, ang_f, parallel=True, sep_base=1.60, diag_tilt=0.35 * sc)
                add_note("right", bt_f, rx_f, ry_f, is_stream=True, musical_score=0.98)
                add_note("left", bt_f, lx_f, ly_f, is_stream=True, musical_score=0.98)

    def place_buildup_coil_drop(b0: int, dur_u: int = 4, lead_hand: str = "right", quiet_pre: bool = False) -> None:
        """[D8] 溜め→解放ビルドアップ専用ムーブ（静かな溜めは本当に静かに沈み込み、ラスト1拍で上品にサビ頭へ放つ！）"""
        s = 1.0 if lead_hand == "right" else -1.0
        if dur_u >= 4:
            if quiet_pre or lvl == 1:
                # 静かなブレイク/落ちBメロ：2.5uかけて低く沈み込む溜めレール → ラスト1uに3〜4発の上昇アークのみ！
                add_note(
                    lead_hand,
                    tb(b0, 0.0),
                    s * 2.8 * sc,
                    0.5 * sc,
                    [[s * 1.9 * sc, -1.75 * sc, tb(b0, 2.25)]],
                    musical_score=0.92,
                )
                if lvl >= 2:
                    n_rise = 2 if lvl == 2 else (3 if lvl == 3 else 4)
                    for k in range(n_rise):
                        u_k = 3.0 + k * 0.25
                        if u_k >= 3.85:
                            break
                        prog = k / max(1, n_rise - 1)
                        h = lead_hand if k % 2 == 0 else ("left" if lead_hand == "right" else "right")
                        sh = 1.0 if h == "right" else -1.0
                        add_note(h, tb(b0, u_k), sh * (1.8 + 2.1 * math.sin(math.pi * prog)) * sc, (-1.8 + 4.1 * prog) * sc, musical_score=0.95)
            else:
                for u_c in (0.0, 1.0):
                    bt = tb(b0, u_c)
                    prog = u_c / 1.5
                    sp = (3.4 - 1.5 * prog) * sc
                    yv = (0.7 - 2.1 * prog) * sc
                    bx, _, _ = body_state(bt)
                    add_note("right", bt, bx * 0.45 + sp, yv, musical_score=0.88)
                    add_note("left", bt, bx * 0.45 - sp, yv, musical_score=0.88)
                place_drum_fill_arc_stream(tb(b0, 2.0), lead_hand, rising=True, cross_end=(lvl >= 3))
        else:
            if quiet_pre:
                add_note(lead_hand, float(b0), s * 2.6 * sc, -1.6 * sc, [[s * 3.8 * sc, 2.1 * sc, tb(b0, max(1.0, float(dur_u) - 0.5))]], musical_score=0.90)
            else:
                place_drum_fill_arc_stream(float(b0), lead_hand, rising=True, cross_end=(lvl >= 3))

    def place_x_cross_rail(b0: float, dur_u: float = 1.5, right_over: bool = True) -> None:
        """[D9] 大胆なXクロス・スウィープレール（上下差 >= 2.35 を終始維持！）"""
        if not prof["allow_cross"]:
            add_note("right", b0, 3.8 * sc, 2.0 * sc, [[2.2 * sc, -1.5 * sc, b0 + dur_u * blk_scale]], musical_score=0.92)
            add_note("left", b0, -3.8 * sc, 2.0 * sc, [[-2.2 * sc, -1.5 * sc, b0 + dur_u * blk_scale]], musical_score=0.92)
            return
        t_mid = b0 + (dur_u * 0.5) * blk_scale
        t_end = b0 + dur_u * blk_scale
        if right_over:
            add_note("right", b0, 4.2 * sc, 2.45 * sc, [[1.1 * sc, 0.65, t_mid], [-2.25 * sc, 0.55, t_end]], musical_score=1.0)
            add_note("left", b0, -4.2 * sc, -1.95 * sc, [[-1.1 * sc, -2.15 * sc, t_mid], [2.25 * sc, -1.95 * sc, t_end]], musical_score=1.0)
        else:
            add_note("left", b0, -4.2 * sc, 2.45 * sc, [[-1.1 * sc, 0.65, t_mid], [2.25 * sc, 0.55, t_end]], musical_score=1.0)
            add_note("right", b0, 4.2 * sc, -1.95 * sc, [[1.1 * sc, -2.15 * sc, t_mid], [-2.25 * sc, -1.95 * sc, t_end]], musical_score=1.0)

    def place_groove_vocal_flow(b0: int, dur_u: int, lead_hand: str, add_counter: bool = True, sec_energy: float = 0.55) -> None:
        """[D10] ボーカル＆グルーヴ追従の連続曲線ダンス（重心移動＋滑らかな片手メロディ弧＋体幹ツイスト・カウンター！）"""
        s = 1.0 if lead_hand == "right" else -1.0
        other = "left" if lead_hand == "right" else "right"
        os = -s
        is_calm = sec_energy < e_p25
        is_mid_e = sec_energy < e_p65
        is_hot = sec_energy >= e_p78

        hit_n = 0
        counter_n = 0
        rail_toggle = 0
        du = 0
        while du < dur_u:
            b_cur = int(round(tb(b0, float(du))))
            b_next = int(round(tb(b0, float(du + 1))))

            # 壁チェック -> 壁一体型ダンスへシームレス移行
            w_hits = [wb for wb in range(b_cur, b_next) if wb in wall_by_beat]
            if w_hits:
                wb = w_hits[0]
                wt = wall_by_beat[wb]["type"]
                if wt == "crouch":
                    place_squat_dance_sequence(float(wb))
                elif wt in ("wall_left", "wall_right", "angle_left", "angle_right", "center"):
                    place_side_dodge_dance(wt, float(wb))
                du += 2
                continue

            # フィルチェック
            f_hits = [fb for fb in range(b_cur, b_next) if fb in selected_fill_beats]
            if f_hits and du + 2 <= dur_u:
                place_drum_fill_arc_stream(float(f_hits[0]), lead_hand, rising=(hit_n % 2 == 0), cross_end=(lvl >= 3 and du % 2 == 1))
                du += 2
                continue

            if unit_is_quiet(b_cur):
                du += 1
                continue

            # ドラム抜きブレイク拍は呼吸の間（静かなロングレール or 余白）にする！
            bf_cur = bf_map.get(b_cur) or {}
            if bf_cur.get("is_break") and not is_hot:
                if du % 2 == 0 and du + 2 <= dur_u:
                    bx_b, by_b, _ = body_state(float(b_cur))
                    add_note(
                        lead_hand,
                        float(b_cur),
                        bx_b * 0.5 + s * 2.2 * sc,
                        by_b * 0.5 + 0.6 * sc,
                        [[bx_b * 0.5 + s * 3.1 * sc, by_b * 0.5 - 0.8 * sc, tb(b_cur, 1.5)]],
                        musical_score=0.80,
                    )
                    du += 2
                    continue
                du += 1
                continue

            # 伸びるロングメロディ → 両手独立レール＆滑らかオービット（Normal/Hard連続時は左右交互リレーで同手ワープ折り返し0%！）
            if unit_sustain(b_cur) >= 0.34 and du + 2 <= dur_u and not near_any_wall_sec(float(b_cur) + 0.5 * blk_scale, 0.75):
                if not any(fb in selected_fill_beats for fb in range(b_cur, int(round(tb(b0, float(du + 2)))))):
                    r_hand_here = (lead_hand if (rail_toggle % 2 == 0) else other) if lvl <= 2 else lead_hand
                    rail_toggle += 1
                    place_rail_orbit_independence(b_cur, 2, r_hand_here, is_hot=is_hot, relay=False)
                    du += 2
                    continue

            u_e = unit_energy(b_cur)
            if u_e < min(0.36, e_p25):
                if du % 2 == 1 and lvl <= 3:
                    du += 1
                    continue
                ang = hit_n * 0.85 * s
                bx, by, _ = body_state(float(b_cur))
                add_note(lead_hand, float(b_cur), bx * 0.65 + s * (2.1 + 1.0 * math.cos(ang)) * sc, by * 0.6 + 1.45 * sc * math.sin(ang), musical_score=0.58)
                hit_n += 1
                du += 1
                continue

            if is_mid_bpm and lvl == 1 and du % 2 == 1 and u_e < e_p65:
                du += 1
                continue

            if is_calm or u_e < e_p25:
                if lvl <= 2 and du % 2 == 1:
                    du += 1
                    continue
                max_h = 1 if lvl <= 2 else 2
                m_thr = float(prof["sub_thresh_main"]) + 0.16
                o_thr = float(prof["sub_thresh_sync16"]) + 0.22
            elif is_mid_e or u_e < e_p65:
                if lvl == 1 and u_e < e_p45 and du % 2 == 1:
                    du += 1
                    continue
                max_h = 1 if lvl == 1 else (2 if lvl <= 3 else (2 if is_mid_bpm else 3))
                m_thr = float(prof["sub_thresh_main"]) + 0.08
                o_thr = float(prof["sub_thresh_sync16"]) + 0.12
            else:
                max_h = 1 if (lvl == 1 and is_mid_bpm) else (2 if lvl == 1 else (2 if (lvl == 2 and is_mid_bpm) else (3 if lvl <= 3 else (3 if is_mid_bpm else 4))))
                m_thr = float(prof["sub_thresh_main"])
                o_thr = float(prof["sub_thresh_sync16"])

            slots = active_unit_slots(
                b_cur,
                include_off=(lvl >= 2 and not (is_calm and lvl == 2) and not (is_mid_bpm and lvl == 2)),
                max_hits=max_h,
                main_thr=m_thr,
                off_thr=o_thr,
            )
            evs_u = unit_sub_events(b_cur)
            if not slots and u_e >= 0.30:
                slots = [{**evs_u[0], "_val": max(0.36, evs_u[0]["str"])}]

            have_u = {x["u"] for x in slots}
            if is_mid_bpm:
                # 128BPM Master: 中エネルギーは両手8分(0.0/0.5 both)でストリーム暴発ゼロ＆高EPS！高エネルギー拍だけ16分交互！
                if lvl == 4 and not is_calm:
                    bt0 = tb(b_cur, 0.0)
                    bt25 = tb(b_cur, 0.25)
                    bt50 = tb(b_cur, 0.5)
                    bt75 = tb(b_cur, 0.75)
                    omega_m = _omega_sec(u_e >= e_p65)
                    (rx0, ry0), (lx0, ly0) = _adaptive_orbit_xy(bt0, (bt0 * spb) * omega_m * s, parallel=True, sep_base=1.45)
                    (rx2, ry2), (lx2, ly2) = _adaptive_orbit_xy(bt25, (bt25 * spb) * omega_m * s, parallel=True, sep_base=1.45)
                    (rx5, ry5), (lx5, ly5) = _adaptive_orbit_xy(bt50, (bt50 * spb) * omega_m * s, parallel=True, sep_base=1.45)
                    (rx7, ry7), (lx7, ly7) = _adaptive_orbit_xy(bt75, (bt75 * spb) * omega_m * s, parallel=True, sep_base=1.45)
                    add_note("right", bt0, rx0, ry0, musical_score=0.90)
                    add_note("left", bt0, lx0, ly0, musical_score=0.90)
                    if u_e >= e_p78 and du % 4 == 1:
                        add_note(lead_hand, bt25, rx2 if lead_hand == "right" else lx2, ry2 if lead_hand == "right" else ly2, is_stream=True, musical_score=0.88)
                        add_note("right", bt50, rx5, ry5, is_stream=True, musical_score=0.90)
                        add_note("left", bt50, lx5, ly5, is_stream=True, musical_score=0.90)
                        add_note(other, bt75, rx7 if other == "right" else lx7, ry7 if other == "right" else ly7, is_stream=True, musical_score=0.88)
                    else:
                        add_note("right", bt50, rx5, ry5, musical_score=0.88)
                        add_note("left", bt50, lx5, ly5, musical_score=0.88)
                    hit_n += 2
                    du += 1
                    continue

                target_n = 1 if (lvl == 1 or is_calm) else (1 if (lvl == 2 and u_e < e_p65) else 2)
                if len(slots) > target_n:
                    slots = sorted(sorted(slots, key=lambda x: x.get("_val", 0.0), reverse=True)[:target_n], key=lambda x: x["u"])
                    have_u = {x["u"] for x in slots}
                if any(sl["u"] == 0.75 for sl in slots) and not any(sl["u"] == 0.25 for sl in slots):
                    slots = [sl for sl in slots if sl["u"] != 0.75]
                    slots.append({**evs_u[1], "_val": max(0.45, evs_u[1]["str"])})
                    slots.sort(key=lambda x: x["u"])
                    have_u = {x["u"] for x in slots}
            else:
                target_n = 1 if (lvl == 1 or is_calm) else (
                    1 if (lvl == 2 and u_e < e_p65) else (
                        3 if (lvl == 3 and is_low_bpm and u_e >= e_p45) else (
                            2 if (lvl == 3 and u_e < e_p65) else (
                                4 if (lvl == 4 and is_low_bpm and u_e >= e_p45) else (
                                    3 if (lvl == 4 and is_mid_e) else (2 if lvl == 2 else (3 if lvl == 3 else 4))
                                )
                            )
                        )
                    )
                )
                if lvl == 2 and (not is_low_bpm) and is_mid_e and u_e < e_p65 and du % 2 == 1:
                    du += 1
                    continue
                if du == dur_u - 1 and lvl <= 3:
                    slots = [sl for sl in slots if sl["u"] <= 0.5]
                    have_u = {x["u"] for x in slots}

            if lvl >= 2 and not is_calm and len(slots) < target_n:
                pref_order = ((0.5, 2),) if (is_mid_bpm and lvl == 2) else (((0.5, 2), (0.25, 1)) if (is_mid_bpm or du == dur_u - 1) else ((0.5, 2), (0.25, 1), (0.75, 3)))
                for pref_u, idx_e in pref_order:
                    if len(slots) >= target_n:
                        break
                    if pref_u not in have_u:
                        slots.append({**evs_u[idx_e], "_val": max(0.45, evs_u[idx_e]["str"])})
                        have_u.add(pref_u)
                slots.sort(key=lambda x: x["u"])

            # ボーカルフロー用角速度＆大スパン楕円：中BPMはrev<=25%保証しつつ、壁クリップなしの純楕円でNormal/Hardのspn完全突破！
            if is_mid_bpm:
                omega_v = 1.32 if lvl == 1 else (1.82 if lvl == 2 else (2.00 if lvl == 3 else 4.55))
            else:
                omega_v = _omega_sec(is_hot or u_e >= e_p65)
            rad_y_v = (2.28 if (lvl == 1 and is_mid_bpm) else (1.96 if lvl == 1 else (2.32 if (lvl == 2 and is_mid_bpm) else (2.02 if lvl == 2 else (1.98 if lvl == 3 else 2.00))))) * sc
            rad_x_v = (4.15 if (lvl == 1 and is_mid_bpm) else (4.35 if (lvl == 2 and is_mid_bpm) else 4.05)) * sc

            def _asym_gv_x(c_x: float, c_ang: float) -> float:
                ca = math.cos(c_ang)
                r_use = min(rad_x_v, max(2.45, 4.45 - c_x)) if ca >= 0.0 else min(rad_x_v, max(2.45, 4.45 + c_x))
                return c_x + r_use * ca

            for se in slots:
                bt = tb(b_cur, se["u"])
                bx, by, _ = body_state(bt)
                cx_b = float(np.clip(bx * (0.86 if (lvl == 2 and is_mid_bpm) else 0.90), -1.85, 1.85))
                cy_b = float(np.clip(by * 1.06, -1.45, 1.35))
                c_lim = 1.28 if (lvl == 2 and is_mid_bpm) else 1.35
                if is_mid_bpm and se["u"] in (0.25, 0.75):
                    ang_c = (bt * spb) * omega_v * os + math.pi * 0.45
                    ox_c = float(np.clip(cx_b + os * 0.55 * sc, -c_lim, c_lim))
                    cx_p = _asym_gv_x(ox_c, ang_c)
                    cy_p = cy_b + rad_y_v * math.sin(ang_c)
                    add_note(other, bt, cx_p, cy_p, is_stream=(lvl >= 3), musical_score=max(0.65, se.get("_val", 0.65)))
                    counter_n += 1
                    hit_n += 1
                    continue

                ang_lead = (bt * spb) * omega_v * s
                lx_c = float(np.clip(cx_b + s * 0.55 * sc, -c_lim, c_lim))
                lx_p = _asym_gv_x(lx_c, ang_lead)
                ly_p = cy_b + rad_y_v * math.sin(ang_lead) + 0.22 * se["pitch"]
                add_note(lead_hand, bt, lx_p, ly_p, is_stream=(lvl >= 3 and len(slots) >= 4), musical_score=max(0.55, se.get("_val", 0.6)))

                if add_counter and not is_calm and (u_e >= e_p65 or (lvl >= 3 and u_e >= e_p45) or ((is_low_bpm or (is_mid_bpm and lvl == 3)) and lvl >= 3 and u_e >= e_p25)) and not (is_mid_bpm and se["u"] == 0.5 and any(sl["u"] == 0.25 for sl in slots)):
                    c_thr = float(prof["verse_counter_thresh"])
                    place_c = (
                        (se["snare"] >= c_thr and se["u"] in (0.0, 0.5))
                        or (se["kick"] >= c_thr + 0.05 and se["u"] in (0.0, 0.5) and lvl >= 2)
                        or (lvl == 2 and se["u"] == 0.0)
                        or (lvl == 3 and (se["u"] == 0.0 or ((u_e >= e_p45 or (is_mid_bpm and u_e >= e_p25)) and se["u"] == 0.5)))
                        or (lvl == 4 and se["u"] in (0.0, 0.5))
                        or (lvl == 4 and not is_mid_bpm and se["u"] in (0.25, 0.75) and (u_e >= e_p45 or (is_low_bpm and u_e >= e_p25)) and se.get("_val", 0.0) >= 0.28)
                    )
                    if place_c:
                        ang_c = (bt * spb) * omega_v * os + math.pi * 0.45
                        ox_c = float(np.clip(cx_b + os * 0.85 * sc, -1.65, 1.65))
                        cx_p = _asym_gv_x(ox_c, ang_c)
                        cy_p = cy_b + rad_y_v * math.sin(ang_c)
                        add_note(other, bt, cx_p, cy_p, is_stream=(lvl == 4 and len(slots) >= 3), musical_score=max(0.70, se.get("_val", 0.70)))
                        counter_n += 1
                hit_n += 1
            du += 1

    # =========================================================================
    # Phase 4: 楽曲構造 × 曲調プロファイル × 溜め/解放カーブによるストーリー展開
    #   ・固定の vstyle % 6 ルーレットを廃止し、曲の実際のセクション役割と曲調(style)で語彙を配分！
    #   ・静/溜め(break, drop_chorus, pre_chorus)では確実に引き算し、サビ頭(starts_with_drop)で大きく解放！
    #   ・爆音アウトロ(outro_intensity == "high")はラストまで全力完走＋大締め！
    # =========================================================================
    verse_idx = 0
    chorus_idx = 0
    pre_idx = 0
    green_blocks_placed = 0
    yellow_blocks_placed = 0
    cross_blocks_placed = 0
    target_green_blocks = (3 if lvl == 1 else (4 if lvl == 2 else (5 if lvl == 3 else 7))) if is_mid_bpm else (4 if lvl == 1 else (5 if lvl == 2 else (7 if lvl == 3 else 8)))
    target_yellow_blocks = (3 if lvl == 1 else (4 if lvl == 2 else (5 if lvl == 3 else 7))) if is_mid_bpm else (4 if lvl == 1 else (5 if lvl == 2 else (7 if lvl == 3 else 9)))
    target_cross_blocks = 0 if lvl == 1 else (5 if lvl == 2 else (11 if lvl == 3 else 16))

    def _place_green_varied(b_start: int, dur_u: int, is_hot: bool, idx_seed: int) -> None:
        nonlocal green_blocks_placed
        mode = green_blocks_placed % 5
        green_blocks_placed += 1
        if mode == 0:
            place_green_figure8_rail(b_start, dur_u, start_left=(idx_seed % 2 == 0), is_hot=is_hot)
        elif mode == 1:
            place_green_vocal_ribbon(b_start, dur_u, start_left=(idx_seed % 2 == 1), is_hot=is_hot)
        elif mode == 2:
            place_green_orbit_pentagon(b_start, dur_u, clockwise=(idx_seed % 2 == 0), is_hot=is_hot)
        elif mode == 3:
            place_green_helix_spiral_rail(b_start, dur_u, direction=1 if idx_seed % 2 == 0 else -1, is_hot=is_hot)
        else:
            place_green_s_wave_accent(b_start, dur_u, start_right=(idx_seed % 2 == 0), is_hot=is_hot)

    def _place_yellow_varied(b_start: int, dur_u: int, idx_seed: int, is_hot: bool = True) -> None:
        nonlocal yellow_blocks_placed
        mode = yellow_blocks_placed % 5
        yellow_blocks_placed += 1
        if mode == 0:
            place_yellow_rainbow_arc_rail(b_start, dur_u, left_to_right=(idx_seed % 2 == 0), is_hot=is_hot)
        elif mode == 1:
            place_yellow_orbit_box(b_start, dur_u, clockwise=(idx_seed % 2 == 1), is_hot=is_hot)
        elif mode == 2:
            place_yellow_infinity_rail(b_start, dur_u, start_left=(idx_seed % 2 == 0), is_hot=is_hot)
        elif mode == 3:
            place_yellow_great_arc_chain(b_start, dur_u, clockwise=(idx_seed % 2 == 0), is_hot=is_hot)
        else:
            place_yellow_helix_vortex_rail(b_start, dur_u, direction=1 if idx_seed % 2 == 0 else -1, is_hot=is_hot)

    def _run_chorus_block(b: int, rem_u: int, pat: str, c_idx: int, blk: int, is_final: bool) -> None:
        nonlocal cross_blocks_placed, yellow_blocks_placed, green_blocks_placed
        # 2ブロック単位で回転方向を揃えてブロック境界での急反転(180°折り返し)を防止！
        cw_dir = ((c_idx + (blk // 2)) % 2 == 0)
        if pat == "weave_stream" and rem_u >= 4:
            place_weave_arc_stream(b, 4, start_right=cw_dir, is_hot=True)
        elif pat == "figure8_cross" and rem_u >= 4:
            place_figure8_cross_flow(b, 4, right_over=cw_dir, is_hot=True)
            cross_blocks_placed += 1
        elif pat == "rail_relay" and rem_u >= 4:
            place_rail_orbit_independence(b, 4, "right" if cw_dir else "left", is_hot=True, relay=True)
        elif pat == "rock_slash":
            place_rock_drive_slash(b, rem_u, clockwise=cw_dir, is_hot=True)
        elif pat == "sway_orbit_par":
            place_body_sway_orbit(b, rem_u, clockwise=cw_dir, is_hot=True, parallel=True)
        elif pat == "sway_orbit_opp":
            place_body_sway_orbit(b, rem_u, clockwise=cw_dir, is_hot=True, parallel=False)
        elif pat == "twist_sweep" and rem_u >= 4:
            place_torso_twist_sweep(b, 4, start_left=cw_dir, is_hot=True, with_rail_half=(lvl <= 2))
        elif pat == "xcross_split" and rem_u >= 4:
            place_x_cross_rail(float(b), dur_u=1.5 if lvl >= 3 else 2.0, right_over=cw_dir)
            place_body_sway_orbit(int(round(tb(b, 2.0))), 2, clockwise=cw_dir, is_hot=True, parallel=True)
            cross_blocks_placed += 1
        elif pat == "yellow_special" and rem_u >= 4:
            _place_yellow_varied(b, 4, idx_seed=c_idx + blk, is_hot=True)
        elif pat == "green_special" and rem_u >= 4:
            _place_green_varied(b, 4, is_hot=True, idx_seed=c_idx + blk)
        else:
            place_body_sway_orbit(b, rem_u, clockwise=cw_dir, is_hot=True, parallel=(style != "driving_rock"))

    # 曲調別のサビ振り付けスクリプト（曲の性格を色濃く反映！）
    if style == "driving_rock":
        chorus_scripts = [
            ["rock_slash", "weave_stream", "figure8_cross", "yellow_special"],
            ["xcross_split", "rail_relay", "rock_slash", "twist_sweep"],
            ["yellow_special", "figure8_cross", "sway_orbit_opp", "weave_stream"],
            ["rock_slash", "green_special", "figure8_cross", "sway_orbit_par"],
        ]
    elif style == "groove_pop":
        chorus_scripts = [
            ["twist_sweep", "weave_stream", "figure8_cross", "yellow_special"],
            ["sway_orbit_par", "figure8_cross", "rail_relay", "weave_stream"],
            ["twist_sweep", "figure8_cross", "sway_orbit_opp", "yellow_special"],
            ["weave_stream", "sway_orbit_par", "figure8_cross", "yellow_special"],
        ]
    elif style == "four_on_floor":
        chorus_scripts = [
            ["sway_orbit_par", "figure8_cross", "weave_stream", "yellow_special"],
            ["twist_sweep", "rail_relay", "sway_orbit_opp", "green_special"],
            ["yellow_special", "weave_stream", "figure8_cross", "sway_orbit_par"],
        ]
    else:
        chorus_scripts = [
            ["twist_sweep", "yellow_special", "rail_relay", "sway_orbit_par"],
            ["green_special", "figure8_cross", "twist_sweep", "weave_stream"],
        ]

    for sec_i, sec in enumerate(sections):
        role = sec.get("role", "verse")
        sec_e = float(sec["energy"])
        e_lvl = float(sec.get("energy_level", 0.5))
        b0 = int(sec["beat_start"])
        b1 = min(int(sec["beat_end"]), end_beat)
        if b0 >= b1:
            continue
        sec_units = max(1, int(round((b1 - b0) / blk_scale)))

        # --- INTRO ---
        if role == "intro":
            if sec_e >= 0.45:
                # 力強いロックイントロ：導入らしく前半はゆったり大きく構え、終盤にかけて立ち上げる（サビとの対比を確保！）
                u_cur = 0
                blk = 0
                while u_cur < sec_units:
                    rem_u = min(4, sec_units - u_cur)
                    b = int(round(tb(b0, float(u_cur))))
                    if blk == 0 and rem_u >= 4:
                        add_note("right", float(b), 2.3 * sc, 2.3 * sc, [[4.1 * sc, 0.2, tb(b, 1.5)], [2.0 * sc, -1.9 * sc, tb(b, 3.0)]], musical_score=0.9)
                    elif blk == 1 and rem_u >= 4:
                        _place_green_varied(b, 4, is_hot=False, idx_seed=sec_i)
                    else:
                        place_groove_vocal_flow(b, rem_u, "right" if blk % 2 == 0 else "left", add_counter=False, sec_energy=min(sec_e, e_p25 - 0.02))
                    u_cur += rem_u
                    blk += 1
            else:
                # 静かなイントロ：曲頭(b0==0)が静寂寄りでも実音開始に同期した繊細な1発キューを必ず配置(先頭実音一致<=50ms＆相関向上！)
                if not unit_is_quiet(b0) and sec_units >= 2:
                    add_note("right", float(b0), 2.1 * sc, 2.2 * sc, [[3.9 * sc, 0.2, tb(b0, 1.5)], [1.8 * sc, -1.8 * sc, tb(b0, min(3.0, float(sec_units) - 0.5))]], musical_score=0.88)
                elif b0 == 0:
                    add_note("right", 0.0, 2.4 * sc, 0.4 * sc, musical_score=0.85)
                if sec_units >= 6 and not unit_is_quiet(int(round(tb(b0, 4.0)))):
                    add_note("left", tb(b0, 4.0), -2.1 * sc, 2.2 * sc, [[-3.9 * sc, 0.2, tb(b0, 5.5)], [-1.8 * sc, -1.8 * sc, tb(b0, min(7.0, float(sec_units) - 0.5))]], musical_score=0.88)
                if sec_units >= 10:
                    _place_green_varied(int(round(tb(b0, 8.0))), min(4, sec_units - 8), is_hot=False, idx_seed=0)
            continue

        # --- BREAK / DROP_CHORUS（静の引き算・落ちサビ・呼吸の間）---
        if role in ("break", "drop_chorus"):
            u_cur = 0
            blk = 0
            while u_cur < sec_units:
                rem_u = min(4, sec_units - u_cur)
                b = int(round(tb(b0, float(u_cur))))
                if sec.get("ends_with_buildup") and u_cur >= sec_units - 4:
                    place_buildup_coil_drop(b, rem_u, lead_hand="right", quiet_pre=True)
                elif blk % 2 == 0 and rem_u >= 4:
                    _place_green_varied(b, 4, is_hot=False, idx_seed=sec_i + blk)
                elif rem_u >= 4:
                    place_rail_orbit_independence(b, 4, "left" if blk % 2 == 1 else "right", is_hot=False, relay=False)
                else:
                    place_groove_vocal_flow(b, rem_u, "right", add_counter=False, sec_energy=min(sec_e, e_p25))
                u_cur += rem_u
                blk += 1
            continue

        # --- OUTRO（爆音アウトロは完走＆大締め / 静アウトロは美しいフェードアウト）---
        if role == "outro":
            is_high_outro = sec.get("outro_intensity") == "high" or sec_e >= e_p65
            is_last_sec = sec_i == len(sections) - 1
            u_cur = 0
            blk = 0
            while u_cur < sec_units:
                rem_u = min(4, sec_units - u_cur)
                b = int(round(tb(b0, float(u_cur))))
                # 最終ブロックのみ美しいインフィニティ大締め（爆音アウトロなら直前まで全力完走！）
                if is_last_sec and u_cur >= sec_units - 4 and rem_u >= 3:
                    if is_high_outro and rem_u >= 4:
                        place_body_sway_orbit(b, 2, clockwise=True, is_hot=True, parallel=True)
                        fin_b = int(round(tb(b, 2.0)))
                        if fin_b + int(round(1.5 * blk_scale)) <= end_beat:
                            place_yellow_infinity_rail(fin_b, dur_u=2, start_left=True, is_finale=True, is_hot=False)
                            yellow_blocks_placed += 1
                    else:
                        if b + int(round(2.0 * blk_scale)) <= end_beat:
                            place_yellow_infinity_rail(b, dur_u=min(4, rem_u), start_left=True, is_finale=True, is_hot=False)
                            yellow_blocks_placed += 1
                    break
                if is_high_outro:
                    pat = "rock_slash" if (style == "driving_rock" and blk % 2 == 0) else "sway_orbit_par"
                    _run_chorus_block(b, rem_u, pat, sec_i, blk, is_final=True)
                else:
                    # 静かなフェードアウト：徐々にステップと音数を絞る
                    if blk == 0 and rem_u >= 4:
                        place_torso_twist_sweep(b, 4, start_left=True, is_hot=False, with_rail_half=True)
                    elif blk == 1 and rem_u >= 4:
                        _place_green_varied(b, 4, is_hot=False, idx_seed=sec_i + 1)
                    else:
                        place_groove_vocal_flow(b, rem_u, "right" if blk % 2 == 0 else "left", add_counter=False, sec_energy=min(sec_e, e_p25 - 0.02))
                u_cur += rem_u
                blk += 1
            continue

        # --- PRE-CHORUS（溜め→ビルドアップ→サビ頭へ放つ！）---
        if role == "pre_chorus":
            p_idx = pre_idx
            pre_idx += 1
            is_quiet_pre = sec_e < e_p65
            u_cur = 0
            blk = 0
            while u_cur < sec_units:
                rem_u = min(4, sec_units - u_cur)
                b = int(round(tb(b0, float(u_cur))))
                b_end_blk = int(round(tb(b0, float(u_cur + rem_u))))

                # ラスト1ブロック：溜めコイル＋サビ突入上昇アークストリーム！
                if u_cur >= sec_units - 4:
                    if any(wb in wall_by_beat for wb in range(b, b1)):
                        place_groove_vocal_flow(b, sec_units - u_cur, "right", add_counter=(not is_quiet_pre), sec_energy=max(sec_e, 0.55))
                    else:
                        place_buildup_coil_drop(b, sec_units - u_cur, lead_hand="right" if p_idx % 2 == 0 else "left", quiet_pre=is_quiet_pre)
                    break

                if any(wb in wall_by_beat for wb in range(b, b_end_blk)):
                    place_groove_vocal_flow(b, rem_u, "right" if blk % 2 == 0 else "left", add_counter=(not is_quiet_pre), sec_energy=sec_e)
                elif is_quiet_pre:
                    # 溜め前半：しっかり呼吸を落として、サビ解放とのコントラストを最大化！
                    if blk == 0 and rem_u >= 4:
                        _place_green_varied(b, 4, is_hot=False, idx_seed=p_idx)
                    elif blk == 1 and rem_u >= 4:
                        place_rail_orbit_independence(b, 4, "left" if p_idx % 2 == 0 else "right", is_hot=False, relay=False)
                    else:
                        place_groove_vocal_flow(b, rem_u, "left" if blk % 2 == 1 else "right", add_counter=False, sec_energy=min(sec_e, e_p45 - 0.01))
                else:
                    if blk == 0 and rem_u >= 4:
                        place_torso_twist_sweep(b, 4, start_left=(p_idx % 2 == 0), is_hot=False, with_rail_half=(lvl <= 2))
                    elif blk == 1 and rem_u >= 4 and prof["allow_cross"]:
                        place_figure8_cross_flow(b, 4, right_over=(p_idx % 2 == 0), is_hot=False)
                        cross_blocks_placed += 1
                    else:
                        _place_yellow_varied(b, rem_u, idx_seed=p_idx + blk, is_hot=False)
                u_cur += rem_u
                blk += 1
            continue

        # --- VERSE（歌メロ・グルーヴ・体幹スウェイの緩急展開）---
        if role == "verse":
            v_idx = verse_idx
            verse_idx += 1
            is_calm_v = sec_e < e_p25 or e_lvl < 0.30
            is_mid_v = sec_e < e_p65
            is_hot_v = sec_e >= e_p78
            u_cur = 0
            blk = 0
            while u_cur < sec_units:
                rem_u = min(4, sec_units - u_cur)
                b = int(round(tb(b0, float(u_cur))))
                b_end_blk = int(round(tb(b0, float(u_cur + rem_u))))

                # 次がサビなら末尾ブロックはビルドアップ溜め！
                if sec.get("ends_with_buildup") and u_cur >= sec_units - 4:
                    place_buildup_coil_drop(b, rem_u, lead_hand="right" if v_idx % 2 == 0 else "left", quiet_pre=is_mid_v)
                    u_cur += rem_u
                    blk += 1
                    continue

                if any(wb in wall_by_beat for wb in range(b, b_end_blk)):
                    place_groove_vocal_flow(b, rem_u, "right" if blk % 2 == 0 else "left", add_counter=(not is_calm_v), sec_energy=sec_e)
                    u_cur += rem_u
                    blk += 1
                    continue

                fill_in_blk = [fb for fb in range(b, b_end_blk - int(round(blk_scale))) if fb in selected_fill_beats]
                if fill_in_blk and rem_u >= 2:
                    fb = fill_in_blk[0]
                    pre_u = int(round((fb - b) / blk_scale))
                    if pre_u > 0:
                        place_groove_vocal_flow(b, pre_u, "right" if blk % 2 == 0 else "left", add_counter=(not is_mid_v), sec_energy=sec_e)
                    place_drum_fill_arc_stream(float(fb), "right" if blk % 2 == 0 else "left", rising=(blk % 2 == 0), cross_end=(lvl >= 3 and blk % 2 == 1))
                    post_u = rem_u - pre_u - 2
                    if post_u > 0:
                        place_groove_vocal_flow(int(round(fb + 2 * blk_scale)), post_u, "left" if blk % 2 == 0 else "right", add_counter=(not is_mid_v), sec_energy=sec_e)
                    u_cur += rem_u
                    blk += 1
                    continue

                if is_calm_v:
                    if blk == 1 and rem_u >= 4:
                        _place_green_varied(b, 4, is_hot=False, idx_seed=v_idx)
                    elif blk == 3 and rem_u >= 4:
                        place_rail_orbit_independence(b, 4, "left" if v_idx % 2 == 0 else "right", is_hot=False, relay=False)
                    else:
                        place_groove_vocal_flow(b, rem_u, "right" if blk % 2 == 0 else "left", add_counter=False, sec_energy=sec_e)
                elif is_mid_v:
                    # A/Bメロ中エネルギー：サビより明確に引き算しつつ、気持ちいいステップ・独立レール・緑/黄を織り交ぜる
                    if blk == 1 and rem_u >= 4 and green_blocks_placed < target_green_blocks:
                        _place_green_varied(b, 4, is_hot=False, idx_seed=v_idx + blk)
                    elif blk == 2 and rem_u >= 4:
                        if yellow_blocks_placed < target_yellow_blocks and v_idx % 2 == 1:
                            _place_yellow_varied(b, 4, idx_seed=v_idx + blk, is_hot=False)
                        elif style == "groove_pop":
                            place_torso_twist_sweep(b, 4, start_left=(v_idx % 2 == 0), is_hot=False, with_rail_half=(not is_low_bpm))
                        elif (is_low_bpm and lvl >= 3) or (is_mid_bpm and lvl == 4):
                            place_body_sway_orbit(b, 4, clockwise=(v_idx % 2 == 0), is_hot=False, parallel=True)
                        else:
                            place_rail_orbit_independence(b, 4, "right" if v_idx % 2 == 0 else "left", is_hot=False, relay=False)
                    else:
                        place_groove_vocal_flow(
                            b,
                            rem_u,
                            "right" if blk % 2 == 0 else "left",
                            add_counter=((is_mid_bpm or is_low_bpm) and lvl == 4) or ((is_low_bpm or (is_mid_bpm and sec_e >= e_p25)) and lvl == 3),
                            sec_energy=sec_e if (lvl >= 3 and (is_mid_bpm or is_low_bpm)) else min(sec_e, e_p45 - 0.02),
                        )
                else:
                    # 高エネルギーVerse / 間奏展開
                    if blk == 1 and rem_u >= 4 and green_blocks_placed < target_green_blocks:
                        _place_green_varied(b, 4, is_hot=is_hot_v, idx_seed=v_idx + blk)
                    elif blk == 2 and rem_u >= 4 and yellow_blocks_placed < target_yellow_blocks:
                        _place_yellow_varied(b, 4, idx_seed=v_idx + blk, is_hot=is_hot_v)
                    elif blk == 3 and rem_u >= 4 and cross_blocks_placed < target_cross_blocks:
                        place_figure8_cross_flow(b, 4, right_over=(cross_blocks_placed % 2 == 0), is_hot=is_hot_v)
                        cross_blocks_placed += 1
                    elif style == "driving_rock" and blk % 2 == 0:
                        place_rock_drive_slash(b, rem_u, clockwise=(v_idx % 2 == 0), is_hot=is_hot_v)
                    elif style == "groove_pop" and blk % 2 == 0:
                        place_torso_twist_sweep(b, rem_u, start_left=(v_idx % 2 == 0), is_hot=is_hot_v, with_rail_half=(lvl <= 2))
                    else:
                        place_groove_vocal_flow(b, rem_u, "right" if blk % 2 == 0 else "left", add_counter=True, sec_energy=sec_e)
                u_cur += rem_u
                blk += 1
            continue

        # --- SOLO（ギター/シンセソロ：片手ロングリードレール＋ウィーブ＋ロック大弧！）---
        if role == "solo":
            u_cur = 0
            blk = 0
            while u_cur < sec_units:
                rem_u = min(4, sec_units - u_cur)
                b = int(round(tb(b0, float(u_cur))))
                if blk == 0 and rem_u >= 4:
                    place_rail_orbit_independence(b, 4, "right", is_hot=True, relay=True)
                elif blk == 1 and rem_u >= 4:
                    _place_green_varied(b, 4, is_hot=True, idx_seed=sec_i + 2)
                elif blk == 2 and rem_u >= 4:
                    place_weave_arc_stream(b, 4, start_right=True, is_hot=True)
                else:
                    place_rock_drive_slash(b, rem_u, clockwise=(blk % 2 == 0), is_hot=True)
                u_cur += rem_u
                blk += 1
            continue

        # --- CHORUS（サビ最大解放！曲調別ダンススクリプト＋ドロップ頭大解放＋ラスサビ強化！）---
        if role == "chorus":
            c_idx = chorus_idx
            chorus_idx += 1
            is_final = bool(sec.get("is_final_chorus"))
            script = chorus_scripts[c_idx % len(chorus_scripts)]
            last_pat = ""
            u_cur = 0
            blk = 0
            while u_cur < sec_units:
                rem_u = min(4, sec_units - u_cur)
                b = int(round(tb(b0, float(u_cur))))
                b_end_blk = int(round(tb(b0, float(u_cur + rem_u))))

                wall_in_blk = [wb for wb in range(b, b_end_blk) if wb in wall_by_beat]
                if wall_in_blk:
                    wb = wall_in_blk[0]
                    pre_u = int(round((wb - b) / blk_scale))
                    if pre_u > 0:
                        place_body_sway_orbit(b, pre_u, clockwise=(blk % 2 == 0), is_hot=True, parallel=True)
                    wt = wall_by_beat[wb]["type"]
                    if wt == "crouch":
                        place_squat_dance_sequence(float(wb))
                    elif wt in ("wall_left", "wall_right", "angle_left", "angle_right", "center"):
                        place_side_dodge_dance(wt, float(wb))
                    post_u = rem_u - pre_u - 2
                    if post_u > 0:
                        place_body_sway_orbit(int(round(wb + 2 * blk_scale)), post_u, clockwise=(blk % 2 == 1), is_hot=True, parallel=True)
                    last_pat = "wall"
                    u_cur += rem_u
                    blk += 1
                    continue

                fill_in_blk = [fb for fb in range(b, b_end_blk - int(round(blk_scale))) if fb in selected_fill_beats]
                if fill_in_blk and rem_u >= 2:
                    fb = fill_in_blk[0]
                    pre_u = int(round((fb - b) / blk_scale))
                    if pre_u > 0:
                        place_body_sway_orbit(b, pre_u, clockwise=(blk % 2 == 0), is_hot=True, parallel=True)
                    place_drum_fill_arc_stream(
                        float(fb),
                        "right" if (c_idx + blk) % 2 == 0 else "left",
                        rising=(blk % 2 == 0),
                        cross_end=(lvl >= 3 and blk % 2 == 1),
                    )
                    post_u = rem_u - pre_u - 2
                    if post_u > 0:
                        place_body_sway_orbit(int(round(fb + 2 * blk_scale)), post_u, clockwise=(blk % 2 == 1), is_hot=True, parallel=True)
                    last_pat = "fill"
                    u_cur += rem_u
                    blk += 1
                    continue

                # サビ頭でも本当に静かなブレイク/掛け声キメ(前半2uの平均E < 0.46)だけは前半2uを静かに溜め、後半2uで解放！
                half_e = block_energy(b, min(2, rem_u))
                if half_e < min(0.46, e_p25) and blk == 0 and rem_u >= 4:
                    place_buildup_coil_drop(b, 2, lead_hand="right" if c_idx % 2 == 0 else "left", quiet_pre=True)
                    place_body_sway_orbit(int(round(tb(b, 2.0))), rem_u - 2, clockwise=(c_idx % 2 == 0), is_hot=True, parallel=True)
                    last_pat = "break_intro"
                    u_cur += rem_u
                    blk += 1
                    continue

                pat = script[blk % len(script)]
                # サビ頭(starts_with_drop)〜2ブロック目は両手全力の解放ダンス＋ウィーブ/クロスでサビ爆発力(Peak 4s)を最大化！
                if blk == 0 and sec.get("starts_with_drop") and rem_u >= 4:
                    pat = "rock_slash" if style == "driving_rock" else "twist_sweep"
                elif blk == 1 and sec.get("starts_with_drop") and rem_u >= 4 and lvl >= 3:
                    pat = "weave_stream" if c_idx % 2 == 0 else "figure8_cross"
                elif rem_u >= 4 and yellow_blocks_placed < target_yellow_blocks and last_pat != "yellow_special" and blk >= 2:
                    pat = "yellow_special"
                elif rem_u >= 4 and cross_blocks_placed < target_cross_blocks and last_pat != "figure8_cross" and prof["allow_cross"]:
                    pat = "figure8_cross"
                elif rem_u >= 4 and green_blocks_placed < target_green_blocks and last_pat != "green_special" and blk >= 2:
                    pat = "green_special"

                _run_chorus_block(b, rem_u, pat, c_idx, blk, is_final=is_final)
                last_pat = pat
                u_cur += rem_u
                blk += 1

    # =========================================================================
    # Phase 5: 重なりゼロ統一物理モデル × SMH警告ゼロ × 滑らか速度安全 × 視界クリア保証
    # =========================================================================
    notes.sort(key=lambda n: (n["beat"], 0 if n["type"] in ("single", "both") else (1 if n["type"] == "right" else 2)))
    max_v = float(prof["max_speed"])

    # 5.1 同手レール重複＋同手極短重複(<132ms / 近接<162ms)を100%除去！
    def _enforce_same_hand_min_gap() -> None:
        nonlocal notes
        notes.sort(key=lambda n: (n["beat"], 0 if "rail" in n else 1))
        kept: list[dict[str, Any]] = []
        last_end_t: dict[str, float] = {"right": -999.0, "left": -999.0, "single": -999.0, "both": -999.0}
        last_xy: dict[str, tuple[float, float]] = {"right": (0.0, 0.0), "left": (0.0, 0.0), "single": (0.0, 0.0), "both": (0.0, 0.0)}
        last_was_rail: dict[str, bool] = {"right": False, "left": False, "single": False, "both": False}
        for n in notes:
            nt = n["type"]
            t_b = float(n["beat"]) * spb
            xy = (float(n["x"]), float(n["y"]))
            dt = t_b - last_end_t[nt]
            dist = math.hypot(xy[0] - last_xy[nt][0], xy[1] - last_xy[nt][1])
            # レール走行中への重複 or 132ms未満の同手連打 or 162ms未満かつ近接重複を完全遮断！
            if last_end_t[nt] >= 0.0:
                if last_was_rail[nt] and dt <= 0.145:
                    continue
                if dt < 0.108 or (dt < 0.160 and dist < 1.35):
                    continue
            kept.append(n)
            if n.get("rail"):
                last_s = n["rail"][-1]
                last_end_t[nt] = float(last_s[2]) * spb
                last_xy[nt] = (float(last_s[0]), float(last_s[1]))
                last_was_rail[nt] = True
            else:
                last_end_t[nt] = t_b
                last_xy[nt] = xy
                last_was_rail[nt] = False
        notes = kept

    _enforce_same_hand_min_gap()

    # 5.2 緑/黄色スペシャルと青/ピンクの同時混在を100%除去
    special_ranges: list[tuple[float, float]] = []
    special_points: list[float] = []
    for n in notes:
        if n["type"] in ("single", "both"):
            nb = float(n["beat"])
            special_points.append(nb)
            if n.get("rail"):
                special_ranges.append((nb - 0.14, float(n["rail"][-1][2]) + 0.14))
    isolated_notes: list[dict[str, Any]] = []
    for n in notes:
        if n["type"] in ("right", "left"):
            nb = float(n["beat"])
            n_end = float(n["rail"][-1][2]) if n.get("rail") else nb
            if any(r0 <= nb <= r1 or r0 <= n_end <= r1 or (nb <= r0 and n_end >= r1) for r0, r1 in special_ranges):
                continue
            if any(abs(nb - sp) <= 0.15 or (nb - 0.06 <= sp <= n_end + 0.06) for sp in special_points):
                continue
        isolated_notes.append(n)
    notes = isolated_notes

    # 5.3 無秩序な超長連打ガード（意図設計ストリームは保護）
    def in_protected_stream(b_val: float) -> bool:
        return any(r0 <= b_val <= r1 for r0, r1 in protected_stream_ranges)

    max_unprotected_run = 3 if lvl == 1 else (5 if lvl == 2 else (10 if lvl == 3 else 18))
    for _ in range(8):
        uniq_b = sorted(set(round(float(n["beat"]) * 8.0) / 8.0 for n in notes))
        if len(uniq_b) < max_unprotected_run + 1:
            break
        drop_beats: set[float] = set()
        cur_run: list[float] = [uniq_b[0]]
        for bn in uniq_b[1:]:
            if (bn - cur_run[-1]) * spb <= 0.195:
                cur_run.append(bn)
            else:
                over = len(cur_run) > (max_unprotected_run + 8 if any(in_protected_stream(x) for x in cur_run) else max_unprotected_run)
                if over:
                    cands = [x for x in cur_run[1:-1] if not any(("rail" in n or n.get("_stream")) and abs(float(n["beat"]) - x) < 0.02 for n in notes)]
                    if cands:
                        drop_beats.add(cands[len(cands) // 2])
                cur_run = [bn]
        if not drop_beats:
            break
        notes = [n for n in notes if round(float(n["beat"]) * 8.0) / 8.0 not in drop_beats]

    # 5.4 SMHゼロ警告 ⇄ 全オブジェクト3D空間衝突解消 ⇄ 物理速度リミッタ の完全収束ループ
    def _enforce_smh_zero_warnings() -> None:
        for n in notes:
            nt = n["type"]
            nx, ny = wall_safe_xy(nt, float(n["beat"]), float(n["x"]), float(n["y"]))
            n["x"], n["y"] = round(nx, 3), round(ny, 3)
            if "rail" in n:
                for seg in n["rail"]:
                    sx, sy = wall_safe_xy(nt, float(seg[2]), float(seg[0]), float(seg[1]))
                    seg[0], seg[1] = round(sx, 3), round(sy, 3)
        for n in notes:
            if "rail" not in n:
                continue
            nt = n["type"]
            neutral_x = float(smh_analysis.SPIRAL_NEUTRAL_OFFSET[nt][0])
            for _ in range(8):
                pts = np.array([[n["x"], n["y"], n["beat"]]] + n["rail"], dtype=float)
                crv = smh_rails.interpolate_nodes(pts, mode="spline", interval=1 / 32)
                hd = np.hypot(crv[:, 0] - HEAD_X, crv[:, 1] - HEAD_Y)
                max_abs_x = float(np.max(np.abs(crv[:, 0])))
                max_dx_n = float(np.max(np.abs(crv[:, 0] - neutral_x)))
                head_bad = float(np.min(hd)) <= math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.12
                spiral_bad = (max_abs_x > smh_analysis.SPIRAL_APEX - 0.08) or (max_dx_n > smh_analysis.SPIRAL_APEX - 0.08)
                if not head_bad and not spiral_bad:
                    break
                if spiral_bad:
                    n["x"] = round(float(n["x"]) * 0.92, 3)
                    for seg in n["rail"]:
                        seg[0] = round(float(seg[0]) * 0.92, 3)
                if head_bad:
                    min_i = int(np.argmin(hd))
                    bad_b = float(crv[min_i, 2])
                    if abs(float(n["beat"]) - bad_b) <= 1.25 and n["y"] > -0.35:
                        n["y"] = round(min(n["y"] - 0.85, -0.35), 3)
                    for seg in n["rail"]:
                        if abs(float(seg[2]) - bad_b) <= 1.25 and seg[1] > -0.35:
                            seg[1] = round(min(seg[1] - 0.85, -0.35), 3)

    def _resolve_all_spatial_collisions() -> bool:
        """クロス・非クロス・レール中間節を含む全オブジェクト間の空間衝突(dt<=0.11s, dist<1.55sq)を完全ゼロ化！"""
        nonlocal notes
        fixed_any = False
        for _ in range(6):
            pts: list[tuple[float, int, str, int | None]] = []
            for n_idx, n in enumerate(notes):
                pts.append((float(n["beat"]) * spb, n_idx, "head", None))
                for s_i, seg in enumerate(n.get("rail", [])):
                    pts.append((float(seg[2]) * spb, n_idx, "seg", s_i))
            pts.sort(key=lambda p: p[0])

            drop_idxs: set[int] = set()
            moved = False
            for i in range(len(pts)):
                t1, id1, k1, si1 = pts[i]
                if id1 in drop_idxs:
                    continue
                n1 = notes[id1]
                x1, y1 = (float(n1["x"]), float(n1["y"])) if k1 == "head" else (float(n1["rail"][si1][0]), float(n1["rail"][si1][1]))
                b1 = float(n1["beat"]) if k1 == "head" else float(n1["rail"][si1][2])
                for j in range(i + 1, len(pts)):
                    t2, id2, k2, si2 = pts[j]
                    if t2 - t1 > 0.145:
                        break
                    if id1 == id2 or id2 in drop_idxs:
                        continue
                    n2 = notes[id2]
                    x2, y2 = (float(n2["x"]), float(n2["y"])) if k2 == "head" else (float(n2["rail"][si2][0]), float(n2["rail"][si2][1]))
                    b2 = float(n2["beat"]) if k2 == "head" else float(n2["rail"][si2][2])
                    dist = math.hypot(x2 - x1, y2 - y1)

                    is_cross_pair = (
                        {n1["type"], n2["type"]} == {"right", "left"}
                        and ((n1["type"] == "right" and x1 < x2 - 0.5) or (n2["type"] == "right" and x2 < x1 - 0.5))
                    )
                    need_fix = ((t2 - t1 <= 0.115) and dist < 1.58) or (is_cross_pair and abs(y2 - y1) < 1.35 and dist < 1.85)
                    if not need_fix:
                        continue

                    fixed_any = True
                    # 片方がレール節で他方が単発ヘッドなら、単発ヘッド側を安全側へ押し出す（押せないならクリーンに除去）
                    if k1 == "seg" and k2 == "head" and "rail" not in n2:
                        dx = x2 - x1
                        dy = y2 - y1
                        push_dir = (1.0 if n2["type"] == "right" else -1.0) if abs(dx) < 0.3 else math.copysign(1.0, dx)
                        cand_x, cand_y = wall_safe_xy(n2["type"], b2, x1 + push_dir * 1.95, y2 + (0.6 if dy >= 0 else -0.6))
                        if math.hypot(cand_x - x1, cand_y - y1) >= 1.65:
                            n2["x"], n2["y"] = round(cand_x, 3), round(cand_y, 3)
                            moved = True
                        else:
                            drop_idxs.add(id2)
                    elif k2 == "seg" and k1 == "head" and "rail" not in n1:
                        dx = x1 - x2
                        dy = y1 - y2
                        push_dir = (1.0 if n1["type"] == "right" else -1.0) if abs(dx) < 0.3 else math.copysign(1.0, dx)
                        cand_x, cand_y = wall_safe_xy(n1["type"], b1, x2 + push_dir * 1.95, y1 + (0.6 if dy >= 0 else -0.6))
                        if math.hypot(cand_x - x2, cand_y - y2) >= 1.65:
                            n1["x"], n1["y"] = round(cand_x, 3), round(cand_y, 3)
                            moved = True
                        else:
                            drop_idxs.add(id1)
                    elif is_cross_pair:
                        # クロス時は上下に明確分離 (+0.72 / -1.78)
                        r_n, r_k, r_si, r_b = (n1, k1, si1, b1) if n1["type"] == "right" else (n2, k2, si2, b2)
                        l_n, l_k, l_si, l_b = (n2, k2, si2, b2) if n1["type"] == "right" else (n1, k1, si1, b1)
                        rx_c, ry_c = (float(r_n["x"]), float(r_n["y"])) if r_k == "head" else (float(r_n["rail"][r_si][0]), float(r_n["rail"][r_si][1]))
                        lx_c, ly_c = (float(l_n["x"]), float(l_n["y"])) if l_k == "head" else (float(l_n["rail"][l_si][0]), float(l_n["rail"][l_si][1]))
                        if ry_c >= ly_c:
                            rx_n, ry_n = wall_safe_xy("right", r_b, rx_c, max(ry_c, 0.65))
                            lx_n, ly_n = wall_safe_xy("left", l_b, lx_c, min(ly_c, -1.85))
                        else:
                            rx_n, ry_n = wall_safe_xy("right", r_b, rx_c, min(ry_c, -1.85))
                            lx_n, ly_n = wall_safe_xy("left", l_b, lx_c, max(ly_c, 0.65))
                        if r_k == "head":
                            r_n["x"], r_n["y"] = round(rx_n, 3), round(ry_n, 3)
                        else:
                            r_n["rail"][r_si][0], r_n["rail"][r_si][1] = round(rx_n, 3), round(ry_n, 3)
                        if l_k == "head":
                            l_n["x"], l_n["y"] = round(lx_n, 3), round(ly_n, 3)
                        else:
                            l_n["rail"][l_si][0], l_n["rail"][l_si][1] = round(lx_n, 3), round(ly_n, 3)
                        moved = True
                    else:
                        # 通常ヘッド同士の近接：左右に自然分離（1.85sq確保）
                        mid_x = 0.5 * (x1 + x2)
                        s1 = 1.0 if (n1["type"] == "right" or (n1["type"] != "left" and x1 >= x2)) else -1.0
                        s2 = -s1
                        nx1, ny1 = wall_safe_xy(n1["type"], b1, mid_x + s1 * 0.98, y1)
                        nx2, ny2 = wall_safe_xy(n2["type"], b2, mid_x + s2 * 0.98, y2)
                        if math.hypot(nx2 - nx1, ny2 - ny1) >= 1.60:
                            if k1 == "head":
                                n1["x"], n1["y"] = round(nx1, 3), round(ny1, 3)
                            else:
                                n1["rail"][si1][0], n1["rail"][si1][1] = round(nx1, 3), round(ny1, 3)
                            if k2 == "head":
                                n2["x"], n2["y"] = round(nx2, 3), round(ny2, 3)
                            else:
                                n2["rail"][si2][0], n2["rail"][si2][1] = round(nx2, 3), round(ny2, 3)
                            moved = True
                        elif "rail" not in n2:
                            drop_idxs.add(id2)
                        elif "rail" not in n1:
                            drop_idxs.add(id1)
                        else:
                            drop_idxs.add(id2)
            if drop_idxs:
                notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_idxs]
            elif not moved:
                break
        return fixed_any

    def _resolve_visual_overlaps() -> None:
        """奥行き視界重なり(0.06〜0.34s内で別ヘッドと距離<0.82sq)を進行接線/外側へ軽く開いて視認性クリア！"""
        for _ in range(3):
            moved = False
            for i in range(len(notes)):
                n1 = notes[i]
                t1 = float(n1["beat"]) * spb
                x1, y1 = float(n1["x"]), float(n1["y"])
                for j in range(i + 1, len(notes)):
                    n2 = notes[j]
                    t2 = float(n2["beat"]) * spb
                    dt = t2 - t1
                    if dt > 0.34:
                        break
                    if dt < 0.055 or "rail" in n2:
                        continue
                    x2, y2 = float(n2["x"]), float(n2["y"])
                    dist = math.hypot(x2 - x1, y2 - y1)
                    if dist >= 0.78:
                        continue
                    # 重なりを外側＆少し上下へずらして奥のノーツをはっきり見せる（壁際で押し戻される場合は内側へ逃がす）
                    ang_s = (0.65 if n2["type"] == "right" else 2.49) + (j % 4) * 0.55
                    for a_try in (ang_s, ang_s + math.pi, ang_s + math.pi * 0.5, ang_s - math.pi * 0.5):
                        cand_x, cand_y = wall_safe_xy(n2["type"], float(n2["beat"]), x1 + 0.98 * math.cos(a_try), y1 + 0.98 * math.sin(a_try))
                        if math.hypot(cand_x - x1, cand_y - y1) >= 0.82:
                            n2["x"], n2["y"] = round(cand_x, 3), round(cand_y, 3)
                            moved = True
                            break
            if not moved:
                break

    _enforce_smh_zero_warnings()

    for _pass in range(4):
        # (a) 速度リミッタ（無理な引き戻しで重複させないよう、速度超過かつ短時間の大ワープ単発は間引く）
        for _ in range(18):
            to_drop: set[int] = set()
            changed = False
            for hand in ("right", "left", "single", "both"):
                seq = []
                for n_idx, n in enumerate(notes):
                    if n["type"] == hand:
                        seq.append(("head", n_idx, n, None, float(n["beat"])))
                        for idx, seg in enumerate(n.get("rail", [])):
                            seq.append(("seg", n_idx, n, idx, float(seg[2])))
                seq.sort(key=lambda x: x[4])
                for (k1, idx1, n1, i1, b1), (k2, idx2, n2, i2, b2) in zip(seq, seq[1:]):
                    if idx1 in to_drop or idx2 in to_drop:
                        continue
                    dt = (b2 - b1) * spb
                    if dt <= 1e-4 or dt > 1.2:
                        continue
                    x1, y1 = (n1["x"], n1["y"]) if k1 == "head" else (n1["rail"][i1][0], n1["rail"][i1][1])
                    x2, y2 = (n2["x"], n2["y"]) if k2 == "head" else (n2["rail"][i2][0], n2["rail"][i2][1])
                    dist = math.hypot(x2 - x1, y2 - y1)
                    max_dist = max_v * dt * 0.94
                    if dist > max_dist:
                        if idx1 != idx2 and dt < 0.15 and dist > max_v * dt * 1.9 and "rail" not in n2:
                            to_drop.add(idx2)
                        else:
                            ratio = max_dist / dist
                            nx, ny = wall_safe_xy(hand, b2, x1 + (x2 - x1) * ratio, y1 + (y2 - y1) * ratio)
                            if math.hypot(nx - x1, ny - y1) > max_v * dt * 0.99:
                                if idx1 != idx2 and "rail" not in n2:
                                    to_drop.add(idx2)
                                else:
                                    mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                                    nx1, ny1 = _sanitize_smh_xy(hand, mx + (x1 - mx) * 0.35, my + (y1 - my) * 0.35)
                                    nx2, ny2 = _sanitize_smh_xy(hand, mx + (x2 - mx) * 0.35, my + (y2 - my) * 0.35)
                                    changed = True
                                    if k1 == "head":
                                        n1["x"], n1["y"] = round(nx1, 3), round(ny1, 3)
                                    else:
                                        n1["rail"][i1][0], n1["rail"][i1][1] = round(nx1, 3), round(ny1, 3)
                                    if k2 == "head":
                                        n2["x"], n2["y"] = round(nx2, 3), round(ny2, 3)
                                    else:
                                        n2["rail"][i2][0], n2["rail"][i2][1] = round(nx2, 3), round(ny2, 3)
                            else:
                                changed = True
                                if k2 == "head":
                                    n2["x"], n2["y"] = round(nx, 3), round(ny, 3)
                                else:
                                    n2["rail"][i2][0], n2["rail"][i2][1] = round(nx, 3), round(ny, 3)
            if to_drop:
                notes = [n for i, n in enumerate(notes) if i not in to_drop]
            elif not changed:
                break

        _enforce_smh_zero_warnings()
        had_col = _resolve_all_spatial_collisions()
        if _pass == 1:
            _resolve_visual_overlaps()
        _enforce_same_hand_min_gap()
        if not had_col and _pass >= 2:
            break

    # 最終不変条件チェック（空間衝突0・同手重複0・SMH警告0を最終確定！）
    for _ in range(3):
        _enforce_smh_zero_warnings()
        had_c = _resolve_all_spatial_collisions()
        _enforce_same_hand_min_gap()
        if not had_c:
            break

    clean_notes: list[dict[str, Any]] = [
        {k: v for k, v in n.items() if not k.startswith("_")} for n in notes
    ]
    walls.sort(key=lambda w: w["beat"])
    return {"notes": clean_notes, "walls": walls}


def build_chart_from_analysis(
    analysis_path: Path,
    *,
    name: str,
    artist: str,
    audio_path: str,
    cover_path: str | None = None,
    difficulties: tuple[str, ...] = ("Normal", "Hard", "Expert", "Master"),
    output_path: Path | None = None,
) -> Path:
    analysis = json.loads(analysis_path.read_text(encoding="utf-8"))
    bookmarks = [
        {"beat": int(s["beat_start"]), "name": f"Bar {s['bar_start']} ({s['role']})"}
        for s in analysis.get("sections", [])
    ]
    chart_doc: dict[str, Any] = {
        "name": name,
        "artist": artist,
        "mapper": "AI Body-First Choreography Mapper v10",
        "bpm": float(analysis["bpm"]),
        "offset_ms": int(analysis["offset_ms"]),
        "audio_path": audio_path,
        "cover_path": cover_path,
        "bookmarks": bookmarks,
        "difficulties": {d: generate_difficulty_from_analysis(analysis, d) for d in difficulties},
    }
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = CHARTS_DIR / f"{artist} - {name}.chart.json"
    output_path.write_text(json.dumps(chart_doc, ensure_ascii=False, indent=2), encoding="utf-8")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Body-First身体軌道×曲調別ダンス語彙×重なりゼロ物理モデルから譜面JSONを生成 (v10)")
    parser.add_argument("analysis", type=Path, help="入力 .analysis.json")
    parser.add_argument("--name", required=True, help="曲名")
    parser.add_argument("--artist", required=True, help="アーティスト名")
    parser.add_argument("--audio", required=True, help="元音源の相対パス (sources/...)")
    parser.add_argument("--cover", default=None, help="カバー画像の相対パス (covers/...)")
    parser.add_argument("-o", "--output", type=Path, default=None, help="出力 .chart.json パス")
    args = parser.parse_args()

    out = build_chart_from_analysis(
        args.analysis,
        name=args.name,
        artist=args.artist,
        audio_path=args.audio,
        cover_path=args.cover,
        output_path=args.output,
    )
    print(f"Generated chart: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
