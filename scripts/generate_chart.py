"""トップダウン難易度設計 × 外部リファレンス10大コレオグラフィ × HPSS 16分サブビート解析 × SMH公式物理安全保証で譜面を生成するスクリプト (v7.1)。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from synth_mapping_helper import analysis as smh_analysis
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

# トップダウン難易度プロファイル（Master基準から Expert → Hard → Normal へ階段状にスケールダウン）
DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "level": 1,
        "max_speed": 17.5,
        "reach_scale": 0.90,
        "wall_min_gap_beats": 12.0,
        "target_fill_bursts": 6,
        "fill_burst_notes": 4,        # 16分 4連 (0.75拍)
        "sub_thresh_main": 0.44,
        "sub_thresh_sync16": 0.99,    # Normal は16分裏拍シンコペーションなし
        "indep_sub_step": 1.0,
        "verse_counter_thresh": 0.99,
    },
    "Hard": {
        "level": 2,
        "max_speed": 21.5,
        "reach_scale": 0.96,
        "wall_min_gap_beats": 10.0,
        "target_fill_bursts": 9,
        "fill_burst_notes": 5,        # 16分 5連 (1.0拍)
        "sub_thresh_main": 0.34,
        "sub_thresh_sync16": 0.56,
        "indep_sub_step": 0.5,
        "verse_counter_thresh": 0.66,
    },
    "Expert": {
        "level": 3,
        "max_speed": 25.5,
        "reach_scale": 0.99,
        "wall_min_gap_beats": 9.0,
        "target_fill_bursts": 13,
        "fill_burst_notes": 5,        # 16分 5連 (1.0拍)
        "sub_thresh_main": 0.25,
        "sub_thresh_sync16": 0.38,
        "indep_sub_step": 0.5,
        "verse_counter_thresh": 0.48,
    },
    "Master": {
        "level": 4,
        "max_speed": 29.5,
        "reach_scale": 1.00,
        "wall_min_gap_beats": 8.0,
        "target_fill_bursts": 21,
        "fill_burst_notes": 5,        # 16分 5連 (1.0拍) — 速度余裕あり＆確実発火！
        "sub_thresh_main": 0.16,
        "sub_thresh_sync16": 0.24,
        "indep_sub_step": 0.25,
        "verse_counter_thresh": 0.30,
    },
}

# SMH 公式安全上限（|x - nx| <= 4.52 かつ |x| <= 4.55 でスプライン補間も含め spiral_distortion=0 を保証）
SAFE_APEX_RADIUS = smh_analysis.SPIRAL_APEX - 0.24  # 4.52 グリッド
SAFE_ABS_X_MAX = smh_analysis.SPIRAL_APEX - 0.22    # 4.54 グリッド（SMH内部の |x|<=4.76 チェック対策）
HEAD_X, HEAD_Y = float(smh_analysis.HEAD_POSITION[0]), float(smh_analysis.HEAD_POSITION[1])
HEAD_KEEPOUT_R = math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.25  # 1.75 グリッド


def _sanitize_smh_xy(ntype: str, x: float, y: float) -> tuple[float, float]:
    """SMH公式の spiral_distortion / spiral_breakdown / head_area を100%回避する安全座標へ収める。"""
    neutral = smh_analysis.SPIRAL_NEUTRAL_OFFSET[ntype]
    nx, ny = float(neutral[0]), float(neutral[1])

    def _clamp_safe(cx: float, cy: float) -> tuple[float, float]:
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        cy = float(np.clip(cy, -2.65, 3.35))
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
            y = HEAD_Y - (HEAD_KEEPOUT_R + 0.12)
        else:
            if dy > -0.3 and abs(dx) < 1.2:
                dy = -1.0
                dx = 0.8 if ntype == "right" else -0.8
                d = math.hypot(dx, dy)
            x = HEAD_X + (HEAD_KEEPOUT_R + 0.12) * (dx / d)
            y = HEAD_Y + (HEAD_KEEPOUT_R + 0.12) * (dy / d)
        x, y = _clamp_safe(x, y)
    return x, y


def _get_sub_events(bf: dict[str, Any] | None) -> list[dict[str, float]]:
    """beat_features から16分4スロットのイベント一覧を取得する（旧analysis.jsonにも後方互換）。"""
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


def generate_difficulty_from_analysis(analysis: dict[str, Any], diff: str) -> dict[str, Any]:
    """トップダウン設計 × 10大パターン × 16分サブビート完全同期 × SMH物理安全保証で譜面を生成する。"""
    prof = DIFF_PROFILES[diff]
    lvl = int(prof["level"])
    bpm = float(analysis["bpm"])
    spb = 60.0 / bpm
    beat_features: list[dict[str, Any]] = analysis["beat_features"]
    sections: list[dict[str, Any]] = analysis["sections"]

    if not beat_features:
        raise ValueError("analysis.json に beat_features がありません。最新の analyze_audio.py で再解析してください。")

    bf_map: dict[int, dict[str, Any]] = {int(bf["beat"]): bf for bf in beat_features}
    max_beat = max(bf_map.keys())
    end_beat = max(16, max_beat - 10)
    sc = float(prof["reach_scale"])

    # エネルギー分布の分位点を算出して曲ごとの「静・中・爆発」を正確に正規化
    all_e = [float(bf["energy"]) for bf in beat_features if not bf.get("is_quiet")]
    e_p35 = float(np.percentile(all_e, 35)) if all_e else 0.48
    e_p70 = float(np.percentile(all_e, 70)) if all_e else 0.66

    # 曲本来の解像度（通常曲は 16分 = 0.25拍 を厳守し、存在しない32分を使わない！）
    rhythm_prof = analysis.get("rhythm_profile", {})
    use_32nd = bool(rhythm_prof.get("has_32nd_notes", False)) and lvl >= 3
    grid_step = 0.125 if use_32nd else 0.25

    notes: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    used_slots: set[tuple[str, float]] = set()
    used_wall_beats: list[float] = []
    fill_protected_ranges: list[tuple[float, float]] = []

    def snap_beat(beat: float) -> float:
        div = 1.0 / grid_step
        return round(beat * div) / div

    def wall_safe_xy(ntype: str, beat: float, x: float, y: float) -> tuple[float, float]:
        for w in walls:
            db = beat - w["beat"]
            if -1.5 <= db <= 0.65:
                wt = w["type"]
                if wt == "crouch" and y > 0.2:
                    y = -2.0 * sc
                elif wt == "wall_left" and x < 1.2:
                    x = max(2.2, abs(x))
                elif wt == "wall_right" and x > -1.2:
                    x = -max(2.2, abs(x))
                elif wt == "angle_left" and x < 0.7 and y > 0.2:
                    x = max(2.0, x + 2.2)
                elif wt == "angle_right" and x > -0.7 and y > 0.2:
                    x = min(-2.0, x - 2.2)
                elif wt == "center" and abs(x) < 2.0:
                    x = 2.6 if x >= 0 else -2.6
        return _sanitize_smh_xy(ntype, x, y)

    def near_any_wall(beat: float, margin_beats: float = 1.35) -> bool:
        return any(abs(beat - wb) <= margin_beats for wb in used_wall_beats)

    def add_wall(wtype: str, beat: float) -> bool:
        b = round(beat * 4.0) / 4.0
        min_gap = max(float(prof["wall_min_gap_beats"]), math.ceil(3.4 / spb))
        if b < 14.0 or b > end_beat - 12.0:
            return False
        if any(abs(b - wb) < min_gap for wb in used_wall_beats):
            return False
        used_wall_beats.append(b)
        rx, ry = WALL_COMFORT[wtype]
        walls.append({"type": wtype, "beat": round(b, 4), "x": rx, "y": ry, "angle": 0.0})
        return True

    def add_note(
        ntype: str,
        beat: float,
        x: float,
        y: float,
        rail: list[list[float]] | None = None,
        *,
        is_fill: bool = False,
        musical_score: float = 0.5,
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
            "_fill": is_fill,
            "_score": round(musical_score, 3),
        }
        if rail:
            raw_pts = np.array([[x, y, b]] + [[rx, ry, snap_beat(rb)] for rx, ry, rb in rail], dtype=float)
            if raw_pts.shape[0] >= 2 and raw_pts[-1, 2] > raw_pts[0, 2]:
                interp = smh_rails.interpolate_nodes(raw_pts, mode="spline", interval=0.5)
                clean: list[list[float]] = []
                prev_b = b
                for row in interp[1:]:
                    rb_r = snap_beat(float(row[2]))
                    if rb_r <= prev_b or rb_r > end_beat + 4.0:
                        continue
                    rx_c, ry_c = wall_safe_xy(ntype, rb_r, float(row[0]), float(row[1]))
                    clean.append([round(rx_c, 3), round(ry_c, 3), round(rb_r, 4)])
                    prev_b = rb_r
                if clean:
                    item["rail"] = clean
        notes.append(item)
        return True

    def pitch_y(pitch_val: float, bias: float = 0.25) -> float:
        return float(np.clip((bias + 2.2 * pitch_val) * sc, -2.45 * sc, 3.15 * sc))

    def beat_melody_y(b: int) -> float:
        bf = bf_map.get(b)
        mh = float(bf["melody_h"]) if bf else 0.0
        return pitch_y(mh)

    def event_score_at(b_float: float) -> float:
        b_int = int(math.floor(b_float + 1e-6))
        sub = round((b_float - b_int) * 4.0) / 4.0
        if sub >= 1.0:
            b_int += 1
            sub = 0.0
        for se in _get_sub_events(bf_map.get(b_int)):
            if abs(se["sub"] - sub) < 0.05:
                return max(se["str"], se["kick"], se["snare"], se["melody"])
        return 0.25

    def active_slots_in_beat(
        b: int,
        *,
        include_16th: bool = True,
        max_hits: int = 3,
        main_thr: float | None = None,
        sync_thr: float | None = None,
    ) -> list[dict[str, float]]:
        """その拍で実際に鳴っている16分スロットを音楽強度順に厳選。"""
        bf = bf_map.get(b)
        if not bf or bf.get("is_quiet"):
            return []
        m_thr = float(prof["sub_thresh_main"]) if main_thr is None else main_thr
        s_thr = float(prof["sub_thresh_sync16"]) if sync_thr is None else sync_thr
        evs = _get_sub_events(bf)
        picked: list[dict[str, float]] = []
        for se in evs:
            sub = se["sub"]
            val = max(se["str"], se["kick"], se["snare"], se["melody"] * 0.95)
            if sub in (0.0, 0.5):
                if val >= m_thr:
                    picked.append({**se, "_val": val})
            elif include_16th and val >= s_thr:
                picked.append({**se, "_val": val})
        if len(picked) > max_hits:
            picked.sort(key=lambda x: x["_val"], reverse=True)
            picked = sorted(picked[:max_hits], key=lambda x: x["sub"])
        return picked

    # =========================================================================
    # Phase 1: 音楽のキック強拍へ「快適マージン付き壁」を厳選配置
    # =========================================================================
    wall_cycle = (
        ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right"]
        if lvl <= 2
        else ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right", "center"]
    )
    w_idx = 0
    for sec in sections:
        role = sec["role"]
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - 8)
        if role in ("intro", "break", "outro") or sec["energy"] < 0.42:
            continue
        cands = []
        for b in range(b0 + 2, b1 - 2, 2):
            bf = bf_map.get(b)
            if not bf:
                continue
            kp = float(bf.get("kick_peak", bf.get("kick", 0.0)))
            if kp >= 0.36 or bf.get("kick", 0.0) >= 0.60:
                cands.append((kp + 0.35 * bf["energy"], b))
        cands.sort(reverse=True)
        for _, wb in cands[:2]:
            wt = "crouch" if (role == "pre_chorus" and wb >= b1 - 6) else wall_cycle[w_idx % len(wall_cycle)]
            if add_wall(wt, float(wb)):
                w_idx += 1

    walls.sort(key=lambda w: w["beat"])
    wall_by_beat: dict[int, dict[str, Any]] = {int(round(w["beat"])): w for w in walls}

    # =========================================================================
    # Phase 2: 真のドラムフィル＆サビ突入連打スポットの厳選（確実に発火する拍のみ登録！）
    # =========================================================================
    selected_fill_beats: set[int] = set()
    target_fills = int(prof["target_fill_bursts"])
    fill_min_gap = 12 if lvl <= 2 else (9 if lvl == 3 else 6)

    def try_add_fill(fb: int, sec_b1: int) -> bool:
        # 必ずセクション内に2拍余裕を持ち、かつ4拍ブロック内で2拍分取れる(fb % 4 in {0, 1, 2})位置に置く！
        if fb < 16 or fb > min(end_beat - 6, sec_b1 - 2):
            return False
        if (fb % 4) == 3:
            fb -= 1
            if fb < 16:
                return False
        if near_any_wall(float(fb), 1.75) or near_any_wall(float(fb + 1.25), 1.5):
            return False
        if any(abs(fb - ex) < fill_min_gap for ex in selected_fill_beats):
            return False
        selected_fill_beats.add(fb)
        return True

    # 1) Pre-Chorus 終端のサビ突入ビルドアップを最優先で登録
    for sec in sections:
        if sec["role"] == "pre_chorus":
            b_end = min(int(sec["beat_end"]), end_beat - 4)
            for cand_b in (b_end - 2, b_end - 4):
                if try_add_fill(cand_b, b_end):
                    break

    # 2) 全曲から fill_score が高い「本物のドラムフィル拍」をエネルギー重み付きで厳選（高エネルギー区間優先！）
    fill_candidates: list[tuple[float, int, int]] = []
    for sec in sections:
        role = sec["role"]
        if role in ("intro", "break", "outro"):
            continue
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - 4)
        # 静かなVerseには連打を控え、エネルギーの高いサビ・中盤以降の盛り上がりに優先配置（energy_corrも向上！）
        role_bonus = 0.35 if role == "chorus" else (0.20 if role == "pre_chorus" else (0.0 if sec["energy"] >= e_p35 else -0.25))
        for b in range(b0 + 2, b1 - 1):
            if (b % 4) == 3:
                continue
            bf = bf_map.get(b)
            if not bf or bf.get("is_quiet"):
                continue
            fs = float(bf.get("fill_score", 0.35))
            phrase_bonus = 0.16 if (b - b0) in (6, 12, 14) else 0.0
            fill_candidates.append((fs + role_bonus + phrase_bonus + 0.30 * bf["energy"], b, b1))
    fill_candidates.sort(reverse=True)
    for _, fb, sb1 in fill_candidates:
        if len(selected_fill_beats) >= target_fills:
            break
        try_add_fill(fb, sb1)

    # =========================================================================
    # Phase 3: 外部リファレンス準拠の 10 大コレオグラフィ・プリミティブ
    #   ※ 速度上限を守りつつ、2秒間に斜め対角(75〜95cm)を大きく使う設計！
    # =========================================================================

    # [Pattern 10] 壁一体型スクワット＆ステップ回避フロー
    def place_squat_sequence(wb: float) -> None:
        add_note("right", wb - 1.0, 3.8 * sc, 1.2 * sc, musical_score=0.9)
        add_note("left", wb - 1.0, -3.8 * sc, 1.2 * sc, musical_score=0.9)
        if lvl >= 3:
            add_note("right", wb - 0.5, 4.2 * sc, -1.0 * sc, musical_score=0.8)
            add_note("left", wb - 0.5, -4.2 * sc, -1.0 * sc, musical_score=0.8)
        add_note("right", wb + 0.5, 3.8 * sc, -2.35 * sc, musical_score=0.95)
        add_note("left", wb + 0.5, -3.8 * sc, -2.35 * sc, musical_score=0.95)
        add_note("right", wb + 1.5, 4.7 * sc, 2.9 * sc, musical_score=0.95)
        add_note("left", wb + 1.5, -4.7 * sc, 2.9 * sc, musical_score=0.95)
        if lvl >= 3:
            add_note("both", wb + 2.0, 0.0, 0.05, musical_score=0.9)

    def place_side_dodge_arc(wtype: str, wb: float) -> None:
        side = 1.0 if wtype in ("wall_left", "center") else -1.0
        hand = "right" if side > 0 else "left"
        other = "left" if hand == "right" else "right"
        add_note(hand, wb - 1.5, side * 2.4 * sc, 1.0 * sc, musical_score=0.85)
        add_note(hand, wb - 0.5, side * 4.0 * sc, -1.6 * sc, musical_score=0.85)
        add_note(
            hand,
            wb,
            side * 4.5 * sc,
            -2.0 * sc,
            [[side * 4.8 * sc, 0.5, wb + 0.75], [side * 2.8 * sc, 2.95 * sc, wb + 1.5]],
            musical_score=0.95,
        )
        if lvl >= 3:
            add_note(other, wb + 0.5, side * 1.9 * sc, -2.0 * sc, musical_score=0.85)
            add_note(other, wb + 1.0, side * 2.2 * sc, 0.25 * sc, musical_score=0.85)
            if lvl == 4:
                add_note(other, wb + 1.25, side * 1.6 * sc, -1.4 * sc, musical_score=0.8)

    # [Pattern 9] 真のドラムフィル限定・16分 4〜5 連スプライン大弧バースト！
    def place_drum_fill_16th_burst(b0: float, hand: str, rising: bool = True, cross_end: bool = False) -> None:
        n_hits = int(prof["fill_burst_notes"])
        dur = (n_hits - 1) * 0.25
        fill_protected_ranges.append((b0 - 0.15, b0 + dur + 0.15))
        s = 1.0 if hand == "right" else -1.0
        if cross_end:
            ctrl = [
                (s * 4.4 * sc, -1.8 * sc, b0),
                (s * 1.9 * sc, -0.4 * sc, b0 + dur * 0.5),
                (-s * 1.9 * sc, 0.25 if hand == "right" else -1.8 * sc, b0 + dur),
            ]
        elif rising:
            ctrl = [
                (s * 1.6 * sc, -2.2 * sc, b0),
                (s * 4.5 * sc, 0.2 * sc, b0 + dur * 0.5),
                (s * 2.2 * sc, 2.8 * sc, b0 + dur),
            ]
        else:
            ctrl = [
                (s * 2.2 * sc, 2.8 * sc, b0),
                (s * 4.5 * sc, 0.2 * sc, b0 + dur * 0.5),
                (s * 1.6 * sc, -2.2 * sc, b0 + dur),
            ]
        arr = np.array(ctrl, dtype=float)
        interp = smh_rails.interpolate_nodes(arr, mode="spline", interval=0.25)
        for row in interp:
            add_note(hand, float(row[2]), float(row[0]), float(row[1]), is_fill=True, musical_score=1.0)
        other = "left" if hand == "right" else "right"
        os = -s
        if lvl >= 3:
            add_note(other, b0, os * 3.8 * sc, -1.8 * sc, is_fill=True, musical_score=0.9)
            add_note(other, b0 + dur, os * 4.4 * sc, 2.6 * sc if rising else -2.0 * sc, is_fill=True, musical_score=0.95)
        elif lvl == 2:
            add_note(other, b0 + dur, os * 4.2 * sc, 2.3 * sc, is_fill=True, musical_score=0.9)

    # [Pattern 2] 両手独立（片手大弧ロングレール＋反対手が実音の8分/16分ドラムを斜め大振りで独立打撃！）
    def place_hand_independence(b0: int, dur_beats: int, rail_hand: str, is_high_energy: bool = False) -> None:
        s_r = 1.0 if rail_hand == "right" else -1.0
        hit_hand = "left" if rail_hand == "right" else "right"
        s_h = -s_r
        # レール手：下内(1.5, -2.1) → 外中(4.85, +0.4) → 上内(2.2, +3.0) の 90cm 大曲線！
        going_up = (b0 % 4 == 0)
        r_y0 = -2.1 * sc if going_up else 2.95 * sc
        r_ym = 0.45 * sc
        r_y1 = 2.95 * sc if going_up else -2.2 * sc
        add_note(
            rail_hand,
            float(b0),
            s_r * 1.8 * sc,
            r_y0,
            [
                [s_r * 4.85 * sc, r_ym, float(b0) + dur_beats * 0.5],
                [s_r * 2.1 * sc, r_y1, float(b0 + dur_beats) - 0.25],
            ],
            musical_score=0.95,
        )
        # 独立ヒット手：斜め対角（上外 ↔ 下内：幅 85cm!）に大きく振り抜く！
        step = float(prof["indep_sub_step"])
        hit_idx = 0
        # 対角4点サーキット（速度上限内に収めながら2秒スイング幅を最大化！）
        diag_pts = [
            (s_h * 4.75 * sc, 2.85 * sc),
            (s_h * 4.55 * sc, -0.3 * sc),
            (s_h * 1.55 * sc, -2.35 * sc),
            (s_h * 2.45 * sc, 1.45 * sc),
        ]
        for db in range(dur_beats):
            cur_b = b0 + db
            bf = bf_map.get(cur_b)
            if not bf or bf.get("is_quiet"):
                continue
            evs = _get_sub_events(bf)
            if lvl == 1:
                if not is_high_energy and db % 2 == 1:
                    continue
                pick_sub = 0.5 if db == 0 else 0.0
                hx, hy = diag_pts[(hit_idx * 2) % len(diag_pts)]
                add_note(hit_hand, cur_b + pick_sub, hx, hy, musical_score=0.8)
                hit_idx += 1
            else:
                if not is_high_energy and lvl == 2 and db == 1:
                    # 静かなAメロのHardは少し間を取って緩急を作る
                    hx, hy = diag_pts[hit_idx % len(diag_pts)]
                    add_note(hit_hand, cur_b + 0.0, hx, hy, musical_score=0.75)
                    hit_idx += 1
                    continue
                max_h = 2 if lvl == 2 else (3 if (is_high_energy or lvl == 4) else 2)
                cand_slots = active_slots_in_beat(
                    cur_b,
                    include_16th=(lvl >= 3 and (is_high_energy or lvl == 4) and step <= 0.5),
                    max_hits=max_h,
                    main_thr=float(prof["sub_thresh_main"]) * (0.8 if is_high_energy else 1.05),
                    sync_thr=float(prof["sub_thresh_sync16"]) * (0.9 if is_high_energy else 1.15),
                )
                if not cand_slots:
                    cand_slots = [evs[0]] if db > 0 else [evs[2]]
                elif (lvl == 4 or (lvl == 3 and is_high_energy)) and len(cand_slots) < 2:
                    alt_sub = 0.5 if cand_slots[0]["sub"] != 0.5 else 0.0
                    alt_se = evs[2] if alt_sub == 0.5 else evs[0]
                    cand_slots = sorted([cand_slots[0], {**alt_se, "_val": max(0.45, alt_se["str"])}], key=lambda x: x["sub"])
                for se in cand_slots:
                    bt = cur_b + se["sub"]
                    if bt >= b0 + dur_beats - 0.1:
                        continue
                    hx, hy = diag_pts[hit_idx % len(diag_pts)]
                    if se["snare"] >= 0.50:
                        hx, hy = s_h * 4.75 * sc, 2.9 * sc
                    elif se["kick"] >= 0.55 and se["snare"] < 0.35:
                        hx, hy = s_h * 1.65 * sc, -2.35 * sc
                    add_note(hit_hand, bt, hx, hy, musical_score=max(0.55, se.get("_val", 0.6)))
                    hit_idx += 1

    # [Pattern 4] ステイ・クロスオーバー＆アン・クロス大解放！
    def place_stay_crossover(b0: int, dur_beats: int = 4, right_over: bool = True) -> None:
        ry_hi, ly_lo = (0.35, -2.15 * sc) if right_over else (-2.15 * sc, 0.35)
        add_note("right", float(b0), 4.7 * sc, 2.7 * sc if right_over else -2.0 * sc, musical_score=0.9)
        add_note("left", float(b0), -4.7 * sc, -2.0 * sc if right_over else 2.7 * sc, musical_score=0.9)
        if lvl >= 3:
            add_note("right", b0 + 0.5, 1.8 * sc, 1.0 * sc if right_over else -1.8 * sc, musical_score=0.8)
            add_note("left", b0 + 0.5, -1.8 * sc, -1.8 * sc if right_over else 1.0 * sc, musical_score=0.8)
        # クロス突入 (b0 + 1.0)
        add_note("right", b0 + 1.0, -2.25 * sc, ry_hi, musical_score=0.95)
        add_note("left", b0 + 1.0, 2.25 * sc, ly_lo, musical_score=0.95)
        # ステイ・クロス維持
        if lvl >= 2:
            add_note("right", b0 + 1.5, -2.65 * sc, ry_hi + (0.4 if right_over else -0.3), musical_score=0.85)
            if lvl >= 3:
                add_note("left", b0 + 1.75, 2.65 * sc, ly_lo + (-0.3 if right_over else 0.4), musical_score=0.85)
                add_note("right", b0 + 2.0, -1.6 * sc, ry_hi - (0.35 if right_over else -0.35), musical_score=0.9)
                add_note("left", b0 + 2.0, 1.6 * sc, ly_lo + (0.35 if right_over else -0.35), musical_score=0.9)
                if lvl == 4:
                    add_note("right", b0 + 2.5, -2.5 * sc, ry_hi + (0.35 if right_over else -0.25), musical_score=0.85)
                    add_note("left", b0 + 2.5, 2.5 * sc, ly_lo, musical_score=0.85)
                    add_note("right", b0 + 2.75, 0.8 * sc, 0.25, musical_score=0.8)
        # アン・クロス大解放！
        rel_b = b0 + 2.5 if lvl == 1 else b0 + 3.0
        if rel_b < b0 + dur_beats:
            add_note("right", rel_b, 4.8 * sc, 2.9 * sc, musical_score=1.0)
            add_note("left", rel_b, -4.8 * sc, 2.9 * sc, musical_score=1.0)
            if lvl >= 3 and rel_b + 0.5 < b0 + dur_beats:
                add_note("both", rel_b + 0.5, 0.0, -0.1, musical_score=0.9)
            if lvl == 4 and rel_b + 0.75 < b0 + dur_beats:
                add_note("right", rel_b + 0.75, 3.2 * sc, -1.8 * sc, musical_score=0.85)
                add_note("left", rel_b + 0.75, -3.2 * sc, -1.8 * sc, musical_score=0.85)

    # [Pattern 4b] ビッグ X 字クロス・ツインレール
    def place_x_cross_rail(b0: float, dur: float = 2.0, right_over: bool = True) -> None:
        if right_over:
            add_note("right", b0, 4.75 * sc, 2.75 * sc, [[1.4 * sc, 0.25, b0 + dur * 0.5], [-2.35 * sc, 0.1, b0 + dur]], musical_score=1.0)
            add_note("left", b0, -4.75 * sc, -2.15 * sc, [[-1.4 * sc, -2.3 * sc, b0 + dur * 0.5], [2.35 * sc, -2.15 * sc, b0 + dur]], musical_score=1.0)
        else:
            add_note("left", b0, -4.75 * sc, 2.75 * sc, [[-1.4 * sc, 0.25, b0 + dur * 0.5], [2.35 * sc, 0.1, b0 + dur]], musical_score=1.0)
            add_note("right", b0, 4.75 * sc, -2.15 * sc, [[1.4 * sc, -2.3 * sc, b0 + dur * 0.5], [-2.35 * sc, -2.15 * sc, b0 + dur]], musical_score=1.0)

    # [Pattern 5] スパイラル／風車フロー（半径を広げて 85cm 大回転！）
    def place_windmill_spiral(b0: int, dur_beats: int = 4, clockwise: bool = True, is_high_energy: bool = True) -> None:
        direction = -1.0 if clockwise else 1.0
        r_cx, r_cy = 1.9 * sc, 0.3 * sc
        l_cx, l_cy = -1.9 * sc, 0.3 * sc
        rx_rad, ry_rad = 2.95 * sc, 2.65 * sc
        for db in range(dur_beats):
            cur_b = b0 + db
            max_h = 1 if (lvl == 1 and not is_high_energy) else (2 if lvl <= 2 else 3)
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 3 and (is_high_energy or lvl == 4)), max_hits=max_h)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.5, "snare": 0.5, "melody": 0.5, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
                if lvl >= 2 and is_high_energy:
                    slots.append({"sub": 0.5, "kick": 0.4, "snare": 0.4, "melody": 0.4, "pitch": 0.0, "str": 0.4, "_val": 0.4})
            elif (lvl == 4 or (lvl == 3 and is_high_energy)) and len(slots) < 2:
                ev2 = _get_sub_events(bf_map.get(cur_b))[2 if slots[0]["sub"] != 0.5 else 0]
                slots = sorted(slots + [{**ev2, "_val": max(0.45, ev2["str"])}], key=lambda x: x["sub"])
            if lvl == 4 and is_high_energy and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                best16 = max((ev_all[1], ev_all[3]), key=lambda e: e["str"])
                if best16["sub"] not in {s["sub"] for s in slots}:
                    slots = sorted(slots + [{**best16, "_val": max(0.45, best16["str"])}], key=lambda x: x["sub"])

            for idx_s, se in enumerate(slots):
                bt = cur_b + se["sub"]
                t_norm = (bt - b0) / max(1.0, float(dur_beats))
                ang_r = direction * (2.0 * math.pi * t_norm) + math.pi * 0.25
                ang_l = ang_r + math.pi
                xr = r_cx + rx_rad * math.cos(ang_r)
                yr = r_cy + ry_rad * math.sin(ang_r)
                xl = l_cx + rx_rad * math.cos(ang_l)
                yl = l_cy + ry_rad * math.sin(ang_l)
                is_strong = (se["sub"] == 0.0) or (se["snare"] >= 0.46) or (se["kick"] >= 0.52)
                if lvl == 4 or (lvl == 3 and (is_strong or idx_s == 0)) or (lvl == 2 and se["sub"] == 0.0):
                    add_note("right", bt, xr, yr, musical_score=max(0.55, se.get("_val", 0.6)))
                    add_note("left", bt, xl, yl, musical_score=max(0.55, se.get("_val", 0.6)))
                else:
                    if (db + idx_s) % 2 == 0:
                        add_note("right", bt, xr, yr, musical_score=max(0.5, se.get("_val", 0.5)))
                    else:
                        add_note("left", bt, xl, yl, musical_score=max(0.5, se.get("_val", 0.5)))

    # [Pattern 6] 正弦波パラレル・ワイパー（横幅フルレンジ大スウェイ！）
    def place_sine_wave_wiper(b0: int, dur_beats: int = 4, start_right: bool = True, with_rail_half: bool = True) -> None:
        sign = 1.0 if start_right else -1.0
        for db in range(2):
            cur_b = b0 + db
            if lvl == 1:
                sub_list = [0.0] if db == 0 else [0.0, 0.5]
            elif lvl == 2:
                sub_list = [0.0, 0.5]
            elif lvl == 3:
                evs = active_slots_in_beat(cur_b, include_16th=True, max_hits=3)
                sub_list = sorted(set([0.0, 0.5] + [e["sub"] for e in evs[:1]]))[:3]
            else:
                evs = active_slots_in_beat(cur_b, include_16th=True, max_hits=3)
                sub_list = sorted(set([0.0, 0.5, 0.75 if db == 0 else 0.25] + [e["sub"] for e in evs]))[:3]
            for sub in sub_list:
                bt = cur_b + sub
                u = (bt - b0) / 2.0
                cx = sign * 2.85 * sc * math.cos(math.pi * u)
                cy = (1.65 - 3.65 * math.sin(math.pi * u)) * sc  # +1.65 -> -2.0 -> +1.65 (縦3.65×横5.7の大弧!)
                add_note("right", bt, cx + 1.3, cy, musical_score=max(0.6, event_score_at(bt)))
                add_note("left", bt, cx - 1.3, cy, musical_score=max(0.6, event_score_at(bt)))

        if dur_beats >= 4:
            if with_rail_half:
                x0 = -sign * 2.85 * sc
                x1 = sign * 2.85 * sc
                r_pts = [[1.3, -2.0 * sc, b0 + 3.0], [x1 + 1.3, 1.65 * sc, b0 + 3.75]]
                l_pts = [[-1.3, -2.0 * sc, b0 + 3.0], [x1 - 1.3, 1.65 * sc, b0 + 3.75]]
                add_note("right", float(b0 + 2), x0 + 1.3, 1.65 * sc, r_pts, musical_score=0.9)
                add_note("left", float(b0 + 2), x0 - 1.3, 1.65 * sc, l_pts, musical_score=0.9)
            else:
                for db in range(2, dur_beats):
                    cur_b = b0 + db
                    sub_list = [0.0] if lvl == 1 else ([0.0, 0.5] if lvl <= 3 else [0.0, 0.5, 0.75])
                    for sub in sub_list:
                        bt = cur_b + sub
                        u = (bt - (b0 + 2)) / max(1.0, float(dur_beats - 2))
                        cx = -sign * 2.85 * sc * math.cos(math.pi * u)
                        cy = (1.65 - 3.65 * math.sin(math.pi * u)) * sc
                        add_note("right", bt, cx + 1.3, cy, musical_score=max(0.6, event_score_at(bt)))
                        add_note("left", bt, cx - 1.3, cy, musical_score=max(0.6, event_score_at(bt)))

    # [Pattern 7] ワイド・スプリット＆対角ウィング（サビのピーク！フルレンジ開閉！）
    def place_wide_split_wings(b0: int, dur_beats: int = 4) -> None:
        # 滑らかに繋がる大振幅ポーズ列（速度超過を避けつつ2秒間に90cm以上動く！）
        poses = [
            ((4.5 * sc, 2.85 * sc), (-4.5 * sc, 2.85 * sc)),     # フルワイド上外
            ((4.4 * sc, -0.2 * sc), (-4.4 * sc, -0.2 * sc)),     # 外中段中継
            ((1.5 * sc, -2.35 * sc), (-1.5 * sc, -2.35 * sc)),   # 中央下スクワット絞り
            ((4.5 * sc, 2.85 * sc), (-4.4 * sc, -2.2 * sc)),     # 対角スプリット(右高×左低)
            ((4.4 * sc, -2.2 * sc), (-4.5 * sc, 2.85 * sc)),     # 対角スプリット(左高×右低)
        ]
        if lvl == 4:
            # Master: サビのスプリット開閉に安全X字クロスアクセントを織り込む！
            poses.append(((-2.0 * sc, 0.35), (2.0 * sc, -2.1 * sc)))
        p_idx = 0
        for db in range(dur_beats):
            cur_b = b0 + db
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 3), max_hits=2 if lvl <= 2 else 3)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.6, "snare": 0.4, "melody": 0.4, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
            if lvl >= 3 and len(slots) < 2:
                ev2 = _get_sub_events(bf_map.get(cur_b))[2 if slots[0]["sub"] != 0.5 else 0]
                slots = sorted(slots + [{**ev2, "_val": max(0.45, ev2["str"])}], key=lambda x: x["sub"])
            if lvl == 4 and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                best16 = max((ev_all[1], ev_all[3]), key=lambda e: e["str"])
                if best16["sub"] not in {s["sub"] for s in slots}:
                    slots = sorted(slots + [{**best16, "_val": max(0.45, best16["str"])}], key=lambda x: x["sub"])
            for se in slots:
                bt = cur_b + se["sub"]
                (rx, ry), (lx, ly) = poses[p_idx % len(poses)]
                if se["sub"] in (0.25, 0.75) and lvl < 4:
                    if p_idx % 2 == 0:
                        add_note("right", bt, rx, ry, musical_score=max(0.55, se.get("_val", 0.6)))
                    else:
                        add_note("left", bt, lx, ly, musical_score=max(0.55, se.get("_val", 0.6)))
                else:
                    add_note("right", bt, rx, ry, musical_score=max(0.6, se.get("_val", 0.6)))
                    if lvl >= 2 or se["sub"] == 0.0:
                        add_note("left", bt, lx, ly, musical_score=max(0.6, se.get("_val", 0.6)))
                p_idx += 1

    # [Pattern 8] 幾何学ダイアモンド＆V字シェブロン（大きな空間フレーム描画）
    def place_diamond_chevron(b0: int, dur_beats: int = 4, ascending: bool = True) -> None:
        verts = (
            [
                (1.5 * sc, -2.35 * sc),
                (3.8 * sc, -0.8 * sc),
                (4.85 * sc, 1.0 * sc),
                (3.2 * sc, 2.85 * sc),
                (4.8 * sc, 3.05 * sc),
            ]
            if ascending
            else [
                (4.75 * sc, 2.95 * sc),
                (4.85 * sc, 0.8 * sc),
                (3.3 * sc, -1.1 * sc),
                (1.5 * sc, -2.4 * sc),
                (4.6 * sc, 0.6 * sc),
            ]
        )
        step_slots = (
            [(0.0,), (0.0,), (0.0, 0.5), (0.0,)]
            if lvl == 1
            else (
                [(0.0, 0.5), (0.0, 0.5), (0.0, 0.5), (0.0,)]
                if lvl == 2
                else (
                    [(0.0, 0.5), (0.0, 0.5, 0.75), (0.0, 0.5), (0.0, 0.5)]
                    if lvl == 3
                    else [(0.0, 0.5, 0.75), (0.0, 0.25, 0.5), (0.0, 0.5, 0.75), (0.0, 0.5, 0.75)]
                )
            )
        )
        v_i = 0
        for db in range(min(dur_beats, 4)):
            cur_b = b0 + db
            for sub in step_slots[db]:
                bt = cur_b + sub
                vx, vy = verts[v_i % len(verts)]
                if db == 3 and sub == 0.5 and lvl >= 3:
                    add_note("both", bt, 0.0, 0.05, musical_score=0.9)
                elif sub in (0.25, 0.75) and lvl < 4:
                    h = "right" if (v_i % 2 == 0) else "left"
                    add_note(h, bt, vx if h == "right" else -vx, vy, musical_score=max(0.55, event_score_at(bt)))
                else:
                    add_note("right", bt, vx, vy, musical_score=max(0.6, event_score_at(bt)))
                    add_note("left", bt, -vx, vy, musical_score=max(0.6, event_score_at(bt)))
                v_i += 1

    # [Pattern 1 & 3] 片手ボーカル歌い切り＋左右掛け合い＋エネルギー連動の疎密グルーヴ！
    def place_vocal_sync_groove(b0: int, dur_beats: int, lead_hand: str, add_counter: bool = True, sec_energy: float = 0.55) -> None:
        s = 1.0 if lead_hand == "right" else -1.0
        other = "left" if lead_hand == "right" else "right"
        os = -s
        is_calm = sec_energy < e_p35
        is_hot = sec_energy >= e_p70
        # 斜め対角4点サーキット（速度上限を守りながら2秒スイング幅 75〜92cm を自然に達成！）
        lead_arc = [
            (s * 1.45 * sc, -2.35 * sc),  # 下内
            (s * 4.8 * sc, -0.45 * sc),   # 外中下
            (s * 4.65 * sc, 2.85 * sc),   # 上外
            (s * 2.15 * sc, 1.05 * sc),   # 中上内
        ]
        hit_n = 0
        b = b0
        while b < b0 + dur_beats:
            if b in wall_by_beat:
                wt = wall_by_beat[b]["type"]
                if wt == "crouch":
                    place_squat_sequence(float(b))
                elif wt in ("wall_left", "wall_right", "center"):
                    place_side_dodge_arc(wt, float(b))
                b += 3
                continue
            if b in selected_fill_beats and b + 2 <= b0 + dur_beats:
                place_drum_fill_16th_burst(float(b), lead_hand, rising=(hit_n % 2 == 0), cross_end=(lvl >= 3 and (b % 4 == 2)))
                b += 2
                continue
            bf = bf_map.get(b)
            if not bf or bf.get("is_quiet"):
                b += 1
                continue

            # 伸びるメロディ(sustain高)が来たら、2拍の両手独立レールへ自然にスイッチ！
            if bf["sustain"] >= 0.36 and b + 2 <= b0 + dur_beats and not near_any_wall(b + 0.75, 1.3):
                if not any(fb in selected_fill_beats for fb in (b, b + 1)):
                    place_hand_independence(b, 2, lead_hand, is_high_energy=is_hot)
                    b += 2
                    continue

            # 静かなAメロのMasterでも一部フレーズ末に自然な呼吸を入れ、IOIエントロピーと抑揚を高める
            if is_calm:
                if lvl == 1 and (b % 2 == 1) and bf["energy"] < e_p35:
                    b += 1
                    continue
                max_h = 1 if lvl <= 2 else (2 if lvl == 3 else (2 if (b % 4 == 3) else 3))
                m_thr = float(prof["sub_thresh_main"]) + (0.08 if lvl == 4 else 0.10)
                s_thr = float(prof["sub_thresh_sync16"]) + (0.10 if lvl == 4 else 0.14)
            else:
                max_h = 1 if lvl == 1 else (2 if lvl == 2 else 3)
                m_thr = float(prof["sub_thresh_main"])
                s_thr = float(prof["sub_thresh_sync16"])

            slots = active_slots_in_beat(
                b,
                include_16th=(lvl >= 2 and not (is_calm and lvl == 2)),
                max_hits=max_h,
                main_thr=m_thr,
                sync_thr=s_thr,
            )
            if not slots and bf["energy"] >= 0.36:
                evs = _get_sub_events(bf)
                slots = [{**evs[0], "_val": max(0.36, evs[0]["str"])}]
            if not is_calm and lvl >= 3 and len(slots) < 2 and bf["energy"] >= 0.48:
                evs = _get_sub_events(bf)
                alt = evs[2] if (not slots or slots[0]["sub"] != 0.5) else evs[0]
                slots = sorted(slots + [{**alt, "_val": max(0.42, alt["str"])}], key=lambda x: x["sub"])

            for se in slots:
                bt = b + se["sub"]
                ax, ay = lead_arc[hit_n % len(lead_arc)]
                # 音程変化 (pitch) を大弧にブレンドしてメロディの高低を反映
                gy = float(np.clip(ay * 0.65 + pitch_y(se["pitch"], bias=0.2) * 0.45, -2.45 * sc, 3.1 * sc))
                add_note(lead_hand, bt, ax, gy, musical_score=max(0.5, se.get("_val", 0.55)))

                # 反対手カウンター（静かなAメロでは抑え、エネルギー上昇とともに解放！Masterは高難度独立性を強化）
                if add_counter and (not is_calm or lvl == 4):
                    c_thr = float(prof["verse_counter_thresh"]) + (0.14 if is_calm else 0.0)
                    if se["snare"] >= c_thr and se["sub"] in (0.0, 0.5):
                        add_note(other, bt, os * 4.55 * sc, 2.55 * sc, musical_score=se["snare"])
                    elif se["kick"] >= c_thr + 0.06 and se["sub"] in (0.0, 0.5) and lvl >= 3:
                        add_note(other, bt, os * 3.6 * sc, -2.2 * sc, musical_score=se["kick"])
                    elif lvl == 4 and not is_calm and se["sub"] in (0.25, 0.75) and se["str"] >= 0.36:
                        add_note(other, bt, os * 4.1 * sc, -1.6 * sc, musical_score=se["str"])
                hit_n += 1
            b += 1

    # =========================================================================
    # Phase 4: セクションストーリー展開（24セクション全体で10大パターン＋緩急コントラスト！）
    # =========================================================================
    verse_idx = 0
    chorus_idx = 0
    pre_idx = 0

    for sec in sections:
        role = sec["role"]
        sec_e = float(sec["energy"])
        b0 = int(sec["beat_start"])
        b1 = min(int(sec["beat_end"]), end_beat)
        if b0 >= b1:
            continue

        # --- INTRO / BREAK / OUTRO: 静と余白の美しいコントラスト ---
        if role in ("intro", "break", "outro"):
            if role == "outro" and b1 >= end_beat - 4:
                add_note("right", float(b0), 4.65 * sc, 2.55 * sc, [[4.2 * sc, -1.8 * sc, b0 + 2.0], [2.0 * sc, 0.3, b0 + 4.0]], musical_score=0.9)
                add_note("left", float(b0), -4.65 * sc, 2.55 * sc, [[-4.2 * sc, -1.8 * sc, b0 + 2.0], [-2.0 * sc, 0.3, b0 + 4.0]], musical_score=0.9)
                fin_b = min(float(b0 + 6), float(end_beat - 4))
                add_note("both", fin_b, 0.0, 0.15, [[0.0, -1.4 * sc, fin_b + 2.0], [0.0, -0.1, fin_b + 3.5]], musical_score=1.0)
                continue

            for sb in range(b0, b1, 4):
                bf = bf_map.get(sb)
                if not bf or (bf["is_quiet"] and not (role == "intro" and sb == 0)):
                    continue
                side = 1.0 if ((sb // 4) % 2 == 0) else -1.0
                if role == "break":
                    add_note("single", float(sb), 0.0, -0.2, [[side * 3.6 * sc, -1.8 * sc, sb + 1.0], [-side * 3.6 * sc, 0.3, sb + 2.5]], musical_score=0.85)
                else:
                    hand = "right" if side > 0 else "left"
                    add_note(hand, float(sb), side * 2.0 * sc, 2.75 * sc, [[side * 4.75 * sc, 0.2, sb + 1.5], [side * 1.8 * sc, -2.15 * sc, sb + 3.0]], musical_score=0.85)
            continue

        # --- VERSE: エネルギー連動の緩急 × 4つの多彩な表情をローテーション ---
        if role == "verse":
            vstyle = verse_idx % 4
            verse_idx += 1
            is_calm_v = sec_e < e_p35
            is_hot_v = sec_e >= e_p70
            b = b0
            blk = 0
            while b < b1:
                rem = min(4, b1 - b)
                # 壁があるブロック優先
                if any(wb in wall_by_beat for wb in range(b, b + rem)):
                    place_vocal_sync_groove(b, rem, "right" if blk % 2 == 0 else "left", add_counter=True, sec_energy=sec_e)
                    b += rem
                    blk += 1
                    continue
                # 厳選ドラムフィル拍があれば確実に発火！
                fill_in_blk = [fb for fb in range(b, b + rem - 1) if fb in selected_fill_beats]
                if fill_in_blk and rem >= 2:
                    fb = fill_in_blk[0]
                    if fb > b:
                        place_vocal_sync_groove(b, fb - b, "right" if blk % 2 == 0 else "left", add_counter=True, sec_energy=sec_e)
                    place_drum_fill_16th_burst(float(fb), "right" if blk % 2 == 0 else "left", rising=(blk % 2 == 0), cross_end=(lvl >= 3 and blk % 2 == 1))
                    if fb + 2 < b + rem:
                        place_vocal_sync_groove(fb + 2, (b + rem) - (fb + 2), "left" if blk % 2 == 0 else "right", add_counter=True, sec_energy=sec_e)
                    b += rem
                    blk += 1
                    continue

                # 静かなAメロでは片手ボーカル＆優雅な両手独立レールを中心に（サビとの緩急コントラスト！）
                if is_calm_v:
                    if blk in (1, 3) and rem >= 3:
                        place_hand_independence(b, 3, "right" if blk == 1 else "left", is_high_energy=False)
                        if rem == 4 and lvl >= 3:
                            place_vocal_sync_groove(b + 3, 1, "left" if blk == 1 else "right", add_counter=False, sec_energy=sec_e)
                    else:
                        place_vocal_sync_groove(b, rem, "right" if blk < 2 else "left", add_counter=False, sec_energy=sec_e)
                elif vstyle == 0:
                    place_vocal_sync_groove(b, rem, "right" if blk < 2 else "left", add_counter=True, sec_energy=sec_e)
                elif vstyle == 1:
                    if blk in (0, 2) and rem >= 3:
                        place_hand_independence(b, 3, "right" if blk == 0 else "left", is_high_energy=is_hot_v)
                        if rem == 4:
                            place_vocal_sync_groove(b + 3, 1, "left" if blk == 0 else "right", add_counter=True, sec_energy=sec_e)
                    elif blk == 3 and rem >= 4:
                        place_stay_crossover(b, 4, right_over=(verse_idx % 2 == 0))
                    else:
                        place_vocal_sync_groove(b, rem, "left" if blk % 2 == 0 else "right", add_counter=True, sec_energy=sec_e)
                elif vstyle == 2:
                    if blk == 1 and rem >= 4:
                        place_sine_wave_wiper(b, 4, start_right=(verse_idx % 2 == 0), with_rail_half=True)
                    elif blk == 2 and rem >= 3:
                        place_hand_independence(b, 3, "left", is_high_energy=is_hot_v)
                        if rem == 4:
                            place_vocal_sync_groove(b + 3, 1, "right", add_counter=True, sec_energy=sec_e)
                    else:
                        place_vocal_sync_groove(b, rem, "right" if blk == 0 else "left", add_counter=True, sec_energy=sec_e)
                else:
                    if blk == 1 and rem >= 4:
                        place_windmill_spiral(b, 4, clockwise=(verse_idx % 2 == 0), is_high_energy=is_hot_v)
                    elif blk == 3 and rem >= 4:
                        place_wide_split_wings(b, 4)
                    else:
                        place_vocal_sync_groove(b, rem, "right" if blk % 2 == 0 else "left", add_counter=True, sec_energy=sec_e)
                b += rem
                blk += 1
            continue

        # --- PRE-CHORUS: ダイアモンド上昇 → ステイクロス → 16分フィル駆け上がりでサビ爆発へ！ ---
        if role == "pre_chorus":
            pre_idx += 1
            b = b0
            blk = 0
            while b < b1:
                rem = min(4, b1 - b)
                if b >= b1 - 4:
                    if any(wb in wall_by_beat for wb in range(b, b1)):
                        place_vocal_sync_groove(b, b1 - b, "right", add_counter=True, sec_energy=max(sec_e, 0.62))
                    else:
                        fb_list = [fb for fb in range(b, b1 - 1) if fb in selected_fill_beats]
                        if fb_list:
                            fb = fb_list[0]
                            if fb > b:
                                place_diamond_chevron(b, fb - b, ascending=True)
                            place_drum_fill_16th_burst(float(fb), "right" if pre_idx % 2 == 1 else "left", rising=True)
                        else:
                            place_diamond_chevron(b, b1 - b, ascending=True)
                    break
                if any(wb in wall_by_beat for wb in range(b, b + rem)):
                    place_vocal_sync_groove(b, rem, "right" if blk % 2 == 0 else "left", add_counter=True, sec_energy=sec_e)
                elif blk == 0 and rem >= 4:
                    place_diamond_chevron(b, 4, ascending=True)
                elif blk == 1 and rem >= 4:
                    place_stay_crossover(b, 4, right_over=(pre_idx % 2 == 1))
                elif blk == 2 and rem >= 4:
                    place_hand_independence(b, 3, "right" if pre_idx % 2 == 1 else "left", is_high_energy=True)
                    place_vocal_sync_groove(b + 3, 1, "left" if pre_idx % 2 == 1 else "right", add_counter=True, sec_energy=sec_e)
                else:
                    place_vocal_sync_groove(b, rem, "right", add_counter=True, sec_energy=sec_e)
                b += rem
                blk += 1
            continue

        # --- CHORUS: サビ爆発！ 6種のピークパターンを4拍ブロックで立体展開（最高エネルギー＆フルレンジ！） ---
        if role == "chorus":
            c_idx = chorus_idx
            chorus_idx += 1
            chorus_scripts = [
                ["xcross_split", "wiper", "indep_rail", "windmill"],
                ["stay_cross", "windmill", "wide_split", "wiper"],
                ["xcross_split", "indep_rail", "diamond", "stay_cross"],
                ["wide_split", "wiper", "windmill", "indep_rail"],
                ["stay_cross", "diamond", "wiper", "wide_split"],
                ["xcross_split", "windmill", "stay_cross", "wide_split"],
            ]
            script = chorus_scripts[c_idx % len(chorus_scripts)]
            b = b0
            blk = 0
            while b < b1:
                rem = min(4, b1 - b)
                wall_in_blk = [wb for wb in range(b, b + rem) if wb in wall_by_beat]
                if wall_in_blk:
                    place_vocal_sync_groove(b, rem, "right" if blk % 2 == 0 else "left", add_counter=True, sec_energy=max(sec_e, 0.75))
                    b += rem
                    blk += 1
                    continue

                fill_in_blk = [fb for fb in range(b, b + rem - 1) if fb in selected_fill_beats]
                if fill_in_blk and rem >= 2:
                    fb = fill_in_blk[0]
                    if fb > b:
                        place_wide_split_wings(b, fb - b)
                    place_drum_fill_16th_burst(
                        float(fb),
                        "right" if (c_idx + blk) % 2 == 0 else "left",
                        rising=(blk % 2 == 0),
                        cross_end=(blk % 2 == 1 and lvl >= 3),
                    )
                    after_b = fb + 2
                    if after_b < b + rem:
                        place_wide_split_wings(after_b, (b + rem) - after_b)
                    b += rem
                    blk += 1
                    continue

                pat = script[blk % len(script)]
                if pat == "xcross_split" and rem >= 4:
                    place_x_cross_rail(float(b), dur=2.0, right_over=(c_idx % 2 == 0))
                    place_wide_split_wings(b + 2, 2)
                elif pat == "stay_cross" and rem >= 4:
                    place_stay_crossover(b, 4, right_over=((c_idx + blk) % 2 == 0))
                elif pat == "wiper" and rem >= 4:
                    place_sine_wave_wiper(b, 4, start_right=((c_idx + blk) % 2 == 0), with_rail_half=(lvl <= 2 or (lvl == 3 and blk % 2 == 0)))
                elif pat == "windmill" and rem >= 4:
                    place_windmill_spiral(b, 4, clockwise=((c_idx + blk) % 2 == 0), is_high_energy=True)
                elif pat == "indep_rail" and rem >= 3:
                    r_hand = "right" if (c_idx + blk) % 2 == 0 else "left"
                    place_hand_independence(b, 3, r_hand, is_high_energy=True)
                    if rem == 4:
                        place_wide_split_wings(b + 3, 1)
                elif pat == "diamond" and rem >= 4:
                    place_diamond_chevron(b, 4, ascending=(blk % 2 == 0))
                else:
                    place_wide_split_wings(b, rem)
                b += rem
                blk += 1

    # =========================================================================
    # Phase 5: SMH公式物理安全＆連打秩序の最終保証パス
    # =========================================================================
    notes.sort(key=lambda n: (n["beat"], 0 if n["type"] == "right" else 1))
    max_v = float(prof["max_speed"])

    # 1. Rail-Overlap Guard
    filtered_notes: list[dict[str, Any]] = []
    active_rail_end: dict[str, float] = {"right": -1.0, "left": -1.0, "single": -1.0, "both": -1.0}
    for n in notes:
        nt = n["type"]
        nb = float(n["beat"])
        if nb <= active_rail_end[nt] + 0.125:
            continue
        filtered_notes.append(n)
        if n.get("rail"):
            active_rail_end[nt] = max(active_rail_end[nt], float(n["rail"][-1][2]))
    notes = filtered_notes

    # 2. Non-Fill Burst Guard（フィル外での偶発4連以上を分割し、連打は本物のフィル限定を100%保証！）
    def in_fill_zone(b_val: float) -> bool:
        return any(r0 <= b_val <= r1 for r0, r1 in fill_protected_ranges)

    for _ in range(12):
        uniq_b = sorted(set(round(float(n["beat"]) * 8.0) / 8.0 for n in notes))
        if len(uniq_b) < 4:
            break
        drop_beats: set[float] = set()
        cur_run: list[float] = [uniq_b[0]]
        for bn in uniq_b[1:]:
            if bn - cur_run[-1] <= 0.28:
                cur_run.append(bn)
            else:
                if len(cur_run) >= 4 and not any(in_fill_zone(x) for x in cur_run):
                    cands = [
                        x for x in cur_run[1:-1]
                        if not any("rail" in n and abs(float(n["beat"]) - x) < 0.02 for n in notes)
                    ]
                    if cands:
                        def _drop_key(x: float) -> tuple[int, float]:
                            is_off16 = 0 if round((x % 1.0) * 4.0) / 4.0 in (0.25, 0.75) else 1
                            sc_min = min((float(n.get("_score", 0.5)) for n in notes if abs(float(n["beat"]) - x) < 0.02), default=0.5)
                            return (is_off16, sc_min)
                        cands.sort(key=_drop_key)
                        drop_beats.add(cands[0])
                cur_run = [bn]
        if len(cur_run) >= 4 and not any(in_fill_zone(x) for x in cur_run):
            cands = [x for x in cur_run[1:-1] if not any("rail" in n and abs(float(n["beat"]) - x) < 0.02 for n in notes)]
            if cands:
                drop_beats.add(cands[len(cands) // 2])
        if not drop_beats:
            break
        notes = [n for n in notes if round(float(n["beat"]) * 8.0) / 8.0 not in drop_beats]

    # 3. 顔面回避レール再チェック（スプライン補間曲線上の全点が HEAD_RADIUS 外になるまで確実に押し出す！）
    for n in notes:
        if "rail" not in n:
            continue
        nt = n["type"]
        for _ in range(4):
            pts = np.array([[n["x"], n["y"], n["beat"]]] + n["rail"], dtype=float)
            crv = smh_rails.interpolate_nodes(pts, mode="spline", interval=1 / 32)
            hd = np.hypot(crv[:, 0] - HEAD_X, crv[:, 1] - HEAD_Y)
            if float(np.min(hd)) > math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.14:
                break
            # 頭上/顔周辺をかすめているノードを確実に下側へ逃がす
            if n["y"] > 0.15 and abs(n["x"]) < 2.6:
                n["x"], n["y"] = [round(v, 3) for v in wall_safe_xy(nt, n["beat"], n["x"], min(n["y"] - 0.8, 0.05))]
            for seg in n["rail"]:
                if seg[1] > 0.15 and abs(seg[0]) < 2.6:
                    sx, sy = wall_safe_xy(nt, seg[2], seg[0], min(seg[1] - 0.8, 0.05))
                    seg[0], seg[1] = round(sx, 3), round(sy, 3)
                elif abs(seg[0] - HEAD_X) < 2.2 and seg[1] > 0.0:
                    sx, sy = wall_safe_xy(nt, seg[2], seg[0], -0.4)
                    seg[0], seg[1] = round(sx, 3), round(sy, 3)

    # 4. 同時刻(±0.14s)クロス近接衝突の完全解消
    def _refs(hand_type: str):
        out = []
        for n in notes:
            if n["type"] == hand_type:
                out.append(("head", n, None, float(n["beat"])))
                for idx, seg in enumerate(n.get("rail", [])):
                    out.append(("seg", n, idx, float(seg[2])))
        return out

    r_refs, l_refs = _refs("right"), _refs("left")
    for rk, rn, ri, rb in r_refs:
        rx, ry = (rn["x"], rn["y"]) if rk == "head" else (rn["rail"][ri][0], rn["rail"][ri][1])
        for lk, ln, li, lb in l_refs:
            if abs(rb - lb) * spb >= 0.14:
                continue
            lx, ly = (ln["x"], ln["y"]) if lk == "head" else (ln["rail"][li][0], ln["rail"][li][1])
            if rx < lx - 0.4 and abs(ry - ly) < 1.3 and math.hypot(rx - lx, ry - ly) < 1.8:
                nrx, nry = wall_safe_xy("right", rb, rx, 0.35)
                nlx, nly = wall_safe_xy("left", lb, lx, -2.0 * sc)
                if abs(nry - nly) < 1.4:
                    nrx, nry = wall_safe_xy("right", rb, max(2.2, abs(rx)), nry)
                    nlx, nly = wall_safe_xy("left", lb, -max(2.2, abs(lx)), nly)
                if rk == "head":
                    rn["x"], rn["y"] = round(nrx, 3), round(nry, 3)
                else:
                    rn["rail"][ri][0], rn["rail"][ri][1] = round(nrx, 3), round(nry, 3)
                if lk == "head":
                    ln["x"], ln["y"] = round(nlx, 3), round(nly, 3)
                else:
                    ln["rail"][li][0], ln["rail"][li][1] = round(nlx, 3), round(nly, 3)
                rx, ry = nrx, nry

    # 5. 最終物理速度リミッタ（全押し出し後に実行し、同一手の速度超過を100% 0件に収束させる！）
    #    ※ is_fill=True の厳選ドラムフィル連打は優先保護して削除しない
    for _ in range(18):
        to_drop: set[int] = set()
        changed = False
        for hand in ("right", "left"):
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
                max_dist = max_v * dt * 0.92
                if dist > max_dist:
                    if idx1 != idx2 and dt < 0.35 and dist > max_v * dt * 1.55 and not n2.get("_fill"):
                        if "rail" not in n2:
                            to_drop.add(idx2)
                        elif "rail" not in n1 and not n1.get("_fill"):
                            to_drop.add(idx1)
                        else:
                            to_drop.add(idx2)
                    else:
                        ratio = max_dist / dist
                        nx, ny = wall_safe_xy(hand, b2, x1 + (x2 - x1) * ratio, y1 + (y2 - y1) * ratio)
                        if math.hypot(nx - x1, ny - y1) > max_v * dt * 0.98 and idx1 != idx2 and not n2.get("_fill"):
                            to_drop.add(idx2 if "rail" not in n2 else idx1)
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

    # 6. 最終 SMH ゼロ警告ガード（速度リミッタ後の全レールスプライン曲線で head_area / spiral_distortion を 0件に確定！）
    for n in notes:
        if "rail" not in n:
            continue
        nt = n["type"]
        neutral_x = float(smh_analysis.SPIRAL_NEUTRAL_OFFSET[nt][0])
        for _ in range(6):
            pts = np.array([[n["x"], n["y"], n["beat"]]] + n["rail"], dtype=float)
            crv = smh_rails.interpolate_nodes(pts, mode="spline", interval=1 / 32)
            hd = np.hypot(crv[:, 0] - HEAD_X, crv[:, 1] - HEAD_Y)
            max_abs_x = float(np.max(np.abs(crv[:, 0])))
            max_dx_n = float(np.max(np.abs(crv[:, 0] - neutral_x)))
            head_bad = float(np.min(hd)) <= math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.08
            spiral_bad = (max_abs_x > smh_analysis.SPIRAL_APEX - 0.06) or (max_dx_n > smh_analysis.SPIRAL_APEX - 0.06)
            if not head_bad and not spiral_bad:
                break
            if spiral_bad:
                # 曲線オーバーシュート分だけ内側へ 0.93 倍縮小
                n["x"] = round(float(n["x"]) * 0.93, 3)
                for seg in n["rail"]:
                    seg[0] = round(float(seg[0]) * 0.93, 3)
            if head_bad:
                # 曲線の中間が顔面 (0, +2.0) を横切るケースも含め、最も顔に近い時刻周辺の全節点を下側へ逃がす
                min_i = int(np.argmin(hd))
                bad_b = float(crv[min_i, 2])
                if abs(float(n["beat"]) - bad_b) <= 1.25 and n["y"] > -0.2:
                    n["y"] = round(min(n["y"] - 0.8, -0.2), 3)
                for seg in n["rail"]:
                    if abs(float(seg[2]) - bad_b) <= 1.25 and seg[1] > -0.2:
                        seg[1] = round(min(seg[1] - 0.8, -0.2), 3)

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
        "mapper": "AI Musical Choreography Mapper v7",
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
    parser = argparse.ArgumentParser(description="トップダウン10大パターン＋16分サブビート解析＋SMH安全保証から譜面JSONを生成")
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
