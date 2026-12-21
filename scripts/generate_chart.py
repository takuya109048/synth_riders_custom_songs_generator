"""HPSS音源解析JSON(beat_features)から、音楽表現連動×フルボディ大円運動のSynth Riders譜面JSONを生成するスクリプト。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
CHARTS_DIR = REPO_ROOT / "charts"

# 避けやすく快適な壁マージン（公式標準位置からの外側・上側逃がし）
WALL_COMFORT: dict[str, tuple[float, float]] = {
    "crouch": (0.0, 1.0),
    "wall_left": (-1.4, 0.0),
    "wall_right": (1.4, 0.0),
    "angle_left": (-1.8, 0.5),
    "angle_right": (1.8, 0.5),
    "center": (0.0, 0.0),
}

DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "onset_thresh": 0.42,
        "allow_16th": False,
        "x_scale": 0.88,
        "y_scale": 0.88,
        "wall_min_gap_beats": 12.0,
        "double_energy_thresh": 0.70,
        "max_subbeats_per_beat": 2,
    },
    "Hard": {
        "onset_thresh": 0.30,
        "allow_16th": False,
        "x_scale": 0.96,
        "y_scale": 0.96,
        "wall_min_gap_beats": 9.0,
        "double_energy_thresh": 0.62,
        "max_subbeats_per_beat": 2,
    },
    "Expert": {
        "onset_thresh": 0.22,
        "allow_16th": True,
        "x_scale": 1.00,
        "y_scale": 1.02,
        "wall_min_gap_beats": 8.0,
        "double_energy_thresh": 0.55,
        "max_subbeats_per_beat": 3,
    },
    "Master": {
        "onset_thresh": 0.16,
        "allow_16th": True,
        "x_scale": 1.04,
        "y_scale": 1.06,
        "wall_min_gap_beats": 7.0,
        "double_energy_thresh": 0.56,
        "max_subbeats_per_beat": 4,
    },
}


def generate_difficulty_from_analysis(analysis: dict[str, Any], diff: str) -> dict[str, Any]:
    """beat_featuresとsectionsを直接駆動し、音楽一致×大円運動×脱交互打ちの譜面を構築する。"""
    prof = DIFF_PROFILES[diff]
    bpm = float(analysis["bpm"])
    spb = 60.0 / bpm
    beat_features: list[dict[str, Any]] = analysis["beat_features"]
    sections: list[dict[str, Any]] = analysis["sections"]

    if not beat_features:
        raise ValueError("analysis.json に beat_features がありません。最新の analyze_audio.py で再解析してください。")

    bf_map: dict[int, dict[str, Any]] = {int(bf["beat"]): bf for bf in beat_features}
    max_beat = max(bf_map.keys())
    end_beat = max(16, max_beat - 8)

    xs_lim = min(6.6, 6.2 * prof["x_scale"])
    ys_lo = max(-3.5, -3.3 * prof["y_scale"])
    ys_hi = min(4.3, 4.1 * prof["y_scale"])

    notes: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    used_slots: set[tuple[str, float]] = set()
    used_wall_beats: list[float] = []

    def clamp_xy(x: float, y: float) -> tuple[float, float]:
        return float(np.clip(x, -xs_lim, xs_lim)), float(np.clip(y, ys_lo, ys_hi))

    def wall_safe_xy(beat: float, x: float, y: float) -> tuple[float, float]:
        for w in walls:
            db = beat - w["beat"]
            if -1.5 <= db <= 0.5:
                wt = w["type"]
                if wt == "crouch" and y > 0.6:
                    y = max(ys_lo, -2.6 * prof["y_scale"])
                elif wt == "wall_left" and x < 1.2:
                    x = max(2.4, abs(x))
                elif wt == "wall_right" and x > -1.2:
                    x = -max(2.4, abs(x))
                elif wt == "angle_left" and x < 0.5 and y > 0.5:
                    x = max(2.2, x + 2.4)
                elif wt == "angle_right" and x > -0.5 and y > 0.5:
                    x = min(-2.2, x - 2.4)
                elif wt == "center" and abs(x) < 2.0:
                    x = 3.2 if x >= 0 else -3.2
        return clamp_xy(x, y)

    def add_wall(wtype: str, beat: float) -> bool:
        b = round(beat * 4.0) / 4.0
        min_gap = max(prof["wall_min_gap_beats"], math.ceil(3.2 / spb))
        if b < 12.0 or b > end_beat - 12.0:
            return False
        if any(abs(b - wb) < min_gap for wb in used_wall_beats):
            return False
        used_wall_beats.append(b)
        rx, ry = WALL_COMFORT[wtype]
        walls.append({"type": wtype, "beat": round(b, 4), "x": rx, "y": ry, "angle": 0.0})
        return True

    def add_note(ntype: str, beat: float, x: float, y: float, rail: list[list[float]] | None = None) -> bool:
        b = round(beat * 4.0) / 4.0
        if b < 0.0 or b > end_beat or (ntype, b) in used_slots:
            return False
        x, y = wall_safe_xy(b, x, y)
        used_slots.add((ntype, b))
        item: dict[str, Any] = {"type": ntype, "beat": round(b, 4), "x": round(x, 3), "y": round(y, 3)}
        if rail:
            clean: list[list[float]] = []
            prev_b = b
            for rx, ry, rb in rail:
                rb_r = round(rb * 4.0) / 4.0
                if rb_r <= prev_b or rb_r > end_beat + 4.0:
                    continue
                rx_c, ry_c = wall_safe_xy(rb_r, rx, ry)
                clean.append([round(rx_c, 3), round(ry_c, 3), round(rb_r, 4)])
                prev_b = rb_r
            if clean:
                item["rail"] = clean
        notes.append(item)
        return True

    # =========================================================================
    # Phase 1: 音楽のセクション役割と kick 強拍から「快適回避壁」を事前配置
    # =========================================================================
    wall_cycle = ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right", "center"]
    w_idx = 0
    for sec in sections:
        role = sec["role"]
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - 8)
        if role in ("intro", "break", "outro") or sec["energy"] < 0.40:
            continue
        candidates = [
            (bf_map[b]["kick"] + 0.5 * bf_map[b]["energy"], b)
            for b in range(b0 + 2, b1 - 2, 2)
            if b in bf_map and bf_map[b]["kick"] >= 0.35
        ]
        candidates.sort(reverse=True)
        for _, wb in candidates[:2]:
            wt = "crouch" if (role == "pre_chorus" and wb >= b1 - 6) else wall_cycle[w_idx % len(wall_cycle)]
            if add_wall(wt, float(wb)):
                w_idx += 1

    walls.sort(key=lambda w: w["beat"])
    wall_by_beat: dict[int, dict[str, Any]] = {int(round(w["beat"])): w for w in walls}

    # =========================================================================
    # Phase 2: 音楽表現プリミティブ（180°ピストン廃止 → 滑らかな大円/大楕円軌道！）
    # =========================================================================
    def get_active_subs(b: int, role: str) -> list[tuple[float, float]]:
        bf = bf_map.get(b)
        if not bf:
            return []
        e = float(bf["energy"])
        if bf["is_quiet"] and role in ("intro", "break", "outro"):
            return []
        base_th = prof["onset_thresh"]
        if role == "chorus" or e >= 0.68:
            th = base_th * 0.72
        elif role in ("intro", "break", "outro") or e < 0.42:
            th = base_th * 1.45
        else:
            th = base_th

        hits: list[tuple[float, float]] = []
        for o in bf["onsets"]:
            sub, st = float(o["sub"]), float(o["str"])
            if sub in (0.25, 0.75) and not prof["allow_16th"]:
                continue
            if st >= th:
                hits.append((b + sub, st))

        if not any(abs(hb - b) < 0.05 for hb, _ in hits):
            if (role == "chorus" and e >= 0.60) or bf["kick"] >= 0.55 or bf["snare"] >= 0.55:
                hits.insert(0, (float(b), max(bf["kick"], bf["snare"], e)))
        # Master のサビ爆発時は 8分裏拍 (b+0.5) も確実に駆動してサビのエネルギー差と高速感を最大化
        if diff == "Master" and role == "chorus" and e >= 0.64 and not any(abs(hb - (b + 0.5)) < 0.05 for hb, _ in hits):
            hits.append((b + 0.5, e))

        cap = 1 if (role in ("intro", "break", "outro") or e < 0.42) else (
            prof["max_subbeats_per_beat"] if (role == "chorus" or e >= 0.65) else min(2, prof["max_subbeats_per_beat"])
        )
        hits.sort(key=lambda x: x[1], reverse=True)
        return sorted(hits[:cap], key=lambda x: x[0])

    def melody_y(b: int, spread: float = 1.0) -> float:
        bf = bf_map.get(b)
        mh = float(bf["melody_h"]) if bf else 0.0
        return float(np.clip((0.5 + 2.4 * mh) * spread * prof["y_scale"], ys_lo + 0.3, ys_hi - 0.3))

    def orbit_xy(sign: float, step_i: int, y_bias: float = 0.0, radius_scale: float = 1.0) -> tuple[float, float]:
        """180°折り返し(ジグザグ)ゼロで1ストローク55〜75cmを大きく回す4点大円軌道(90°回転！)"""
        # 時計回り / 反時計回りの滑らかな大円 (中心 x=sign*3.3, y=0.5+bias, 半径 rx=2.6, ry=3.0)
        cx = sign * 3.4 * prof["x_scale"]
        cy = 0.4 * prof["y_scale"] + y_bias * 0.55
        rx = 2.6 * prof["x_scale"] * radius_scale
        ry = 3.1 * prof["y_scale"] * radius_scale
        ang = math.radians(90.0 - sign * (step_i * 90.0))  # 1音ごとに90°進む→鋭角折り返しゼロ＆大ストローク！
        return clamp_xy(cx + rx * math.cos(ang), cy + ry * math.sin(ang))

    def place_squat_sequence(wb: float):
        """crouch壁の1拍前下降誘導 → 直後ディープスクワット低段(-3.0) → 頭上ジャンプ立ち上がり(+4.0)"""
        add_note("right", wb - 1.0, 4.4 * prof["x_scale"], 1.0)
        add_note("left", wb - 1.0, -4.4 * prof["x_scale"], 1.0)
        add_note("right", wb + 0.5, 4.8 * prof["x_scale"], max(ys_lo, -3.1 * prof["y_scale"]))
        add_note("left", wb + 0.5, -4.8 * prof["x_scale"], max(ys_lo, -3.1 * prof["y_scale"]))
        add_note("both", wb + 2.0, 0.0, min(ys_hi, 4.0 * prof["y_scale"]))

    def place_big_x_cross_rail(b0: float, dur: float = 2.0, right_over: bool = True):
        """フルワイド X 字クロス・ツインレール（+5.8 -> -4.8 × -5.8 -> +4.8、上下段差3.0以上）"""
        sx = 5.8 * prof["x_scale"]
        ex = 4.8 * prof["x_scale"]
        ry0, ry1 = (3.4 * prof["y_scale"], 1.6 * prof["y_scale"]) if right_over else (-2.8 * prof["y_scale"], -1.2 * prof["y_scale"])
        ly0, ly1 = (-2.8 * prof["y_scale"], -1.2 * prof["y_scale"]) if right_over else (3.4 * prof["y_scale"], 1.6 * prof["y_scale"])
        add_note("right", b0, sx, ry0, [[0.0, (ry0 + ry1) * 0.5 + (0.3 if right_over else -0.3), b0 + dur * 0.5], [-ex, ry1, b0 + dur]])
        add_note("left", b0, -sx, ly0, [[0.0, (ly0 + ly1) * 0.5 + (-0.3 if right_over else 0.3), b0 + dur * 0.5], [ex, ly1, b0 + dur]])

    # =========================================================================
    # Phase 3: セクション役割 × 音楽特徴に応じた滑らか大運動コレオグラフィ
    # =========================================================================
    chorus_idx = 0
    verse_idx = 0

    for sec in sections:
        role = sec["role"]
        b0 = int(sec["beat_start"])
        b1 = min(int(sec["beat_end"]), end_beat)
        if b0 >= b1:
            continue

        # --- INTRO / BREAK / OUTRO ---
        if role in ("intro", "break", "outro"):
            if role == "outro" and b1 >= end_beat - 4:
                add_note("right", float(b0), 5.6 * prof["x_scale"], 3.2 * prof["y_scale"], [
                    [4.4 * prof["x_scale"], -2.2 * prof["y_scale"], b0 + 2.0],
                    [1.6 * prof["x_scale"], 2.2 * prof["y_scale"], b0 + 4.0],
                ])
                add_note("left", float(b0), -5.6 * prof["x_scale"], 3.2 * prof["y_scale"], [
                    [-4.4 * prof["x_scale"], -2.2 * prof["y_scale"], b0 + 2.0],
                    [-1.6 * prof["x_scale"], 2.2 * prof["y_scale"], b0 + 4.0],
                ])
                fin_b = min(float(b0 + 6), float(end_beat - 4))
                add_note("both", fin_b, 0.0, min(ys_hi, 3.8 * prof["y_scale"]), [
                    [0.0, 2.0 * prof["y_scale"], fin_b + 2.0],
                    [0.0, 0.4, fin_b + 4.0],
                ])
                continue

            for sb in range(b0, b1, 4):
                bf = bf_map.get(sb)
                if not bf or (bf["is_quiet"] and not (role == "intro" and sb == 0)):
                    continue
                my = melody_y(sb)
                side = 1.0 if ((sb // 4) % 2 == 0) else -1.0
                if role == "break":
                    add_note("single", float(sb), 0.0, max(1.8, my), [
                        [side * 5.2 * prof["x_scale"], 0.6, sb + 1.5],
                        [-side * 5.2 * prof["x_scale"], -2.0 * prof["y_scale"], sb + 3.0],
                    ])
                else:
                    hand = "right" if side > 0 else "left"
                    add_note(hand, float(sb), side * 1.8 * prof["x_scale"], 3.2 * prof["y_scale"], [
                        [side * 5.8 * prof["x_scale"], 0.6, sb + 1.5],
                        [side * 2.2 * prof["x_scale"], -2.6 * prof["y_scale"], sb + 3.0],
                    ])
            continue

        # --- VERSE: 「片手大円メロディ歌い切り」×「大振りワイパー」×「片手レール＋片手大円ドラム」 ---
        if role == "verse":
            verse_mode = verse_idx % 3
            verse_idx += 1
            orbit_step = 0
            b = b0
            while b < b1:
                if b in wall_by_beat and wall_by_beat[b]["type"] == "crouch":
                    place_squat_sequence(float(b))
                    b += 3
                    continue
                bf = bf_map.get(b)
                if not bf:
                    b += 1
                    continue
                rel = b - b0
                hits = get_active_subs(b, role)

                if verse_mode == 0:
                    # 片手歌い切り：前半8拍右手のみ・後半8拍左手のみで90°大円軌道(ジグザグゼロ＆脱交互！)
                    lead_right = (rel < 8)
                    hand = "right" if lead_right else "left"
                    sign = 1.0 if lead_right else -1.0
                    if bf["sustain"] >= 0.42 and b + 2 <= b1 and (b + 1) not in wall_by_beat:
                        p0 = orbit_xy(sign, orbit_step, melody_y(b) * 0.4)
                        p1 = orbit_xy(sign, orbit_step + 1, melody_y(b) * 0.4)
                        p2 = orbit_xy(sign, orbit_step + 2, melody_y(min(b + 2, max_beat)) * 0.4)
                        add_note(hand, float(b), p0[0], p0[1], [[p1[0], p1[1], b + 1.0], [p2[0], p2[1], b + 2.0]])
                        orbit_step += 3
                        b += 2
                        continue

                    for hb, hst in hits:
                        gx, gy = orbit_xy(sign, orbit_step, melody_y(b) * 0.5)
                        add_note(hand, hb, gx, gy)
                        orbit_step += 1
                        if (hst >= 0.55 or diff == "Master") and bf["energy"] >= prof["double_energy_thresh"]:
                            other = "left" if hand == "right" else "right"
                            add_note(other, hb, -gx, gy)
                    b += 1

                elif verse_mode == 1:
                    # 大振りパラレル・ワイパー（2拍かけて滑らかに大楕円周を描く＝折り返し角が超滑らか！）
                    for hb, _ in hits:
                        ang = ((hb - b0) / 4.0) * 2.0 * math.pi  # 4拍で1周の大楕円ワイパー！
                        cx = 4.4 * math.cos(ang) * prof["x_scale"]
                        cy = (0.4 + 3.0 * math.sin(ang)) * prof["y_scale"]
                        gap = 1.5 * prof["x_scale"]
                        add_note("right", hb, cx + gap, cy)
                        add_note("left", hb, cx - gap, cy)
                    b += 1

                else:
                    # 片手大曲線レール ＋ 片手90°大円ドラム強打
                    lead_right = (rel < 8)
                    lead_hand = "right" if lead_right else "left"
                    drum_hand = "left" if lead_right else "right"
                    lsign = 1.0 if lead_right else -1.0
                    if rel % 4 == 0 and b + 3 <= b1:
                        add_note(lead_hand, float(b), lsign * 2.2 * prof["x_scale"], 3.0 * prof["y_scale"], [
                            [lsign * 6.0 * prof["x_scale"], 0.4, b + 1.5],
                            [lsign * 2.2 * prof["x_scale"], -2.6 * prof["y_scale"], b + 3.0],
                        ])
                    for hb, _ in hits:
                        dx, dy = orbit_xy(-lsign, orbit_step, melody_y(b) * 0.4)
                        add_note(drum_hand, hb, dx, dy)
                        orbit_step += 1
                    b += 1
            continue

        # --- PRE-CHORUS ---
        if role == "pre_chorus":
            orbit_step = 0
            b = b0
            while b < b1:
                if b in wall_by_beat and wall_by_beat[b]["type"] == "crouch":
                    place_squat_sequence(float(b))
                    b += 3
                    continue
                rel = b - b0
                bf = bf_map.get(b)
                if not bf:
                    b += 1
                    continue
                if b >= b1 - 4:
                    hits = get_active_subs(b, "chorus")
                    for hb, _ in hits:
                        frac = (hb - (b1 - 4)) / 4.0
                        gx = (5.8 - 3.8 * frac) * prof["x_scale"]
                        gy = (-3.0 + 6.8 * frac) * prof["y_scale"]
                        if hb >= b1 - 0.75:
                            add_note("both", hb, 0.0, min(ys_hi, 4.0 * prof["y_scale"]))
                        else:
                            add_note("right", hb, gx, gy)
                            add_note("left", hb, -gx, gy)
                    b += 1
                    continue

                if rel == 0 and b + 2 <= b1:
                    place_big_x_cross_rail(float(b), dur=2.0, right_over=True)
                    b += 2
                    continue

                hits = get_active_subs(b, role)
                hand = "right" if ((rel // 4) % 2 == 0) else "left"
                sign = 1.0 if hand == "right" else -1.0
                for h_i, (hb, _) in enumerate(hits):
                    if bf["snare"] >= 0.55 and h_i == 0 and rel % 4 == 2:
                        add_note("right", hb, -3.4 * prof["x_scale"], 3.0 * prof["y_scale"])
                        add_note("left", hb, 3.4 * prof["x_scale"], -2.0 * prof["y_scale"])
                    else:
                        gx, gy = orbit_xy(sign, orbit_step, melody_y(b) * 0.45)
                        add_note(hand, hb, gx, gy)
                        orbit_step += 1
                b += 1
            continue

        # --- CHORUS: 大楕円ワイパー × ビッグX字クロス大循環 × フルワイド両手ウィンドミル ---
        if role == "chorus":
            c_style = chorus_idx % 3
            chorus_idx += 1
            b = b0
            while b < b1:
                if b in wall_by_beat and wall_by_beat[b]["type"] == "crouch":
                    place_squat_sequence(float(b))
                    b += 3
                    continue
                bf = bf_map.get(b)
                if not bf:
                    b += 1
                    continue
                rel = b - b0

                if rel in (0, 8) and b + 2 <= b1 and (b + 1) not in wall_by_beat:
                    place_big_x_cross_rail(float(b), dur=2.0, right_over=(rel == 0))
                    b += 2
                    continue

                hits = get_active_subs(b, "chorus")
                if not hits:
                    b += 1
                    continue

                blk = (rel // 4) % 4
                if (blk + c_style) % 3 == 0:
                    # 大楕円パラレル・ワイパー（両手同方向で大きく円を描く→ジグザグ0＆120cmスイング！）
                    for hb, _ in hits:
                        ang = ((hb - b0) / 3.0) * 2.0 * math.pi  # 3拍で1周の大楕円ワイパー
                        cx = 4.6 * math.cos(ang) * prof["x_scale"]
                        cy = (0.5 + 3.2 * math.sin(ang)) * prof["y_scale"]
                        gap = 1.5 * prof["x_scale"]
                        add_note("right", hb, cx + gap, cy)
                        add_note("left", hb, cx - gap, cy)
                elif (blk + c_style) % 3 == 1:
                    # 4点循環パワークロス（上内クロス → 上外開き → 下外開き → 下内クロス：滑らかな大循環！）
                    for hb, _ in hits:
                        step_q = int(round((hb - b0) * 2.0)) % 4
                        if step_q == 0:
                            # 右上・左下クロス（上下差 4.6！）
                            add_note("right", hb, -3.2 * prof["x_scale"], 3.0 * prof["y_scale"])
                            add_note("left", hb, 3.2 * prof["x_scale"], -2.0 * prof["y_scale"])
                        elif step_q == 1:
                            # 上外へ大きく開く
                            add_note("right", hb, 5.8 * prof["x_scale"], 3.2 * prof["y_scale"])
                            add_note("left", hb, -5.8 * prof["x_scale"], 1.4 * prof["y_scale"])
                        elif step_q == 2:
                            # 下外へ振り下ろす
                            add_note("right", hb, 5.8 * prof["x_scale"], -2.4 * prof["y_scale"])
                            add_note("left", hb, -5.8 * prof["x_scale"], -2.8 * prof["y_scale"])
                        else:
                            # 逆クロス（左上・右下、上下差 4.6！）
                            add_note("right", hb, -3.2 * prof["x_scale"], -2.0 * prof["y_scale"])
                            add_note("left", hb, 3.2 * prof["x_scale"], 3.0 * prof["y_scale"])
                else:
                    # 両手対称大円ウィンドミル（下外 → 上外 → 頭上 → 下内：1ストローク70cm＆超滑らか！）
                    for hb, hst in hits:
                        step_q = int(round((hb - b0) * 2.0))
                        if hst >= 0.75 and bf["snare"] >= 0.55 and step_q % 4 == 2:
                            add_note("both", hb, 0.0, min(ys_hi, 4.0 * prof["y_scale"]))
                        else:
                            rx, ry = orbit_xy(1.0, step_q, melody_y(b) * 0.45, radius_scale=1.08)
                            add_note("right", hb, rx, ry)
                            add_note("left", hb, -rx, ry)
                b += 1

    # =========================================================================
    # Phase 4: 最終安全保証パス（同時クロス衝突ゼロ＋高速ワープゼロを構造的に保証）
    # =========================================================================
    notes.sort(key=lambda n: n["beat"])

    # 1. 同時刻(±0.15s)のクロス近接衝突を自動で上下分離(|dy| >= 2.0)
    r_notes = [n for n in notes if n["type"] == "right"]
    l_notes = [n for n in notes if n["type"] == "left"]
    for rn in r_notes:
        for ln in l_notes:
            if abs(rn["beat"] - ln["beat"]) * spb < 0.16:
                if rn["x"] < ln["x"] - 0.3:
                    dy = abs(rn["y"] - ln["y"])
                    dist = math.hypot(rn["x"] - ln["x"], rn["y"] - ln["y"])
                    if dy < 1.8 or dist < 2.2:
                        # 右手を上へ、左手を下へ確実に分離（壁安全も維持）
                        _, ry_new = wall_safe_xy(rn["beat"], rn["x"], max(rn["y"], 2.4 * prof["y_scale"]))
                        _, ly_new = wall_safe_xy(ln["beat"], ln["x"], min(ln["y"], -1.6 * prof["y_scale"]))
                        if abs(ry_new - ly_new) < 1.8:
                            # crouch 壁中で上に上げられない場合はクロス自体を解消して外へ開く
                            rn["x"], rn["y"] = [round(v, 3) for v in wall_safe_xy(rn["beat"], abs(rn["x"]) + 1.8, rn["y"])]
                            ln["x"], ln["y"] = [round(v, 3) for v in wall_safe_xy(ln["beat"], -abs(ln["x"]) - 1.8, ln["y"])]
                        else:
                            rn["y"] = round(ry_new, 3)
                            ln["y"] = round(ly_new, 3)

    # 2. 同一手の物理不可能な高速ワープを安全スムージング
    for _ in range(3):
        for hand in ("right", "left"):
            pts = [n for n in notes if n["type"] == hand]
            for a, b_n in zip(pts, pts[1:]):
                dt = (b_n["beat"] - a["beat"]) * spb
                dx, dy = b_n["x"] - a["x"], b_n["y"] - a["y"]
                dist = math.hypot(dx, dy)
                limit = 6.2 if dt < 0.25 else (8.6 if dt < 0.40 else 999.0)
                if 0.0 < dt and dist > limit:
                    sc = (limit - 0.3) / dist
                    nx, ny = wall_safe_xy(b_n["beat"], a["x"] + dx * sc, a["y"] + dy * sc)
                    b_n["x"], b_n["y"] = round(nx, 3), round(ny, 3)

    # 3. レール節点も含めた同時刻(±0.15s)クロス近接衝突を完全に解消
    def _collect_hand_refs(hand_type: str):
        refs = []
        for n in notes:
            if n["type"] == hand_type:
                refs.append(("head", n, None, float(n["beat"])))
                for idx, seg in enumerate(n.get("rail", [])):
                    refs.append(("seg", n, idx, float(seg[2])))
        return refs

    r_refs = _collect_hand_refs("right")
    l_refs = _collect_hand_refs("left")
    for rk, rn, ri, rb in r_refs:
        rx, ry = (rn["x"], rn["y"]) if rk == "head" else (rn["rail"][ri][0], rn["rail"][ri][1])
        for lk, ln, li, lb in l_refs:
            if abs(rb - lb) * spb >= 0.15:
                continue
            lx, ly = (ln["x"], ln["y"]) if lk == "head" else (ln["rail"][li][0], ln["rail"][li][1])
            if rx < lx - 0.4 and abs(ry - ly) < 1.3 and math.hypot(rx - lx, ry - ly) < 1.9:
                # 確実に上下分離 (|dy| >= 2.2) または左右分離
                new_rx, new_ry = wall_safe_xy(rb, rx, max(ry, 2.2 * prof["y_scale"]))
                new_lx, new_ly = wall_safe_xy(lb, lx, min(ly, -1.8 * prof["y_scale"]))
                if abs(new_ry - new_ly) < 1.5:
                    new_rx, new_ry = wall_safe_xy(rb, max(2.4, abs(rx)), new_ry)
                    new_lx, new_ly = wall_safe_xy(lb, -max(2.4, abs(lx)), new_ly)
                if rk == "head":
                    rn["x"], rn["y"] = round(new_rx, 3), round(new_ry, 3)
                else:
                    rn["rail"][ri][0], rn["rail"][ri][1] = round(new_rx, 3), round(new_ry, 3)
                if lk == "head":
                    ln["x"], ln["y"] = round(new_lx, 3), round(new_ly, 3)
                else:
                    ln["rail"][li][0], ln["rail"][li][1] = round(new_lx, 3), round(new_ly, 3)
                rx, ry = new_rx, new_ry

    walls.sort(key=lambda w: w["beat"])
    return {"notes": notes, "walls": walls}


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
        "mapper": "AI Music-First Exercise Mapper",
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
    parser = argparse.ArgumentParser(description="HPSS解析JSONから音楽主導・フルボディ大運動譜面JSONを生成")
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
