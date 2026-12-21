"""譜面JSONの「音楽表現一致度・実質エクササイズ強度(cm)・非単調性(脱交互打ち)・安全性」を厳格に定量監査するスクリプト。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

GRID_CM = 13.65  # Synth Riders 1グリッド = 13.65 cm

# 本物の音楽表現 × 本物の大運動エクササイズ基準（小刻み交互打ちの水増しを物理的に封じる）
THRESHOLDS: dict[str, dict[str, float]] = {
    "Easy": {
        "min_nps": 0.9,
        "min_median_step_cm": 32.0,
        "max_tiny_step_ratio": 0.30,
        "min_x_span_cm": 115.0,
        "min_y_span_cm": 68.0,
        "min_motion_m_per_min": 28.0,
        "min_walls_per_min": 2.0,
        "min_wall_types": 2,
        "max_alt_rl_ratio": 0.72,
        "min_safe_crosses": 2,
        "min_wiper_sways": 2,
        "max_zigzag_ratio": 0.32,
        "min_energy_corr": 0.35,
        "min_onset_precision": 0.48,
    },
    "Normal": {
        "min_nps": 1.3,
        "min_median_step_cm": 38.0,
        "max_tiny_step_ratio": 0.25,
        "min_x_span_cm": 135.0,
        "min_y_span_cm": 82.0,
        "min_motion_m_per_min": 42.0,
        "min_walls_per_min": 3.0,
        "min_wall_types": 3,
        "max_alt_rl_ratio": 0.70,
        "min_safe_crosses": 4,
        "min_wiper_sways": 4,
        "max_zigzag_ratio": 0.32,
        "min_energy_corr": 0.42,
        "min_onset_precision": 0.52,
    },
    "Hard": {
        "min_nps": 1.9,
        "min_median_step_cm": 44.0,
        "max_tiny_step_ratio": 0.22,
        "min_x_span_cm": 150.0,
        "min_y_span_cm": 92.0,
        "min_motion_m_per_min": 60.0,
        "min_walls_per_min": 4.0,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.68,
        "min_safe_crosses": 6,
        "min_wiper_sways": 6,
        "max_zigzag_ratio": 0.34,
        "min_energy_corr": 0.45,
        "min_onset_precision": 0.55,
    },
    "Expert": {
        "min_nps": 2.6,
        "min_median_step_cm": 48.0,
        "max_tiny_step_ratio": 0.22,
        "min_x_span_cm": 162.0,
        "min_y_span_cm": 98.0,
        "min_motion_m_per_min": 80.0,
        "min_walls_per_min": 4.5,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.66,
        "min_safe_crosses": 10,
        "min_wiper_sways": 8,
        "max_zigzag_ratio": 0.36,
        "min_energy_corr": 0.45,
        "min_onset_precision": 0.52,
    },
    "Master": {
        "min_nps": 3.3,
        "min_median_step_cm": 50.0,
        "max_tiny_step_ratio": 0.22,
        "min_x_span_cm": 168.0,
        "min_y_span_cm": 102.0,
        "min_motion_m_per_min": 98.0,
        "min_walls_per_min": 5.0,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.66,
        "min_safe_crosses": 12,
        "min_wiper_sways": 8,
        "max_zigzag_ratio": 0.38,
        "min_energy_corr": 0.45,
        "min_onset_precision": 0.50,
    },
}


def _measure_music_alignment(
    notes: list[dict[str, Any]],
    bpm: float,
    offset_ms: int,
    analysis: dict[str, Any] | None,
) -> dict[str, float | None]:
    """実音源解析データに対する譜面の音楽一致度(エネルギー相関・オンセット精度・メロディ高低相関)を計測。"""
    if not analysis or not notes:
        return {"energy_corr": None, "onset_precision_pct": None, "melody_y_corr": None}

    spb = 60.0 / bpm
    offset_s = offset_ms / 1000.0
    ec = analysis.get("energy_curve", [])
    onsets = np.array([float(o["t"]) for o in analysis.get("onsets", []) if float(o.get("strength", 0.0)) >= 0.20])
    beat_feats = {int(bf["beat"]): bf for bf in analysis.get("beat_features", [])}

    # 1. 2秒窓の「音源エネルギー」vs「譜面の実質運動量(ノーツ密度×ストローク距離)」相関
    win_e, win_m = [], []
    if ec:
        t_start = max(offset_s, ec[0]["t"])
        t_end = min(offset_s + max(float(n["beat"]) for n in notes) * spb, ec[-1]["t"])
        t0 = t_start
        while t0 + 2.0 <= t_end:
            e_pts = [float(c["energy"]) for c in ec if t0 <= float(c["t"]) < t0 + 2.0]
            if e_pts:
                b0 = (t0 - offset_s) / spb
                b1 = (t0 + 2.0 - offset_s) / spb
                sub_notes = [n for n in notes if b0 <= float(n["beat"]) < b1]
                # 密度＋空間広がり（サビで大きく激しく、静区間で小さく少ないほど相関が高い）
                score = float(len(sub_notes))
                for sn in sub_notes:
                    score += 0.15 * math.hypot(float(sn["x"]), float(sn["y"]))
                win_e.append(float(np.mean(e_pts)))
                win_m.append(score)
            t0 += 2.0
    energy_corr = float(np.corrcoef(win_e, win_m)[0, 1]) if (len(win_e) >= 10 and np.std(win_m) > 1e-6 and np.std(win_e) > 1e-6) else 0.0

    # 2. オンセット精度 (ノーツ時刻が実音源のオンセット ±65ms に乗っている割合)
    # ただしロングレールの開始点・強拍(kick/snare >= 0.45)も音楽的発音点としてカウント
    uniq_beats = sorted(set(round(float(n["beat"]) * 4.0) / 4.0 for n in notes))
    hits = 0
    for b in uniq_beats:
        t_note = offset_s + b * spb
        bf = beat_feats.get(int(math.floor(b)))
        has_onset = len(onsets) > 0 and float(np.min(np.abs(onsets - t_note))) <= 0.065
        has_drum = bf is not None and (b % 1.0 == 0.0) and (float(bf.get("kick", 0.0)) >= 0.45 or float(bf.get("snare", 0.0)) >= 0.45)
        if has_onset or has_drum:
            hits += 1
    onset_prec = hits / max(1, len(uniq_beats))

    # 3. メロディ高低 (melody_h) とノーツ平均 y 座標の相関（4拍ウィンドウ）
    mel_y_corr: float | None = None
    if beat_feats:
        w_mh, w_y = [], []
        max_b = int(max(float(n["beat"]) for n in notes))
        for b0 in range(0, max_b, 4):
            chunk_n = [float(n["y"]) for n in notes if b0 <= float(n["beat"]) < b0 + 4]
            chunk_bf = [float(beat_feats[b]["melody_h"]) for b in range(b0, b0 + 4) if b in beat_feats]
            if chunk_n and chunk_bf:
                w_mh.append(float(np.mean(chunk_bf)))
                w_y.append(float(np.mean(chunk_n)))
        if len(w_mh) >= 10 and np.std(w_mh) > 1e-6 and np.std(w_y) > 1e-6:
            mel_y_corr = round(float(np.corrcoef(w_mh, w_y)[0, 1]), 3)

    return {
        "energy_corr": round(energy_corr, 3),
        "onset_precision_pct": round(onset_prec * 100.0, 1),
        "melody_y_corr": mel_y_corr,
    }


def _measure_flow_and_exercise(notes: list[dict[str, Any]], spb: float) -> dict[str, Any]:
    """実質ストローク距離(cm)・手首チョンチョン率・左右交互率・ジグザグ・クロス・ワイパーを計測。"""
    hand_heads: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    hand_all: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    rl_seq: list[str] = []

    for n in sorted(notes, key=lambda x: float(x["beat"])):
        t = float(n["beat"]) * spb
        x, y = float(n["x"]), float(n["y"])
        nt = n["type"]
        if nt in ("right", "left"):
            rl_seq.append(nt)
            hand_heads[nt].append((t, x, y))
            hand_all[nt].append((t, x, y))
            for rx, ry, rb in n.get("rail", []):
                hand_all[nt].append((float(rb) * spb, float(rx), float(ry)))

    # 1. 単発ノーツ列の左右交互打ち率（同時刻の両手ダブルは交互打ちではなく"両手"として除外して正確に計測）
    by_beat_hands: dict[float, set[str]] = {}
    for n in notes:
        if n["type"] in ("right", "left"):
            kb = round(float(n["beat"]) * 4.0) / 4.0
            by_beat_hands.setdefault(kb, set()).add(n["type"])
    single_seq = [next(iter(hs)) for _, hs in sorted(by_beat_hands.items()) if len(hs) == 1]
    if len(single_seq) >= 4:
        alt_rl = sum(1 for a, b in zip(single_seq, single_seq[1:]) if a != b) / (len(single_seq) - 1)
    else:
        alt_rl = 0.0

    # 2. 1ストロークあたりの実質移動距離 (cm) — ノーツ頭ベース + レール全長も含めて評価
    step_dists_cm: list[float] = []
    for pts in hand_heads.values():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2) in zip(pts, pts[1:]):
            if 0.0 < (t2 - t1) <= 2.2:
                step_dists_cm.append(math.hypot(x2 - x1, y2 - y1) * GRID_CM)
    # レール自体の移動距離も1ストロークとしてカウント
    for n in notes:
        if n.get("rail"):
            px, py = float(n["x"]), float(n["y"])
            r_len = 0.0
            for rx, ry, _ in n["rail"]:
                r_len += math.hypot(float(rx) - px, float(ry) - py)
                px, py = float(rx), float(ry)
            if r_len > 0.5:
                step_dists_cm.append(r_len * GRID_CM)

    median_step_cm = float(np.median(step_dists_cm)) if step_dists_cm else 0.0
    tiny_step_ratio = float(np.mean(np.array(step_dists_cm) < 20.0)) if step_dists_cm else 1.0

    # 3. 急角度折り返し (ジグザグ率)
    sharp_turns, total_triples = 0, 0
    for pts in hand_all.values():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2), (t3, x3, y3) in zip(pts, pts[1:], pts[2:]):
            if t3 - t1 > 1.8:
                continue
            v1, v2 = (x2 - x1, y2 - y1), (x3 - x2, y3 - y2)
            l1, l2 = math.hypot(*v1), math.hypot(*v2)
            if l1 < 0.8 or l2 < 0.8:
                continue
            cos_th = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
            total_triples += 1
            if cos_th < -0.55 and (t3 - t2) < 0.85:
                sharp_turns += 1
    zigzag_ratio = (sharp_turns / total_triples) if total_triples > 0 else 0.0

    # 4. 安全な左右クロス・危険な衝突・パラレルワイパー
    r_pts = sorted(hand_all["right"])
    l_pts = sorted(hand_all["left"])
    safe_cross_ts: list[float] = []
    unsafe_collisions = 0
    wiper_sides: list[tuple[float, int]] = []

    for tr, xr, yr in r_pts:
        best_l, best_dt = None, 0.25
        for tl, xl, yl in l_pts:
            dt = abs(tr - tl)
            if dt <= best_dt:
                best_dt = dt
                best_l = (tl, xl, yl)
        if best_l is None:
            continue
        _, xl, yl = best_l
        dist = math.hypot(xr - xl, yr - yl)
        dy = abs(yr - yl)

        if xr < xl - 0.5:
            if best_dt < 0.15 and dy < 1.2 and dist < 1.8:
                unsafe_collisions += 1
            else:
                if not safe_cross_ts or (tr - safe_cross_ts[-1]) > 0.6:
                    safe_cross_ts.append(tr)

        if xr > 1.2 and xl > 0.5 and (xr - xl) > 0.8:
            wiper_sides.append((tr, +1))
        elif xl < -1.2 and xr < -0.5 and (xr - xl) > 0.8:
            wiper_sides.append((tr, -1))

    wiper_sways, last_side, last_t = 0, 0, -999.0
    for wt, side in wiper_sides:
        if side != last_side or (wt - last_t) > 3.0:
            wiper_sways += 1
            last_side = side
            last_t = wt

    return {
        "alt_rl_ratio": alt_rl,
        "median_step_cm": median_step_cm,
        "tiny_step_ratio": tiny_step_ratio,
        "zigzag_ratio": zigzag_ratio,
        "safe_cross_count": len(safe_cross_ts),
        "unsafe_collisions": unsafe_collisions,
        "wiper_sway_count": wiper_sways,
    }


def _check_safety(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    spb: float,
    unsafe_collisions: int,
) -> list[str]:
    issues: list[str] = []
    by_hand: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    for n in notes:
        t = float(n["beat"]) * spb
        x, y = float(n["x"]), float(n["y"])
        if n["type"] in by_hand:
            by_hand[n["type"]].append((t, x, y))
        # フルレンジ安全上限 (x ±6.8 = ±93cm, y [-3.6, +4.4] = 109cm幅)
        if abs(x) > 6.8 or y < -3.6 or y > 4.4:
            issues.append(f"安全範囲外の座標: {n['type']} beat={n['beat']} ({x:.2f}, {y:.2f})")

    # 同一手の物理不可能な超高速ワープ (0.20s未満で7.0グリッド=95cm超)
    fast_warps = 0
    for pts in by_hand.values():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2) in zip(pts, pts[1:]):
            dt = t2 - t1
            dist = math.hypot(x2 - x1, y2 - y1)
            if 0 < dt < 0.25 and dist > 7.0:
                fast_warps += 1
            elif 0 < dt < 0.40 and dist > 9.5:
                fast_warps += 1
    if fast_warps > 0:
        issues.append(f"物理的に無理な高速ワープが {fast_warps} 件あります")

    if unsafe_collisions > 0:
        issues.append(f"上下差のない危険な同時クロス衝突が {unsafe_collisions} 件あります")

    # 壁オフセット妥当性 & 壁間隔チェック
    bad_wall_offsets, tight_walls = 0, 0
    sorted_walls = sorted(walls, key=lambda w: float(w["beat"]))
    for w in sorted_walls:
        wtype = w["type"]
        wx, wy = float(w.get("x", 0.0)), float(w.get("y", 0.0))
        if wtype == "crouch" and (wy < 0.0 or wy > 2.2 or abs(wx) > 1.0):
            bad_wall_offsets += 1
        elif wtype in ("wall_left", "angle_left") and (wx > 0.0 or wx < -2.6 or abs(wy) > 1.2):
            bad_wall_offsets += 1
        elif wtype in ("wall_right", "angle_right") and (wx < 0.0 or wx > 2.6 or abs(wy) > 1.2):
            bad_wall_offsets += 1
        elif wtype == "center" and (abs(wx) > 1.0 or abs(wy) > 1.0):
            bad_wall_offsets += 1
    for w1, w2 in zip(sorted_walls, sorted_walls[1:]):
        if (float(w2["beat"]) - float(w1["beat"])) * spb < 3.0:
            tight_walls += 1
    if bad_wall_offsets > 0:
        issues.append(f"回避困難な方向へズレた壁が {bad_wall_offsets} 件あります")
    if tight_walls > 0:
        issues.append(f"間隔が狭すぎて回避困難な連続壁が {tight_walls} 組あります (<3.0秒)")

    # 1/4拍(16分)グリッド厳密チェック
    off_16th = sum(1 for n in notes if abs(float(n["beat"]) * 4.0 - round(float(n["beat"]) * 4.0)) > 0.02)
    if off_16th > 0:
        issues.append(f"1/4拍(16分)グリッドからズレたノーツが {off_16th} 件あります（音ズレ原因）")

    # 壁通過位置とノーツの干渉チェック
    wall_conflicts = 0
    for w in sorted_walls:
        wb = float(w["beat"])
        wtype = w["type"]
        for n in notes:
            nb = float(n["beat"])
            if abs(nb - wb) <= 0.45:
                nx, ny = float(n["x"]), float(n["y"])
                if wtype == "crouch" and ny > 1.0:
                    wall_conflicts += 1
                elif wtype == "wall_left" and nx < -0.5:
                    wall_conflicts += 1
                elif wtype == "wall_right" and nx > 0.5:
                    wall_conflicts += 1
                elif wtype == "center" and abs(nx) < 1.5:
                    wall_conflicts += 1
    if wall_conflicts > 0:
        issues.append(f"壁の通過位置と干渉するノーツが {wall_conflicts} 件あります")

    return issues


def audit_difficulty(
    diff_name: str,
    diff_data: dict[str, Any],
    bpm: float,
    offset_ms: int,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    notes = diff_data.get("notes", [])
    walls = diff_data.get("walls", [])
    spb = 60.0 / bpm
    th = THRESHOLDS.get(diff_name, THRESHOLDS["Hard"])

    if len(notes) < 10:
        return {"passed": False, "score_100": 0.0, "failures": ["ノーツ数が極端に少なすぎます"], "metrics": {}}

    beats = [float(n["beat"]) for n in notes]
    dur_sec = max(1.0, (max(beats) - min(beats)) * spb)
    dur_min = dur_sec / 60.0

    xs, ys = [], []
    hand_traj: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    rail_count = 0
    for n in notes:
        x, y, b = float(n["x"]), float(n["y"]), float(n["beat"])
        xs.append(x)
        ys.append(y)
        if n["type"] in hand_traj:
            hand_traj[n["type"]].append((b, x, y))
        elif n["type"] == "both":
            hand_traj["right"].append((b, x + 0.5, y))
            hand_traj["left"].append((b, x - 0.5, y))
        if n.get("rail"):
            rail_count += 1
            for rx, ry, rb in n["rail"]:
                xs.append(float(rx))
                ys.append(float(ry))
                if n["type"] in hand_traj:
                    hand_traj[n["type"]].append((float(rb), float(rx), float(ry)))

    x_span_cm = (max(xs) - min(xs)) * GRID_CM
    y_span_cm = (max(ys) - min(ys)) * GRID_CM

    total_motion_grid = 0.0
    for pts in hand_traj.values():
        pts.sort()
        for (_, x1, y1), (_, x2, y2) in zip(pts, pts[1:]):
            total_motion_grid += math.hypot(x2 - x1, y2 - y1)
    motion_m_per_min = (total_motion_grid * GRID_CM / 100.0) / dur_min

    walls_per_min = len(walls) / dur_min
    wall_type_counts = Counter(w["type"] for w in walls)
    wall_types_used = len(wall_type_counts)
    crouch_walls = [float(w["beat"]) for w in walls if w["type"] == "crouch"]
    crouch_coupled = sum(
        1 for cb in crouch_walls
        if any(0.0 <= float(n["beat"]) - cb <= 1.5 and float(n["y"]) <= -1.0 for n in notes)
    )

    fe = _measure_flow_and_exercise(notes, spb)
    music = _measure_music_alignment(notes, bpm, offset_ms, analysis)
    safety = _check_safety(notes, walls, spb, fe["unsafe_collisions"])
    avg_nps = len(notes) / dur_sec

    failures: list[str] = []
    if avg_nps < th["min_nps"]:
        failures.append(f"平均NPS不足: {avg_nps:.2f} < {th['min_nps']:.2f}")
    if fe["median_step_cm"] < th["min_median_step_cm"]:
        failures.append(
            f"1ストローク移動距離が小さすぎます: 中央値 {fe['median_step_cm']:.1f}cm < {th['min_median_step_cm']:.1f}cm"
            "（手首の小動きではなく肩・体幹から大きく振りましょう）"
        )
    if fe["tiny_step_ratio"] > th["max_tiny_step_ratio"]:
        failures.append(
            f"20cm未満の小刻み移動が多すぎます: {fe['tiny_step_ratio']*100:.1f}% > {th['max_tiny_step_ratio']*100:.1f}%"
        )
    if x_span_cm < th["min_x_span_cm"]:
        failures.append(f"左右フル可動域不足: {x_span_cm:.0f}cm < {th['min_x_span_cm']:.0f}cm")
    if y_span_cm < th["min_y_span_cm"]:
        failures.append(f"上下フル可動域不足: {y_span_cm:.0f}cm < {th['min_y_span_cm']:.0f}cm")
    if motion_m_per_min < th["min_motion_m_per_min"]:
        failures.append(f"総運動量不足: {motion_m_per_min:.1f} < {th['min_motion_m_per_min']:.1f} m/分")
    if walls_per_min < th["min_walls_per_min"]:
        failures.append(f"壁頻度不足: {walls_per_min:.2f} < {th['min_walls_per_min']:.2f} 回/分")
    if wall_types_used < th["min_wall_types"]:
        failures.append(f"壁の種類不足: {wall_types_used} < {int(th['min_wall_types'])} 種")
    if fe["alt_rl_ratio"] > th["max_alt_rl_ratio"]:
        failures.append(
            f"左右交互打ち(R-L-R-L)に偏りすぎで単調です: {fe['alt_rl_ratio']*100:.1f}% > {th['max_alt_rl_ratio']*100:.1f}%"
            "（片手連続フレーズ・両手同時大振りを増やしましょう）"
        )
    if fe["safe_cross_count"] < th["min_safe_crosses"]:
        failures.append(f"安全な左右クロス不足: {fe['safe_cross_count']} < {int(th['min_safe_crosses'])} 回")
    if fe["wiper_sway_count"] < th["min_wiper_sways"]:
        failures.append(f"パラレル・ワイパー不足: {fe['wiper_sway_count']} < {int(th['min_wiper_sways'])} 回")
    if fe["zigzag_ratio"] > th["max_zigzag_ratio"]:
        failures.append(f"煩雑なジグザグ軌道過多: {fe['zigzag_ratio']*100:.1f}% > {th['max_zigzag_ratio']*100:.1f}%")
    if music["energy_corr"] is not None and music["energy_corr"] < th["min_energy_corr"]:
        failures.append(
            f"音楽エネルギーとの相関が低すぎます: r={music['energy_corr']:+.3f} < +{th['min_energy_corr']:.2f}"
            "（曲の静/動・サビ爆発と譜面展開を一致させてください）"
        )
    if music["onset_precision_pct"] is not None and (music["onset_precision_pct"] / 100.0) < th["min_onset_precision"]:
        failures.append(
            f"実音源オンセット一致率(Precision)が低すぎます: {music['onset_precision_pct']:.1f}% < {th['min_onset_precision']*100:.1f}%"
            "（鳴っていない拍への空打ちを減らし、実際の音に合わせて配置してください）"
        )
    failures.extend(safety)

    # 総合スコア (音楽一致度30点 + 実運動強度40点 + 非単調＆表現30点)
    e_corr_val = max(0.0, float(music["energy_corr"] or 0.0))
    on_prec_val = float(music["onset_precision_pct"] or 0.0) / 100.0
    score_parts = [
        min(1.0, e_corr_val / max(0.1, th["min_energy_corr"] * 1.25)) * 16,
        min(1.0, on_prec_val / max(0.1, th["min_onset_precision"] * 1.20)) * 14,
        min(1.0, fe["median_step_cm"] / (th["min_median_step_cm"] * 1.15)) * 14,
        min(1.0, motion_m_per_min / (th["min_motion_m_per_min"] * 1.15)) * 12,
        min(1.0, x_span_cm / (th["min_x_span_cm"] * 1.08)) * 7,
        min(1.0, y_span_cm / (th["min_y_span_cm"] * 1.08)) * 7,
        max(0.0, min(1.0, (0.85 - fe["alt_rl_ratio"]) / (0.85 - th["max_alt_rl_ratio"] + 0.05))) * 10,
        min(1.0, fe["safe_cross_count"] / max(1, th["min_safe_crosses"])) * 7,
        min(1.0, fe["wiper_sway_count"] / max(1, th["min_wiper_sways"])) * 7,
        min(1.0, walls_per_min / max(0.5, th["min_walls_per_min"])) * 6,
    ]
    total_score = max(0.0, sum(score_parts) - len(safety) * 15.0)

    return {
        "passed": len(failures) == 0,
        "score_100": round(total_score, 1),
        "metrics": {
            "note_heads": len(notes),
            "rails": rail_count,
            "walls": len(walls),
            "wall_types": dict(wall_type_counts),
            "crouch_low_coupled": f"{crouch_coupled}/{len(crouch_walls)}",
            "avg_nps": round(avg_nps, 2),
            "median_step_cm": round(fe["median_step_cm"], 1),
            "tiny_step_ratio_pct": round(fe["tiny_step_ratio"] * 100.0, 1),
            "x_span_cm": round(x_span_cm, 1),
            "y_span_cm": round(y_span_cm, 1),
            "motion_m_per_min": round(motion_m_per_min, 1),
            "alt_rl_ratio_pct": round(fe["alt_rl_ratio"] * 100.0, 1),
            "safe_cross_count": fe["safe_cross_count"],
            "wiper_sway_count": fe["wiper_sway_count"],
            "zigzag_ratio_pct": round(fe["zigzag_ratio"] * 100.0, 1),
            "energy_corr": music["energy_corr"],
            "onset_precision_pct": music["onset_precision_pct"],
            "melody_y_corr": music["melody_y_corr"],
        },
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="譜面JSONの音楽表現一致度・実質エクササイズ強度・非単調性・安全性を厳格監査")
    parser.add_argument("chart", type=Path, help="検査対象の .chart.json")
    parser.add_argument("--analysis", type=Path, default=None, help="対応する .analysis.json（必須推奨）")
    args = parser.parse_args()

    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    analysis = json.loads(args.analysis.read_text(encoding="utf-8")) if (args.analysis and args.analysis.is_file()) else None
    bpm = float(chart["bpm"])
    offset_ms = int(chart.get("offset_ms", 0))

    report: dict[str, Any] = {
        "song": f"{chart.get('artist', '')} - {chart.get('name', '')}",
        "bpm": bpm,
        "difficulties": {},
        "passed": True,
    }
    for dname, ddata in chart.get("difficulties", {}).items():
        res = audit_difficulty(dname, ddata, bpm, offset_ms, analysis)
        report["difficulties"][dname] = res
        if not res["passed"]:
            report["passed"] = False

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
