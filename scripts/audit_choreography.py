"""SMH公式物理チェッカー・実質難易度階段(EPS)・連打スパム禁止・32分乱用禁止・正直な実音一致率・黄色/緑スペシャル多彩展開・9大パターン多様性を厳格監査するスクリプト。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from synth_mapping_helper import analysis as smh_analysis
from synth_mapping_helper import synth_format

GRID_CM = 13.65

THRESHOLDS: dict[str, dict[str, float]] = {
    "Easy": {
        "min_nps": 0.9,
        "min_effective_eps": 0.85,
        "max_hand_speed_sq_s": 16.0,
        "min_phrase_span_cm": 50.0,
        "min_motion_m_per_min": 25.0,
        "min_stream_bursts": 1,
        "max_stream_bursts": 8,
        "max_stream_note_ratio": 0.16,
        "min_ioi_entropy": 1.15,
        "min_walls_per_min": 1.5,
        "min_wall_types": 2,
        "max_alt_rl_ratio": 0.72,
        "min_safe_crosses": 2,
        "min_wiper_sways": 2,
        "min_rail_plus_hits": 0,
        "min_green_notes": 8,
        "min_green_rails": 2,
        "min_yellow_notes": 6,
        "min_yellow_rails": 2,
        "max_yellow_center_dot_pct": 35.0,
        "min_yellow_x_span_cm": 50.0,
        "min_pattern_variety": 6,
        "min_sync16_pct": 0.0,
        "min_honest_onset_pct": 65.0,
        "min_energy_corr": 0.35,
    },
    "Normal": {
        "min_nps": 1.5,
        "min_effective_eps": 1.25,
        "max_hand_speed_sq_s": 18.5,
        "min_phrase_span_cm": 58.0,
        "min_motion_m_per_min": 38.0,
        "min_stream_bursts": 3,
        "max_stream_bursts": 12,
        "max_stream_note_ratio": 0.22,
        "min_ioi_entropy": 1.35,
        "min_walls_per_min": 2.4,
        "min_wall_types": 3,
        "max_alt_rl_ratio": 0.68,
        "min_safe_crosses": 4,
        "min_wiper_sways": 4,
        "min_rail_plus_hits": 2,
        "min_green_notes": 14,
        "min_green_rails": 3,
        "min_yellow_notes": 10,
        "min_yellow_rails": 4,
        "max_yellow_center_dot_pct": 35.0,
        "min_yellow_x_span_cm": 55.0,
        "min_pattern_variety": 8,
        "min_sync16_pct": 0.0,
        "min_honest_onset_pct": 65.0,
        "min_energy_corr": 0.40,
    },
    "Hard": {
        "min_nps": 2.3,
        "min_effective_eps": 1.85,
        "max_hand_speed_sq_s": 22.5,
        "min_phrase_span_cm": 65.0,
        "min_motion_m_per_min": 54.0,
        "min_stream_bursts": 5,
        "max_stream_bursts": 16,
        "max_stream_note_ratio": 0.26,
        "min_ioi_entropy": 1.45,
        "min_walls_per_min": 2.8,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.65,
        "min_safe_crosses": 8,
        "min_wiper_sways": 6,
        "min_rail_plus_hits": 6,
        "min_green_notes": 18,
        "min_green_rails": 4,
        "min_yellow_notes": 14,
        "min_yellow_rails": 4,
        "max_yellow_center_dot_pct": 35.0,
        "min_yellow_x_span_cm": 60.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 5.0,
        "min_honest_onset_pct": 62.0,
        "min_energy_corr": 0.42,
    },
    "Expert": {
        "min_nps": 3.2,
        "min_effective_eps": 2.55,
        "max_hand_speed_sq_s": 26.5,
        "min_phrase_span_cm": 70.0,
        "min_motion_m_per_min": 72.0,
        "min_stream_bursts": 7,
        "max_stream_bursts": 20,
        "max_stream_note_ratio": 0.30,
        "min_ioi_entropy": 1.55,
        "min_walls_per_min": 3.2,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.65,
        "min_safe_crosses": 14,
        "min_wiper_sways": 8,
        "min_rail_plus_hits": 14,
        "min_green_notes": 22,
        "min_green_rails": 4,
        "min_yellow_notes": 18,
        "min_yellow_rails": 5,
        "max_yellow_center_dot_pct": 30.0,
        "min_yellow_x_span_cm": 65.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 12.0,
        "min_honest_onset_pct": 58.0,
        "min_energy_corr": 0.42,
    },
    "Master": {
        "min_nps": 4.0,
        "min_effective_eps": 3.15,
        "max_hand_speed_sq_s": 30.5,
        "min_phrase_span_cm": 74.0,
        "min_motion_m_per_min": 88.0,
        "min_stream_bursts": 9,
        "max_stream_bursts": 26,
        "max_stream_note_ratio": 0.34,
        "min_ioi_entropy": 1.60,
        "min_walls_per_min": 3.5,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.65,
        "min_safe_crosses": 18,
        "min_wiper_sways": 10,
        "min_rail_plus_hits": 20,
        "min_green_notes": 26,
        "min_green_rails": 5,
        "min_yellow_notes": 22,
        "min_yellow_rails": 5,
        "max_yellow_center_dot_pct": 30.0,
        "min_yellow_x_span_cm": 68.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 18.0,
        "min_honest_onset_pct": 55.0,
        "min_energy_corr": 0.42,
    },
}


def _to_smh_datacontainer(diff_data: dict[str, Any], bpm: float) -> synth_format.DataContainer:
    dc = synth_format.DataContainer(bpm=bpm)
    for n in diff_data.get("notes", []):
        nt = n["type"]
        b = float(n["beat"])
        pts = [[float(n["x"]), float(n["y"]), b]]
        for seg in n.get("rail", []):
            pts.append([float(seg[0]), float(seg[1]), float(seg[2])])
        getattr(dc, nt)[b] = np.array(pts, dtype=float)
    for w in diff_data.get("walls", []):
        wt = w["type"]
        wb = float(w["beat"])
        wid, off = synth_format.WALL_TYPES[wt]
        dc.walls[wb] = np.array(
            [[off[0] + float(w.get("x", 0.0)), off[1] + float(w.get("y", 0.0)), wb, wid, float(w.get("angle", 0.0))]],
            dtype=float,
        )
    return dc


def _measure_music_alignment(
    notes: list[dict[str, Any]],
    bpm: float,
    offset_ms: int,
    analysis: dict[str, Any] | None,
) -> dict[str, float | None]:
    if not analysis or not notes:
        return {"energy_corr": None, "honest_onset_prec_pct": None, "raw_onset_prec_pct": None}
    spb = 60.0 / bpm
    offset_s = offset_ms / 1000.0
    ec = analysis.get("energy_curve", [])
    raw_onsets = np.array([float(o["t"]) for o in analysis.get("onsets", []) if float(o.get("strength", 0.0)) >= 0.20])

    bf_map: dict[int, dict[str, Any]] = {int(bf["beat"]): bf for bf in analysis.get("beat_features", [])}
    active_sub_beats: set[float] = set()
    for b_int, bf in bf_map.items():
        if bf.get("is_quiet"):
            continue
        if bf.get("sub_events"):
            for se in bf["sub_events"]:
                if (
                    float(se.get("str", 0.0)) >= 0.36
                    or float(se.get("kick", 0.0)) >= 0.36
                    or float(se.get("snare", 0.0)) >= 0.36
                    or float(se.get("melody", 0.0)) >= 0.40
                ):
                    active_sub_beats.add(round((b_int + float(se["sub"])) * 4.0) / 4.0)
        else:
            for o in bf.get("onsets", []):
                if float(o.get("str", 0.0)) >= 0.28:
                    active_sub_beats.add(round((b_int + float(o["sub"])) * 4.0) / 4.0)

    win_e, win_m = [], []
    if ec:
        t0 = max(offset_s, float(ec[0]["t"]))
        t_end = min(offset_s + max(float(n["beat"]) for n in notes) * spb, float(ec[-1]["t"]))
        while t0 + 2.0 <= t_end:
            e_pts = [float(c["energy"]) for c in ec if t0 <= float(c["t"]) < t0 + 2.0]
            if e_pts:
                b0 = (t0 - offset_s) / spb
                b1 = (t0 + 2.0 - offset_s) / spb
                sub = [n for n in notes if b0 <= float(n["beat"]) < b1]
                # 極短スワイプ水増しを防ぎつつ、レール走行中の腕の連続運動(中間節)も正当に評価する
                uniq_sub_b = len(set(round(float(s["beat"]) * 4.0) / 4.0 for s in sub))
                rail_segs = [
                    seg
                    for n in notes
                    for seg in n.get("rail", [])
                    if b0 <= float(seg[2]) < b1
                ]
                rail_motion = 0.25 * len(set(round(float(seg[2]) * 2.0) / 2.0 for seg in rail_segs))
                score = (
                    float(uniq_sub_b)
                    + rail_motion
                    + sum(0.12 * math.hypot(float(s["x"]), float(s["y"])) for s in sub)
                )
                win_e.append(float(np.mean(e_pts)))
                win_m.append(score)
            t0 += 2.0
    energy_corr = (
        float(np.corrcoef(win_e, win_m)[0, 1])
        if (len(win_e) >= 10 and np.std(win_m) > 1e-6 and np.std(win_e) > 1e-6)
        else 0.0
    )

    uniq_beats = sorted(set(round(float(n["beat"]) * 8.0) / 8.0 for n in notes))
    raw_hits = 0
    honest_hits = 0
    for b in uniq_beats:
        t_note = offset_s + b * spb
        is_raw = bool(len(raw_onsets) > 0 and float(np.min(np.abs(raw_onsets - t_note))) <= 0.065)
        if is_raw:
            raw_hits += 1
        is_16th = abs(b * 4.0 - round(b * 4.0)) <= 0.02
        b16 = round(b * 4.0) / 4.0
        is_sub_hit = is_16th and (b16 in active_sub_beats)
        if is_raw or is_sub_hit:
            honest_hits += 1

    denom = max(1, len(uniq_beats))
    return {
        "energy_corr": round(energy_corr, 3),
        "honest_onset_prec_pct": round(honest_hits / denom * 100.0, 1),
        "raw_onset_prec_pct": round(raw_hits / denom * 100.0, 1),
    }


def audit_difficulty(
    diff_name: str,
    diff_data: dict[str, Any],
    bpm: float,
    offset_ms: int,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    notes = sorted(diff_data.get("notes", []), key=lambda n: float(n["beat"]))
    walls = sorted(diff_data.get("walls", []), key=lambda w: float(w["beat"]))
    spb = 60.0 / bpm
    th = THRESHOLDS.get(diff_name, THRESHOLDS["Hard"])

    if len(notes) < 10:
        return {"passed": False, "score_100": 0.0, "failures": ["ノーツ数が極端に少なすぎます"], "metrics": {}}

    beats = [float(n["beat"]) for n in notes]
    min_b, max_b = min(beats), max(beats)
    dur_sec = max(1.0, (max_b - min_b) * spb)
    dur_min = dur_sec / 60.0

    # 1. SMH 公式警告検査
    dc = _to_smh_datacontainer(diff_data, bpm)
    smh_warns = smh_analysis.warnings(dc, last_beat=max_b + 8.0)
    smh_warn_counts = Counter(w.type for w in smh_warns)

    # 2. 実測手速度(sq/s: right/left だけでなく single/both の連続軌道も監査！)・総運動量・フレーズスイング幅
    hand_all: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    special_all: dict[str, list[tuple[float, float, float]]] = {"single": [], "both": []}
    rail_intervals: dict[str, list[tuple[float, float]]] = {"right": [], "left": [], "single": [], "both": []}
    rail_count = 0
    for n in notes:
        b_n = float(n["beat"])
        t = b_n * spb
        x, y = float(n["x"]), float(n["y"])
        nt = n["type"]
        if nt in hand_all:
            hand_all[nt].append((t, x, y))
        elif nt in special_all:
            special_all[nt].append((t, x, y))
        if n.get("rail"):
            rail_count += 1
            r_end = float(n["rail"][-1][2])
            if nt in rail_intervals and r_end > b_n + 0.4:
                rail_intervals[nt].append((b_n, r_end))
            for rx, ry, rb in n["rail"]:
                if nt in hand_all:
                    hand_all[nt].append((float(rb) * spb, float(rx), float(ry)))
                elif nt in special_all:
                    special_all[nt].append((float(rb) * spb, float(rx), float(ry)))

    speeds_sq_s: list[float] = []
    total_motion_grid = 0.0
    over_speed_count = 0
    for track_pts in (*hand_all.values(), *special_all.values()):
        track_pts.sort()
        for (t1, x1, y1), (t2, x2, y2) in zip(track_pts, track_pts[1:]):
            dt = t2 - t1
            if dt <= 1e-4:
                continue
            d_grid = math.hypot(x2 - x1, y2 - y1)
            total_motion_grid += d_grid
            if dt <= 1.2:
                v = d_grid / dt
                speeds_sq_s.append(v)
                if v > th["max_hand_speed_sq_s"]:
                    over_speed_count += 1

    max_speed = max(speeds_sq_s) if speeds_sq_s else 0.0
    p95_speed = float(np.percentile(speeds_sq_s, 95)) if speeds_sq_s else 0.0
    motion_m_per_min = (total_motion_grid * GRID_CM / 100.0) / dur_min

    # 2秒ウィンドウごとの実質フレーズスイング幅（right/left/single/both 全チャンネル評価）
    phrase_spans_cm: list[float] = []
    t_cur = min_b * spb
    t_max = max_b * spb
    while t_cur + 2.0 <= t_max:
        for pts in (*hand_all.values(), *special_all.values()):
            wpts = [(x, y) for t, x, y in pts if t_cur <= t < t_cur + 2.0]
            if len(wpts) >= 2:
                wxs = [p[0] for p in wpts]
                wys = [p[1] for p in wpts]
                span = math.hypot(max(wxs) - min(wxs), max(wys) - min(wys)) * GRID_CM
                phrase_spans_cm.append(span)
        t_cur += 2.0
    med_phrase_span_cm = float(np.median(phrase_spans_cm)) if phrase_spans_cm else 0.0

    # 3. 連打バースト・占有率・実質ジェスチャーEPS・32分比率・16分シンコペーション率
    uniq_b = sorted(set(round(b * 8.0) / 8.0 for b in beats))
    iois = [round(b2 - b1, 3) for b1, b2 in zip(uniq_b, uniq_b[1:]) if b2 - b1 > 0.01]
    bins = [round(min(d, 4.0) * 8.0) / 8.0 for d in iois]
    b_cnt = Counter(bins)
    tot_b = sum(b_cnt.values())
    ioi_entropy = -sum((c / tot_b) * math.log2(c / tot_b) for c in b_cnt.values() if c > 0) if tot_b else 0.0

    stream_lens: list[int] = []
    stream_beats_set: set[float] = set()
    cur_group: list[float] = [uniq_b[0]]
    for b_next in uniq_b[1:]:
        if b_next - cur_group[-1] <= 0.28:
            cur_group.append(b_next)
        else:
            if len(cur_group) >= 4:
                stream_lens.append(len(cur_group))
                stream_beats_set.update(cur_group)
            cur_group = [b_next]
    if len(cur_group) >= 4:
        stream_lens.append(len(cur_group))
        stream_beats_set.update(cur_group)

    stream_note_count = sum(1 for n in notes if (round(float(n["beat"]) * 8.0) / 8.0) in stream_beats_set)
    stream_note_ratio = stream_note_count / max(1, len(notes))

    by_slot: dict[float, list[dict[str, Any]]] = {}
    for n in notes:
        by_slot.setdefault(round(float(n["beat"]) * 8.0) / 8.0, []).append(n)

    eff_actions = 0.0
    prev_act_b = -999.0
    in_short_run = 0
    for b_slot in sorted(by_slot.keys()):
        dt_b = b_slot - prev_act_b
        slot_notes = by_slot[b_slot]
        has_both = any(n["type"] == "both" for n in slot_notes)
        mult = 1.20 if (len(slot_notes) >= 2 or has_both) else 1.0
        if dt_b < 0.20:
            eff_actions += 0.08
            in_short_run += 1
        elif b_slot in stream_beats_set and dt_b <= 0.28:
            in_short_run += 1
            eff_actions += (0.50 if in_short_run >= 2 else 1.0) * mult
        else:
            in_short_run = 0
            eff_actions += 1.0 * mult
        prev_act_b = b_slot
    effective_gesture_eps = eff_actions / dur_sec

    notes_32nd = sum(
        1
        for n in notes
        if abs((float(n["beat"]) % 1.0) * 8.0 - round((float(n["beat"]) % 1.0) * 8.0)) <= 0.05
        and int(round((float(n["beat"]) % 1.0) * 8.0)) % 2 == 1
    )
    ratio_32nd_pct = notes_32nd / max(1, len(notes)) * 100.0

    notes_sync16 = sum(
        1
        for n in notes
        if round((float(n["beat"]) % 1.0) * 4.0) / 4.0 in (0.25, 0.75)
        and abs(float(n["beat"]) * 4.0 - round(float(n["beat"]) * 4.0)) <= 0.02
    )
    syncopated_16th_pct = notes_sync16 / max(1, len(notes)) * 100.0

    # 4. 緑(single) / 黄色(both) スペシャル演出の徹底監査！
    green_notes = [n for n in notes if n["type"] == "single"]
    yellow_notes = [n for n in notes if n["type"] == "both"]
    green_rails = sum(1 for n in green_notes if n.get("rail"))
    yellow_rails = sum(1 for n in yellow_notes if n.get("rail"))

    # 黄色「ど真ん中1点ポツン」率（|x| < 0.6 かつレールなし単発）と左右スパン(cm)
    yellow_center_dots = sum(1 for n in yellow_notes if abs(float(n["x"])) < 0.6 and not n.get("rail"))
    yellow_center_dot_pct = (yellow_center_dots / max(1, len(yellow_notes))) * 100.0 if yellow_notes else 100.0
    yellow_all_xs = [p[1] for p in special_all["both"]]
    yellow_x_span_cm = (max(yellow_all_xs) - min(yellow_all_xs)) * GRID_CM if len(yellow_all_xs) >= 2 else 0.0

    # 緑スペシャルセクション回数（3連続以上の緑チェーン or 緑ロングレール）
    green_chains = 0
    if green_notes:
        g_cur = 1
        for g1, g2 in zip(green_notes, green_notes[1:]):
            if float(g2["beat"]) - float(g1["beat"]) <= 1.25:
                g_cur += 1
            else:
                if g_cur >= 3:
                    green_chains += 1
                g_cur = 1
        if g_cur >= 3:
            green_chains += 1
    green_special_sections = green_chains + green_rails

    # 緑(single)/黄色(both)と青/ピンクの同時混在衝突チェック（Special の手ロック混乱を防止！）
    special_hand_conflicts = 0
    for n in notes:
        if n["type"] not in ("right", "left"):
            continue
        nb = float(n["beat"])
        # 緑/黄レール走行中、または同スロットの黄色/緑に青・ピンクが重なるのを検知
        if any((rs - 0.05) <= nb <= (re + 0.05) for rs, re in (*rail_intervals["single"], *rail_intervals["both"])):
            special_hand_conflicts += 1
        elif any(abs(nb - float(sn["beat"])) <= 0.12 for sn in (*green_notes, *yellow_notes)):
            special_hand_conflicts += 1

    # 5. 両手独立・スプリット・交互率・安全クロス・危険衝突・パラレルワイパー
    rail_plus_hit_count = 0
    for n in notes:
        nt = n["type"]
        if nt not in ("right", "left"):
            continue
        other = "left" if nt == "right" else "right"
        nb = float(n["beat"])
        if any((rs + 0.12) <= nb <= (re - 0.12) for rs, re in rail_intervals[other]):
            rail_plus_hit_count += 1

    by_b_hands: dict[float, dict[str, dict[str, Any]]] = {}
    for n in notes:
        if n["type"] in ("right", "left"):
            by_b_hands.setdefault(round(float(n["beat"]) * 8.0) / 8.0, {})[n["type"]] = n
    single_seq = [next(iter(hs.keys())) for _, hs in sorted(by_b_hands.items()) if len(hs) == 1]
    alt_rl = (
        sum(1 for a, b in zip(single_seq, single_seq[1:]) if a != b) / max(1, len(single_seq) - 1)
        if len(single_seq) >= 4
        else 0.0
    )

    wide_split_count = sum(
        1
        for hs in by_b_hands.values()
        if "right" in hs and "left" in hs and abs(float(hs["right"]["x"]) - float(hs["left"]["x"])) >= 4.2
    )

    r_pts = sorted(hand_all["right"])
    l_pts = sorted(hand_all["left"])
    safe_cross_ts: list[float] = []
    unsafe_collisions = 0
    wiper_sides: list[tuple[float, int]] = []
    for tr, xr, yr in r_pts:
        best_l, best_dt = None, 0.22
        for tl, xl, yl in l_pts:
            dt = abs(tr - tl)
            if dt <= best_dt:
                best_dt = dt
                best_l = (tl, xl, yl)
        if best_l is None:
            continue
        _, xl, yl = best_l
        if xr < xl - 0.5:
            if best_dt < 0.14 and abs(yr - yl) < 1.2 and math.hypot(xr - xl, yr - yl) < 1.7:
                unsafe_collisions += 1
            elif not safe_cross_ts or (tr - safe_cross_ts[-1]) > 0.55:
                safe_cross_ts.append(tr)
        if xr > 1.0 and xl > 0.3 and (xr - xl) > 0.8:
            wiper_sides.append((tr, +1))
        elif xl < -1.0 and xr < -0.3 and (xr - xl) > 0.8:
            wiper_sides.append((tr, -1))
    wiper_sways, last_side, last_t = 0, 0, -999.0
    for wt, side in wiper_sides:
        if side != last_side or (wt - last_t) > 2.2:
            wiper_sways += 1
            last_side = side
            last_t = wt

    # 6. 壁チェック
    walls_per_min = len(walls) / dur_min
    wall_type_counts = Counter(w["type"] for w in walls)
    wall_types_used = len(wall_type_counts)
    tight_walls = sum(1 for w1, w2 in zip(walls, walls[1:]) if (float(w2["beat"]) - float(w1["beat"])) * spb < 3.0)
    wall_conflicts = 0
    for w in walls:
        wb, wt = float(w["beat"]), w["type"]
        for n in notes:
            if abs(float(n["beat"]) - wb) <= 0.45:
                nx, ny = float(n["x"]), float(n["y"])
                if (
                    (wt == "crouch" and ny > 1.0)
                    or (wt == "wall_left" and nx < -0.2)
                    or (wt == "wall_right" and nx > 0.2)
                    or (wt == "center" and abs(nx) < 1.5)
                ):
                    wall_conflicts += 1

    # 7. パターン多様性（9大カテゴリの網羅度：緑＆黄色スペシャルを含む！）
    pattern_cats = {
        "long_rails": rail_count >= 10,
        "safe_cross": len(safe_cross_ts) >= 4,
        "parallel_wiper": wiper_sways >= 4,
        "wide_split": wide_split_count >= 6,
        "hand_independence": rail_plus_hit_count >= 4,
        "drum_fill_burst": len(stream_lens) >= 3,
        "wall_choreography": len(walls) >= 8 and wall_types_used >= 3,
        "green_specials": len(green_notes) >= int(th["min_green_notes"]) and green_rails >= int(th["min_green_rails"]),
        "yellow_dynamic": (
            len(yellow_notes) >= int(th["min_yellow_notes"])
            and yellow_rails >= int(th["min_yellow_rails"])
            and yellow_center_dot_pct <= th["max_yellow_center_dot_pct"]
            and yellow_x_span_cm >= th["min_yellow_x_span_cm"]
        ),
    }
    pattern_variety_count = sum(1 for v in pattern_cats.values() if v)

    # 8. グリッド＆音楽一致度
    off_32nd = sum(1 for n in notes if abs(float(n["beat"]) * 8.0 - round(float(n["beat"]) * 8.0)) > 0.02)
    rhythm_prof = (analysis or {}).get("rhythm_profile", {})
    has_32nd_in_song = bool(rhythm_prof.get("has_32nd_notes", False))
    song_has_16th_groove = float(rhythm_prof.get("ratio_16th_offbeat", 0.20)) >= 0.16

    music = _measure_music_alignment(notes, bpm, offset_ms, analysis)
    avg_nps = len(notes) / dur_sec

    failures: list[str] = []
    if smh_warn_counts.get("spiral_breakdown", 0) > 0:
        failures.append(f"SMH公式警告: 到達不可能な spiral_breakdown が {smh_warn_counts['spiral_breakdown']} 件あります")
    if smh_warn_counts.get("spiral_distortion", 0) > 0:
        failures.append(f"SMH公式警告: 過遠距離の spiral_distortion が {smh_warn_counts['spiral_distortion']} 件あります")
    if smh_warn_counts.get("head_area", 0) > 0:
        failures.append(f"SMH公式警告: 顔面視界ブロック(head_area) が {smh_warn_counts['head_area']} 件あります")
    if smh_warn_counts.get("straight_rail", 0) > 0:
        failures.append(f"SMH公式警告: 中間節不足レール(straight_rail) が {smh_warn_counts['straight_rail']} 件あります")
    if over_speed_count > 0:
        failures.append(
            f"人間限界を超える高速移動が {over_speed_count} 件あります (max={max_speed:.1f} > {th['max_hand_speed_sq_s']:.1f} sq/s)"
        )
    if unsafe_collisions > 0:
        failures.append(f"上下差のない同時クロス衝突が {unsafe_collisions} 件あります")
    if special_hand_conflicts > 0:
        failures.append(f"緑/黄色スペシャルと青/ピンクの同時混在衝突が {special_hand_conflicts} 件あります")
    if off_32nd > 0:
        failures.append(f"1/8拍音楽グリッドから外れたノーツが {off_32nd} 件あります")
    if not has_32nd_in_song and ratio_32nd_pct > 4.0:
        failures.append(f"曲テンポに存在しない32分音符の乱用: {ratio_32nd_pct:.1f}% > 4.0% (実音源は16分基準です)")
    if tight_walls > 0:
        failures.append(f"間隔が狭い連続壁が {tight_walls} 組あります (<3.0秒)")
    if wall_conflicts > 0:
        failures.append(f"壁の通過位置と干渉するノーツが {wall_conflicts} 件あります")
    if avg_nps < th["min_nps"]:
        failures.append(f"平均NPS不足: {avg_nps:.2f} < {th['min_nps']:.2f}")
    if effective_gesture_eps < th["min_effective_eps"]:
        failures.append(
            f"実質ジェスチャー頻度不足(スワイプ水増し疑い): EPS={effective_gesture_eps:.2f} < {th['min_effective_eps']:.2f}"
        )
    if len(stream_lens) < th["min_stream_bursts"]:
        failures.append(f"連打バースト(4連以上)不足: {len(stream_lens)} < {int(th['min_stream_bursts'])} 回")
    if len(stream_lens) > th["max_stream_bursts"]:
        failures.append(f"連打バースト過多(連打スパム): {len(stream_lens)} > {int(th['max_stream_bursts'])} 回")
    if stream_note_ratio > th["max_stream_note_ratio"]:
        failures.append(
            f"連打ノーツ占有率過多(連打偏重): {stream_note_ratio*100:.1f}% > {th['max_stream_note_ratio']*100:.1f}%"
        )
    if ioi_entropy < th["min_ioi_entropy"]:
        failures.append(f"リズムが等間隔すぎます: IOIエントロピー {ioi_entropy:.2f} < {th['min_ioi_entropy']:.2f} bits")
    if song_has_16th_groove and syncopated_16th_pct < th["min_sync16_pct"]:
        failures.append(f"16分裏拍シンコペーション不足: {syncopated_16th_pct:.1f}% < {th['min_sync16_pct']:.1f}%")
    if med_phrase_span_cm < th["min_phrase_span_cm"]:
        failures.append(
            f"2秒フレーズの実質スイング幅不足: 中央値 {med_phrase_span_cm:.1f}cm < {th['min_phrase_span_cm']:.1f}cm"
        )
    if motion_m_per_min < th["min_motion_m_per_min"]:
        failures.append(f"総運動量不足: {motion_m_per_min:.1f} < {th['min_motion_m_per_min']:.1f} m/分")
    if walls_per_min < th["min_walls_per_min"] or wall_types_used < th["min_wall_types"]:
        failures.append(f"壁頻度または種類不足: {walls_per_min:.2f}/分 ({wall_types_used}種)")
    if alt_rl > th["max_alt_rl_ratio"]:
        failures.append(f"単発左右交互打ち偏重: {alt_rl*100:.1f}% > {th['max_alt_rl_ratio']*100:.1f}%")
    if len(safe_cross_ts) < th["min_safe_crosses"]:
        failures.append(f"安全な左右クロス不足: {len(safe_cross_ts)} < {int(th['min_safe_crosses'])} 回")
    if wiper_sways < th["min_wiper_sways"]:
        failures.append(f"パラレル・ワイパー不足: {wiper_sways} < {int(th['min_wiper_sways'])} 回")
    if rail_plus_hit_count < th["min_rail_plus_hits"]:
        failures.append(f"両手独立(片手レール＋別手ヒット)不足: {rail_plus_hit_count} < {int(th['min_rail_plus_hits'])} 回")
    # 緑・黄色スペシャル演出の厳格ゲート
    if len(green_notes) < th["min_green_notes"]:
        failures.append(f"緑(single)ノーツ不足: {len(green_notes)} < {int(th['min_green_notes'])} 件")
    if green_rails < th["min_green_rails"]:
        failures.append(f"緑(single)レール不足: {green_rails} < {int(th['min_green_rails'])} 本")
    if len(yellow_notes) < th["min_yellow_notes"]:
        failures.append(f"黄色(both)ノーツ不足: {len(yellow_notes)} < {int(th['min_yellow_notes'])} 件")
    if yellow_rails < th["min_yellow_rails"]:
        failures.append(f"黄色(both)レール不足: {yellow_rails} < {int(th['min_yellow_rails'])} 本")
    if yellow_center_dot_pct > th["max_yellow_center_dot_pct"]:
        failures.append(
            f"黄色(both)のど真ん中1点偏重: {yellow_center_dot_pct:.1f}% > {th['max_yellow_center_dot_pct']:.1f}% (左右大弧・レール・チェーンで展開してください)"
        )
    if yellow_x_span_cm < th["min_yellow_x_span_cm"]:
        failures.append(
            f"黄色(both)の左右スイング幅不足: {yellow_x_span_cm:.1f}cm < {th['min_yellow_x_span_cm']:.1f}cm"
        )
    if pattern_variety_count < th["min_pattern_variety"]:
        missing = [k for k, v in pattern_cats.items() if not v]
        failures.append(
            f"パターン多様性不足: {pattern_variety_count}/9 < {int(th['min_pattern_variety'])} (欠落: {missing})"
        )
    if music["energy_corr"] is not None and music["energy_corr"] < th["min_energy_corr"]:
        failures.append(f"音楽エネルギー相関不足: r={music['energy_corr']:+.3f} < +{th['min_energy_corr']:.2f}")
    if music["honest_onset_prec_pct"] is not None and music["honest_onset_prec_pct"] < th["min_honest_onset_pct"]:
        failures.append(
            f"正直な全ノーツ実音一致率不足: {music['honest_onset_prec_pct']:.1f}% < {th['min_honest_onset_pct']:.1f}%"
        )

    # 総合スコア (100点満点)
    e_val = max(0.0, float(music["energy_corr"] or 0.0))
    on_val = float(music["honest_onset_prec_pct"] or 70.0)
    stream_ok = 1.0 if th["min_stream_bursts"] <= len(stream_lens) <= th["max_stream_bursts"] else 0.35
    if stream_note_ratio > th["max_stream_note_ratio"]:
        stream_ok *= 0.25
    special_ok = (
        0.5 * min(1.0, len(green_notes) / max(1, th["min_green_notes"]))
        + 0.25 * min(1.0, yellow_x_span_cm / max(1.0, th["min_yellow_x_span_cm"]))
        + 0.25 * max(0.0, min(1.0, (100.0 - yellow_center_dot_pct) / max(1.0, 100.0 - th["max_yellow_center_dot_pct"])))
    )
    score_parts = [
        min(1.0, e_val / max(0.1, th["min_energy_corr"] * 1.25)) * 14,
        min(1.0, on_val / max(50.0, th["min_honest_onset_pct"] * 1.15)) * 16,
        min(1.0, effective_gesture_eps / max(0.5, th["min_effective_eps"] * 1.15)) * 14,
        stream_ok * 8,
        min(1.0, ioi_entropy / (th["min_ioi_entropy"] * 1.12)) * 8,
        min(1.0, med_phrase_span_cm / (th["min_phrase_span_cm"] * 1.15)) * 10,
        min(1.0, motion_m_per_min / (th["min_motion_m_per_min"] * 1.15)) * 8,
        min(1.0, pattern_variety_count / 9.0) * 8,
        special_ok * 8,
        max(0.0, min(1.0, (0.85 - alt_rl) / (0.85 - th["max_alt_rl_ratio"] + 0.05))) * 6,
    ]
    hard_penalties = (
        smh_warn_counts.get("spiral_breakdown", 0) * 20
        + smh_warn_counts.get("spiral_distortion", 0) * 5
        + smh_warn_counts.get("head_area", 0) * 5
        + over_speed_count * 5
        + unsafe_collisions * 15
        + special_hand_conflicts * 10
        + wall_conflicts * 10
        + (20 if (not has_32nd_in_song and ratio_32nd_pct > 4.0) else 0)
    )
    total_score = max(0.0, sum(score_parts) - hard_penalties)

    return {
        "passed": len(failures) == 0,
        "score_100": round(total_score, 1),
        "metrics": {
            "note_heads": len(notes),
            "rails": rail_count,
            "walls": len(walls),
            "wall_types": dict(wall_type_counts),
            "avg_nps": round(avg_nps, 2),
            "effective_gesture_eps": round(effective_gesture_eps, 2),
            "smh_warnings": dict(smh_warn_counts),
            "max_speed_sq_s": round(max_speed, 1),
            "p95_speed_sq_s": round(p95_speed, 1),
            "over_speed_count": over_speed_count,
            "special_hand_conflicts": special_hand_conflicts,
            "stream_bursts": len(stream_lens),
            "stream_avg_len": round(float(np.mean(stream_lens)), 1) if stream_lens else 0.0,
            "stream_note_ratio_pct": round(stream_note_ratio * 100.0, 1),
            "ratio_32nd_pct": round(ratio_32nd_pct, 1),
            "syncopated_16th_pct": round(syncopated_16th_pct, 1),
            "ioi_entropy_bits": round(ioi_entropy, 2),
            "med_phrase_span_cm": round(med_phrase_span_cm, 1),
            "motion_m_per_min": round(motion_m_per_min, 1),
            "alt_rl_ratio_pct": round(alt_rl * 100.0, 1),
            "safe_cross_count": len(safe_cross_ts),
            "wiper_sway_count": wiper_sways,
            "wide_split_count": wide_split_count,
            "rail_plus_hit_count": rail_plus_hit_count,
            "green_single_notes": len(green_notes),
            "green_single_rails": green_rails,
            "green_special_sections": green_special_sections,
            "yellow_both_notes": len(yellow_notes),
            "yellow_both_rails": yellow_rails,
            "yellow_center_dot_pct": round(yellow_center_dot_pct, 1),
            "yellow_x_span_cm": round(yellow_x_span_cm, 1),
            "pattern_variety": f"{pattern_variety_count}/9",
            "energy_corr": music["energy_corr"],
            "honest_onset_prec_pct": music["honest_onset_prec_pct"],
            "raw_onset_prec_pct": music["raw_onset_prec_pct"],
        },
        "failures": failures,
    }


def _check_cross_difficulty_progression(diff_results: dict[str, Any]) -> list[str]:
    order = [d for d in ("Easy", "Normal", "Hard", "Expert", "Master") if d in diff_results]
    errs: list[str] = []
    for d1, d2 in zip(order, order[1:]):
        m1 = diff_results[d1].get("metrics", {})
        m2 = diff_results[d2].get("metrics", {})
        if not m1 or not m2:
            continue
        eps1, eps2 = float(m1["effective_gesture_eps"]), float(m2["effective_gesture_eps"])
        nps1, nps2 = float(m1["avg_nps"]), float(m2["avg_nps"])
        if eps2 <= eps1 + 0.18:
            errs.append(f"難易度階段の破綻(実質EPS逆転/停滞): {d2}({eps2:.2f}) <= {d1}({eps1:.2f}) + 0.18")
        if nps2 <= nps1 + 0.25:
            errs.append(f"難易度階段の破綻(NPS停滞): {d2}({nps2:.2f}) <= {d1}({nps1:.2f}) + 0.25")
    if "Normal" in diff_results and "Expert" in diff_results:
        en = float(diff_results["Normal"]["metrics"].get("effective_gesture_eps", 1.0))
        ex = float(diff_results["Expert"]["metrics"].get("effective_gesture_eps", 0.0))
        if en > 0 and (ex / en) < 1.45:
            errs.append(f"Expertの実質難度不足: Expert/Normal EPS比 = {ex/en:.2f} < 1.45")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="SMH公式物理・実質難易度・連打バランス・黄色/緑スペシャル多彩展開・音楽完全一致の総合監査")
    parser.add_argument("chart", type=Path, help="検査対象の .chart.json")
    parser.add_argument("--analysis", type=Path, default=None, help="対応する .analysis.json")
    args = parser.parse_args()

    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    analysis = (
        json.loads(args.analysis.read_text(encoding="utf-8"))
        if (args.analysis and args.analysis.is_file())
        else None
    )
    bpm = float(chart["bpm"])
    offset_ms = int(chart.get("offset_ms", 0))

    report: dict[str, Any] = {
        "song": f"{chart.get('artist', '')} - {chart.get('name', '')}",
        "bpm": bpm,
        "difficulties": {},
        "cross_difficulty_failures": [],
        "passed": True,
    }
    for dname, ddata in chart.get("difficulties", {}).items():
        res = audit_difficulty(dname, ddata, bpm, offset_ms, analysis)
        report["difficulties"][dname] = res
        if not res["passed"]:
            report["passed"] = False

    cross_errs = _check_cross_difficulty_progression(report["difficulties"])
    report["cross_difficulty_failures"] = cross_errs
    if cross_errs:
        report["passed"] = False

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
