"""SMH公式物理チェッカー・Synth Riders実機準拠の難易度階段・全身ダンス/非振動・全種重なりゼロ・楽曲構造コントラストを厳格監査するスクリプト (v10)。"""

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

# Synth Riders 実機基準＋全身ダンス/非振動/無重なりキャリブレーション (v10)
THRESHOLDS: dict[str, dict[str, float]] = {
    "Easy": {
        "min_nps": 1.00,
        "max_nps": 2.20,
        "min_effective_eps": 0.90,
        "min_peak_4s_nps": 1.8,
        "max_hand_speed_sq_s": 17.5,
        "min_p90_speed_sq_s": 4.5,
        "min_phrase_span_cm": 46.0,
        "min_motion_m_per_min": 24.0,
        "max_reversal_pct": 28.0,
        "max_fast_y_vib_pct": 4.0,
        "max_center_static_pct": 62.0,
        "min_body_sway_x_std": 1.10,
        "min_macro_y_std": 0.45,
        "max_visual_overlap_pct": 3.0,
        "min_section_contrast": 1.20,
        "min_stream_bursts": 0,
        "max_stream_bursts": 4,
        "max_stream_note_ratio": 0.12,
        "min_stream_avg_len": 0.0,
        "min_stream_max_len": 0,
        "min_ioi_entropy": 1.05,
        "min_walls_per_min": 1.2,
        "min_wall_gap_sec": 4.5,
        "min_wall_types": 2,
        "max_alt_rl_ratio": 0.78,
        "min_safe_crosses": 0,
        "min_wiper_sways": 2,
        "min_rail_plus_hits": 0,
        "min_green_notes": 8,
        "min_green_rails": 2,
        "min_yellow_notes": 6,
        "min_yellow_rails": 2,
        "max_yellow_center_dot_pct": 35.0,
        "min_yellow_x_span_cm": 50.0,
        "min_pattern_variety": 5,
        "min_sync16_pct": 0.0,
        "min_honest_onset_pct": 62.0,
        "min_energy_corr": 0.34,
    },
    "Normal": {
        "min_nps": 1.70,
        "max_nps": 3.20,
        "min_effective_eps": 1.45,
        "min_peak_4s_nps": 2.6,
        "max_hand_speed_sq_s": 21.5,
        "min_p90_speed_sq_s": 6.5,
        "min_phrase_span_cm": 54.0,
        "min_motion_m_per_min": 35.0,
        "max_reversal_pct": 28.0,
        "max_fast_y_vib_pct": 4.0,
        "max_center_static_pct": 58.0,
        "min_body_sway_x_std": 1.20,
        "min_macro_y_std": 0.50,
        "max_visual_overlap_pct": 3.0,
        "min_section_contrast": 1.22,
        "min_stream_bursts": 0,
        "max_stream_bursts": 8,
        "max_stream_note_ratio": 0.16,
        "min_stream_avg_len": 0.0,
        "min_stream_max_len": 0,
        "min_ioi_entropy": 1.20,
        "min_walls_per_min": 2.0,
        "min_wall_gap_sec": 3.8,
        "min_wall_types": 3,
        "max_alt_rl_ratio": 0.72,
        "min_safe_crosses": 0,
        "min_wiper_sways": 4,
        "min_rail_plus_hits": 2,
        "min_green_notes": 12,
        "min_green_rails": 3,
        "min_yellow_notes": 10,
        "min_yellow_rails": 3,
        "max_yellow_center_dot_pct": 35.0,
        "min_yellow_x_span_cm": 55.0,
        "min_pattern_variety": 7,
        "min_sync16_pct": 0.0,
        "min_honest_onset_pct": 60.0,
        "min_energy_corr": 0.36,
    },
    "Hard": {
        "min_nps": 2.85,
        "max_nps": 4.90,
        "min_effective_eps": 2.35,
        "min_peak_4s_nps": 4.4,
        "max_hand_speed_sq_s": 28.5,
        "min_p90_speed_sq_s": 10.0,
        "min_phrase_span_cm": 62.0,
        "min_motion_m_per_min": 58.0,
        "max_reversal_pct": 28.0,
        "max_fast_y_vib_pct": 5.0,
        "max_center_static_pct": 56.0,
        "min_body_sway_x_std": 1.25,
        "min_macro_y_std": 0.55,
        "max_visual_overlap_pct": 3.5,
        "min_section_contrast": 1.25,
        "min_stream_bursts": 2,
        "max_stream_bursts": 16,
        "max_stream_note_ratio": 0.26,
        "min_stream_avg_len": 4.0,
        "min_stream_max_len": 4,
        "min_ioi_entropy": 1.35,
        "min_walls_per_min": 2.8,
        "min_wall_gap_sec": 3.0,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.68,
        "min_safe_crosses": 6,
        "min_wiper_sways": 6,
        "min_rail_plus_hits": 10,
        "min_green_notes": 20,
        "min_green_rails": 4,
        "min_yellow_notes": 18,
        "min_yellow_rails": 4,
        "max_yellow_center_dot_pct": 30.0,
        "min_yellow_x_span_cm": 62.0,
        "min_pattern_variety": 8,
        "min_sync16_pct": 5.0,
        "min_honest_onset_pct": 56.0,
        "min_energy_corr": 0.38,
    },
    "Expert": {
        "min_nps": 4.35,
        "max_nps": 7.20,
        "min_effective_eps": 3.45,
        "min_peak_4s_nps": 6.8,
        "max_hand_speed_sq_s": 37.5,
        "min_p90_speed_sq_s": 14.5,
        "min_phrase_span_cm": 70.0,
        "min_motion_m_per_min": 90.0,
        "max_reversal_pct": 30.0,
        "max_fast_y_vib_pct": 5.5,
        "max_center_static_pct": 55.0,
        "min_body_sway_x_std": 1.30,
        "min_macro_y_std": 0.60,
        "max_visual_overlap_pct": 4.0,
        "min_section_contrast": 1.28,
        "min_stream_bursts": 5,
        "max_stream_bursts": 28,
        "max_stream_note_ratio": 0.38,
        "min_stream_avg_len": 4.8,
        "min_stream_max_len": 6,
        "min_ioi_entropy": 1.40,
        "min_walls_per_min": 3.6,
        "min_wall_gap_sec": 2.4,
        "min_wall_types": 5,
        "max_alt_rl_ratio": 0.66,
        "min_safe_crosses": 16,
        "min_wiper_sways": 10,
        "min_rail_plus_hits": 24,
        "min_green_notes": 28,
        "min_green_rails": 5,
        "min_yellow_notes": 26,
        "min_yellow_rails": 5,
        "max_yellow_center_dot_pct": 25.0,
        "min_yellow_x_span_cm": 70.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 10.0,
        "min_honest_onset_pct": 52.0,
        "min_energy_corr": 0.40,
    },
    "Master": {
        "min_nps": 5.80,
        "max_nps": 14.50,
        "min_effective_eps": 4.65,
        "min_peak_4s_nps": 9.5,
        "max_hand_speed_sq_s": 50.0,
        "min_p90_speed_sq_s": 19.0,
        "min_phrase_span_cm": 76.0,
        "min_motion_m_per_min": 125.0,
        "max_reversal_pct": 32.0,
        "max_fast_y_vib_pct": 6.0,
        "max_center_static_pct": 56.0,
        "min_body_sway_x_std": 1.30,
        "min_macro_y_std": 0.60,
        "max_visual_overlap_pct": 4.5,
        "min_section_contrast": 1.28,
        "min_stream_bursts": 10,
        "max_stream_bursts": 45,
        "max_stream_note_ratio": 0.50,
        "min_stream_avg_len": 5.5,
        "min_stream_max_len": 8,
        "min_ioi_entropy": 1.35,
        "min_walls_per_min": 4.4,
        "min_wall_gap_sec": 1.9,
        "min_wall_types": 5,
        "max_alt_rl_ratio": 0.66,
        "min_safe_crosses": 26,
        "min_wiper_sways": 14,
        "min_rail_plus_hits": 40,
        "min_green_notes": 38,
        "min_green_rails": 6,
        "min_yellow_notes": 36,
        "min_yellow_rails": 6,
        "max_yellow_center_dot_pct": 20.0,
        "min_yellow_x_span_cm": 78.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 14.0,
        "min_honest_onset_pct": 48.0,
        "min_energy_corr": 0.40,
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
        is_raw = bool(len(raw_onsets) > 0 and float(np.min(np.abs(raw_onsets - t_note))) <= 0.068)
        if is_raw:
            raw_hits += 1
        is_16th = abs(b * 4.0 - round(b * 4.0)) <= 0.02
        b16 = round(b * 4.0) / 4.0
        is_sub_hit = is_16th and (b16 in active_sub_beats)
        # 低BPM曲の32分ストリーム補間（前後0.125拍に実音がある滑らかロール）も実音連動として誠実に評価
        is_low_bpm_roll = (
            not is_16th
            and bpm < 115.0
            and (
                (round((b - 0.125) * 4.0) / 4.0 in active_sub_beats)
                and (round((b + 0.125) * 4.0) / 4.0 in active_sub_beats)
            )
        )
        if is_raw or is_sub_hit or is_low_bpm_roll:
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
    p90_speed = float(np.percentile(speeds_sq_s, 90)) if speeds_sq_s else 0.0
    p95_speed = float(np.percentile(speeds_sq_s, 95)) if speeds_sq_s else 0.0
    motion_m_per_min = (total_motion_grid * GRID_CM / 100.0) / dur_min

    # 4秒スライディングウィンドウでの瞬間最大 NPS（サビ・ドロップの爆発力）
    note_times_sorted = sorted(float(n["beat"]) * spb for n in notes)
    peak_4s_nps = 0.0
    j_ptr = 0
    for i_ptr, t0 in enumerate(note_times_sorted):
        while j_ptr < len(note_times_sorted) and note_times_sorted[j_ptr] < t0 + 4.0:
            j_ptr += 1
        win_nps = (j_ptr - i_ptr) / 4.0
        if win_nps > peak_4s_nps:
            peak_4s_nps = win_nps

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

    # 3. 実時間ベースのストリーム検出・実質ジェスチャーEPS・極短スパム検査・16分シンコペーション率
    uniq_b = sorted(set(round(b * 8.0) / 8.0 for b in beats))
    iois = [round(b2 - b1, 3) for b1, b2 in zip(uniq_b, uniq_b[1:]) if b2 - b1 > 0.01]
    bins = [round(min(d, 4.0) * 8.0) / 8.0 for d in iois]
    b_cnt = Counter(bins)
    tot_b = sum(b_cnt.values())
    ioi_entropy = -sum((c / tot_b) * math.log2(c / tot_b) for c in b_cnt.values() if c > 0) if tot_b else 0.0

    # 難易度別の実時間基準でストリームをBPM非依存検出（Normal/Hard: <=0.185sの4連以上、Expert/Master: <=0.155sの高速ストリーム）
    stream_dt_max = 0.185 if diff_name in ("Easy", "Normal", "Hard") else 0.155
    stream_lens: list[int] = []
    stream_beats_set: set[float] = set()
    cur_group: list[float] = [uniq_b[0]]
    for b_next in uniq_b[1:]:
        if (b_next - cur_group[-1]) * spb <= stream_dt_max:
            cur_group.append(b_next)
        else:
            if len(cur_group) >= 4:
                stream_lens.append(len(cur_group))
                stream_beats_set.update(cur_group)
            cur_group = [b_next]
    if len(cur_group) >= 4:
        stream_lens.append(len(cur_group))
        stream_beats_set.update(cur_group)

    stream_avg_len = float(np.mean(stream_lens)) if stream_lens else 0.0
    stream_max_len = max(stream_lens) if stream_lens else 0
    stream_note_count = sum(1 for n in notes if (round(float(n["beat"]) * 8.0) / 8.0) in stream_beats_set)
    stream_note_ratio = stream_note_count / max(1, len(notes))

    by_slot: dict[float, list[dict[str, Any]]] = {}
    for n in notes:
        by_slot.setdefault(round(float(n["beat"]) * 8.0) / 8.0, []).append(n)

    eff_actions = 0.0
    prev_act_b = -999.0
    in_fast_run = 0
    micro_spam_slots = 0
    for b_slot in sorted(by_slot.keys()):
        dt_sec = (b_slot - prev_act_b) * spb
        slot_notes = by_slot[b_slot]
        has_both = any(n["type"] == "both" for n in slot_notes)
        mult = 1.25 if (len(slot_notes) >= 2 or has_both) else 1.0
        if prev_act_b >= 0 and dt_sec < 0.058:
            # 58ms未満の非音楽的な極短水増し連打は厳しくディスカウント
            eff_actions += 0.12
            in_fast_run += 1
            micro_spam_slots += 1
        elif prev_act_b >= 0 and dt_sec <= 0.135:
            # 7.4〜17発/秒の高速ストリーム（本物のMaster/Expert連打）
            in_fast_run += 1
            eff_actions += (0.72 if in_fast_run >= 3 else 0.92) * mult
        else:
            in_fast_run = 0
            eff_actions += 1.0 * mult
        prev_act_b = b_slot
    effective_gesture_eps = eff_actions / dur_sec
    micro_spam_pct = micro_spam_slots / max(1, len(by_slot)) * 100.0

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

    # 5b. v10 全身ダンス・非上下振動・全種重なりゼロ・楽曲構造コントラスト検査
    # (A) アンチ振動（125°以上の急折り返し率 & 0.45s以内の高速上下振動率）
    reversal_cnt = 0
    fast_y_vib_cnt = 0
    flow_moves_cnt = 0
    for nt in ("right", "left", "single", "both"):
        seq: list[tuple[float, float, float]] = []
        for n in notes:
            if n["type"] != nt:
                continue
            seq.append((float(n["beat"]) * spb, float(n["x"]), float(n["y"])))
            if n.get("rail"):
                last_seg = n["rail"][-1]
                seq.append((float(last_seg[2]) * spb, float(last_seg[0]), float(last_seg[1])))
        seq.sort()
        for i in range(1, len(seq) - 1):
            t0, x0, y0 = seq[i - 1]
            t1, x1, y1 = seq[i]
            t2, x2, y2 = seq[i + 1]
            dt1, dt2 = t1 - t0, t2 - t1
            if dt1 <= 0.01 or dt2 <= 0.01 or dt1 > 0.65 or dt2 > 0.65:
                continue
            vx1, vy1 = x1 - x0, y1 - y0
            vx2, vy2 = x2 - x1, y2 - y1
            m1, m2 = math.hypot(vx1, vy1), math.hypot(vx2, vy2)
            if m1 < 0.55 or m2 < 0.55:
                continue
            flow_moves_cnt += 1
            cos_a = max(-1.0, min(1.0, (vx1 * vx2 + vy1 * vy2) / (m1 * m2)))
            if cos_a < -0.5736:  # > 125 degrees (ピンポン往復折り返し)
                reversal_cnt += 1
            if dt1 <= 0.45 and dt2 <= 0.45 and abs(vy1) >= 2.0 and abs(vy2) >= 2.0 and (vy1 * vy2 < 0):
                fast_y_vib_cnt += 1
    reversal_pct = (reversal_cnt / max(1, flow_moves_cnt)) * 100.0
    fast_y_vib_pct = (fast_y_vib_cnt / max(1, flow_moves_cnt)) * 100.0

    # (B) 全身ダンス・非棒立ち（両手稼働時の重心シフト & 2秒窓の重心X/Yマクロ変動）
    both_cx_vals: list[float] = []
    for tr, xr, _ in r_pts:
        best_l_x, best_dt = None, 0.12
        for tl, xl, _ in l_pts:
            dt = abs(tr - tl)
            if dt <= best_dt:
                best_dt = dt
                best_l_x = xl
        if best_l_x is not None:
            both_cx_vals.append(0.5 * (xr + best_l_x))
    center_static_pct = (
        sum(1 for cx in both_cx_vals if abs(cx) < 0.65) / max(1, len(both_cx_vals)) * 100.0
        if both_cx_vals
        else 0.0
    )
    win_mean_xs: list[float] = []
    win_mean_ys: list[float] = []
    t_sw = min_b * spb
    while t_sw + 2.0 <= t_max:
        w_ns = [n for n in notes if t_sw <= float(n["beat"]) * spb < t_sw + 2.0]
        if w_ns:
            win_mean_xs.append(float(np.mean([float(n["x"]) for n in w_ns])))
            win_mean_ys.append(float(np.mean([float(n["y"]) for n in w_ns])))
        t_sw += 1.0
    body_sway_x_std = float(np.std(win_mean_xs)) if len(win_mean_xs) >= 4 else 0.0
    macro_y_std = float(np.std(win_mean_ys)) if len(win_mean_ys) >= 4 else 0.0

    # (C) 全種「重なりゼロ」物理検査（同手極短重複 / 全オブジェクト空間衝突 / 奥行き視界重なり）
    same_hand_micro_overlap = 0
    for nt in ("right", "left", "single", "both"):
        prev_end_t = -999.0
        prev_xy = (0.0, 0.0)
        for n in notes:
            if n["type"] != nt:
                continue
            t_cur_n = float(n["beat"]) * spb
            xy_cur = (float(n["x"]), float(n["y"]))
            dt_prev = t_cur_n - prev_end_t
            dist_prev = math.hypot(xy_cur[0] - prev_xy[0], xy_cur[1] - prev_xy[1])
            if prev_end_t >= 0.0 and (dt_prev < 0.105 or (dt_prev < 0.155 and dist_prev < 1.25)):
                same_hand_micro_overlap += 1
            if n.get("rail"):
                last_s = n["rail"][-1]
                prev_end_t = float(last_s[2]) * spb
                prev_xy = (float(last_s[0]), float(last_s[1]))
            else:
                prev_end_t = t_cur_n
                prev_xy = xy_cur

    all_obj_pts: list[tuple[float, float, float, str, int, str]] = []
    head_pts: list[tuple[float, float, float, int]] = []
    for idx_n, n in enumerate(notes):
        t_h = float(n["beat"]) * spb
        xh, yh = float(n["x"]), float(n["y"])
        all_obj_pts.append((t_h, xh, yh, n["type"], idx_n, "head"))
        head_pts.append((t_h, xh, yh, idx_n))
        for seg in n.get("rail", []):
            all_obj_pts.append((float(seg[2]) * spb, float(seg[0]), float(seg[1]), n["type"], idx_n, "rail"))
    all_obj_pts.sort(key=lambda p: p[0])
    head_pts.sort(key=lambda p: p[0])

    spatial_collisions = 0
    for i in range(len(all_obj_pts)):
        t1, x1, y1, tp1, id1, _ = all_obj_pts[i]
        for j in range(i + 1, len(all_obj_pts)):
            t2, x2, y2, tp2, id2, _ = all_obj_pts[j]
            if t2 - t1 > 0.10:
                break
            if id1 == id2:
                continue
            if math.hypot(x2 - x1, y2 - y1) < 1.45:
                spatial_collisions += 1

    vis_overlap_heads: set[int] = set()
    for i in range(len(head_pts)):
        t1, x1, y1, id1 = head_pts[i]
        for j in range(i + 1, len(head_pts)):
            t2, x2, y2, id2 = head_pts[j]
            dt = t2 - t1
            if dt > 0.34:
                break
            if dt >= 0.06 and math.hypot(x2 - x1, y2 - y1) < 0.72:
                vis_overlap_heads.add(id2)
    visual_overlap_pct = (len(vis_overlap_heads) / max(1, len(notes))) * 100.0

    # (D) 楽曲構造コントラスト（サビ vs 溜め/静区間）および爆音アウトロ尻切れ検出
    section_contrast_ratio: float | None = None
    high_outro_dropped = False
    if analysis and analysis.get("sections"):
        avg_nps_tmp = len(notes) / dur_sec
        chorus_nps_list: list[float] = []
        calm_nps_list: list[float] = []
        secs_a = analysis["sections"]
        sec_es = [float(s["energy"]) for s in secs_a]
        e_p60_s = float(np.percentile(sec_es, 60)) if sec_es else 0.6
        for sec in secs_a:
            sb0, sb1 = float(sec["beat_start"]), float(sec["beat_end"])
            s_dur = (sb1 - sb0) * spb
            if s_dur < 2.5:
                continue
            s_cnt = sum(1 for n in notes if sb0 <= float(n["beat"]) < sb1)
            s_nps = s_cnt / s_dur
            s_role = sec.get("role", "verse")
            if s_role == "chorus":
                chorus_nps_list.append(s_nps)
            elif s_role in ("break", "drop_chorus") or (s_role in ("verse", "pre_chorus") and float(sec["energy"]) <= e_p60_s):
                calm_nps_list.append(s_nps)
            if s_role == "outro" and sec.get("outro_intensity") == "high" and s_dur >= 3.0:
                if s_nps < avg_nps_tmp * 0.45:
                    high_outro_dropped = True
        if chorus_nps_list and calm_nps_list:
            section_contrast_ratio = float(np.mean(chorus_nps_list)) / max(0.25, float(np.mean(calm_nps_list)))

    # 6. 壁チェック（難易度別の最小安全間隔を適用）
    walls_per_min = len(walls) / dur_min
    wall_type_counts = Counter(w["type"] for w in walls)
    wall_types_used = len(wall_type_counts)
    min_wall_gap_sec = float(th.get("min_wall_gap_sec", 3.0))
    tight_walls = sum(
        1 for w1, w2 in zip(walls, walls[1:]) if (float(w2["beat"]) - float(w1["beat"])) * spb < min_wall_gap_sec
    )
    wall_conflicts = 0
    for w in walls:
        wb, wt = float(w["beat"]), w["type"]
        for n in notes:
            if abs(float(n["beat"]) - wb) * spb <= 0.24:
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
        "safe_cross": len(safe_cross_ts) >= max(4, int(th["min_safe_crosses"])),
        "parallel_wiper": wiper_sways >= max(3, int(th["min_wiper_sways"])),
        "wide_split": wide_split_count >= 6,
        "hand_independence": rail_plus_hit_count >= max(2, int(th["min_rail_plus_hits"])),
        "drum_fill_burst": len(stream_lens) >= max(1, int(th["min_stream_bursts"])),
        "wall_choreography": len(walls) >= 6 and wall_types_used >= int(th["min_wall_types"]),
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
    # 高BPM(>=115)では曲にない32分(<65ms)を厳格禁止。低BPM(<115)のExpert/Masterでは0.125拍(>=65ms)のストリームのみ24%上限で許可
    is_high_diff = diff_name in ("Expert", "Master")
    max_32nd_pct = 100.0 if has_32nd_in_song else (24.0 if (bpm < 115.0 and is_high_diff) else 4.0)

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
    if p90_speed < th["min_p90_speed_sq_s"]:
        failures.append(
            f"手速度のキレ不足(難易度感不足): p90={p90_speed:.1f} < {th['min_p90_speed_sq_s']:.1f} sq/s"
        )
    if unsafe_collisions > 0:
        failures.append(f"上下差のない同時クロス衝突が {unsafe_collisions} 件あります")
    if spatial_collisions > 0:
        failures.append(f"空間衝突(±100ms・距離<1.45sqの重なり/レール接触)が {spatial_collisions} 件あります")
    if same_hand_micro_overlap > 0:
        failures.append(f"同手ノーツの極短重複(<105msまたは近接<155ms)が {same_hand_micro_overlap} 件あります")
    if visual_overlap_pct > th["max_visual_overlap_pct"]:
        failures.append(
            f"奥行き視界重なり過多(0.06〜0.34s同位置): {visual_overlap_pct:.1f}% > {th['max_visual_overlap_pct']:.1f}%"
        )
    if reversal_pct > th["max_reversal_pct"]:
        failures.append(
            f"急折り返し・往復振動過多(>125°): {reversal_pct:.1f}% > {th['max_reversal_pct']:.1f}% (滑らかな曲線フローへ改善が必要)"
        )
    if fast_y_vib_pct > th["max_fast_y_vib_pct"]:
        failures.append(
            f"高速上下振動過多(<=0.45s縦往復): {fast_y_vib_pct:.1f}% > {th['max_fast_y_vib_pct']:.1f}%"
        )
    if both_cx_vals and center_static_pct > th["max_center_static_pct"]:
        failures.append(
            f"中央棒立ち偏重(両手重心|cx|<0.65): {center_static_pct:.1f}% > {th['max_center_static_pct']:.1f}% (左右への重心移動/ステップが必要)"
        )
    if body_sway_x_std < th["min_body_sway_x_std"]:
        failures.append(
            f"フレーズ単位の左右重心移動不足: body_sway_x_std={body_sway_x_std:.2f} < {th['min_body_sway_x_std']:.2f}"
        )
    if macro_y_std < th["min_macro_y_std"]:
        failures.append(
            f"フレーズ単位の姿勢高低変化(沈み込み/伸び上がり)不足: macro_y_std={macro_y_std:.2f} < {th['min_macro_y_std']:.2f}"
        )
    if section_contrast_ratio is not None and section_contrast_ratio < th["min_section_contrast"]:
        failures.append(
            f"曲の溜め/サビ盛り上がりコントラスト不足: Chorus/Calm比={section_contrast_ratio:.2f} < {th['min_section_contrast']:.2f}"
        )
    if high_outro_dropped:
        failures.append("高エネルギーのアウトロが途中でスカスカに途切れています")
    if special_hand_conflicts > 0:
        failures.append(f"緑/黄色スペシャルと青/ピンクの同時混在衝突が {special_hand_conflicts} 件あります")
    if off_32nd > 0:
        failures.append(f"1/8拍音楽グリッドから外れたノーツが {off_32nd} 件あります")
    if ratio_32nd_pct > max_32nd_pct:
        failures.append(
            f"32分音符の乱用: {ratio_32nd_pct:.1f}% > {max_32nd_pct:.1f}% (BPM={bpm:.1f}, has_32nd={has_32nd_in_song})"
        )
    if micro_spam_pct > 2.0:
        failures.append(f"極短水増し連打(<58ms)が過多: {micro_spam_pct:.1f}% > 2.0%")
    if tight_walls > 0:
        failures.append(f"間隔が狭い連続壁が {tight_walls} 組あります (<{min_wall_gap_sec:.1f}秒)")
    if wall_conflicts > 0:
        failures.append(f"壁の通過位置と干渉するノーツが {wall_conflicts} 件あります")
    if avg_nps < th["min_nps"]:
        failures.append(f"平均NPS不足: {avg_nps:.2f} < {th['min_nps']:.2f}")
    if avg_nps > th.get("max_nps", 99.0):
        failures.append(f"平均NPS過多(下位難易度逸脱): {avg_nps:.2f} > {th['max_nps']:.2f}")
    if peak_4s_nps < th["min_peak_4s_nps"]:
        failures.append(f"サビ/ピーク爆発力不足(4秒最大NPS): {peak_4s_nps:.2f} < {th['min_peak_4s_nps']:.2f}")
    if effective_gesture_eps < th["min_effective_eps"]:
        failures.append(
            f"実質ジェスチャー頻度不足: EPS={effective_gesture_eps:.2f} < {th['min_effective_eps']:.2f}"
        )
    if len(stream_lens) < th["min_stream_bursts"]:
        failures.append(f"高速ストリーム(4連以上)不足: {len(stream_lens)} < {int(th['min_stream_bursts'])} 回")
    if len(stream_lens) > th["max_stream_bursts"]:
        failures.append(f"高速ストリーム過多(連打スパム): {len(stream_lens)} > {int(th['max_stream_bursts'])} 回")
    if stream_note_ratio > th["max_stream_note_ratio"]:
        failures.append(
            f"ストリーム占有率過多(単調連打偏重): {stream_note_ratio*100:.1f}% > {th['max_stream_note_ratio']*100:.1f}%"
        )
    if th["min_stream_avg_len"] > 0 and stream_avg_len < th["min_stream_avg_len"]:
        failures.append(f"ストリーム平均長不足: {stream_avg_len:.1f} < {th['min_stream_avg_len']:.1f} 連")
    if th["min_stream_max_len"] > 0 and stream_max_len < th["min_stream_max_len"]:
        failures.append(f"ロングストリーム不足(最大長): {stream_max_len} < {int(th['min_stream_max_len'])} 連")
    if ioi_entropy < th["min_ioi_entropy"]:
        failures.append(f"リズムが等間隔すぎます: IOIエントロピー {ioi_entropy:.2f} < {th['min_ioi_entropy']:.2f} bits")
    if (song_has_16th_groove or bpm < 148.0) and syncopated_16th_pct < th["min_sync16_pct"]:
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
    flow_smooth_ok = max(0.0, min(1.0, (50.0 - reversal_pct) / max(1.0, 50.0 - th["max_reversal_pct"] * 0.75)))
    body_dance_ok = (
        0.5 * max(0.0, min(1.0, (85.0 - center_static_pct) / max(1.0, 85.0 - th["max_center_static_pct"] * 0.85)))
        + 0.25 * min(1.0, body_sway_x_std / max(0.1, th["min_body_sway_x_std"] * 1.15))
        + 0.25 * min(1.0, macro_y_std / max(0.1, th["min_macro_y_std"] * 1.15))
    )
    score_parts = [
        min(1.0, e_val / max(0.1, th["min_energy_corr"] * 1.25)) * 12,
        min(1.0, on_val / max(50.0, th["min_honest_onset_pct"] * 1.15)) * 11,
        min(1.0, effective_gesture_eps / max(0.5, th["min_effective_eps"] * 1.12)) * 11,
        min(1.0, peak_4s_nps / max(1.0, th["min_peak_4s_nps"] * 1.12)) * 7,
        stream_ok * 7,
        min(1.0, ioi_entropy / (th["min_ioi_entropy"] * 1.12)) * 6,
        flow_smooth_ok * 12,
        body_dance_ok * 12,
        min(1.0, med_phrase_span_cm / (th["min_phrase_span_cm"] * 1.10)) * 5,
        min(1.0, motion_m_per_min / (th["min_motion_m_per_min"] * 1.12)) * 5,
        min(1.0, pattern_variety_count / 9.0) * 6,
        special_ok * 6,
    ]
    hard_penalties = (
        smh_warn_counts.get("spiral_breakdown", 0) * 20
        + smh_warn_counts.get("spiral_distortion", 0) * 5
        + smh_warn_counts.get("head_area", 0) * 5
        + over_speed_count * 5
        + unsafe_collisions * 15
        + spatial_collisions * 8
        + same_hand_micro_overlap * 8
        + special_hand_conflicts * 10
        + wall_conflicts * 10
        + (15 if reversal_pct > th["max_reversal_pct"] else 0)
        + (12 if fast_y_vib_pct > th["max_fast_y_vib_pct"] else 0)
        + (10 if (both_cx_vals and center_static_pct > th["max_center_static_pct"]) else 0)
        + (20 if ratio_32nd_pct > max_32nd_pct else 0)
        + (15 if micro_spam_pct > 2.0 else 0)
        + (10 if high_outro_dropped else 0)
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
            "peak_4s_nps": round(peak_4s_nps, 2),
            "effective_gesture_eps": round(effective_gesture_eps, 2),
            "smh_warnings": dict(smh_warn_counts),
            "max_speed_sq_s": round(max_speed, 1),
            "p90_speed_sq_s": round(p90_speed, 1),
            "p95_speed_sq_s": round(p95_speed, 1),
            "over_speed_count": over_speed_count,
            "spatial_collisions": spatial_collisions,
            "same_hand_micro_overlap": same_hand_micro_overlap,
            "visual_overlap_pct": round(visual_overlap_pct, 1),
            "reversal_pct": round(reversal_pct, 1),
            "fast_y_vib_pct": round(fast_y_vib_pct, 1),
            "center_static_pct": round(center_static_pct, 1),
            "body_sway_x_std": round(body_sway_x_std, 2),
            "macro_y_std": round(macro_y_std, 2),
            "section_contrast_ratio": round(section_contrast_ratio, 2) if section_contrast_ratio is not None else None,
            "high_outro_dropped": high_outro_dropped,
            "special_hand_conflicts": special_hand_conflicts,
            "stream_bursts": len(stream_lens),
            "stream_avg_len": round(stream_avg_len, 1),
            "stream_max_len": stream_max_len,
            "stream_note_ratio_pct": round(stream_note_ratio * 100.0, 1),
            "ratio_32nd_pct": round(ratio_32nd_pct, 1),
            "micro_spam_pct": round(micro_spam_pct, 1),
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
        pk1, pk2 = float(m1.get("peak_4s_nps", 0.0)), float(m2.get("peak_4s_nps", 0.0))
        v1, v2 = float(m1.get("p90_speed_sq_s", 0.0)), float(m2.get("p90_speed_sq_s", 0.0))
        if eps2 <= eps1 + 0.40:
            errs.append(f"難易度階段の破綻(実質EPS差不足): {d2}({eps2:.2f}) <= {d1}({eps1:.2f}) + 0.40")
        if nps2 <= nps1 + 0.55:
            errs.append(f"難易度階段の破綻(NPS差不足): {d2}({nps2:.2f}) <= {d1}({nps1:.2f}) + 0.55")
        if pk2 <= pk1 + 0.60:
            errs.append(f"難易度階段の破綻(ピーク爆発力停滞): {d2}({pk2:.2f}) <= {d1}({pk1:.2f}) + 0.60")
        if v2 <= v1 + 1.2:
            errs.append(f"難易度階段の破綻(手速度p90停滞): {d2}({v2:.1f}) <= {d1}({v1:.1f}) + 1.2 sq/s")
    if "Normal" in diff_results and "Expert" in diff_results:
        en = float(diff_results["Normal"]["metrics"].get("effective_gesture_eps", 1.0))
        ex = float(diff_results["Expert"]["metrics"].get("effective_gesture_eps", 0.0))
        if en > 0 and (ex / en) < 1.85:
            errs.append(f"Expertの実質難度不足: Expert/Normal EPS比 = {ex/en:.2f} < 1.85")
    if "Expert" in diff_results and "Master" in diff_results:
        ex = float(diff_results["Expert"]["metrics"].get("effective_gesture_eps", 1.0))
        ma = float(diff_results["Master"]["metrics"].get("effective_gesture_eps", 0.0))
        if ex > 0 and (ma / ex) < 1.24:
            errs.append(f"MasterのExpert超過幅不足: Master/Expert EPS比 = {ma/ex:.2f} < 1.24")
    if "Normal" in diff_results and "Master" in diff_results:
        en = float(diff_results["Normal"]["metrics"].get("effective_gesture_eps", 1.0))
        ma = float(diff_results["Master"]["metrics"].get("effective_gesture_eps", 0.0))
        if en > 0 and (ma / en) < 2.50:
            errs.append(f"Masterの実質難度不足: Master/Normal EPS比 = {ma/en:.2f} < 2.50")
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
