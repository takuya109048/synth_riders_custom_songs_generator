"""SMH公式物理チェッカー(warnings/手速度)＋スプライン連打(ストリーム)＋フレーズ運動幅＋音楽一致度を厳格監査するスクリプト。"""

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
        "max_hand_speed_sq_s": 16.0,
        "min_phrase_span_cm": 50.0,
        "min_motion_m_per_min": 25.0,
        "min_stream_bursts": 2,
        "min_ioi_entropy": 1.25,
        "min_walls_per_min": 1.5,
        "min_wall_types": 2,
        "max_alt_rl_ratio": 0.70,
        "min_safe_crosses": 2,
        "min_wiper_sways": 2,
        "min_energy_corr": 0.35,
    },
    "Normal": {
        "min_nps": 1.5,
        "max_hand_speed_sq_s": 18.5,
        "min_phrase_span_cm": 58.0,
        "min_motion_m_per_min": 38.0,
        "min_stream_bursts": 6,
        "min_ioi_entropy": 1.45,
        "min_walls_per_min": 2.5,
        "min_wall_types": 3,
        "max_alt_rl_ratio": 0.68,
        "min_safe_crosses": 4,
        "min_wiper_sways": 4,
        "min_energy_corr": 0.40,
    },
    "Hard": {
        "min_nps": 2.3,
        "max_hand_speed_sq_s": 22.5,
        "min_phrase_span_cm": 65.0,
        "min_motion_m_per_min": 52.0,
        "min_stream_bursts": 12,
        "min_ioi_entropy": 1.55,
        "min_walls_per_min": 3.0,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.65,
        "min_safe_crosses": 8,
        "min_wiper_sways": 6,
        "min_energy_corr": 0.42,
    },
    "Expert": {
        "min_nps": 3.4,
        "max_hand_speed_sq_s": 26.5,
        "min_phrase_span_cm": 70.0,
        "min_motion_m_per_min": 68.0,
        "min_stream_bursts": 20,
        "min_ioi_entropy": 1.60,
        "min_walls_per_min": 3.5,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.65,
        "min_safe_crosses": 12,
        "min_wiper_sways": 8,
        "min_energy_corr": 0.42,
    },
    "Master": {
        "min_nps": 4.4,
        "max_hand_speed_sq_s": 30.5,
        "min_phrase_span_cm": 74.0,
        "min_motion_m_per_min": 82.0,
        "min_stream_bursts": 28,
        "min_ioi_entropy": 1.65,
        "min_walls_per_min": 3.8,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.65,
        "min_safe_crosses": 14,
        "min_wiper_sways": 8,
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
        dc.walls[wb] = np.array([[off[0] + float(w.get("x", 0.0)), off[1] + float(w.get("y", 0.0)), wb, wid, float(w.get("angle", 0.0))]], dtype=float)
    return dc


def _measure_music_alignment(
    notes: list[dict[str, Any]],
    bpm: float,
    offset_ms: int,
    analysis: dict[str, Any] | None,
) -> dict[str, float | None]:
    if not analysis or not notes:
        return {"energy_corr": None, "onset_precision_pct": None}
    spb = 60.0 / bpm
    offset_s = offset_ms / 1000.0
    ec = analysis.get("energy_curve", [])
    onsets = np.array([float(o["t"]) for o in analysis.get("onsets", []) if float(o.get("strength", 0.0)) >= 0.20])

    # 2秒窓の音源エネルギー vs 譜面の運動強度（ノーツ数＋空間広がり）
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
                score = float(len(sub)) + sum(0.15 * math.hypot(float(s["x"]), float(s["y"])) for s in sub)
                win_e.append(float(np.mean(e_pts)))
                win_m.append(score)
            t0 += 2.0
    energy_corr = float(np.corrcoef(win_e, win_m)[0, 1]) if (len(win_e) >= 10 and np.std(win_m) > 1e-6 and np.std(win_e) > 1e-6) else 0.0

    # フレーズ開始点（連打の途中ノードを除く独立打撃）の実音オンセット一致率
    uniq_beats = sorted(set(round(float(n["beat"]) * 8.0) / 8.0 for n in notes))
    # 0.25拍超空いたフレーズ頭・アクセントが実オンセットにどれだけ合っているか
    phrase_heads = [b for i, b in enumerate(uniq_beats) if i == 0 or (b - uniq_beats[i - 1]) >= 0.35]
    hits = sum(1 for b in phrase_heads if len(onsets) > 0 and float(np.min(np.abs(onsets - (offset_s + b * spb)))) <= 0.070)
    onset_prec = hits / max(1, len(phrase_heads))
    return {"energy_corr": round(energy_corr, 3), "onset_precision_pct": round(onset_prec * 100.0, 1)}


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

    # 1. SMH 公式警告検査（spiral_breakdown / spiral_distortion / head_area / straight_rail）
    dc = _to_smh_datacontainer(diff_data, bpm)
    smh_warns = smh_analysis.warnings(dc, last_beat=max_b + 8.0)
    smh_warn_counts = Counter(w.type for w in smh_warns)

    # 2. 実測手速度(sq/s)・総運動量(m/分)・フレーズスイング幅(cm)
    hand_all: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    rail_count = 0
    for n in notes:
        t = float(n["beat"]) * spb
        x, y = float(n["x"]), float(n["y"])
        nt = n["type"]
        if nt in hand_all:
            hand_all[nt].append((t, x, y))
        if n.get("rail"):
            rail_count += 1
            for rx, ry, rb in n["rail"]:
                if nt in hand_all:
                    hand_all[nt].append((float(rb) * spb, float(rx), float(ry)))

    speeds_sq_s: list[float] = []
    total_motion_grid = 0.0
    over_speed_count = 0
    for pts in hand_all.values():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2) in zip(pts, pts[1:]):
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

    # 2秒ウィンドウごとの実質フレーズスイング幅（腕が2秒間にどれだけの空間幅を動いたか）
    phrase_spans_cm: list[float] = []
    t_cur = min_b * spb
    t_max = max_b * spb
    while t_cur + 2.0 <= t_max:
        for pts in hand_all.values():
            wpts = [(x, y) for t, x, y in pts if t_cur <= t < t_cur + 2.0]
            if len(wpts) >= 2:
                wxs = [p[0] for p in wpts]
                wys = [p[1] for p in wpts]
                span = math.hypot(max(wxs) - min(wxs), max(wys) - min(wys)) * GRID_CM
                phrase_spans_cm.append(span)
        t_cur += 2.0
    med_phrase_span_cm = float(np.median(phrase_spans_cm)) if phrase_spans_cm else 0.0

    # 3. 連打ストリーム（<= 0.28拍間隔が4発以上連なる塊）と IOI エントロピー（非等間隔性）
    uniq_b = sorted(set(round(b * 8.0) / 8.0 for b in beats))
    iois = [round(b2 - b1, 3) for b1, b2 in zip(uniq_b, uniq_b[1:]) if b2 - b1 > 0.01]
    bins = [round(min(d, 4.0) * 8.0) / 8.0 for d in iois]
    b_cnt = Counter(bins)
    tot_b = sum(b_cnt.values())
    ioi_entropy = -sum((c / tot_b) * math.log2(c / tot_b) for c in b_cnt.values() if c > 0) if tot_b else 0.0

    stream_lens: list[int] = []
    cur_len = 1
    for d in iois:
        if d <= 0.28:
            cur_len += 1
        else:
            if cur_len >= 4:
                stream_lens.append(cur_len)
            cur_len = 1
    if cur_len >= 4:
        stream_lens.append(cur_len)

    # 4. 単発交互率・安全クロス・危険衝突・パラレルワイパー
    by_b_hands: dict[float, set[str]] = {}
    for n in notes:
        if n["type"] in ("right", "left"):
            by_b_hands.setdefault(round(float(n["beat"]) * 8.0) / 8.0, set()).add(n["type"])
    single_seq = [next(iter(hs)) for _, hs in sorted(by_b_hands.items()) if len(hs) == 1]
    alt_rl = sum(1 for a, b in zip(single_seq, single_seq[1:]) if a != b) / max(1, len(single_seq) - 1) if len(single_seq) >= 4 else 0.0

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
            elif not safe_cross_ts or (tr - safe_cross_ts[-1]) > 0.6:
                safe_cross_ts.append(tr)
        if xr > 1.0 and xl > 0.3 and (xr - xl) > 0.8:
            wiper_sides.append((tr, +1))
        elif xl < -1.0 and xr < -0.3 and (xr - xl) > 0.8:
            wiper_sides.append((tr, -1))
    wiper_sways, last_side, last_t = 0, 0, -999.0
    for wt, side in wiper_sides:
        if side != last_side or (wt - last_t) > 2.5:
            wiper_sways += 1
            last_side = side
            last_t = wt

    # 5. 壁チェック（種類・頻度・間隔・干渉・マージン）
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
                if (wt == "crouch" and ny > 1.0) or (wt == "wall_left" and nx < -0.2) or (wt == "wall_right" and nx > 0.2) or (wt == "center" and abs(nx) < 1.5):
                    wall_conflicts += 1

    # 6. 1/8拍(32分)音楽グリッド厳密チェック
    off_32nd = sum(1 for n in notes if abs(float(n["beat"]) * 8.0 - round(float(n["beat"]) * 8.0)) > 0.02)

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
        failures.append(f"人間限界を超える高速移動が {over_speed_count} 件あります (max={max_speed:.1f} > {th['max_hand_speed_sq_s']:.1f} sq/s)")
    if unsafe_collisions > 0:
        failures.append(f"上下差のない同時クロス衝突が {unsafe_collisions} 件あります")
    if off_32nd > 0:
        failures.append(f"1/8拍(32分)音楽グリッドから外れたノーツが {off_32nd} 件あります")
    if tight_walls > 0:
        failures.append(f"間隔が狭い連続壁が {tight_walls} 組あります (<3.0秒)")
    if wall_conflicts > 0:
        failures.append(f"壁の通過位置と干渉するノーツが {wall_conflicts} 件あります")
    if avg_nps < th["min_nps"]:
        failures.append(f"平均NPS不足: {avg_nps:.2f} < {th['min_nps']:.2f}")
    if len(stream_lens) < th["min_stream_bursts"]:
        failures.append(f"連打ストリーム(4連以上)不足: {len(stream_lens)} < {int(th['min_stream_bursts'])} 回")
    if ioi_entropy < th["min_ioi_entropy"]:
        failures.append(f"リズムが等間隔すぎます: IOIエントロピー {ioi_entropy:.2f} < {th['min_ioi_entropy']:.2f} bits")
    if med_phrase_span_cm < th["min_phrase_span_cm"]:
        failures.append(f"2秒フレーズの実質スイング幅不足: 中央値 {med_phrase_span_cm:.1f}cm < {th['min_phrase_span_cm']:.1f}cm")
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
    if music["energy_corr"] is not None and music["energy_corr"] < th["min_energy_corr"]:
        failures.append(f"音楽エネルギー相関不足: r={music['energy_corr']:+.3f} < +{th['min_energy_corr']:.2f}")

    # 総合スコア
    e_val = max(0.0, float(music["energy_corr"] or 0.0))
    score_parts = [
        min(1.0, e_val / max(0.1, th["min_energy_corr"] * 1.25)) * 18,
        min(1.0, len(stream_lens) / max(1, th["min_stream_bursts"] * 1.15)) * 16,
        min(1.0, ioi_entropy / (th["min_ioi_entropy"] * 1.15)) * 12,
        min(1.0, med_phrase_span_cm / (th["min_phrase_span_cm"] * 1.15)) * 14,
        min(1.0, motion_m_per_min / (th["min_motion_m_per_min"] * 1.15)) * 12,
        min(1.0, len(safe_cross_ts) / max(1, th["min_safe_crosses"])) * 10,
        min(1.0, wiper_sways / max(1, th["min_wiper_sways"])) * 8,
        max(0.0, min(1.0, (0.85 - alt_rl) / (0.85 - th["max_alt_rl_ratio"] + 0.05))) * 10,
    ]
    hard_penalties = (
        smh_warn_counts.get("spiral_breakdown", 0) * 20
        + smh_warn_counts.get("spiral_distortion", 0) * 5
        + smh_warn_counts.get("head_area", 0) * 5
        + over_speed_count * 5
        + unsafe_collisions * 15
        + wall_conflicts * 10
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
            "smh_warnings": dict(smh_warn_counts),
            "max_speed_sq_s": round(max_speed, 1),
            "p95_speed_sq_s": round(p95_speed, 1),
            "over_speed_count": over_speed_count,
            "stream_bursts": len(stream_lens),
            "stream_avg_len": round(float(np.mean(stream_lens)), 1) if stream_lens else 0.0,
            "ioi_entropy_bits": round(ioi_entropy, 2),
            "med_phrase_span_cm": round(med_phrase_span_cm, 1),
            "motion_m_per_min": round(motion_m_per_min, 1),
            "alt_rl_ratio_pct": round(alt_rl * 100.0, 1),
            "safe_cross_count": len(safe_cross_ts),
            "wiper_sway_count": wiper_sways,
            "energy_corr": music["energy_corr"],
            "phrase_onset_prec_pct": music["onset_precision_pct"],
        },
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SMH公式物理チェッカー＋連打ストリーム＋音楽表現の総合監査")
    parser.add_argument("chart", type=Path, help="検査対象の .chart.json")
    parser.add_argument("--analysis", type=Path, default=None, help="対応する .analysis.json")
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
