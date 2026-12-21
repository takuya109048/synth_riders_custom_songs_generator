"""譜面JSONの「エクササイズ効果・線形美(非煩雑)・ワイパー・クロス・壁回避・安全性」を定量監査するスクリプト。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

# 難易度ごとの合格しきい値
THRESHOLDS: dict[str, dict[str, float]] = {
    "Easy": {
        "min_nps": 1.0,
        "min_x_range": 4.5,
        "min_y_range": 2.2,
        "min_walls_per_min": 2.0,
        "min_wall_types": 2,
        "min_non_quarter_ratio": 0.15,
        "min_dynamics_ratio": 1.15,
        "min_motion_per_min": 180.0,
        "min_safe_crosses": 1,
        "min_wiper_sways": 2,
        "max_zigzag_ratio": 0.28,
    },
    "Normal": {
        "min_nps": 1.6,
        "min_x_range": 5.5,
        "min_y_range": 2.8,
        "min_walls_per_min": 3.5,
        "min_wall_types": 3,
        "min_non_quarter_ratio": 0.25,
        "min_dynamics_ratio": 1.25,
        "min_motion_per_min": 280.0,
        "min_safe_crosses": 3,
        "min_wiper_sways": 4,
        "max_zigzag_ratio": 0.30,
    },
    "Hard": {
        "min_nps": 2.6,
        "min_x_range": 6.5,
        "min_y_range": 3.6,
        "min_walls_per_min": 4.5,
        "min_wall_types": 4,
        "min_non_quarter_ratio": 0.45,
        "min_dynamics_ratio": 1.35,
        "min_motion_per_min": 450.0,
        "min_safe_crosses": 6,
        "min_wiper_sways": 6,
        "max_zigzag_ratio": 0.34,
    },
    "Expert": {
        "min_nps": 4.0,
        "min_x_range": 7.2,
        "min_y_range": 4.0,
        "min_walls_per_min": 5.0,
        "min_wall_types": 4,
        "min_non_quarter_ratio": 0.60,
        "min_dynamics_ratio": 1.40,
        "min_motion_per_min": 650.0,
        "min_safe_crosses": 10,
        "min_wiper_sways": 8,
        "max_zigzag_ratio": 0.36,
    },
    "Master": {
        "min_nps": 5.0,
        "min_x_range": 7.5,
        "min_y_range": 4.2,
        "min_walls_per_min": 5.5,
        "min_wall_types": 4,
        "min_non_quarter_ratio": 0.70,
        "min_dynamics_ratio": 1.40,
        "min_motion_per_min": 800.0,
        "min_safe_crosses": 12,
        "min_wiper_sways": 10,
        "max_zigzag_ratio": 0.38,
    },
}


def _ioi_entropy(beats: list[float]) -> tuple[float, float]:
    """ノーツ間隔(IOI)のエントロピーと、非4分音符(0.9〜1.1拍以外)の比率を計算する。"""
    if len(beats) < 3:
        return 0.0, 0.0
    uniq = sorted(set(round(b, 3) for b in beats))
    diffs = [round(b2 - b1, 2) for b1, b2 in zip(uniq, uniq[1:]) if b2 - b1 > 0.02]
    if not diffs:
        return 0.0, 0.0
    bins = [round(min(d, 4.0) * 4.0) / 4.0 for d in diffs]
    counts = Counter(bins)
    total = sum(counts.values())
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
    non_quarter = sum(1 for d in diffs if not (0.90 <= d <= 1.10)) / len(diffs)
    return entropy, non_quarter


def _measure_flow_and_features(
    notes: list[dict[str, Any]],
    spb: float,
) -> dict[str, Any]:
    """線形フロー滑らかさ(ジグザグ率)、安全な左右クロス回数、両手ワイパー回数を計測する。"""
    # 1. 同一手軌道（ノーツ頭＋レール節）から急角度折り返し(ジグザグ)率を計算
    hand_pts: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    for n in notes:
        t = float(n["beat"]) * spb
        x, y = float(n["x"]), float(n["y"])
        if n["type"] in hand_pts:
            hand_pts[n["type"]].append((t, x, y))
            for rx, ry, rb in n.get("rail", []):
                hand_pts[n["type"]].append((float(rb) * spb, float(rx), float(ry)))

    sharp_turns = 0
    total_triples = 0
    for pts in hand_pts.values():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2), (t3, x3, y3) in zip(pts, pts[1:], pts[2:]):
            if t3 - t1 > 1.8:  # 遠いフレーズ間は対象外
                continue
            v1 = (x2 - x1, y2 - y1)
            v2 = (x3 - x2, y3 - y2)
            l1 = math.hypot(*v1)
            l2 = math.hypot(*v2)
            if l1 < 0.6 or l2 < 0.6:
                continue
            cos_th = (v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
            total_triples += 1
            # cos < -0.55 (約123度以上の急激な逆折り返し) かつ短時間(dt < 0.8s)を煩雑ジグザグと判定
            if cos_th < -0.55 and (t3 - t2) < 0.85:
                sharp_turns += 1

    zigzag_ratio = (sharp_turns / total_triples) if total_triples > 0 else 0.0

    # 2. 同時刻(±0.25s)の左右配置から「安全な意図的クロス」「危険な衝突」「パラレル・ワイパー」を計測
    r_pts = sorted(hand_pts["right"])
    l_pts = sorted(hand_pts["left"])
    safe_cross_beats: list[float] = []
    unsafe_collisions = 0
    wiper_sides: list[tuple[float, int]] = []  # (time, +1=both_right, -1=both_left)

    for tr, xr, yr in r_pts:
        # 最も近い左手点を探す
        best_l = None
        best_dt = 0.25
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

        # 左右交差 (右手が左手より左にある: xr < xl - 0.5)
        if xr < xl - 0.5:
            if best_dt < 0.15 and dy < 1.2 and dist < 1.8:
                unsafe_collisions += 1
            else:
                if not safe_cross_beats or (tr - safe_cross_beats[-1]) > 0.6:
                    safe_cross_beats.append(tr)

        # パラレル・ワイパー（両手が同じ方向へ揃って大きく振れている）
        if xr > 1.2 and xl > 0.6 and (xr - xl) > 0.8:
            wiper_sides.append((tr, +1))
        elif xl < -1.2 and xr < -0.6 and (xr - xl) > 0.8:
            wiper_sides.append((tr, -1))

    # ワイパーの左右スイング回数（+1 <-> -1 の切り替わり、または独立ブロック）をカウント
    wiper_sways = 0
    last_side = 0
    last_t = -999.0
    for wt, side in wiper_sides:
        if side != last_side or (wt - last_t) > 3.0:
            wiper_sways += 1
            last_side = side
            last_t = wt

    return {
        "zigzag_ratio": zigzag_ratio,
        "safe_cross_count": len(safe_cross_beats),
        "unsafe_collisions": unsafe_collisions,
        "wiper_sway_count": wiper_sways,
    }


def _check_safety(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    spb: float,
    unsafe_collisions: int,
) -> list[str]:
    """VRプレイ時の安全・壁回避可能性をチェックする。"""
    issues: list[str] = []
    by_hand: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    for n in notes:
        t = float(n["beat"]) * spb
        x, y = float(n["x"]), float(n["y"])
        if n["type"] in by_hand:
            by_hand[n["type"]].append((t, x, y))
        if abs(x) > 5.5 or y < -3.0 or y > 3.8:
            issues.append(f"快適範囲外の座標: {n['type']} beat={n['beat']} ({x:.2f}, {y:.2f})")

    # 同一手の高速ワープ
    fast_warps = 0
    for pts in by_hand.values():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2) in zip(pts, pts[1:]):
            dt = t2 - t1
            dist = math.hypot(x2 - x1, y2 - y1)
            if 0 < dt < 0.35 and dist > 5.5:
                fast_warps += 1
    if fast_warps > 0:
        issues.append(f"同一手の無理な高速ワープが {fast_warps} 件あります (dt<0.35s & dist>5.5)")

    if unsafe_collisions > 0:
        issues.append(f"上下差のない危険な同時クロス衝突が {unsafe_collisions} 件あります")

    # 壁の相対オフセット妥当性 & 壁間隔チェック（最低2.8秒以上空けて避けやすくする）
    bad_wall_offsets = 0
    tight_walls = 0
    sorted_walls = sorted(walls, key=lambda w: float(w["beat"]))
    for w in sorted_walls:
        wtype = w["type"]
        wx, wy = float(w.get("x", 0.0)), float(w.get("y", 0.0))
        # 中央へ食い込む方向・地面方向への悪化オフセットのみ厳格に弾く（外側/上側への余裕マージンは最大2.0まで許可）
        if wtype == "crouch" and (wy < -0.2 or wy > 2.0 or abs(wx) > 1.0):
            bad_wall_offsets += 1
        elif wtype in ("wall_left", "angle_left") and (wx > 0.2 or wx < -2.2 or abs(wy) > 1.0):
            bad_wall_offsets += 1
        elif wtype in ("wall_right", "angle_right") and (wx < -0.2 or wx > 2.2 or abs(wy) > 1.0):
            bad_wall_offsets += 1
        elif wtype == "center" and (abs(wx) > 1.0 or abs(wy) > 1.0):
            bad_wall_offsets += 1
    for w1, w2 in zip(sorted_walls, sorted_walls[1:]):
        if (float(w2["beat"]) - float(w1["beat"])) * spb < 2.6:
            tight_walls += 1
    if bad_wall_offsets > 0:
        issues.append(f"回避困難な方向へズレた壁が {bad_wall_offsets} 件あります")
    if tight_walls > 0:
        issues.append(f"間隔が狭すぎて回避困難な連続壁が {tight_walls} 組あります (<2.6秒)")

    # 1/4拍(16分)グリッド厳密チェック
    off_16th = sum(1 for n in notes if abs(float(n["beat"]) * 4.0 - round(float(n["beat"]) * 4.0)) > 0.02)
    if off_16th > 0:
        issues.append(f"1/4拍(16分)グリッドからズレたノーツが {off_16th} 件あります（音ズレ原因）")

    # 壁とノーツの干渉チェック
    wall_conflicts = 0
    for w in sorted_walls:
        wb = float(w["beat"])
        wtype = w["type"]
        for n in notes:
            nb = float(n["beat"])
            if abs(nb - wb) <= 0.45:
                nx, ny = float(n["x"]), float(n["y"])
                if wtype == "crouch" and ny > 1.2:
                    wall_conflicts += 1
                elif wtype == "wall_left" and nx < -0.5:
                    wall_conflicts += 1
                elif wtype == "wall_right" and nx > 0.5:
                    wall_conflicts += 1
                elif wtype == "center" and abs(nx) < 1.2:
                    wall_conflicts += 1
    if wall_conflicts > 0:
        issues.append(f"壁の通過位置と干渉するノーツが {wall_conflicts} 件あります")

    return issues


def audit_difficulty(
    diff_name: str,
    diff_data: dict[str, Any],
    bpm: float,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    notes = diff_data.get("notes", [])
    walls = diff_data.get("walls", [])
    spb = 60.0 / bpm
    th = THRESHOLDS.get(diff_name, THRESHOLDS["Hard"])

    if len(notes) < 10:
        return {"passed": False, "failures": ["ノーツ数が極端に少なすぎます"], "metrics": {}}

    beats = [float(n["beat"]) for n in notes]
    min_b, max_b = min(beats), max(beats)
    dur_sec = max(1.0, (max_b - min_b) * spb)
    dur_min = dur_sec / 60.0

    xs: list[float] = []
    ys: list[float] = []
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

    x_range = float(np.percentile(xs, 95) - np.percentile(xs, 5))
    y_range = float(np.percentile(ys, 95) - np.percentile(ys, 5))

    total_motion = 0.0
    for pts in hand_traj.values():
        pts.sort()
        for (_, x1, y1), (_, x2, y2) in zip(pts, pts[1:]):
            total_motion += math.hypot(x2 - x1, y2 - y1)
    motion_per_min = total_motion / dur_min

    walls_per_min = len(walls) / dur_min
    wall_type_counts = Counter(w["type"] for w in walls)
    wall_types_used = len(wall_type_counts)

    crouch_walls = [float(w["beat"]) for w in walls if w["type"] == "crouch"]
    crouch_coupled = sum(
        1 for cb in crouch_walls
        if any(0.0 <= float(n["beat"]) - cb <= 1.5 and float(n["y"]) <= -0.8 for n in notes)
    )

    ioi_ent, non_quarter_ratio = _ioi_entropy(beats)

    win_nps: list[float] = []
    win_beats = 16.0
    b_cur = min_b
    while b_cur + win_beats <= max_b:
        cnt = sum(1 for b in beats if b_cur <= b < b_cur + win_beats)
        win_nps.append(cnt / (win_beats * spb))
        b_cur += win_beats
    if len(win_nps) >= 4:
        win_nps.sort()
        k = max(1, len(win_nps) // 4)
        dynamics_ratio = float(np.mean(win_nps[-k:])) / max(0.2, float(np.mean(win_nps[:k])))
    else:
        dynamics_ratio = 1.0

    flow = _measure_flow_and_features(notes, spb)
    safety_issues = _check_safety(notes, walls, spb, flow["unsafe_collisions"])
    avg_nps = len(notes) / dur_sec

    failures: list[str] = []
    if avg_nps < th["min_nps"]:
        failures.append(f"平均NPS不足: {avg_nps:.2f} < {th['min_nps']:.2f}")
    if x_range < th["min_x_range"]:
        failures.append(f"左右可動域(p95-p05)不足: {x_range:.2f} < {th['min_x_range']:.2f}")
    if y_range < th["min_y_range"]:
        failures.append(f"上下可動域(p95-p05)不足: {y_range:.2f} < {th['min_y_range']:.2f}")
    if motion_per_min < th["min_motion_per_min"]:
        failures.append(f"推定腕移動量不足: {motion_per_min:.1f} < {th['min_motion_per_min']:.1f} grid/分")
    if walls_per_min < th["min_walls_per_min"]:
        failures.append(f"壁頻度不足: {walls_per_min:.2f} < {th['min_walls_per_min']:.2f} 回/分")
    if wall_types_used < th["min_wall_types"]:
        failures.append(f"壁の種類不足: {wall_types_used} < {int(th['min_wall_types'])} 種")
    if non_quarter_ratio < th["min_non_quarter_ratio"]:
        failures.append(f"リズムが単調(4分偏重): 非4分比率 {non_quarter_ratio*100:.1f}% < {th['min_non_quarter_ratio']*100:.1f}%")
    if dynamics_ratio < th["min_dynamics_ratio"]:
        failures.append(f"緩急コントラスト不足: 上位/下位NPS比 {dynamics_ratio:.2f}x < {th['min_dynamics_ratio']:.2f}x")
    if flow["safe_cross_count"] < th["min_safe_crosses"]:
        failures.append(f"安全な左右クロス演出不足: {flow['safe_cross_count']} < {int(th['min_safe_crosses'])} 回（X字交差を増やしましょう）")
    if flow["wiper_sway_count"] < th["min_wiper_sways"]:
        failures.append(f"パラレル・ワイパー(両手左右スイング)不足: {flow['wiper_sway_count']} < {int(th['min_wiper_sways'])} 回")
    if flow["zigzag_ratio"] > th["max_zigzag_ratio"]:
        failures.append(
            f"煩雑なジグザグ軌道が多すぎます: {flow['zigzag_ratio']*100:.1f}% > {th['max_zigzag_ratio']*100:.1f}%"
            "（もっと直線・円弧の美しいラインで構成してください）"
        )
    failures.extend(safety_issues)

    score_parts = [
        min(1.0, avg_nps / (th["min_nps"] * 1.15)) * 14,
        min(1.0, x_range / (th["min_x_range"] * 1.15)) * 11,
        min(1.0, y_range / (th["min_y_range"] * 1.15)) * 11,
        min(1.0, motion_per_min / (th["min_motion_per_min"] * 1.2)) * 12,
        min(1.0, walls_per_min / (th["min_walls_per_min"] * 1.2)) * 10,
        min(1.0, wall_types_used / max(1, th["min_wall_types"])) * 6,
        min(1.0, non_quarter_ratio / (th["min_non_quarter_ratio"] * 1.2)) * 8,
        min(1.0, dynamics_ratio / (th["min_dynamics_ratio"] * 1.15)) * 6,
        min(1.0, flow["safe_cross_count"] / max(1, th["min_safe_crosses"])) * 8,
        min(1.0, flow["wiper_sway_count"] / max(1, th["min_wiper_sways"])) * 7,
        max(0.0, 1.0 - max(0.0, flow["zigzag_ratio"] - 0.15) / 0.35) * 7,
    ]
    total_score = max(0.0, sum(score_parts) - len(safety_issues) * 15.0)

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
            "x_range_p95_p05": round(x_range, 2),
            "y_range_p95_p05": round(y_range, 2),
            "motion_grid_per_min": round(motion_per_min, 1),
            "walls_per_min": round(walls_per_min, 2),
            "non_quarter_ratio_pct": round(non_quarter_ratio * 100.0, 1),
            "ioi_entropy_bits": round(ioi_ent, 2),
            "dynamics_nps_ratio": round(dynamics_ratio, 2),
            "safe_cross_count": flow["safe_cross_count"],
            "wiper_sway_count": flow["wiper_sway_count"],
            "zigzag_ratio_pct": round(flow["zigzag_ratio"] * 100.0, 1),
        },
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="譜面JSONのエクササイズ強度・線形美・ワイパー・クロス・安全性を定量監査")
    parser.add_argument("chart", type=Path, help="検査対象の .chart.json")
    parser.add_argument("--analysis", type=Path, default=None, help="対応する .analysis.json（任意）")
    args = parser.parse_args()

    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    analysis = json.loads(args.analysis.read_text(encoding="utf-8")) if (args.analysis and args.analysis.is_file()) else None
    bpm = float(chart["bpm"])

    report: dict[str, Any] = {
        "song": f"{chart.get('artist', '')} - {chart.get('name', '')}",
        "bpm": bpm,
        "difficulties": {},
        "passed": True,
    }
    for dname, ddata in chart.get("difficulties", {}).items():
        res = audit_difficulty(dname, ddata, bpm, analysis)
        report["difficulties"][dname] = res
        if not res["passed"]:
            report["passed"] = False

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
