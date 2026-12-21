"""譜面JSONの「エクササイズ効果・非単調性・音ゲー完成度・安全性」を定量監査するスクリプト。"""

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
        "min_nps": 0.8,
        "min_x_range": 4.0,
        "min_y_range": 2.0,
        "min_walls_per_min": 2.5,
        "min_wall_types": 2,
        "min_non_quarter_ratio": 0.10,
        "min_dynamics_ratio": 1.15,
        "min_motion_per_min": 150.0,
    },
    "Normal": {
        "min_nps": 1.3,
        "min_x_range": 5.2,
        "min_y_range": 2.6,
        "min_walls_per_min": 4.5,
        "min_wall_types": 3,
        "min_non_quarter_ratio": 0.20,
        "min_dynamics_ratio": 1.25,
        "min_motion_per_min": 220.0,
    },
    "Hard": {
        "min_nps": 2.0,
        "min_x_range": 6.2,
        "min_y_range": 3.4,
        "min_walls_per_min": 7.0,
        "min_wall_types": 4,
        "min_non_quarter_ratio": 0.35,
        "min_dynamics_ratio": 1.35,
        "min_motion_per_min": 340.0,
    },
    "Expert": {
        "min_nps": 3.0,
        "min_x_range": 6.8,
        "min_y_range": 3.8,
        "min_walls_per_min": 9.0,
        "min_wall_types": 4,
        "min_non_quarter_ratio": 0.45,
        "min_dynamics_ratio": 1.40,
        "min_motion_per_min": 450.0,
    },
    "Master": {
        "min_nps": 3.5,
        "min_x_range": 7.0,
        "min_y_range": 4.0,
        "min_walls_per_min": 10.0,
        "min_wall_types": 4,
        "min_non_quarter_ratio": 0.50,
        "min_dynamics_ratio": 1.40,
        "min_motion_per_min": 500.0,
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
    # 0.25拍単位で量子化して分布を見る
    bins = [round(min(d, 4.0) * 4.0) / 4.0 for d in diffs]
    counts = Counter(bins)
    total = sum(counts.values())
    entropy = -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)
    non_quarter = sum(1 for d in diffs if not (0.90 <= d <= 1.10)) / len(diffs)
    return entropy, non_quarter


def _check_safety(notes: list[dict[str, Any]], walls: list[dict[str, Any]], spb: float) -> list[str]:
    """VRプレイ時の衝突・視界妨害・無理な瞬間移動をチェックする。"""
    issues: list[str] = []
    # 1. 同時刻クロス衝突チェック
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
    for hand, pts in by_hand.items():
        pts.sort()
        for (t1, x1, y1), (t2, x2, y2) in zip(pts, pts[1:]):
            dt = t2 - t1
            dist = math.hypot(x2 - x1, y2 - y1)
            if 0 < dt < 0.35 and dist > 5.5:
                fast_warps += 1
    if fast_warps > 0:
        issues.append(f"同一手の無理な高速ワープが {fast_warps} 件あります (dt<0.35s & dist>5.5)")

    # 同時刻クロス近接衝突
    cross_collisions = 0
    for tr, xr, yr in by_hand["right"]:
        for tl, xl, yl in by_hand["left"]:
            if abs(tr - tl) < 0.15 and xr < xl and math.hypot(xr - xl, yr - yl) < 1.8:
                cross_collisions += 1
    if cross_collisions > 0:
        issues.append(f"同時刻クロス近接衝突の恐れが {cross_collisions} 件あります")

    # 2. 壁とノーツの干渉チェック
    wall_conflicts = 0
    for w in walls:
        wb = float(w["beat"])
        wtype = w["type"]
        for n in notes:
            nb = float(n["beat"])
            if abs(nb - wb) <= 0.45:
                nx, ny = float(n["x"]), float(n["y"])
                if wtype == "crouch" and ny > 1.2:
                    wall_conflicts += 1
                elif wtype == "wall_left" and nx < -1.2:
                    wall_conflicts += 1
                elif wtype == "wall_right" and nx > 1.2:
                    wall_conflicts += 1
                elif wtype == "center" and abs(nx) < 1.0:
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

    # 全座標（ノーツ頭＋レール節）から可動域を算出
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

    # 推定総移動距離（両手の軌跡合計 / 分）
    total_motion = 0.0
    for pts in hand_traj.values():
        pts.sort()
        for (_, x1, y1), (_, x2, y2) in zip(pts, pts[1:]):
            total_motion += math.hypot(x2 - x1, y2 - y1)
    motion_per_min = total_motion / dur_min

    # 壁メトリクス
    walls_per_min = len(walls) / dur_min
    wall_type_counts = Counter(w["type"] for w in walls)
    wall_types_used = len(wall_type_counts)

    # スクワット連動率（crouch 壁の前後1.5拍以内に y <= -0.8 の低段ノーツがあるか）
    crouch_walls = [float(w["beat"]) for w in walls if w["type"] == "crouch"]
    crouch_coupled = 0
    for cb in crouch_walls:
        if any(0.0 <= float(n["beat"]) - cb <= 1.5 and float(n["y"]) <= -0.8 for n in notes):
            crouch_coupled += 1

    # リズム多様性
    ioi_ent, non_quarter_ratio = _ioi_entropy(beats)

    # 緩急コントラスト（16拍ウィンドウごとの NPS の上位25%平均 / 下位25%平均）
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
        low_nps = float(np.mean(win_nps[:k]))
        high_nps = float(np.mean(win_nps[-k:]))
        dynamics_ratio = high_nps / max(0.2, low_nps)
    else:
        dynamics_ratio = 1.0

    # 安全性チェック
    safety_issues = _check_safety(notes, walls, spb)

    avg_nps = len(notes) / dur_sec

    failures: list[str] = []
    if avg_nps < th["min_nps"]:
        failures.append(f"平均NPS不足: {avg_nps:.2f} < {th['min_nps']:.2f}（曲テンポに対してスカスカです）")
    if x_range < th["min_x_range"]:
        failures.append(f"左右可動域(p95-p05)不足: {x_range:.2f} < {th['min_x_range']:.2f}（もっと大きく左右に振りましょう）")
    if y_range < th["min_y_range"]:
        failures.append(f"上下可動域(p95-p05)不足: {y_range:.2f} < {th['min_y_range']:.2f}（ハイリーチと低段スクワットを増やしましょう）")
    if motion_per_min < th["min_motion_per_min"]:
        failures.append(f"推定腕移動量不足: {motion_per_min:.1f} < {th['min_motion_per_min']:.1f} grid/分（エクササイズ強度が不足しています）")
    if walls_per_min < th["min_walls_per_min"]:
        failures.append(f"壁頻度不足: {walls_per_min:.2f} < {th['min_walls_per_min']:.2f} 回/分（スクワット・ウィービング・ステップ壁を増やしましょう）")
    if wall_types_used < th["min_wall_types"]:
        failures.append(f"壁の種類不足: {wall_types_used} < {int(th['min_wall_types'])} 種（使用中: {dict(wall_type_counts)}）")
    if non_quarter_ratio < th["min_non_quarter_ratio"]:
        failures.append(f"リズムが単調(4分偏重): 非4分比率 {non_quarter_ratio*100:.1f}% < {th['min_non_quarter_ratio']*100:.1f}%（8分・16分・付点を増やしましょう）")
    if dynamics_ratio < th["min_dynamics_ratio"]:
        failures.append(f"緩急コントラスト不足: 上位/下位NPS比 {dynamics_ratio:.2f}x < {th['min_dynamics_ratio']:.2f}x（サビと静区間のメリハリをつけましょう）")
    failures.extend(safety_issues)

    # 総合エクササイズ＆音ゲースコア (0〜100)
    score_parts = [
        min(1.0, avg_nps / (th["min_nps"] * 1.15)) * 18,
        min(1.0, x_range / (th["min_x_range"] * 1.15)) * 14,
        min(1.0, y_range / (th["min_y_range"] * 1.15)) * 14,
        min(1.0, motion_per_min / (th["min_motion_per_min"] * 1.2)) * 16,
        min(1.0, walls_per_min / (th["min_walls_per_min"] * 1.2)) * 12,
        min(1.0, wall_types_used / max(1, th["min_wall_types"])) * 8,
        min(1.0, non_quarter_ratio / (th["min_non_quarter_ratio"] * 1.2)) * 10,
        min(1.0, dynamics_ratio / (th["min_dynamics_ratio"] * 1.15)) * 8,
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
        },
        "failures": failures,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="譜面JSONのエクササイズ強度・非単調性・安全性を定量監査")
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
