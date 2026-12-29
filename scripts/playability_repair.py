"""Synth Riders 実機プレイアビリティ自動修正エンジン (v12: Auto-Repair Loop)。

audit_choreography.inspect_playability() が検出した実機プレイアビリティ違反
  1. 壁オフセット欠落 (offset_x/y -> x/y 正規化)
  2. 非現実的な連続壁 (短時間左右反転壁・連続しゃがみ壁・過密壁の自動間引き)
  3. 持続クロス追従 (2打点目以降・0.65s超過交差の安全側アンラップ → アクセントクロス単発のみ残存)
  4. 壁通過前後 (±0.72s) の回避逆側ノーツ・しゃがみ高位置ノーツの回避側スライド＆壁前予兆誘導 (Lead-in)
  5. ライン上テンポ同期プロット (Note-on-Rail) のスプライン厳密再スナップ＆長尺ライン欠落点の自動補完
  6. 明確な休符・無音ブレイク拍への誤配置間引き
  7. SMH 公式安全 (head_area/spiral_distortion=0)・空間衝突0・同手重複0・速度超過0 の最終収束
をクローズドループ（監査 → 自動修正 → 再監査）で自動収束させる。
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from synth_mapping_helper import analysis as smh_analysis
from synth_mapping_helper import rails as smh_rails

sys.path.insert(0, str(Path(__file__).resolve().parent))
import audit_choreography as auditor
from hand_flow import HandFlow

SAFE_APEX_RADIUS = smh_analysis.SPIRAL_APEX - 0.26  # 4.50
SAFE_ABS_X_MAX = smh_analysis.SPIRAL_APEX - 0.24    # 4.52
HEAD_X, HEAD_Y = float(smh_analysis.HEAD_POSITION[0]), float(smh_analysis.HEAD_POSITION[1])
HEAD_KEEPOUT_R = math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.28  # 1.78

WALL_COMFORT: dict[str, tuple[float, float]] = {
    "crouch": (0.0, 1.2),
    "wall_left": (-1.6, 0.0),
    "wall_right": (1.6, 0.0),
    "angle_left": (-2.0, 0.6),
    "angle_right": (2.0, 0.6),
    "center": (0.0, 0.0),
}


def sanitize_smh_xy(ntype: str, x: float, y: float) -> tuple[float, float]:
    """SMH 公式の spiral_distortion / spiral_breakdown / head_area = 0 を数学的に保証する座標クランプ。"""
    neutral = smh_analysis.SPIRAL_NEUTRAL_OFFSET[ntype]
    nx, ny = float(neutral[0]), float(neutral[1])

    def _clamp(cx: float, cy: float) -> tuple[float, float]:
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        cy = float(np.clip(cy, -2.50, 3.15))
        dx, dy = cx - nx, cy - ny
        dist = math.hypot(dx, dy)
        if dist > SAFE_APEX_RADIUS:
            scale = SAFE_APEX_RADIUS / dist
            cx = nx + dx * scale
            cy = ny + dy * scale
        return float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX)), cy

    x, y = _clamp(x, y)
    dx, dy = x - HEAD_X, y - HEAD_Y
    d = math.hypot(dx, dy)
    if d < HEAD_KEEPOUT_R:
        if d < 1e-4:
            dx = 1.0 if ntype == "right" else (-1.0 if ntype == "left" else 0.0)
            dy = -1.0 if dx == 0.0 else 0.0
            d = math.hypot(dx, dy)
        if ntype in ("both", "single"):
            if abs(dx) >= 0.9:
                x = HEAD_X + math.copysign(HEAD_KEEPOUT_R + 0.16, dx)
                y = min(y, HEAD_Y - 0.25)
            else:
                y = HEAD_Y - (HEAD_KEEPOUT_R + 0.16)
        else:
            if dy > -0.3 and abs(dx) < 1.2:
                dy = -1.0
                dx = 0.85 if ntype == "right" else -0.85
                d = math.hypot(dx, dy)
            x = HEAD_X + (HEAD_KEEPOUT_R + 0.16) * (dx / d)
            y = HEAD_Y + (HEAD_KEEPOUT_R + 0.16) * (dy / d)
        x, y = _clamp(x, y)
    return x, y


def wall_safe_xy(
    hand: str,
    beat: float,
    x: float,
    y: float,
    walls: list[dict[str, Any]],
    spb: float,
    window_sec: float = 0.72,
    lead_in_sec: float = 1.25,
) -> tuple[float, float]:
    """壁通過前後 (±window_sec) で回避側へ安全誘導し、直前 (lead_in_sec) に予兆シフトを加える。"""
    t = beat * spb
    for w in walls:
        wt_sec = float(w["beat"]) * spb
        dt = wt_sec - t  # 正なら壁の手前、負なら壁通過直後
        wtype = w["type"]
        if abs(dt) <= window_sec:
            if wtype == "crouch":
                y = min(y, -0.35)
            elif wtype in ("wall_left", "angle_left"):
                # 左が壁なので右側へ安全回避。right は外側 (>=+2.25)、left は内側 (+0.55〜+1.85) に分離し壁回避中の意図しないクロスを根絶！
                if hand == "right":
                    x = max(x, 2.25)
                elif hand == "left":
                    x = float(np.clip(x, 0.55, 1.85))
                else:
                    x = max(x, 0.85)
            elif wtype in ("wall_right", "angle_right"):
                # 右が壁なので左側へ安全回避。left は外側 (<=-2.25)、right は内側 (-1.85〜-0.55) に分離し壁回避中の意図しないクロスを根絶！
                if hand == "left":
                    x = min(x, -2.25)
                elif hand == "right":
                    x = float(np.clip(x, -1.85, -0.55))
                else:
                    x = min(x, -0.85)
            elif wtype == "center":
                if abs(x) < 1.70:
                    x = 1.95 if (hand == "right" or (hand != "left" and x >= 0.0)) else -1.95
        elif window_sec < dt <= lead_in_sec:
            # 壁の 0.72〜1.25 秒前：回避方向へ滑らかに予兆誘導 (Lead-in)
            w_prog = 1.0 - (dt - window_sec) / max(0.1, lead_in_sec - window_sec)
            if wtype == "crouch" and y > 0.25:
                y = y - (y - 0.10) * (0.45 * w_prog)
            elif wtype in ("wall_left", "angle_left") and x < 0.8:
                x = x + (1.0 - x) * (0.40 * w_prog)
            elif wtype in ("wall_right", "angle_right") and x > -0.8:
                x = x + (-1.0 - x) * (0.40 * w_prog)
    return sanitize_smh_xy(hand, x, y)


def _snap_all_rail_plots(notes: list[dict[str, Any]], walls: list[dict[str, Any]], spb: float) -> list[dict[str, Any]]:
    """全 Note-on-Rail 単発ノーツを親レールの厳密スプライン座標へ再スナップする。"""
    rails_by_type: dict[str, list[tuple[int, float, float, np.ndarray]]] = {}
    for idx_n, n in enumerate(notes):
        if n.get("rail"):
            b0 = float(n["beat"])
            pts = np.array(
                [[float(n["x"]), float(n["y"]), b0]] + [[float(s[0]), float(s[1]), float(s[2])] for s in n["rail"]],
                dtype=float,
            )
            if float(pts[-1, 2]) > b0 + 0.1:
                rails_by_type.setdefault(n["type"], []).append((idx_n, b0, float(pts[-1, 2]), pts))

    drop_ids: set[int] = set()
    for idx_n, n in enumerate(notes):
        if n.get("rail"):
            continue
        b = float(n["beat"])
        for _r_idx, rs, re, pts in rails_by_type.get(n["type"], ()):
            if rs - 0.05 <= b <= re + 0.05:
                # 親レール始点と同時/極近接 (<0.20拍) だと DataContainer キー衝突・重複するため間引く
                if b < rs + 0.22 or b > re - 0.06:
                    drop_ids.add(idx_n)
                    break
                snapped = smh_rails.interpolate_spline(pts, [b])[0]
                sx, sy = float(snapped[0]), float(snapped[1])
                # 壁通過前後 (±0.70s) でスプライン補間点が壁禁止側へはみ出す場合は安全に除外
                t_b = b * spb
                wall_bad = False
                for w in walls:
                    if abs(t_b - float(w["beat"]) * spb) <= 0.70:
                        wt = w["type"]
                        if (
                            (wt == "crouch" and sy > 0.30)
                            or (wt in ("wall_left", "angle_left") and sx < -0.20)
                            or (wt in ("wall_right", "angle_right") and sx > 0.20)
                            or (wt == "center" and abs(sx) < 1.55)
                        ):
                            wall_bad = True
                            break
                if wall_bad:
                    drop_ids.add(idx_n)
                    break
                n["x"], n["y"] = round(sx, 3), round(sy, 3)
                n["_is_rail_plot"] = True
                break
    if drop_ids:
        notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_ids]
    return notes


def _enforce_smh_rail_curves(notes: list[dict[str, Any]], walls: list[dict[str, Any]], spb: float) -> None:
    """全ノーツ・全レール補間曲線で SMH head_area / spiral_distortion = 0 および壁回避を完全保証。"""
    for n in notes:
        if n.get("_is_rail_plot"):
            continue
        nt = n["type"]
        x, y = wall_safe_xy(nt, float(n["beat"]), float(n["x"]), float(n["y"]), walls, spb)
        n["x"], n["y"] = round(x, 3), round(y, 3)
        if "rail" in n:
            for seg in n["rail"]:
                sx, sy = wall_safe_xy(nt, float(seg[2]), float(seg[0]), float(seg[1]), walls, spb)
                seg[0], seg[1] = round(sx, 3), round(sy, 3)

    for n in notes:
        if "rail" not in n:
            continue
        nt = n["type"]
        neutral_x = float(smh_analysis.SPIRAL_NEUTRAL_OFFSET[nt][0])
        for _ in range(10):
            pts = np.array([[n["x"], n["y"], n["beat"]]] + n["rail"], dtype=float)
            if len(pts) < 2 or pts[-1, 2] <= pts[0, 2]:
                break
            crv = smh_rails.interpolate_nodes(pts, mode="spline", interval=1 / 32)
            hd = np.hypot(crv[:, 0] - HEAD_X, crv[:, 1] - HEAD_Y)
            max_abs_x = float(np.max(np.abs(crv[:, 0])))
            max_dx_n = float(np.max(np.abs(crv[:, 0] - neutral_x)))
            head_bad = float(np.min(hd)) <= math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.14
            spiral_bad = (max_abs_x > smh_analysis.SPIRAL_APEX - 0.10) or (max_dx_n > smh_analysis.SPIRAL_APEX - 0.10)
            if not head_bad and not spiral_bad:
                break
            if spiral_bad:
                n["x"] = round(float(n["x"]) * 0.90, 3)
                for seg in n["rail"]:
                    seg[0] = round(float(seg[0]) * 0.90, 3)
            if head_bad:
                min_i = int(np.argmin(hd))
                bad_b = float(crv[min_i, 2])
                if abs(float(n["beat"]) - bad_b) <= 1.5 and n["y"] > -0.45:
                    n["y"] = round(min(float(n["y"]) - 0.85, -0.45), 3)
                for seg in n["rail"]:
                    if abs(float(seg[2]) - bad_b) <= 1.5 and seg[1] > -0.45:
                        seg[1] = round(min(float(seg[1]) - 0.85, -0.45), 3)


def refine_hand_flow(
    notes: list[dict], walls: list[dict], bpm: float, diff_name: str, analysis: dict | None,
) -> tuple[list[dict], dict]:
    """全色の接続を補正し、元譜面にない物理違反が生じた候補を棄却する。"""
    spb = 60.0 / bpm
    cap = auditor.THRESHOLDS.get(diff_name, auditor.THRESHOLDS["Hard"])["max_hand_speed_sq_s"]
    parents = auditor._classify_rail_beat_plots(notes)[0]
    candidate = copy.deepcopy(notes)
    flow = HandFlow(candidate, parents, spb, cap)
    before = flow.metrics()
    changed = flow.refine(lambda hand, b, x, y: wall_safe_xy(hand, b, x, y, walls, spb))
    after = flow.metrics()
    accept = all(after[key] <= before[key] for key in (
        "rail_curve_overspeed", "both_transition_overspeed", "fast_reversals",
    ))
    if changed and accept and len(notes) >= 10:
        report = auditor.audit_difficulty(diff_name, {"notes": candidate, "walls": walls},
                                          bpm, int((analysis or {}).get("offset_ms", 0)), analysis)
        m = report["metrics"]
        accept = not m["smh_warnings"] and not any(m[key] for key in (
            "spatial_collisions", "same_hand_micro_overlap", "over_speed_count", "sustained_cross_runs",
            "wall_opposite_side_notes", "rail_plot_off_curve_count", "special_hand_conflicts",
            "unsafe_cross_collisions", "wall_conflicts",
        ))
    return (candidate if accept else notes), {
        "changed": changed if accept else 0, "before": before, "after": after if accept else before,
    }


def repair_difficulty_playability(
    diff_data: dict[str, Any],
    bpm: float,
    analysis: dict[str, Any] | None = None,
    *,
    diff_name: str = "Master",
    max_v: float | None = None,
    allow_cross: bool = True,
    max_rounds: int = 6,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """実機プレイアビリティ監査 → 原因別自動修正 → 再監査の自律収束ループを実行する。"""
    spb = 60.0 / bpm
    th = auditor.THRESHOLDS.get(diff_name, auditor.THRESHOLDS["Master"])
    hard_speed_cap = float(th["max_hand_speed_sq_s"])
    if max_v is None:
        max_v = hard_speed_cap * 0.88
    else:
        max_v = min(float(max_v), hard_speed_cap * 0.90)

    notes = [dict(n) for n in diff_data.get("notes", [])]
    for n in notes:
        if "rail" in n:
            n["rail"] = [list(s) for s in n["rail"]]
    walls = [dict(w) for w in diff_data.get("walls", [])]

    # Step 0: 壁オフセットキーを x / y へ正規化（offset_x / offset_y 欠落バグを根絶）
    for w in walls:
        wtype = w["type"]
        def_x, def_y = WALL_COMFORT.get(wtype, (0.0, 0.0))
        wx = float(w.get("x", w.get("offset_x", def_x)))
        wy = float(w.get("y", w.get("offset_y", def_y)))
        w["x"] = round(wx, 3)
        w["y"] = round(wy, 3)
        w.pop("offset_x", None)
        w.pop("offset_y", None)

    notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    walls.sort(key=lambda w: float(w["beat"]))

    # 拍単位の実音アクセント強度マップ（欠落ライン上テンポ点の補完位置決定に使用）
    bf_accent: dict[int, float] = {}
    if analysis and analysis.get("beat_features"):
        for bf in analysis["beat_features"]:
            bf_accent[int(bf["beat"])] = float(bf.get("sync_accent", bf.get("energy", 0.5)))

    repair_log: list[str] = []
    for rnd in range(max_rounds):
        notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
        walls.sort(key=lambda w: float(w["beat"]))
        for n in notes:
            n.pop("_is_rail_plot", None)

        insp = auditor.inspect_playability({"notes": notes, "walls": walls}, bpm, analysis=analysis, diff_name=diff_name)
        issues = insp["issues"]
        if not issues:
            # プレイアビリティ違反 0 件でも、最終 SMH＆衝突収束だけは 1 回保証して抜ける
            if rnd > 0:
                break

        # (A) 無理な連続壁の間引き（tight_wall / wall_rapid_lr_flip / wall_rapid_crouch）
        drop_walls: set[int] = set()
        for iss in issues:
            if iss["kind"] in ("tight_wall", "wall_rapid_lr_flip", "wall_rapid_crouch"):
                drop_walls.add(int(iss["wall_idx"]))
        if drop_walls:
            walls = [w for wi, w in enumerate(walls) if wi not in drop_walls]
            repair_log.append(f"r{rnd}: dropped {len(drop_walls)} unrealistic walls")

        # (B) 持続クロスの外科的アンラップ（最初のアクセント1打点以外を通常左右配置へ展開！Note-on-Rail親レールも連動！）
        unwrap_ids: set[int] = set()
        for iss in issues:
            if iss["kind"] == "sustained_cross":
                for nid in iss.get("unwrap_note_idxs", []):
                    unwrap_ids.add(int(nid))
        if unwrap_ids:
            plot_parent_b = auditor._classify_rail_beat_plots(notes)[0]
            for nid in sorted(unwrap_ids):
                if 0 <= nid < len(notes):
                    n = notes[nid]
                    nb_u = float(n["beat"])
                    # 壁近傍かどうかを確認し、壁回避方向と矛盾しない非クロス左右位置へ展開
                    near_side_wall = None
                    for w in walls:
                        if abs((nb_u - float(w["beat"])) * spb) <= 0.80:
                            if w["type"] in ("wall_left", "angle_left"):
                                near_side_wall = "left_wall"
                                break
                            if w["type"] in ("wall_right", "angle_right"):
                                near_side_wall = "right_wall"
                                break
                    if n["type"] == "right":
                        tx = 2.85 if near_side_wall == "left_wall" else (-0.95 if near_side_wall == "right_wall" else max(abs(float(n["x"])), 1.55))
                        n["x"] = round(tx, 3)
                        for seg in n.get("rail", []):
                            seg[0] = round(2.65 if near_side_wall == "left_wall" else (-0.95 if near_side_wall == "right_wall" else max(abs(float(seg[0])), 1.45)), 3)
                    elif n["type"] == "left":
                        tx = 0.95 if near_side_wall == "left_wall" else (-2.85 if near_side_wall == "right_wall" else -max(abs(float(n["x"])), 1.55))
                        n["x"] = round(tx, 3)
                        for seg in n.get("rail", []):
                            seg[0] = round(0.95 if near_side_wall == "left_wall" else (-2.65 if near_side_wall == "right_wall" else -max(abs(float(seg[0])), 1.45)), 3)
                    # Note-on-Rail 点なら親レールの該当時刻近傍ノードも通常側へ展開（再スナップ戻りを根絶！）
                    if nid in plot_parent_b:
                        pid = plot_parent_b[nid]
                        pn = notes[pid]
                        if pn["type"] == "right":
                            rx_safe = 2.65 if near_side_wall == "left_wall" else (-0.95 if near_side_wall == "right_wall" else 1.45)
                            if abs(float(pn["beat"]) - nb_u) <= 0.75:
                                pn["x"] = round(max(float(pn["x"]), rx_safe) if near_side_wall != "right_wall" else min(max(float(pn["x"]), -1.65), -0.75), 3)
                            for seg in pn.get("rail", []):
                                if abs(float(seg[2]) - nb_u) <= 0.75:
                                    seg[0] = round(max(float(seg[0]), rx_safe) if near_side_wall != "right_wall" else min(max(float(seg[0]), -1.65), -0.75), 3)
                        elif pn["type"] == "left":
                            lx_safe = 0.95 if near_side_wall == "left_wall" else (-2.65 if near_side_wall == "right_wall" else -1.45)
                            if abs(float(pn["beat"]) - nb_u) <= 0.75:
                                pn["x"] = round(min(float(pn["x"]), lx_safe) if near_side_wall != "left_wall" else max(min(float(pn["x"]), 1.65), 0.75), 3)
                            for seg in pn.get("rail", []):
                                if abs(float(seg[2]) - nb_u) <= 0.75:
                                    seg[0] = round(min(float(seg[0]), lx_safe) if near_side_wall != "left_wall" else max(min(float(seg[0]), 1.65), 0.75), 3)
            repair_log.append(f"r{rnd}: unwrapped {len(unwrap_ids)} sustained-cross notes")

        # (C) 明確な無音・休符ブレイク拍の誤配置間引き（専用フィニッシュ _ending_lock は保護！）
        if insp["quiet_rest_intrusion_pct"] > float(th.get("max_quiet_rest_intrusion_pct", 12.0)):
            drop_rest = {
                int(iss["note_idx"])
                for iss in issues
                if iss["kind"] == "quiet_rest_note" and not notes[int(iss["note_idx"])].get("_ending_lock")
            }
            if drop_rest:
                notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_rest]
                repair_log.append(f"r{rnd}: removed {len(drop_rest)} quiet-rest notes")
                notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
                # インデックスが変わったので再検査して次ステップへ
                insp = auditor.inspect_playability({"notes": notes, "walls": walls}, bpm, analysis=analysis, diff_name=diff_name)
                issues = insp["issues"]

        # (D) 長尺ライン(>=2.0拍)のテンポ同期点欠落を自動補完！
        added_plots = 0
        for iss in issues:
            if iss["kind"] == "long_rail_missing_plot":
                r_idx = int(iss["note_idx"])
                if not (0 <= r_idx < len(notes)) or not notes[r_idx].get("rail"):
                    continue
                rn = notes[r_idx]
                rs = float(rn["beat"])
                pts = np.array(
                    [[float(rn["x"]), float(rn["y"]), rs]] + [[float(s[0]), float(s[1]), float(s[2])] for s in rn["rail"]],
                    dtype=float,
                )
                re = float(pts[-1, 2])
                # 整拍候補（始点+0.5拍 〜 終点-0.25拍）から音楽アクセント最強拍へ 1〜2 点をプロット！
                cand_beats = [float(b) for b in range(int(math.ceil(rs + 0.5)), int(math.floor(re - 0.25)) + 1)]
                if not cand_beats and re - rs >= 1.2:
                    cand_beats = [round((rs + re) * 0.5 * 4.0) / 4.0]
                cand_beats.sort(key=lambda bv: bf_accent.get(int(round(bv)), 0.5), reverse=True)
                for pb in cand_beats[:2]:
                    snapped = smh_rails.interpolate_spline(pts, [pb])[0]
                    notes.append(
                        {
                            "beat": round(pb, 3),
                            "type": rn["type"],
                            "x": round(float(snapped[0]), 3),
                            "y": round(float(snapped[1]), 3),
                            "_is_rail_plot": True,
                        }
                    )
                    added_plots += 1
        if added_plots:
            repair_log.append(f"r{rnd}: added {added_plots} tempo-synced rail plots")

        # (E) 壁前後安全スライド＋壁前予兆誘導＋SMH スプライン曲線安全
        _enforce_smh_rail_curves(notes, walls, spb)
        notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
        notes = _snap_all_rail_plots(notes, walls, spb)

        # (F) 速度超過・空間衝突・同手重複・視界重なりの局所収束（Note-on-Rail 点は親レールと衝突させない！）
        plot_parent_map = auditor._classify_rail_beat_plots(notes)[0]
        # 1. 同手極短重複除去（Note-on-Rail 以外の重複、または同一レール上の極短 <108ms プロット点）
        keep_n: list[dict[str, Any]] = []
        last_hand: dict[str, tuple[float, float, float]] = {}
        last_plot_by_r: dict[int, float] = {}
        for idx_n, n in enumerate(notes):
            h = n["type"]
            t = float(n["beat"]) * spb
            x, y = float(n["x"]), float(n["y"])
            has_r = "rail" in n
            if idx_n in plot_parent_map:
                pr = plot_parent_map[idx_n]
                if pr in last_plot_by_r and (t - last_plot_by_r[pr]) < 0.115:
                    continue
                last_plot_by_r[pr] = t
                keep_n.append(n)
                continue
            prev = last_hand.get(h)
            if prev is not None:
                pt, px, py = prev
                dt = t - pt
                dist = math.hypot(x - px, y - py)
                if dt < 0.108 or (dt < 0.155 and dist < 1.28):
                    if (not has_r) and (not n.get("_ending_lock")):
                        continue
            keep_n.append(n)
            end_t = float(n["rail"][-1][2]) * spb if has_r else t
            end_x = float(n["rail"][-1][0]) if has_r else x
            end_y = float(n["rail"][-1][1]) if has_r else y
            last_hand[h] = (end_t, end_x, end_y)
        notes = keep_n

        # 2. 速度上限＆空間衝突ゼロ収束
        for _p in range(4):
            plot_parent_map = auditor._classify_rail_beat_plots(notes)[0]
            drop_ids: set[int] = set()
            # 速度上限緩和（ヘッド＆レール内部節点）
            for hand in ("right", "left", "single", "both"):
                seq_idx = [idx for idx, n in enumerate(notes) if n["type"] == hand and idx not in plot_parent_map]
                for i1, i2 in zip(seq_idx, seq_idx[1:]):
                    if i1 in drop_ids or i2 in drop_ids:
                        continue
                    a, b = notes[i1], notes[i2]
                    t1 = float(a["rail"][-1][2]) * spb if "rail" in a else float(a["beat"]) * spb
                    x1 = float(a["rail"][-1][0]) if "rail" in a else float(a["x"])
                    y1 = float(a["rail"][-1][1]) if "rail" in a else float(a["y"])
                    t2 = float(b["beat"]) * spb
                    dt = t2 - t1
                    if dt <= 1e-4 or dt > 1.2:
                        continue
                    dist = math.hypot(float(b["x"]) - x1, float(b["y"]) - y1)
                    if dist / dt > max_v * 0.92:
                        lim = max_v * dt * 0.84
                        ratio = lim / max(dist, 1e-4)
                        nx, ny = wall_safe_xy(hand, float(b["beat"]), x1 + (float(b["x"]) - x1) * ratio, y1 + (float(b["y"]) - y1) * ratio, walls, spb)
                        if math.hypot(nx - x1, ny - y1) / dt <= max_v * 0.95:
                            b["x"], b["y"] = round(nx, 3), round(ny, 3)
                        elif "rail" not in b:
                            drop_ids.add(i2)
                        elif "rail" not in a:
                            drop_ids.add(i1)

            # レール内部セグメントの速度チェック
            for ni, n in enumerate(notes):
                if ni in drop_ids or "rail" not in n:
                    continue
                px, py, pb = float(n["x"]), float(n["y"]), float(n["beat"])
                for seg in n["rail"]:
                    sb = float(seg[2])
                    dt_s = (sb - pb) * spb
                    if dt_s > 1e-4:
                        sx, sy = float(seg[0]), float(seg[1])
                        d_s = math.hypot(sx - px, sy - py)
                        if d_s / dt_s > max_v * 0.90:
                            lim_s = max_v * dt_s * 0.82
                            r_s = lim_s / max(d_s, 1e-4)
                            nsx, nsy = wall_safe_xy(n["type"], sb, px + (sx - px) * r_s, py + (sy - py) * r_s, walls, spb)
                            seg[0], seg[1] = round(nsx, 3), round(nsy, 3)
                    px, py, pb = float(seg[0]), float(seg[1]), float(seg[2])

            # 空間衝突ゼロ＆同時クロス上下分離（Note-on-Rail と親レールは除外）
            pts_f: list[tuple[float, int, str, int | None]] = []
            for ni, n in enumerate(notes):
                if ni in drop_ids:
                    continue
                pts_f.append((float(n["beat"]) * spb, ni, "head", None))
                for si, seg in enumerate(n.get("rail", [])):
                    pts_f.append((float(seg[2]) * spb, ni, "seg", si))
            pts_f.sort(key=lambda p: p[0])
            for i in range(len(pts_f)):
                t1, id1, k1, si1 = pts_f[i]
                if id1 in drop_ids:
                    continue
                n1 = notes[id1]
                x1, y1 = (float(n1["x"]), float(n1["y"])) if k1 == "head" else (float(n1["rail"][si1][0]), float(n1["rail"][si1][1]))
                b1 = float(n1["beat"]) if k1 == "head" else float(n1["rail"][si1][2])
                for j in range(i + 1, len(pts_f)):
                    t2, id2, k2, si2 = pts_f[j]
                    if t2 - t1 > 0.145:
                        break
                    if id1 == id2 or id2 in drop_ids:
                        continue
                    if plot_parent_map.get(id1) == id2 or plot_parent_map.get(id2) == id1:
                        continue
                    if plot_parent_map.get(id1) is not None and plot_parent_map.get(id1) == plot_parent_map.get(id2):
                        continue
                    n2 = notes[id2]
                    x2, y2 = (float(n2["x"]), float(n2["y"])) if k2 == "head" else (float(n2["rail"][si2][0]), float(n2["rail"][si2][1]))
                    b2 = float(n2["beat"]) if k2 == "head" else float(n2["rail"][si2][2])
                    dist_f = math.hypot(x2 - x1, y2 - y1)
                    is_cross = (
                        {n1["type"], n2["type"]} == {"right", "left"}
                        and ((n1["type"] == "right" and x1 < x2 - 0.35) or (n2["type"] == "right" and x2 < x1 - 0.35))
                    )
                    need_fix = ((t2 - t1 <= 0.115) and dist_f < 1.56) or (is_cross and abs(y2 - y1) < 1.85)
                    if not need_fix:
                        continue
                    if is_cross and allow_cross:
                        r_n, r_k, r_si, r_b = (n1, k1, si1, b1) if n1["type"] == "right" else (n2, k2, si2, b2)
                        l_n, l_k, l_si, l_b = (n2, k2, si2, b2) if n1["type"] == "right" else (n1, k1, si1, b1)
                        rx_c, ry_c = (float(r_n["x"]), float(r_n["y"])) if r_k == "head" else (float(r_n["rail"][r_si][0]), float(r_n["rail"][r_si][1]))
                        lx_c, ly_c = (float(l_n["x"]), float(l_n["y"])) if l_k == "head" else (float(l_n["rail"][l_si][0]), float(l_n["rail"][l_si][1]))
                        if ry_c >= ly_c:
                            rx_n, ry_n = wall_safe_xy("right", r_b, rx_c, max(ry_c, 0.90), walls, spb)
                            lx_n, ly_n = wall_safe_xy("left", l_b, lx_c, min(ly_c, -1.55), walls, spb)
                        else:
                            rx_n, ry_n = wall_safe_xy("right", r_b, rx_c, min(ry_c, -1.55), walls, spb)
                            lx_n, ly_n = wall_safe_xy("left", l_b, lx_c, max(ly_c, 0.90), walls, spb)
                        if abs(ry_n - ly_n) >= 1.85 and math.hypot(rx_n - lx_n, ry_n - ly_n) >= 1.56:
                            if r_k == "head":
                                r_n["x"], r_n["y"] = round(rx_n, 3), round(ry_n, 3)
                            else:
                                r_n["rail"][r_si][0], r_n["rail"][r_si][1] = round(rx_n, 3), round(ry_n, 3)
                            if l_k == "head":
                                l_n["x"], l_n["y"] = round(lx_n, 3), round(ly_n, 3)
                            else:
                                l_n["rail"][l_si][0], l_n["rail"][l_si][1] = round(lx_n, 3), round(ly_n, 3)
                        else:
                            drop_ids.add(id2 if "rail" not in n2 else (id1 if "rail" not in n1 else id2))
                    else:
                        if id2 in plot_parent_map:
                            drop_ids.add(id2)
                        elif id1 in plot_parent_map:
                            drop_ids.add(id1)
                        else:
                            mid_x = 0.5 * (x1 + x2)
                            s1 = 1.0 if (n1["type"] == "right" or (n1["type"] != "left" and x1 >= x2)) else -1.0
                            nx1, ny1 = wall_safe_xy(n1["type"], b1, mid_x + s1 * 1.05, y1, walls, spb)
                            nx2, ny2 = wall_safe_xy(n2["type"], b2, mid_x - s1 * 1.05, y2, walls, spb)
                            if math.hypot(nx2 - nx1, ny2 - ny1) >= 1.58:
                                if k1 == "head":
                                    n1["x"], n1["y"] = round(nx1, 3), round(ny1, 3)
                                else:
                                    n1["rail"][si1][0], n1["rail"][si1][1] = round(nx1, 3), round(ny1, 3)
                                if k2 == "head":
                                    n2["x"], n2["y"] = round(nx2, 3), round(ny2, 3)
                                else:
                                    n2["rail"][si2][0], n2["rail"][si2][1] = round(nx2, 3), round(ny2, 3)
                            else:
                                drop_ids.add(id2 if "rail" not in n2 else (id1 if "rail" not in n1 else id2))
            if drop_ids:
                notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_ids]
            _enforce_smh_rail_curves(notes, walls, spb)
            notes = _snap_all_rail_plots(notes, walls, spb)

        # 3. 視界重なり解消（Note-on-Rail 以外の単発：ドット→ドット および ドット→レール頭 の双方を安全に分離！）
        plot_parent_map = auditor._classify_rail_beat_plots(notes)[0]
        for i in range(len(notes)):
            if i in plot_parent_map:
                continue
            n1 = notes[i]
            t1 = float(n1["beat"]) * spb
            x1, y1 = float(n1["x"]), float(n1["y"])
            for j in range(i + 1, len(notes)):
                if j in plot_parent_map:
                    continue
                n2 = notes[j]
                dt = float(n2["beat"]) * spb - t1
                if dt > 0.34:
                    break
                if dt < 0.055:
                    continue
                x2, y2 = float(n2["x"]), float(n2["y"])
                if math.hypot(x2 - x1, y2 - y1) >= 0.84:
                    continue
                # 後ろがドットなら後ろを動かし、後ろがレールで前がドットなら前を動かす（レール形状は壊さない！）
                if "rail" not in n2:
                    ang_s = (0.65 if n2["type"] == "right" else 2.49) + (j % 4) * 0.55
                    for a_try in (ang_s, ang_s + math.pi, ang_s + math.pi * 0.5, ang_s - math.pi * 0.5):
                        cx, cy = wall_safe_xy(n2["type"], float(n2["beat"]), x1 + 1.05 * math.cos(a_try), y1 + 1.05 * math.sin(a_try), walls, spb)
                        if math.hypot(cx - x1, cy - y1) >= 0.86:
                            n2["x"], n2["y"] = round(cx, 3), round(cy, 3)
                            break
                elif "rail" not in n1:
                    ang_s = (0.65 if n1["type"] == "right" else 2.49) + (i % 4) * 0.55
                    for a_try in (ang_s, ang_s + math.pi, ang_s + math.pi * 0.5, ang_s - math.pi * 0.5):
                        cx, cy = wall_safe_xy(n1["type"], float(n1["beat"]), x2 + 1.05 * math.cos(a_try), y2 + 1.05 * math.sin(a_try), walls, spb)
                        if math.hypot(cx - x2, cy - y2) >= 0.86:
                            n1["x"], n1["y"] = round(cx, 3), round(cy, 3)
                            x1, y1 = cx, cy
                            break

        # 親レール調整後に必ず Note-on-Rail 点を 0.000sq 再スナップし、残存する衝突/速度超過を最終ゼロ化
        notes = _snap_all_rail_plots(notes, walls, spb)
        for _fin_p in range(3):
            plot_parent_map = auditor._classify_rail_beat_plots(notes)[0]
            final_drop_col: set[int] = set()
            all_chk: list[tuple[float, float, float, int]] = []
            for ni, n in enumerate(notes):
                all_chk.append((float(n["beat"]) * spb, float(n["x"]), float(n["y"]), ni))
                for seg in n.get("rail", []):
                    all_chk.append((float(seg[2]) * spb, float(seg[0]), float(seg[1]), ni))
            all_chk.sort(key=lambda p: p[0])
            for i in range(len(all_chk)):
                t1, x1, y1, id1 = all_chk[i]
                if id1 in final_drop_col:
                    continue
                tp1 = notes[id1]["type"]
                for j in range(i + 1, len(all_chk)):
                    t2, x2, y2, id2 = all_chk[j]
                    if t2 - t1 > 0.145:
                        break
                    if id1 == id2 or id2 in final_drop_col:
                        continue
                    if plot_parent_map.get(id1) == id2 or plot_parent_map.get(id2) == id1:
                        continue
                    if plot_parent_map.get(id1) is not None and plot_parent_map.get(id1) == plot_parent_map.get(id2):
                        continue
                    tp2 = notes[id2]["type"]
                    d_ij = math.hypot(x2 - x1, y2 - y1)
                    is_bad_cross = (
                        {tp1, tp2} == {"right", "left"}
                        and ((tp1 == "right" and x1 < x2 - 0.45) or (tp2 == "right" and x2 < x1 - 0.45))
                        and abs(y2 - y1) < 1.35
                        and d_ij < 1.80
                    )
                    if ((t2 - t1 <= 0.11) and d_ij < 1.50) or is_bad_cross:
                        if id2 in plot_parent_map:
                            final_drop_col.add(id2)
                        elif id1 in plot_parent_map:
                            final_drop_col.add(id1)
                        elif notes[id2].get("_ending_lock") and not notes[id1].get("_ending_lock"):
                            final_drop_col.add(id1)
                        elif notes[id1].get("_ending_lock") and not notes[id2].get("_ending_lock"):
                            final_drop_col.add(id2)
                        elif "rail" not in notes[id2]:
                            final_drop_col.add(id2)
                        elif "rail" not in notes[id1]:
                            final_drop_col.add(id1)
                        else:
                            final_drop_col.add(id2)
            # レール終端→次ヘッドおよびレール内部セグメントの厳密速度上限＆同手極短重複ゼロ最終チェック
            for hand in ("right", "left", "single", "both"):
                seq_idx = [idx for idx, n in enumerate(notes) if n["type"] == hand and idx not in plot_parent_map and idx not in final_drop_col]
                for i1, i2 in zip(seq_idx, seq_idx[1:]):
                    a, b = notes[i1], notes[i2]
                    t1 = float(a["rail"][-1][2]) * spb if "rail" in a else float(a["beat"]) * spb
                    x1 = float(a["rail"][-1][0]) if "rail" in a else float(a["x"])
                    y1 = float(a["rail"][-1][1]) if "rail" in a else float(a["y"])
                    t2 = float(b["beat"]) * spb
                    dt = t2 - t1
                    if 1e-4 < dt <= 1.2:
                        d_ab = math.hypot(float(b["x"]) - x1, float(b["y"]) - y1)
                        if (dt < 0.105 or (dt < 0.155 and d_ab < 1.28)) and ("rail" not in b):
                            if b.get("_ending_lock") and not a.get("_ending_lock") and ("rail" not in a):
                                final_drop_col.add(i1)
                            else:
                                final_drop_col.add(i2)
                            continue
                        if d_ab / dt > hard_speed_cap * 0.94:
                            lim = hard_speed_cap * dt * 0.84
                            r_ab = lim / max(d_ab, 1e-4)
                            nx, ny = wall_safe_xy(hand, float(b["beat"]), x1 + (float(b["x"]) - x1) * r_ab, y1 + (float(b["y"]) - y1) * r_ab, walls, spb)
                            nd_ab = math.hypot(nx - x1, ny - y1)
                            if (dt < 0.155 and nd_ab < 1.28) and ("rail" not in b):
                                if b.get("_ending_lock") and not a.get("_ending_lock") and ("rail" not in a):
                                    final_drop_col.add(i1)
                                else:
                                    final_drop_col.add(i2)
                            elif nd_ab / dt <= hard_speed_cap * 0.96:
                                b["x"], b["y"] = round(nx, 3), round(ny, 3)
                            elif "rail" not in b and not b.get("_ending_lock"):
                                final_drop_col.add(i2)
            if not final_drop_col:
                break
            notes = [n for ni, n in enumerate(notes) if ni not in final_drop_col]
            notes = _snap_all_rail_plots(notes, walls, spb)

    notes, flow_summary = refine_hand_flow(notes, walls, bpm, diff_name, analysis)
    for n in notes:
        n.pop("_is_rail_plot", None)
        n.pop("_cross", None)
        n.pop("_pose_lock", None)
        n.pop("_ending_lock", None)
        n.pop("_vocal_dyn", None)
    notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    walls.sort(key=lambda w: float(w["beat"]))

    final_insp = auditor.inspect_playability({"notes": notes, "walls": walls}, bpm, analysis=analysis, diff_name=diff_name)
    return {"notes": notes, "walls": walls}, {
        "rounds_used": rnd + 1,
        "remaining_issues": (final_insp["issue_count"] + flow_summary["after"]["both_transition_overspeed"]
                             + flow_summary["after"]["rail_curve_overspeed"]),
        "hand_flow": flow_summary,
        "log": repair_log,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="譜面JSONの実機プレイアビリティ自動修正 (v12)")
    ap.add_argument("chart", type=Path, help="対象の .chart.json")
    ap.add_argument("--analysis", type=Path, default=None, help="対応する .analysis.json")
    ap.add_argument("--out", type=Path, default=None, help="出力先（省略時は上書き）")
    args = ap.parse_args()

    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    analysis = (
        json.loads(args.analysis.read_text(encoding="utf-8"))
        if (args.analysis and args.analysis.is_file())
        else None
    )
    bpm = float(chart["bpm"])
    summary: dict[str, Any] = {}
    for dname, ddata in chart.get("difficulties", {}).items():
        fixed, info = repair_difficulty_playability(
            ddata,
            bpm,
            analysis=analysis,
            diff_name=dname,
            allow_cross=(dname not in ("Easy", "Normal")),
        )
        chart["difficulties"][dname] = fixed
        summary[dname] = info

    out_path = args.out or args.chart
    out_path.write_text(json.dumps(chart, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
