"""SMH公式物理チェッカー・v17実機プレイアビリティ（ボーカル音節楽譜±55ms適合率/再現率/無音誤配置/真の声量強弱ダイナミクス・曲終端フィニッシュ品質・点線レール禁止・明確な間×大空間切り替え＆対角スラッシュ・決めポーズ・6ステム主役同期・13種編曲同期・ライン＆テンポ点・持続クロス禁止・壁物理リアリズム・モチーフ再現性）を厳格監査するスクリプト (v17)。"""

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
from synth_mapping_helper import rails as smh_rails
from synth_mapping_helper import synth_format

if __package__:
    from .hand_flow import HandFlow
else:
    from hand_flow import HandFlow

GRID_CM = 13.65

# Synth Riders 実機基準＋v15（点線レール廃止・拍合わせ×明確な間×大空間切り替え・決めポーズ・対角スラッシュ・左右独立）
THRESHOLDS: dict[str, dict[str, float]] = {
    "Easy": {
        "min_nps": 0.90,
        "max_nps": 2.10,
        "min_effective_eps": 0.85,
        "min_peak_4s_nps": 1.6,
        "max_hand_speed_sq_s": 17.5,
        "min_p90_speed_sq_s": 4.5,
        "min_phrase_span_cm": 48.0,
        "min_motion_m_per_min": 24.0,
        "max_reversal_pct": 28.0,
        "max_fast_y_vib_pct": 4.0,
        "max_center_static_pct": 62.0,
        "min_body_sway_x_std": 1.10,
        "min_macro_y_std": 0.45,
        "max_visual_overlap_pct": 3.0,
        "min_section_contrast": 1.18,
        "max_dense_dot_run_len": 4,
        "max_dense_dot_share_pct": 0.0,
        "min_clear_breath_ratio_pct": 90.0,
        "min_space_snap_rate_pct": 28.0,
        "min_diagonal_slashes": 6,
        "min_pose_impacts": 10,
        "min_ioi_entropy": 1.05,
        "min_walls_per_min": 1.2,
        "max_walls_per_min": 6.5,
        "min_wall_gap_sec": 5.0,
        "min_wall_lr_flip_sec": 6.0,
        "min_wall_crouch_gap_sec": 5.5,
        "min_wall_types": 2,
        "max_alt_rl_ratio": 0.78,
        "min_safe_crosses": 0,
        "max_safe_crosses": 4,
        "max_sustained_cross_runs": 0,
        "max_cross_duration_sec": 0.65,
        "min_rail_time_coverage_pct": 32.0,
        "min_long_rail_plot_pct": 60.0,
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
        "min_honest_onset_pct": 68.0,
        "max_quiet_rest_intrusion_pct": 12.0,
        "min_energy_corr": 0.34,
        "min_motif_rhythm_sim": 0.50,
        "min_motif_pose_sim": 0.40,
        "min_vocal_peak_hit_pct": 30.0,
        "min_vocal_dynamics_ratio": 1.05,
    },
    "Normal": {
        "min_nps": 1.50,
        "max_nps": 2.95,
        "min_effective_eps": 1.35,
        "min_peak_4s_nps": 2.4,
        "max_hand_speed_sq_s": 21.5,
        "min_p90_speed_sq_s": 7.0,
        "min_phrase_span_cm": 54.0,
        "min_motion_m_per_min": 35.0,
        "max_reversal_pct": 28.0,
        "max_fast_y_vib_pct": 4.0,
        "max_center_static_pct": 58.0,
        "min_body_sway_x_std": 1.20,
        "min_macro_y_std": 0.50,
        "max_visual_overlap_pct": 3.0,
        "min_section_contrast": 1.22,
        "max_dense_dot_run_len": 4,
        "max_dense_dot_share_pct": 2.0,
        "min_clear_breath_ratio_pct": 82.0,
        "min_space_snap_rate_pct": 26.0,
        "min_diagonal_slashes": 10,
        "min_pose_impacts": 18,
        "min_ioi_entropy": 1.18,
        "min_walls_per_min": 1.8,
        "max_walls_per_min": 7.5,
        "min_wall_gap_sec": 4.5,
        "min_wall_lr_flip_sec": 5.5,
        "min_wall_crouch_gap_sec": 5.0,
        "min_wall_types": 3,
        "max_alt_rl_ratio": 0.72,
        "min_safe_crosses": 0,
        "max_safe_crosses": 6,
        "max_sustained_cross_runs": 0,
        "max_cross_duration_sec": 0.65,
        "min_rail_time_coverage_pct": 30.0,
        "min_long_rail_plot_pct": 65.0,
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
        "min_honest_onset_pct": 68.0,
        "max_quiet_rest_intrusion_pct": 12.0,
        "min_energy_corr": 0.36,
        "min_motif_rhythm_sim": 0.50,
        "min_motif_pose_sim": 0.40,
        "min_vocal_peak_hit_pct": 45.0,
        "min_vocal_dynamics_ratio": 1.12,
        "min_vocal_syllable_prec_pct": 80.0,
        "min_vocal_syllable_recall_pct": 38.0,
        "max_vocal_silence_intrusion_pct": 4.5,
    },
    "Hard": {
        "min_nps": 2.30,
        "max_nps": 4.10,
        "min_effective_eps": 2.00,
        "min_peak_4s_nps": 3.8,
        "max_hand_speed_sq_s": 28.5,
        "min_p90_speed_sq_s": 10.5,
        "min_phrase_span_cm": 64.0,
        "min_motion_m_per_min": 56.0,
        "max_reversal_pct": 28.0,
        "max_fast_y_vib_pct": 5.0,
        "max_center_static_pct": 56.0,
        "min_body_sway_x_std": 1.25,
        "min_macro_y_std": 0.55,
        "max_visual_overlap_pct": 3.5,
        "min_section_contrast": 1.24,
        "max_dense_dot_run_len": 5,
        "max_dense_dot_share_pct": 8.0,
        "min_clear_breath_ratio_pct": 66.0,
        "min_space_snap_rate_pct": 28.0,
        "min_diagonal_slashes": 18,
        "min_pose_impacts": 32,
        "min_ioi_entropy": 1.28,
        "min_walls_per_min": 2.2,
        "max_walls_per_min": 9.0,
        "min_wall_gap_sec": 3.8,
        "min_wall_lr_flip_sec": 4.8,
        "min_wall_crouch_gap_sec": 4.5,
        "min_wall_types": 4,
        "max_alt_rl_ratio": 0.68,
        "min_safe_crosses": 3,
        "max_safe_crosses": 20,
        "max_sustained_cross_runs": 0,
        "max_cross_duration_sec": 0.65,
        "min_rail_time_coverage_pct": 26.0,
        "min_long_rail_plot_pct": 65.0,
        "min_wiper_sways": 6,
        "min_rail_plus_hits": 12,
        "min_green_notes": 20,
        "min_green_rails": 4,
        "min_yellow_notes": 18,
        "min_yellow_rails": 4,
        "max_yellow_center_dot_pct": 30.0,
        "min_yellow_x_span_cm": 62.0,
        "min_pattern_variety": 8,
        "min_sync16_pct": 3.0,
        "min_honest_onset_pct": 66.0,
        "max_quiet_rest_intrusion_pct": 12.0,
        "min_energy_corr": 0.38,
        "min_motif_rhythm_sim": 0.52,
        "min_motif_pose_sim": 0.42,
        "min_vocal_peak_hit_pct": 64.0,
        "min_vocal_dynamics_ratio": 1.18,
        "min_vocal_syllable_prec_pct": 80.0,
        "min_vocal_syllable_recall_pct": 54.0,
        "max_vocal_silence_intrusion_pct": 4.5,
    },
    "Expert": {
        "min_nps": 3.25,
        "max_nps": 5.50,
        "min_effective_eps": 2.75,
        "min_peak_4s_nps": 5.2,
        "max_hand_speed_sq_s": 38.0,
        "min_p90_speed_sq_s": 15.0,
        "min_phrase_span_cm": 72.0,
        "min_motion_m_per_min": 84.0,
        "max_reversal_pct": 30.0,
        "max_fast_y_vib_pct": 5.5,
        "max_center_static_pct": 55.0,
        "min_body_sway_x_std": 1.30,
        "min_macro_y_std": 0.60,
        "max_visual_overlap_pct": 4.0,
        "min_section_contrast": 1.26,
        "max_dense_dot_run_len": 6,
        "max_dense_dot_share_pct": 14.0,
        "min_clear_breath_ratio_pct": 50.0,
        "min_space_snap_rate_pct": 30.0,
        "min_diagonal_slashes": 32,
        "min_pose_impacts": 52,
        "min_ioi_entropy": 1.35,
        "min_walls_per_min": 2.8,
        "max_walls_per_min": 11.0,
        "min_wall_gap_sec": 3.2,
        "min_wall_lr_flip_sec": 4.2,
        "min_wall_crouch_gap_sec": 4.5,
        "min_wall_types": 5,
        "max_alt_rl_ratio": 0.66,
        "min_safe_crosses": 6,
        "max_safe_crosses": 28,
        "max_sustained_cross_runs": 0,
        "max_cross_duration_sec": 0.65,
        "min_rail_time_coverage_pct": 24.0,
        "min_long_rail_plot_pct": 65.0,
        "min_wiper_sways": 10,
        "min_rail_plus_hits": 26,
        "min_green_notes": 26,
        "min_green_rails": 5,
        "min_yellow_notes": 24,
        "min_yellow_rails": 5,
        "max_yellow_center_dot_pct": 25.0,
        "min_yellow_x_span_cm": 70.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 7.0,
        "min_honest_onset_pct": 62.0,
        "max_quiet_rest_intrusion_pct": 12.0,
        "min_energy_corr": 0.40,
        "min_motif_rhythm_sim": 0.54,
        "min_motif_pose_sim": 0.44,
        "min_vocal_peak_hit_pct": 76.0,
        "min_vocal_dynamics_ratio": 1.20,
        "min_vocal_syllable_prec_pct": 78.0,
        "min_vocal_syllable_recall_pct": 66.0,
        "max_vocal_silence_intrusion_pct": 4.5,
    },
    "Master": {
        "min_nps": 4.25,
        "max_nps": 7.60,
        "min_effective_eps": 3.55,
        "min_peak_4s_nps": 6.8,
        "max_hand_speed_sq_s": 50.0,
        "min_p90_speed_sq_s": 20.0,
        "min_phrase_span_cm": 78.0,
        "min_motion_m_per_min": 112.0,
        "max_reversal_pct": 32.0,
        "max_fast_y_vib_pct": 6.0,
        "max_center_static_pct": 56.0,
        "min_body_sway_x_std": 1.30,
        "min_macro_y_std": 0.60,
        "max_visual_overlap_pct": 4.5,
        "min_section_contrast": 1.26,
        "max_dense_dot_run_len": 8,
        "max_dense_dot_share_pct": 20.0,
        "min_clear_breath_ratio_pct": 38.0,
        "min_space_snap_rate_pct": 28.0,
        "min_diagonal_slashes": 48,
        "min_pose_impacts": 75,
        "min_ioi_entropy": 1.35,
        "min_walls_per_min": 3.2,
        "max_walls_per_min": 13.5,
        "min_wall_gap_sec": 2.8,
        "min_wall_lr_flip_sec": 3.8,
        "min_wall_crouch_gap_sec": 4.5,
        "min_wall_types": 5,
        "max_alt_rl_ratio": 0.66,
        "min_safe_crosses": 8,
        "max_safe_crosses": 38,
        "max_sustained_cross_runs": 0,
        "max_cross_duration_sec": 0.65,
        "min_rail_time_coverage_pct": 22.0,
        "min_long_rail_plot_pct": 65.0,
        "min_wiper_sways": 14,
        "min_rail_plus_hits": 40,
        "min_green_notes": 34,
        "min_green_rails": 6,
        "min_yellow_notes": 32,
        "min_yellow_rails": 6,
        "max_yellow_center_dot_pct": 20.0,
        "min_yellow_x_span_cm": 78.0,
        "min_pattern_variety": 9,
        "min_sync16_pct": 10.0,
        "min_honest_onset_pct": 58.0,
        "max_quiet_rest_intrusion_pct": 12.0,
        "min_energy_corr": 0.40,
        "min_motif_rhythm_sim": 0.54,
        "min_motif_pose_sim": 0.44,
        "min_vocal_peak_hit_pct": 84.0,
        "min_vocal_dynamics_ratio": 1.22,
        "min_vocal_syllable_prec_pct": 76.0,
        "min_vocal_syllable_recall_pct": 76.0,
        "max_vocal_silence_intrusion_pct": 4.5,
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
        wx_rel = float(w.get("x", w.get("offset_x", 0.0)))
        wy_rel = float(w.get("y", w.get("offset_y", 0.0)))
        dc.walls[wb] = np.array(
            [[off[0] + wx_rel, off[1] + wy_rel, wb, wid, float(w.get("angle", 0.0))]],
            dtype=float,
        )
    return dc


def _classify_rail_beat_plots(
    notes: list[dict[str, Any]],
) -> tuple[dict[int, int], list[dict[str, Any]], dict[int, int], float, float]:
    """Synth Riders 公式 Note-on-Rail（ライン上テンポ同期プロット）を分類する。

    Returns:
      - plot_parent: {note_idx: parent_rail_note_idx} 正規ライン上テンポ点の親レールマップ
      - off_curve_issues: レール区間内の同色単発がスプライン軌道からズレている違反リスト
      - rail_plot_counts: {rail_note_idx: plot_count}
      - rail_time_cov_ratio: 全レールの時間和集合 / 曲全長
      - long_rail_plot_ratio: 長さ>=2.0拍のレールのうちテンポ点を持つ割合
    """
    rails_by_type: dict[str, list[tuple[int, float, float, np.ndarray]]] = {}
    rail_intervals_all: list[tuple[float, float]] = []
    rail_plot_counts: dict[int, int] = {}
    long_rail_ids: list[int] = []

    for idx_n, n in enumerate(notes):
        if n.get("rail"):
            b0 = float(n["beat"])
            pts = np.array([[float(n["x"]), float(n["y"]), b0]] + [[float(s[0]), float(s[1]), float(s[2])] for s in n["rail"]], dtype=float)
            b1 = float(pts[-1, 2])
            if b1 > b0 + 0.1:
                rails_by_type.setdefault(n["type"], []).append((idx_n, b0, b1, pts))
                rail_intervals_all.append((b0, b1))
                rail_plot_counts[idx_n] = 0
                if b1 - b0 >= 1.95:
                    long_rail_ids.append(idx_n)

    plot_parent: dict[int, int] = {}
    off_curve_issues: list[dict[str, Any]] = []
    for idx_n, n in enumerate(notes):
        if n.get("rail"):
            continue
        b = float(n["beat"])
        nx, ny = float(n["x"]), float(n["y"])
        for r_idx, rs, re, pts in rails_by_type.get(n["type"], ()):
            if rs + 0.08 <= b <= re - 0.04:
                try:
                    snapped = smh_rails.interpolate_spline(pts, [b])[0]
                    sx, sy = float(snapped[0]), float(snapped[1])
                except Exception:
                    sx, sy = float(pts[0, 0]), float(pts[0, 1])
                dist = math.hypot(nx - sx, ny - sy)
                if dist <= 0.16:
                    plot_parent[idx_n] = r_idx
                    rail_plot_counts[r_idx] = rail_plot_counts.get(r_idx, 0) + 1
                else:
                    off_curve_issues.append(
                        {
                            "kind": "rail_plot_off_curve",
                            "note_idx": idx_n,
                            "parent_rail_idx": r_idx,
                            "beat": round(b, 3),
                            "target_xy": [round(sx, 3), round(sy, 3)],
                            "dist": round(dist, 3),
                        }
                    )
                break

    # レール時間和集合カバー率
    if rail_intervals_all and notes:
        rail_intervals_all.sort()
        merged: list[list[float]] = []
        for s, e in rail_intervals_all:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        covered_beats = sum(e - s for s, e in merged)
        total_beats = max(1.0, max(float(n["beat"]) for n in notes) - min(float(n["beat"]) for n in notes))
        rail_time_cov_ratio = min(1.0, covered_beats / total_beats)
    else:
        rail_time_cov_ratio = 0.0

    long_rail_plot_ratio = (
        sum(1 for rid in long_rail_ids if rail_plot_counts.get(rid, 0) >= 1) / len(long_rail_ids)
        if long_rail_ids
        else 1.0
    )
    return plot_parent, off_curve_issues, rail_plot_counts, rail_time_cov_ratio, long_rail_plot_ratio


def _measure_section_motif_consistency(
    notes: list[dict[str, Any]],
    analysis: dict[str, Any] | None,
) -> dict[str, float | None]:
    """同一 motif_group（特にサビ1番 vs 2番/ラスサビ）の譜面再現性（リズム一致率 & 空間相関）を計測。"""
    if not analysis or not analysis.get("sections") or not notes:
        return {"chorus_rhythm_sim": None, "chorus_pose_sim": None, "all_motif_pairs": 0}
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in analysis["sections"]:
        gid = s.get("motif_group")
        if gid and (float(s["beat_end"]) - float(s["beat_start"])) >= 12.0:
            groups.setdefault(str(gid), []).append(s)

    vnotes_m = list(analysis.get("vocal_notes") or [])
    vmode_m = str((analysis.get("vocal_summary") or {}).get("mode", ""))
    c_rhy: list[float] = []
    c_pos: list[float] = []
    pair_cnt = 0
    for gid, secs in groups.items():
        if len(secs) < 2:
            continue
        is_ch = any(s.get("role") == "chorus" for s in secs)
        if not is_ch:
            continue
        anchor = secs[0]
        b0_a = float(anchor["beat_start"])
        len_a = float(anchor["beat_end"]) - b0_a
        for other in secs[1:]:
            if other.get("role") == "drop_chorus":
                continue
            b0_b = float(other["beat_start"])
            cmp_beats = min(16.0, len_a, float(other["beat_end"]) - b0_b)
            if cmp_beats < 12.0:
                continue
            L = int(round(cmp_beats * 2.0))  # 0.5拍解像度
            # v17: 元曲自体のボーカル音節リズムが大きく異なる別メロディ・別歌詞サビ同士（例: 英語ラップ部や無歌間奏）に
            #      無理やり同一リズムを強制するとボーカルズレの原因になるため、実歌唱メロディが反復しているペアのみ比較する！
            if vmode_m in ("vocal_pcenter_v17", "vocal_attack_multigrid_v18", "vocal_musical_grid_v20") and len(vnotes_m) >= 12:
                va_r = np.zeros(L)
                vb_r = np.zeros(L)
                for vn in vnotes_m:
                    vnb = float(vn["beat"])
                    if b0_a <= vnb < b0_a + cmp_beats:
                        va_r[min(L - 1, int(round((vnb - b0_a) * 2.0)))] = 1.0
                    if b0_b <= vnb < b0_b + cmp_beats:
                        vb_r[min(L - 1, int(round((vnb - b0_b) * 2.0)))] = 1.0
                if np.sum(va_r) >= 4 and np.sum(vb_r) >= 4:
                    voc_rhy_sim = float(np.sum((va_r > 0) & (vb_r > 0)) / max(1.0, float(np.sum((va_r > 0) | (vb_r > 0)))))
                    if voc_rhy_sim < 0.50:
                        continue
            ha = np.zeros(L)
            hb = np.zeros(L)
            xa = np.zeros((L, 4))  # rx, ry, lx, ly
            xb = np.zeros((L, 4))
            ma = np.zeros((L, 2))  # has_r, has_l
            mb = np.zeros((L, 2))
            for n in notes:
                bn = float(n["beat"])
                nt = n["type"]
                nx, ny = float(n["x"]), float(n["y"])
                if b0_a <= bn < b0_a + cmp_beats:
                    k = min(L - 1, int(round((bn - b0_a) * 2.0)))
                    ha[k] = 1.0
                    if nt in ("right", "single", "both"):
                        xa[k, 0], xa[k, 1], ma[k, 0] = nx, ny, 1.0
                    if nt in ("left", "both"):
                        xa[k, 2], xa[k, 3], ma[k, 1] = nx, ny, 1.0
                if b0_b <= bn < b0_b + cmp_beats:
                    k = min(L - 1, int(round((bn - b0_b) * 2.0)))
                    hb[k] = 1.0
                    if nt in ("right", "single", "both"):
                        xb[k, 0], xb[k, 1], mb[k, 0] = nx, ny, 1.0
                    if nt in ("left", "both"):
                        xb[k, 2], xb[k, 3], mb[k, 1] = nx, ny, 1.0
            rhy = float(np.sum((ha > 0) & (hb > 0)) / max(1.0, float(np.sum((ha > 0) | (hb > 0)))))
            ov_r = (ma[:, 0] > 0) & (mb[:, 0] > 0)
            ov_l = (ma[:, 1] > 0) & (mb[:, 1] > 0)
            v0_list, v1_list, v1m_list = [], [], []
            if np.any(ov_r):
                v0_list.append(xa[ov_r, 0:2].ravel())
                v1_list.append(xb[ov_r, 0:2].ravel())
                mir_r = xb[ov_r, 0:2].copy()
                mir_r[:, 0] *= -1.0
                v1m_list.append(mir_r.ravel())
            if np.any(ov_l):
                v0_list.append(xa[ov_l, 2:4].ravel())
                v1_list.append(xb[ov_l, 2:4].ravel())
                mir_l = xb[ov_l, 2:4].copy()
                mir_l[:, 0] *= -1.0
                v1m_list.append(mir_l.ravel())
            if v0_list:
                va = np.concatenate(v0_list)
                vb = np.concatenate(v1_list)
                vbm = np.concatenate(v1m_list)
                c_norm = float(np.dot(va, vb) / max(1e-6, float(np.linalg.norm(va) * np.linalg.norm(vb))))
                c_mir = float(np.dot(va, vbm) / max(1e-6, float(np.linalg.norm(va) * np.linalg.norm(vbm))))
                pos_sim = max(c_norm, c_mir)
            else:
                pos_sim = 0.0
            c_rhy.append(rhy)
            c_pos.append(pos_sim)
            pair_cnt += 1

    return {
        "chorus_rhythm_sim": round(float(np.mean(c_rhy)), 3) if c_rhy else None,
        "chorus_pose_sim": round(float(np.mean(c_pos)), 3) if c_pos else None,
        "all_motif_pairs": pair_cnt,
    }


def inspect_playability(
    diff_data: dict[str, Any],
    bpm: float,
    analysis: dict[str, Any] | None = None,
    diff_name: str = "Master",
) -> dict[str, Any]:
    """実機プレイアビリティ違反を箇所単位（note_idx / wall_idx / beat）で詳細検出する。
    generate_dance_chart.py の自動修正ループ（Auto-Repair Engine）が直接呼び出す。
    """
    notes = sorted(diff_data.get("notes", []), key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    walls = sorted(diff_data.get("walls", []), key=lambda w: float(w["beat"]))
    spb = 60.0 / bpm
    th = THRESHOLDS.get(diff_name, THRESHOLDS["Master"])

    issues: list[dict[str, Any]] = []
    plot_parent, off_curve_issues, rail_plot_counts, rail_time_cov, long_rail_plot_ratio = _classify_rail_beat_plots(notes)
    issues.extend(off_curve_issues)

    # 1. 長尺レール(>=2.0拍)のテンポ同期点欠落チェック
    for idx_n, n in enumerate(notes):
        if n.get("rail"):
            dur_b = float(n["rail"][-1][2]) - float(n["beat"])
            if dur_b >= 1.95 and rail_plot_counts.get(idx_n, 0) == 0:
                issues.append(
                    {
                        "kind": "long_rail_missing_plot",
                        "note_idx": idx_n,
                        "beat": round(float(n["beat"]), 3),
                        "end_beat": round(float(n["rail"][-1][2]), 3),
                    }
                )

    # 2. 持続クロス検出（2打点以上連続または >0.65s 継続するクロス区間を不格好として禁止！）
    r_events: list[tuple[float, float, float, int, bool]] = []
    l_events: list[tuple[float, float, float, int, bool]] = []
    for idx_n, n in enumerate(notes):
        if idx_n in plot_parent:
            continue
        t = float(n["beat"]) * spb
        is_r = bool(n.get("rail"))
        if n["type"] == "right":
            r_events.append((t, float(n["x"]), float(n["y"]), idx_n, is_r))
            for s in n.get("rail", []):
                r_events.append((float(s[2]) * spb, float(s[0]), float(s[1]), idx_n, True))
        elif n["type"] == "left":
            l_events.append((t, float(n["x"]), float(n["y"]), idx_n, is_r))
            for s in n.get("rail", []):
                l_events.append((float(s[2]) * spb, float(s[0]), float(s[1]), idx_n, True))
    r_events.sort(key=lambda e: e[0])
    l_events.sort(key=lambda e: e[0])

    # 時系列で右手・左手の近接ペアからクロス発生イベントと通常復帰イベントを追跡
    timeline_states: list[tuple[float, bool, int, int, bool]] = []  # (t, is_cross, r_idx, l_idx, is_rail_pt)
    for tr, xr, yr, r_idx, r_is_r in r_events:
        best_l = None
        best_dt = 0.34
        for tl, xl, yl, l_idx, l_is_r in l_events:
            dt = abs(tr - tl)
            if dt <= best_dt:
                best_dt = dt
                best_l = (tl, xl, yl, l_idx, l_is_r)
        if best_l is None:
            continue
        _, xl, _, l_idx, l_is_r = best_l
        if xr < xl - 0.30:
            timeline_states.append((tr, True, r_idx, l_idx, r_is_r or l_is_r))
        elif xr > xl + 0.45:
            timeline_states.append((tr, False, r_idx, l_idx, r_is_r or l_is_r))

    cross_runs: list[list[tuple[float, int, int, bool]]] = []
    cur_run: list[tuple[float, int, int, bool]] = []
    for t_s, is_c, r_idx, l_idx, is_rl in timeline_states:
        if is_c:
            if cur_run and (t_s - cur_run[-1][0]) > 1.15:
                cross_runs.append(cur_run)
                cur_run = [(t_s, r_idx, l_idx, is_rl)]
            else:
                cur_run.append((t_s, r_idx, l_idx, is_rl))
        else:
            if cur_run:
                cross_runs.append(cur_run)
                cur_run = []
    if cur_run:
        cross_runs.append(cur_run)

    sustained_cross_runs = 0
    max_cross_dur = 0.0
    max_cross_lim = float(th.get("max_cross_duration_sec", 0.65))
    for run in cross_runs:
        dur_r = run[-1][0] - run[0][0]
        uniq_pairs = list(dict.fromkeys((p[1], p[2]) for p in run))
        uniq_single_r = len({p[1] for p in run if not p[3]})
        if dur_r > max_cross_dur:
            max_cross_dur = dur_r
        # 持続クロス判定: 時間 > 0.65s、または異なるヘッド打点が2発以上連続でクロス状態のまま追従！
        if dur_r > max_cross_lim or (len(uniq_pairs) >= 2 and (dur_r > 0.30 or uniq_single_r >= 2)):
            sustained_cross_runs += 1
            issues.append(
                {
                    "kind": "sustained_cross",
                    "start_beat": round(run[0][0] / spb, 3),
                    "end_beat": round(run[-1][0] / spb, 3),
                    "duration_sec": round(dur_r, 3),
                    "keep_pair": list(uniq_pairs[0]),
                    "unwrap_note_idxs": sorted({idx for pair in uniq_pairs[1:] for idx in pair} | ({uniq_pairs[0][0], uniq_pairs[0][1]} if dur_r > max_cross_lim else set())),
                }
            )

    # 3. 壁の物理リアリズム検査
    wall_missing_offset = 0
    wall_rapid_lr_flip = 0
    wall_rapid_crouch = 0
    wall_opposite_notes = 0
    min_lr_flip = float(th.get("min_wall_lr_flip_sec", 4.2))
    min_crouch_gap = float(th.get("min_wall_crouch_gap_sec", 4.5))
    min_w_gap = float(th.get("min_wall_gap_sec", 3.0))

    for wi, w in enumerate(walls):
        if ("offset_x" in w or "offset_y" in w) and ("x" not in w and "y" not in w):
            wall_missing_offset += 1
            issues.append({"kind": "wall_missing_offset", "wall_idx": wi, "beat": round(float(w["beat"]), 3)})

    for wi in range(1, len(walls)):
        w1, w2 = walls[wi - 1], walls[wi]
        dt_w = (float(w2["beat"]) - float(w1["beat"])) * spb
        t1, t2 = w1["type"], w2["type"]
        if dt_w < min_w_gap:
            issues.append({"kind": "tight_wall", "wall_idx": wi, "beat": round(float(w2["beat"]), 3), "dt_sec": round(dt_w, 2)})
        if dt_w < min_lr_flip and (("left" in t1 and "right" in t2) or ("right" in t1 and "left" in t2)):
            wall_rapid_lr_flip += 1
            issues.append({"kind": "wall_rapid_lr_flip", "wall_idx": wi, "beat": round(float(w2["beat"]), 3), "dt_sec": round(dt_w, 2)})
        if dt_w < min_crouch_gap and t1 == "crouch" and t2 == "crouch":
            wall_rapid_crouch += 1
            issues.append({"kind": "wall_rapid_crouch", "wall_idx": wi, "beat": round(float(w2["beat"]), 3), "dt_sec": round(dt_w, 2)})

    for wi, w in enumerate(walls):
        wb = float(w["beat"])
        wt_s = wb * spb
        wtype = w["type"]
        for ni, n in enumerate(notes):
            # ヘッドとレール節点の双方をチェック
            pts_chk = [("head", None, float(n["beat"]), float(n["x"]), float(n["y"]))]
            for si, seg in enumerate(n.get("rail", [])):
                pts_chk.append(("seg", si, float(seg[2]), float(seg[0]), float(seg[1])))
            for kind_p, si, nb, nx, ny in pts_chk:
                if abs(nb * spb - wt_s) > 0.68:
                    continue
                bad = (
                    (wtype == "crouch" and ny > 0.35)
                    or (wtype in ("wall_left", "angle_left") and nx < -0.25)
                    or (wtype in ("wall_right", "angle_right") and nx > 0.25)
                    or (wtype == "center" and abs(nx) < 1.50)
                )
                if bad:
                    wall_opposite_notes += 1
                    issues.append(
                        {
                            "kind": "wall_opposite_note",
                            "wall_idx": wi,
                            "wall_type": wtype,
                            "note_idx": ni,
                            "part": kind_p,
                            "seg_idx": si,
                            "beat": round(nb, 3),
                        }
                    )

    # 4. 明確な休符・無音ブレイク拍への誤配置チェック
    quiet_rest_beats = {
        int(bf["beat"])
        for bf in (analysis.get("beat_features", []) if analysis else [])
        if bf.get("is_musical_rest")
    }
    rest_intrusion_notes = 0
    if quiet_rest_beats:
        for ni, n in enumerate(notes):
            if n.get("rail") or ni in plot_parent:
                continue
            b_int = int(round(float(n["beat"])))
            if b_int in quiet_rest_beats and float(n["beat"]) > 1.0:
                rest_intrusion_notes += 1
                issues.append({"kind": "quiet_rest_note", "note_idx": ni, "beat": round(float(n["beat"]), 3)})
    quiet_rest_intrusion_pct = (
        (rest_intrusion_notes / max(1, len(quiet_rest_beats))) * 100.0 if quiet_rest_beats else 0.0
    )

    return {
        "issues": issues,
        "issue_count": len(issues),
        "plot_parent": plot_parent,
        "rail_plot_counts": rail_plot_counts,
        "rail_time_coverage_pct": round(rail_time_cov * 100.0, 1),
        "long_rail_plot_pct": round(long_rail_plot_ratio * 100.0, 1),
        "rail_plot_off_curve_count": len(off_curve_issues),
        "sustained_cross_runs": sustained_cross_runs,
        "max_cross_duration_sec": round(max_cross_dur, 2),
        "wall_missing_offset_count": wall_missing_offset,
        "wall_rapid_lr_flip_count": wall_rapid_lr_flip,
        "wall_rapid_crouch_count": wall_rapid_crouch,
        "wall_opposite_side_notes": wall_opposite_notes,
        "quiet_rest_intrusion_pct": round(quiet_rest_intrusion_pct, 1),
    }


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
                    or float(se.get("salience", 0.0)) >= 0.34
                    or float(se.get("vocal", 0.0)) >= 0.22
                    or float(se.get("guitar", 0.0)) >= 0.34
                    or float(se.get("bass", 0.0)) >= 0.36
                    or bool(se.get("is_unison", False))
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


def _measure_arrangement_sync(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    analysis: dict[str, Any] | None,
) -> dict[str, Any]:
    """v13 編曲イベント（13種）に対する実譜面の客観的反応率 (Arrangement Sync Rate) を計測する。"""
    if not analysis or not analysis.get("arrangement_events"):
        return {"checked": 0, "hits": 0, "sync_pct": None, "by_type": {}}

    evs = [
        e for e in analysis["arrangement_events"]
        if e.get("role") in ("primary", "modifier") and float(e.get("confidence", 0.0)) >= 0.62
    ]
    if not evs:
        return {"checked": 0, "hits": 0, "sync_pct": None, "by_type": {}}

    def _notes_in(b0: float, b1: float) -> list[dict[str, Any]]:
        return [n for n in notes if b0 - 0.12 <= float(n["beat"]) <= b1 + 0.12]

    def _has_double_near(b_ref: float, tol: float = 0.75) -> bool:
        near = _notes_in(b_ref - tol, b_ref + tol)
        by_b: dict[float, set[str]] = {}
        for n in near:
            bk = round(float(n["beat"]) * 4.0) / 4.0
            by_b.setdefault(bk, set()).add(str(n["type"]))
        return any(("right" in ts and "left" in ts) or ("both" in ts) for ts in by_b.values())

    # 基準サビ平均密度（落ちサビ・転調比較用）
    secs = analysis.get("sections") or []
    ch_secs = [s for s in secs if s.get("role") == "chorus"]
    chorus_dens_list = [
        len(_notes_in(float(s["beat_start"]), float(s["beat_end"]))) / max(4.0, float(s["beat_end"]) - float(s["beat_start"]))
        for s in ch_secs
    ]
    chorus_avg_dens = float(np.mean(chorus_dens_list)) if chorus_dens_list else 1.5

    hits = 0
    by_type: dict[str, list[int]] = {}  # type -> [hits, total]
    for ev in evs:
        et = str(ev["type"])
        es, ee, er = float(ev["start_beat"]), float(ev["end_beat"]), float(ev["resolve_beat"])
        meta = ev.get("meta") or {}
        ns_win = _notes_in(es, max(ee, er))
        ok = False

        if et == "cut_in":
            ok = _has_double_near(0.0, tol=0.25) or any("rail" in n for n in _notes_in(0.0, 2.0))
        elif et == "key_change":
            anc_b = meta.get("anchor_beat")
            kc_ys = [float(n["y"]) for n in ns_win]
            ok = _has_double_near(er, tol=1.0) or (bool(kc_ys) and max(kc_ys) >= 2.0)
            if anc_b is not None and kc_ys:
                anc_ns = _notes_in(float(anc_b), float(anc_b) + min(32.0, ee - es))
                if anc_ns and float(np.mean(kc_ys)) >= float(np.mean([float(n["y"]) for n in anc_ns])) + 0.12:
                    ok = True
        elif et == "drop_chorus":
            dens = len(ns_win) / max(4.0, ee - es)
            w_in = sum(1 for w in walls if es <= float(w["beat"]) <= ee)
            ok = (dens <= chorus_avg_dens * 0.92) or (w_in == 0) or any("rail" in n for n in ns_win)
        elif et == "break_stop":
            val_ns = _notes_in(es + 0.25, er - 0.35)
            val_dens = len(val_ns) / max(1.0, (er - es))
            ok = _has_double_near(er, tol=1.0) or (val_dens <= chorus_avg_dens * 0.75)
        elif et == "kime":
            hbs = [float(h) for h in (meta.get("hit_beats") or [])]
            if hbs:
                matched = sum(1 for hb in hbs if _has_double_near(hb, tol=0.35) or bool(_notes_in(hb - 0.15, hb + 0.15)))
                ok = matched >= max(1, int(math.ceil(len(hbs) * 0.5)))
            else:
                ok = len(ns_win) >= 2
        elif et in ("reverse_cymbal", "riser_sweep", "filter_sweep", "dominant_motion"):
            has_r = any("rail" in n for n in _notes_in(es - 1.0, er))
            ys_w = [float(n["y"]) for n in _notes_in(es - 0.5, er + 1.0)]
            y_lift = (max(ys_w) - min(ys_w)) >= 1.2 if len(ys_w) >= 2 else False
            ok = has_r or _has_double_near(er, tol=1.0) or y_lift
        elif et in ("fill_in", "buildup"):
            tail_ns = _notes_in(max(es, er - 4.0), er + 0.5)
            ok = len(tail_ns) >= 3 or _has_double_near(er, tol=1.0)
        elif et == "pedal_point":
            has_r = any("rail" in n for n in ns_win)
            ok = has_r and len(ns_win) >= 3
        elif et == "crescendo":
            mid_b = 0.5 * (es + ee)
            n1 = _notes_in(es, mid_b)
            n2 = _notes_in(mid_b, ee)
            if n1 and n2:
                y1, y2 = float(np.mean([float(n["y"]) for n in n1])), float(np.mean([float(n["y"]) for n in n2]))
                x1, x2 = float(np.mean([abs(float(n["x"])) for n in n1])), float(np.mean([abs(float(n["x"])) for n in n2]))
                ok = (y2 >= y1 - 0.10) or (x2 >= x1 - 0.05) or (len(n2) >= len(n1))
            else:
                ok = bool(ns_win)

        bt = by_type.setdefault(et, [0, 0])
        bt[1] += 1
        if ok:
            hits += 1
            bt[0] += 1

    return {
        "checked": len(evs),
        "hits": hits,
        "sync_pct": round(100.0 * hits / max(1, len(evs)), 1),
        "by_type": {k: f"{v[0]}/{v[1]}" for k, v in sorted(by_type.items())},
    }


def _measure_saliency_alignment(
    notes: list[dict[str, Any]],
    analysis: dict[str, Any] | None,
) -> dict[str, Any]:
    """v14 6ステム主役度(Saliency)イベントおよびボーカル・ロングトーンに対する譜面の同期精度を計測する。"""
    if not analysis or not notes or not analysis.get("salient_events"):
        return {
            "mode": None,
            "salient_note_prec_pct": None,
            "salient_peak_recall_pct": None,
            "vocal_sustain_rail_pct": None,
            "stem_hit_share_pct": {},
        }

    sal_evs = list(analysis.get("salient_events") or [])
    voc_spans = list(analysis.get("vocal_sustain_spans") or [])
    mode = str((analysis.get("stem_analysis") or {}).get("mode", "hpss_fallback"))

    # 主役発音イベントの拍 -> 最強イベントマップ
    ev_by_q: dict[int, dict[str, Any]] = {}
    for ev in sal_evs:
        q = int(round(float(ev.get("beat", 0.0)) * 4.0))
        prev = ev_by_q.get(q)
        if prev is None or float(ev.get("salience", 0.0)) > float(prev.get("salience", 0.0)):
            ev_by_q[q] = ev

    # 譜面のユニーク拍とレール区間
    uniq_beats = sorted(set(round(float(n["beat"]) * 4.0) / 4.0 for n in notes))
    rail_spans: list[tuple[float, float]] = []
    for n in notes:
        if n.get("rail"):
            rail_spans.append((float(n["beat"]), float(n["rail"][-1][2])))

    def _in_vocal_span(b_f: float) -> bool:
        return any(float(sp["start_beat"]) - 0.25 <= b_f <= float(sp["end_beat"]) + 0.25 for sp in voc_spans)

    sal_hits = 0
    stem_counts: Counter[str] = Counter()
    for b in uniq_beats:
        q = int(round(b * 4.0))
        matched_ev = ev_by_q.get(q)
        if matched_ev is None:
            # ±0.25拍（16分1スロット）以内の近接強イベントを許容確認（スナップ誤差耐性）
            for dq in (-1, 1):
                cand = ev_by_q.get(q + dq)
                if cand is not None and (float(cand.get("salience", 0.0)) >= 0.42 or cand.get("is_unison")):
                    matched_ev = cand
                    break
        if matched_ev is not None and (float(matched_ev.get("salience", 0.0)) >= 0.24 or matched_ev.get("is_unison")):
            sal_hits += 1
            stem_counts[str(matched_ev.get("stem", "drums"))] += 1
        elif _in_vocal_span(b):
            sal_hits += 1
            stem_counts["vocals"] += 1

    # 曲中の強い主役アクセント（上位ピーク＋ユニゾン）に対する譜面の回収率（Recall）
    peak_evs = [
        ev for ev in sal_evs
        if float(ev.get("salience", 0.0)) >= 0.56 or bool(ev.get("is_unison", False))
    ]
    max_note_b = max(uniq_beats) if uniq_beats else 0.0
    peak_evs = [ev for ev in peak_evs if 0.5 <= float(ev.get("beat", 0.0)) <= max_note_b + 0.25]
    peak_recalled = 0
    uniq_arr = np.array(uniq_beats, dtype=float)
    for ev in peak_evs:
        eb = float(ev["beat"])
        hit_dot = bool(len(uniq_arr) > 0 and float(np.min(np.abs(uniq_arr - eb))) <= 0.26)
        hit_rail = any(r0 - 0.15 <= eb <= r1 + 0.15 for r0, r1 in rail_spans)
        if hit_dot or hit_rail:
            peak_recalled += 1

    # ボーカル・ロングトーン（>=1.0拍）のうち、レール（ライン）で重なって表現されている割合
    valid_vspans = [
        sp for sp in voc_spans
        if float(sp.get("duration_beats", 0.0)) >= 1.0 and float(sp.get("start_beat", 0.0)) <= max_note_b - 0.5
    ]
    vspan_railed = 0
    for sp in valid_vspans:
        s0, s1 = float(sp["start_beat"]), float(sp["end_beat"])
        if any(min(r1, s1) - max(r0, s0) >= 0.50 for r0, r1 in rail_spans):
            vspan_railed += 1

    tot_stem_hits = max(1, sum(stem_counts.values()))
    return {
        "mode": mode,
        "salient_note_prec_pct": round(100.0 * sal_hits / max(1, len(uniq_beats)), 1),
        "salient_peak_recall_pct": round(100.0 * peak_recalled / max(1, len(peak_evs)), 1) if peak_evs else None,
        "vocal_sustain_rail_pct": round(100.0 * vspan_railed / max(1, len(valid_vspans)), 1) if valid_vspans else None,
        "stem_hit_share_pct": {k: round(100.0 * v / tot_stem_hits, 1) for k, v in stem_counts.most_common()},
    }


def _measure_ending_quality(
    notes: list[dict[str, Any]],
    plot_parent: dict[int, int],
    bpm: float,
    analysis: dict[str, Any] | None,
) -> dict[str, Any]:
    """v16 フィニッシュ品質監査：
    1) 片手単発ポツン終了を禁止し、最終要素が両手同時（または黄色 both）で美しく締まっていること
    2) ending_profile の終わり方タイプ（power_sustain / hard_stop / fade_out）と実音終端タイミングに一致すること
    """
    spb = 60.0 / max(40.0, float(bpm))
    non_plot = [n for i, n in enumerate(notes) if i not in plot_parent]
    if not non_plot:
        return {
            "ending_type": "unknown",
            "ending_clean_finish": False,
            "ending_has_rail": False,
            "last_end_beat": 0.0,
            "target_end_beat": None,
            "ending_timing_diff_sec": None,
        }

    def _end_b(n: dict[str, Any]) -> float:
        return float(n["rail"][-1][2]) if n.get("rail") else float(n["beat"])

    last_end_b = max(_end_b(n) for n in non_plot)
    end_elems = [n for n in non_plot if _end_b(n) >= last_end_b - 0.30]
    end_types = {str(n["type"]) for n in end_elems}
    has_both_finish = (("right" in end_types) and ("left" in end_types)) or ("both" in end_types)
    has_rail_finish = any(bool(n.get("rail")) for n in end_elems)

    ep = (analysis or {}).get("ending_profile")
    ending_type = str(ep.get("type", "unknown")) if ep else "unknown"
    target_end_b = float(ep["finish_end_beat"]) if (ep and "finish_end_beat" in ep) else None
    timing_diff_sec = round(abs(last_end_b - target_end_b) * spb, 2) if target_end_b is not None else None

    return {
        "ending_type": ending_type,
        "ending_clean_finish": bool(has_both_finish),
        "ending_has_rail": bool(has_rail_finish),
        "last_end_beat": round(last_end_b, 2),
        "target_end_beat": round(target_end_b, 2) if target_end_b is not None else None,
        "ending_timing_diff_sec": timing_diff_sec,
    }


def _measure_vocal_dynamics_sync(
    notes: list[dict[str, Any]],
    plot_parent: dict[int, int],
    bpm: float,
    analysis: dict[str, Any] | None,
) -> dict[str, Any]:
    """v17 厳密ボーカル音節同期＆知覚声量ダイナミクス監査（6ステム実分離時）：
    - v17 `vocal_notes` が存在する場合は「±55ms ジャスト許容（16分ズレ不合格！）」で以下を厳格計測:
      1) `vocal_syllable_prec_pct`: ボーカル区間非プロット打点の音節同期適合率（±55ms 音節一致＋ロングトーン中裏支え＋息継ぎ強楽器バトンタッチ）
      2) `vocal_exact_onset_prec_pct`: 純粋な音節開始拍との ±55ms ジャスト一致率（ごまかしなし実測）
      3) `vocal_syllable_recall_pct`: 実ボーカル全音節に対する ±55ms 再現率
      4) `vocal_peak_hit_pct`: 本命強拍音節 (`is_strong`) に対する ±55ms ジャストヒット率
      5) `vocal_silence_intrusion_pct`: ボーカル無音かつ裏楽器も弱い完全空打ち率
      6) `vocal_dynamics_ratio`: 強拍音節 vs 弱拍音節の打点重さ・移動振幅コントラスト比
    """
    empty = {
        "mode": "none",
        "vocal_syllable_prec_pct": None,
        "vocal_exact_onset_prec_pct": None,
        "vocal_syllable_recall_pct": None,
        "vocal_silence_intrusion_pct": None,
        "vocal_peak_hit_pct": None,
        "vocal_strong_dbl_pct": None,
        "vocal_soft_dbl_pct": None,
        "vocal_strong_mean_d": None,
        "vocal_soft_mean_d": None,
        "vocal_dynamics_ratio": None,
        "strong_samples": 0,
        "soft_samples": 0,
    }
    if not analysis:
        return empty
    mode = str((analysis.get("stem_analysis") or {}).get("mode", "none"))
    bfs = analysis.get("beat_features") or []
    if mode != "demucs_6stem" or not bfs:
        return empty

    spb = 60.0 / max(40.0, float(bpm))
    vnotes = list(analysis.get("vocal_notes") or [])
    vmode = str((analysis.get("vocal_summary") or {}).get("mode", ""))

    # スロット単位の音響補助マップ（無音判定・裏楽器判定・フォールバック用）
    slot_voc: dict[int, float] = {}
    slot_snd: dict[int, bool] = {}
    slot_inst: dict[int, float] = {}
    slot_uni: dict[int, bool] = {}
    slot_dom: dict[int, str] = {}
    slot_real_atk: dict[int, bool] = {}
    for bf in bfs:
        b_i = int(round(float(bf.get("beat", 0))))
        for si, se in enumerate(bf.get("sub_events") or []):
            ti = b_i * 4 + si
            slot_voc[ti] = float(se.get("vocal", 0.0))
            slot_snd[ti] = bool(se.get("vocal_sounding", float(se.get("vocal", 0.0)) >= 0.20))
            slot_inst[ti] = max(
                float(se.get("drums", 0.0)),
                float(se.get("guitar", 0.0)),
                float(se.get("lead", 0.0)),
                0.85 * float(se.get("bass", 0.0)),
            )
            slot_uni[ti] = bool(se.get("is_unison", False))
            slot_dom[ti] = str(se.get("dominant_stem", "other"))
            slot_real_atk[ti] = bool(se.get("has_real_attack", slot_inst[ti] >= 0.30 or slot_voc[ti] >= 0.22))

    non_plot = [n for i, n in enumerate(notes) if i not in plot_parent]
    if not non_plot:
        return empty

    # ===== v17 / v18 / v20 厳密ボーカル音節楽譜 (`vocal_notes`) 監査 =====
    if vmode in ("vocal_pcenter_v17", "vocal_attack_multigrid_v18", "vocal_musical_grid_v20") and len(vnotes) >= 12:
        is_v18_mode = vmode in ("vocal_attack_multigrid_v18", "vocal_musical_grid_v20")
        # v18 / v20: ±40ms の厳格許容（v17 は ±55ms）
        tol_b = (0.040 if is_v18_mode else 0.055) / spb
        ep = analysis.get("ending_profile") or {}
        fin_cut = float(ep.get("finish_start_beat", 99999.0)) - 0.5
        valid_vns = [vn for vn in vnotes if float(vn["beat"]) <= fin_cut]
        if not valid_vns:
            return empty

        vn_beats = np.array([float(vn["beat"]) for vn in valid_vns], dtype=np.float64)
        # lcm(4, 6, 8) = 24 ティックで 8分/16分/3連/6連/32分 を衝突ゼロでマッピング
        vn_by_t24: dict[int, dict[str, Any]] = {int(round(float(vn["beat"]) * 24.0)): vn for vn in valid_vns}
        long_spans = [
            (float(vn["beat"]), float(vn["end_beat"]))
            for vn in valid_vns
            if float(vn.get("sustain_beats", 0.0)) >= 0.75
        ]
        # ボーカル主役小節セット
        voc_bars = {
            int(pf["bar"]) - 1
            for pf in (analysis.get("phrase_focus") or [])
            if str(pf.get("primary_stem", "")) == "vocals"
        }
        # レール区間（反対手独立打ちの判定用）
        rail_spans_by_h: dict[str, list[tuple[float, float]]] = {"right": [], "left": []}
        for n in non_plot:
            if n.get("rail") and n["type"] in ("right", "left"):
                rail_spans_by_h[n["type"]].append((float(n["beat"]), float(n["rail"][-1][2])))

        # 1. 全非プロットユニーク拍での音節再現率 & 本命強拍ヒット率
        uniq_np_b = np.array(sorted({round(float(n["beat"]) * 24.0) / 24.0 for n in non_plot}), dtype=np.float64)
        rec_hits = sum(1 for vb in vn_beats if float(np.min(np.abs(uniq_np_b - vb))) <= tol_b)
        syl_recall = round(100.0 * rec_hits / max(1, len(vn_beats)), 1)

        strong_vns = [vn for vn in valid_vns if bool(vn.get("is_strong"))]
        str_hits = sum(1 for vn in strong_vns if float(np.min(np.abs(uniq_np_b - float(vn["beat"])))) <= tol_b)
        peak_hit_pct = round(100.0 * str_hits / max(1, len(strong_vns)), 1) if strong_vns else None

        # 2. ボーカル主役区間での適合率 & 無音空打ち率（ユニーク拍単位で誠実に計測）
        sec_drops = {float(s["beat_start"]) for s in (analysis.get("sections") or []) if s.get("starts_with_drop")}
        voc_sec_slots: dict[float, list[dict[str, Any]]] = {}
        for n in non_plot:
            nb = float(n["beat"])
            if nb >= fin_cut or nb < 1.0:
                continue
            if int(nb // 4.0) in voc_bars:
                voc_sec_slots.setdefault(round(nb * 24.0) / 24.0, []).append(n)

        exact_ok = 0
        synced_ok = 0
        silent_bad = 0
        tot_voc_slots = len(voc_sec_slots)
        for nb, slot_ns in voc_sec_slots.items():
            d_vn = float(np.min(np.abs(vn_beats - nb)))
            if d_vn <= tol_b:
                exact_ok += 1
                synced_ok += 1
                continue
            ti = int(round(nb * 4.0))
            inst_here = slot_inst.get(ti, 0.0)
            uni_here = slot_uni.get(ti, False)
            real_here = slot_real_atk.get(ti, False)
            # ロングトーン持続中の反対手独立ビート支えか？（v18: 実楽器物理アタック必須！）
            in_long = any((s0 + 0.20) <= nb <= (s1 + 0.05) for s0, s1 in long_spans)
            other_rail_active = False
            for sn in slot_ns:
                if sn["type"] == "right" and any(r0 <= nb <= r1 for r0, r1 in rail_spans_by_h["left"]):
                    other_rail_active = True
                elif sn["type"] == "left" and any(r0 <= nb <= r1 for r0, r1 in rail_spans_by_h["right"]):
                    other_rail_active = True
            if in_long and other_rail_active and ((not is_v18_mode) or (real_here and (inst_here >= 0.26 or uni_here))):
                synced_ok += 1
                continue
            # 息継ぎ無歌中の明確な裏楽器強打（ドラム/ギター/ユニゾン）またはサビ頭ドロップ着地か？
            is_sounding_here = slot_snd.get(ti, False)
            is_drop_head = any(abs(nb - db) <= 0.15 for db in sec_drops)
            if (not is_sounding_here) and (((not is_v18_mode) or real_here) and (inst_here >= 0.42 or uni_here) or is_drop_head):
                synced_ok += 1
                continue
            if (not is_sounding_here) and (inst_here < 0.42 or (is_v18_mode and not real_here)) and (not uni_here):
                silent_bad += 1

        syl_prec = round(100.0 * synced_ok / max(1, tot_voc_slots), 1) if tot_voc_slots else None
        exact_prec = round(100.0 * exact_ok / max(1, tot_voc_slots), 1) if tot_voc_slots else None
        sil_intr = round(100.0 * silent_bad / max(1, tot_voc_slots), 1) if tot_voc_slots else 0.0

        # v18: 全曲ユニーク打点（フィニッシュ除く）の実物理アタック一致率（ボーカル音節 OR 実楽器物理アタック）
        real_all_ok = 0
        real_all_tot = 0
        for nb in uniq_np_b:
            if nb >= fin_cut or nb < 0.5:
                continue
            real_all_tot += 1
            if float(np.min(np.abs(vn_beats - nb))) <= tol_b:
                real_all_ok += 1
            else:
                ti_a = int(round(nb * 4.0))
                if slot_real_atk.get(ti_a, False) or any(abs(nb - db) <= 0.15 for db in sec_drops):
                    real_all_ok += 1
        real_attack_hit_pct = round(100.0 * real_all_ok / max(1, real_all_tot), 1) if (is_v18_mode and real_all_tot > 0) else None

        # 3. 真の知覚声量強弱コントラスト比（強拍音節 vs 弱拍音節の打点重さ・移動振幅）
        by_t24_types: dict[int, set[str]] = {}
        for n in non_plot:
            t24_n = int(round(float(n["beat"]) * 24.0))
            by_t24_types.setdefault(t24_n, set()).add(str(n["type"]))

        prev_by_h: dict[str, tuple[float, float, float]] = {}
        strong_ds: list[float] = []
        soft_ds: list[float] = []
        strong_dbl_flags: list[int] = []
        soft_dbl_flags: list[int] = []

        for n in sorted(non_plot, key=lambda x: (float(x["beat"]), 0 if x["type"] == "right" else 1)):
            h = str(n["type"])
            b_n = float(n["beat"])
            t_n = b_n * spb
            x_n, y_n = float(n["x"]), float(n["y"])
            t24_n = int(round(b_n * 24.0))
            prev = prev_by_h.get(h)
            d_mv = math.hypot(x_n - prev[1], y_n - prev[2]) if (prev is not None and 0.04 < (t_n - prev[0]) <= 1.35) else None
            if n.get("rail"):
                le = n["rail"][-1]
                prev_by_h[h] = (float(le[2]) * spb, float(le[0]), float(le[1]))
            else:
                prev_by_h[h] = (t_n, x_n, y_n)

            if h not in ("right", "left"):
                continue
            vn_m = vn_by_t24.get(t24_n)
            if vn_m is None:
                continue
            ts_here = by_t24_types.get(t24_n, set())
            is_dbl = 1 if ("right" in ts_here and "left" in ts_here) else 0
            iv = float(vn_m.get("intensity", 0.5))
            if bool(vn_m.get("is_strong")) or iv >= 0.68:
                strong_dbl_flags.append(is_dbl)
                if d_mv is not None:
                    strong_ds.append(d_mv)
            elif iv < 0.44:
                soft_dbl_flags.append(is_dbl)
                if d_mv is not None:
                    soft_ds.append(d_mv)

        if len(strong_ds) >= 6 and len(soft_ds) >= 6:
            s_dbl = float(np.mean(strong_dbl_flags))
            w_dbl = float(np.mean(soft_dbl_flags))
            s_d = float(np.mean(strong_ds))
            w_d = float(np.mean(soft_ds))
            s_imp = s_d * (1.0 + 0.65 * s_dbl)
            w_imp = w_d * (1.0 + 0.65 * w_dbl)
            ratio = round(s_imp / max(0.5, w_imp), 2)
        else:
            s_dbl = w_dbl = s_d = w_d = ratio = None

        return {
            "mode": vmode,
            "vocal_syllable_prec_pct": syl_prec,
            "vocal_exact_onset_prec_pct": exact_prec,
            "vocal_syllable_recall_pct": syl_recall,
            "vocal_silence_intrusion_pct": sil_intr,
            "real_attack_hit_pct": real_attack_hit_pct,
            "vocal_peak_hit_pct": peak_hit_pct,
            "vocal_strong_dbl_pct": round(s_dbl * 100.0, 1) if s_dbl is not None else None,
            "vocal_soft_dbl_pct": round(w_dbl * 100.0, 1) if w_dbl is not None else None,
            "vocal_strong_mean_d": round(s_d, 2) if s_d is not None else None,
            "vocal_soft_mean_d": round(w_d, 2) if w_d is not None else None,
            "vocal_dynamics_ratio": ratio,
            "strong_samples": len(strong_ds),
            "soft_samples": len(soft_ds),
        }

    # ===== 旧形式 analysis.json 向け後方互換フォールバック =====
    if not slot_voc:
        return empty
    max_ti = max(slot_voc.keys())

    all_note_beats = sorted({round(float(n["beat"]) * 4.0) / 4.0 for n in notes})
    last_n_b = all_note_beats[-1] if all_note_beats else 0.0
    peaks_b: list[float] = []
    for ti in range(4, max_ti):
        v = slot_voc.get(ti, 0.0)
        if v < 0.72:
            continue
        if v >= slot_voc.get(ti - 1, 0.0) and v >= slot_voc.get(ti + 1, 0.0):
            b_pk = ti / 4.0
            if b_pk <= last_n_b - 1.0 and (not peaks_b or b_pk - peaks_b[-1] >= 0.45):
                peaks_b.append(b_pk)

    hit_pk = 0
    for b_pk in peaks_b:
        if any(abs(nb - b_pk) <= 0.26 for nb in all_note_beats):
            hit_pk += 1
    peak_hit_pct = round(100.0 * hit_pk / max(1, len(peaks_b)), 1) if peaks_b else None

    by_slot_types: dict[int, set[str]] = {}
    for n in non_plot:
        ti = int(round(float(n["beat"]) * 4.0))
        by_slot_types.setdefault(ti, set()).add(str(n["type"]))

    prev_by_h: dict[str, tuple[float, float, float]] = {}
    strong_ds: list[float] = []
    soft_ds: list[float] = []
    strong_dbl_flags: list[int] = []
    soft_dbl_flags: list[int] = []

    for n in sorted(non_plot, key=lambda x: (float(x["beat"]), 0 if x["type"] == "right" else 1)):
        h = str(n["type"])
        b_n = float(n["beat"])
        t_n = b_n * spb
        x_n, y_n = float(n["x"]), float(n["y"])
        ti = int(round(b_n * 4.0))
        prev = prev_by_h.get(h)
        d_mv = math.hypot(x_n - prev[1], y_n - prev[2]) if (prev is not None and 0.04 < (t_n - prev[0]) <= 1.35) else None
        if n.get("rail"):
            le = n["rail"][-1]
            prev_by_h[h] = (float(le[2]) * spb, float(le[0]), float(le[1]))
        else:
            prev_by_h[h] = (t_n, x_n, y_n)

        if h not in ("right", "left"):
            continue
        voc_v = slot_voc.get(ti, 0.0)
        uni_v = slot_uni.get(ti, False)
        dom_v = slot_dom.get(ti, "other")
        if dom_v != "vocals" and voc_v < 0.20 and (not uni_v):
            continue
        ts_here = by_slot_types.get(ti, set())
        is_dbl = 1 if ("right" in ts_here and "left" in ts_here) else 0
        if voc_v >= 0.72 or uni_v:
            strong_dbl_flags.append(is_dbl)
            if d_mv is not None:
                strong_ds.append(d_mv)
        elif voc_v < 0.44 and (not uni_v):
            soft_dbl_flags.append(is_dbl)
            if d_mv is not None:
                soft_ds.append(d_mv)

    if len(strong_ds) < 8 or len(soft_ds) < 8:
        return {
            **empty,
            "mode": mode,
            "vocal_peak_hit_pct": peak_hit_pct,
            "strong_samples": len(strong_ds),
            "soft_samples": len(soft_ds),
        }

    s_dbl = float(np.mean(strong_dbl_flags))
    w_dbl = float(np.mean(soft_dbl_flags))
    s_d = float(np.mean(strong_ds))
    w_d = float(np.mean(soft_ds))
    s_imp = s_d * (1.0 + 0.65 * s_dbl)
    w_imp = w_d * (1.0 + 0.65 * w_dbl)
    ratio = s_imp / max(0.5, w_imp)
    return {
        **empty,
        "mode": mode,
        "vocal_peak_hit_pct": peak_hit_pct,
        "vocal_strong_dbl_pct": round(s_dbl * 100.0, 1),
        "vocal_soft_dbl_pct": round(w_dbl * 100.0, 1),
        "vocal_strong_mean_d": round(s_d, 2),
        "vocal_soft_mean_d": round(w_d, 2),
        "vocal_dynamics_ratio": round(ratio, 2),
        "strong_samples": len(strong_ds),
        "soft_samples": len(soft_ds),
    }


def _special_conflicts(notes: list[dict]) -> int:
    """時刻順のノーツから、同時に異なる特殊色の操作を要求する組を数える。"""
    busy_until = {}
    conflicts = 0
    for n in notes:
        hand, beat = n["type"], float(n["beat"])
        if any(beat <= end and other != hand and {hand, other} != {"left", "right"}
               for other, end in busy_until.items()):
            conflicts += 1
        end = float(n["rail"][-1][2]) + 0.05 if n.get("rail") else beat
        busy_until[hand] = max(beat + 0.12, end, busy_until.get(hand, -math.inf))
    return conflicts


def audit_difficulty(
    diff_name: str,
    diff_data: dict[str, Any],
    bpm: float,
    offset_ms: int,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    notes = sorted(diff_data.get("notes", []), key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    walls = sorted(diff_data.get("walls", []), key=lambda w: float(w["beat"]))
    spb = 60.0 / bpm
    th = THRESHOLDS.get(diff_name, THRESHOLDS["Hard"])

    if len(notes) < 10:
        return {"passed": False, "score_100": 0.0, "failures": ["ノーツ数が極端に少なすぎます"], "metrics": {}}

    beats = [float(n["beat"]) for n in notes]
    min_b, max_b = min(beats), max(beats)
    dur_sec = max(1.0, (max_b - min_b) * spb)
    dur_min = dur_sec / 60.0

    # 0. v12〜v16 実機プレイアビリティ＆Note-on-Rail 公式分類・モチーフ・編曲同期・主役度同期・ボーカル強弱・フィニッシュ品質検査
    playability = inspect_playability({"notes": notes, "walls": walls}, bpm, analysis=analysis, diff_name=diff_name)
    plot_parent: dict[int, int] = playability["plot_parent"]
    flow = HandFlow(notes, plot_parent, spb, th["max_hand_speed_sq_s"]).metrics()
    motif_stats = _measure_section_motif_consistency(notes, analysis)
    arrangement_sync = _measure_arrangement_sync(notes, walls, analysis)
    saliency_sync = _measure_saliency_alignment(notes, analysis)
    ending_quality = _measure_ending_quality(notes, plot_parent, bpm, analysis)
    vocal_dyn_sync = _measure_vocal_dynamics_sync(notes, plot_parent, bpm, analysis)

    # 1. SMH 公式警告検査
    dc = _to_smh_datacontainer(diff_data, bpm)
    smh_warns = smh_analysis.warnings(dc, last_beat=max_b + 8.0)
    smh_warn_counts = Counter(w.type for w in smh_warns)

    # 2. 実測手速度(sq/s: right/left だけでなく single/both の連続軌道も監査！)・総運動量・フレーズスイング幅
    #    ※親レール上の正規 Note-on-Rail テンポ点は既に親レール軌道で計測されるため、速度の二重計上を防ぐ
    hand_all: dict[str, list[tuple[float, float, float]]] = {"right": [], "left": []}
    special_all: dict[str, list[tuple[float, float, float]]] = {"single": [], "both": []}
    rail_intervals: dict[str, list[tuple[float, float]]] = {"right": [], "left": [], "single": [], "both": []}
    rail_count = 0
    for idx_n, n in enumerate(notes):
        b_n = float(n["beat"])
        t = b_n * spb
        x, y = float(n["x"]), float(n["y"])
        nt = n["type"]
        if idx_n not in plot_parent:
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

    # 3. v15 点線レール(長尺連拍ドット塊)検出・明確な間(Breath)・大空間切り替え(Space-Snap)・対角スラッシュ・実質EPS検査
    uniq_b = sorted(set(round(b * 8.0) / 8.0 for b in beats))
    iois = [round(b2 - b1, 3) for b1, b2 in zip(uniq_b, uniq_b[1:]) if b2 - b1 > 0.01]
    bins = [round(min(d, 4.0) * 8.0) / 8.0 for d in iois]
    b_cnt = Counter(bins)
    tot_b = sum(b_cnt.values())
    ioi_entropy = -sum((c / tot_b) * math.log2(c / tot_b) for c in b_cnt.values() if c > 0) if tot_b else 0.0

    # 点線レール検出: 親レール上の正規 Note-on-Rail を除いた通常ドットで、<=0.22s 間隔で 5連以上続く塊を検出！
    non_plot_dot_beats = sorted(
        set(
            round(float(n["beat"]) * 8.0) / 8.0
            for idx_n, n in enumerate(notes)
            if (not n.get("rail")) and (idx_n not in plot_parent)
        )
    )
    dense_dot_runs: list[int] = []
    dense_dot_beats_set: set[float] = set()
    if non_plot_dot_beats:
        cur_d: list[float] = [non_plot_dot_beats[0]]
        for b_next in non_plot_dot_beats[1:]:
            if (b_next - cur_d[-1]) * spb <= 0.22:
                cur_d.append(b_next)
            else:
                if len(cur_d) >= 5:
                    dense_dot_runs.append(len(cur_d))
                    dense_dot_beats_set.update(cur_d)
                cur_d = [b_next]
        if len(cur_d) >= 5:
            dense_dot_runs.append(len(cur_d))
            dense_dot_beats_set.update(cur_d)
    max_dense_dot_run_len = max(dense_dot_runs) if dense_dot_runs else 0
    dense_dot_count = sum(
        1
        for idx_n, n in enumerate(notes)
        if (not n.get("rail"))
        and (idx_n not in plot_parent)
        and (round(float(n["beat"]) * 8.0) / 8.0) in dense_dot_beats_set
    )
    dense_dot_share_pct = (dense_dot_count / max(1, len(notes))) * 100.0

    # 明確な間(Breath)率: Note-on-Rail 以外のユニーク拍のうち、直前拍から >=0.24s の打感ある間を持つ割合
    head_uniq_b = sorted(
        set(round(float(n["beat"]) * 8.0) / 8.0 for idx_n, n in enumerate(notes) if idx_n not in plot_parent)
    )
    breath_gaps = [(b2 - b1) * spb for b1, b2 in zip(head_uniq_b, head_uniq_b[1:]) if b2 > b1 + 0.01]
    clear_breath_ratio_pct = (
        sum(1 for dt in breath_gaps if dt >= 0.24) / max(1, len(breath_gaps)) * 100.0
        if breath_gaps
        else 100.0
    )

    # 大空間切り替え率 (Space-Snap) ＆ 対角スラッシュ回数 (Diagonal Slash)
    # レール自体の内部移動 (head -> rail_end) は除外し、純粋に「打点/レール終端 → 次打点」の空間切替だけを計測する！
    snap_dist_th = {"Easy": 2.4, "Normal": 2.6, "Hard": 2.9, "Expert": 3.2, "Master": 3.5}.get(diff_name, 3.2)
    space_snap_moves = 0
    space_snap_total = 0
    diagonal_slash_count = 0
    for nt in ("right", "left", "single", "both"):
        seq_sp: list[tuple[float, float, float, float, float, float]] = []
        for idx_n, n in enumerate(notes):
            if n["type"] != nt or idx_n in plot_parent:
                continue
            t_s = float(n["beat"]) * spb
            x_s, y_s = float(n["x"]), float(n["y"])
            if n.get("rail"):
                ls = n["rail"][-1]
                t_e, x_e, y_e = float(ls[2]) * spb, float(ls[0]), float(ls[1])
            else:
                t_e, x_e, y_e = t_s, x_s, y_s
            seq_sp.append((t_s, x_s, y_s, t_e, x_e, y_e))
        seq_sp.sort(key=lambda item: item[0])
        for (_, _, _, t1_e, x1_e, y1_e), (t2_s, x2_s, y2_s, _, _, _) in zip(seq_sp, seq_sp[1:]):
            dt_sp = t2_s - t1_e
            if 0.14 <= dt_sp <= 1.25:
                dx_sp, dy_sp = abs(x2_s - x1_e), abs(y2_s - y1_e)
                d_sp = math.hypot(dx_sp, dy_sp)
                space_snap_total += 1
                if d_sp >= snap_dist_th:
                    space_snap_moves += 1
                if dx_sp >= 2.1 and dy_sp >= 1.5 and d_sp >= 3.0:
                    diagonal_slash_count += 1
    space_snap_rate_pct = (space_snap_moves / max(1, space_snap_total)) * 100.0

    # 参考メトリクスとして高速ストリームも計測継続（強制ゲートは廃止）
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

    # v18: vocal_attack_multigrid_v18 の実ボーカル音節由来の精密 32 分スナップは「機械的32分乱用」から除外して評価
    vmode_g = str(((analysis or {}).get("vocal_summary") or {}).get("mode", ""))
    v_32nd_beats = (
        [float(vn["beat"]) for vn in (analysis or {}).get("vocal_notes", []) if str(vn.get("grid_kind", "")) == "32nd"]
        if vmode_g == "vocal_attack_multigrid_v18"
        else []
    )
    notes_32nd = 0
    for n in notes:
        bf_n = float(n["beat"])
        if abs((bf_n % 1.0) * 8.0 - round((bf_n % 1.0) * 8.0)) <= 0.05 and int(round((bf_n % 1.0) * 8.0)) % 2 == 1:
            if v_32nd_beats and any(abs(bf_n - vb) <= 0.03 for vb in v_32nd_beats):
                continue
            notes_32nd += 1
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

    # 黄色「ど真ん中1点ポツン」率（|x| < 0.6 かつレールなし単発。親レール通過中の正規 Note-on-Rail テンポ点は除外！）
    yellow_non_plot = [n for idx_n, n in enumerate(notes) if n["type"] == "both" and idx_n not in plot_parent]
    yellow_center_dots = sum(1 for n in yellow_non_plot if abs(float(n["x"])) < 0.6 and not n.get("rail"))
    yellow_center_dot_pct = (yellow_center_dots / max(1, len(yellow_non_plot))) * 100.0 if yellow_non_plot else 100.0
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
    # 通常レール中に特殊色が入る逆方向の拘束や、緑と黄の同時指定も検出する。
    special_hand_conflicts = _special_conflicts(notes)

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
    for idx_n, n in enumerate(notes):
        if idx_n in plot_parent:
            continue  # 親レール上を通過する Note-on-Rail オーブは単発左右交互打ちの対象外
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
    # 決めポーズ回数 (ワイド開放 + 上下対角スプリット + クロス決め + 左右ダイナミック黄色キメ)
    diag_split_pose_count = sum(
        1
        for hs in by_b_hands.values()
        if "right" in hs
        and "left" in hs
        and (
            abs(float(hs["right"]["x"]) - float(hs["left"]["x"])) >= 4.2
            or (
                abs(float(hs["right"]["y"]) - float(hs["left"]["y"])) >= 1.8
                and abs(float(hs["right"]["x"]) - float(hs["left"]["x"])) >= 2.2
            )
        )
    )
    dynamic_yellow_poses = sum(1 for n in yellow_non_plot if abs(float(n["x"])) >= 1.6)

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
        for idx_n, n in enumerate(notes):
            if n["type"] != nt or idx_n in plot_parent:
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
    #     ※親レール軌道上の正規 Note-on-Rail テンポ点は公式仕様のため衝突除外し、点同士の過密(<105ms)のみ厳格検査
    same_hand_micro_overlap = 0
    for nt in ("right", "left", "single", "both"):
        prev_end_t = -999.0
        prev_xy = (0.0, 0.0)
        prev_plot_t_by_rail: dict[int, float] = {}
        for idx_n, n in enumerate(notes):
            if n["type"] != nt:
                continue
            t_cur_n = float(n["beat"]) * spb
            xy_cur = (float(n["x"]), float(n["y"]))
            if idx_n in plot_parent:
                p_rid = plot_parent[idx_n]
                pt_prev = prev_plot_t_by_rail.get(p_rid, -999.0)
                if pt_prev >= 0.0 and (t_cur_n - pt_prev) < 0.105:
                    same_hand_micro_overlap += 1
                prev_plot_t_by_rail[p_rid] = t_cur_n
                continue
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
        if idx_n not in plot_parent:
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
            # 同一レールの正規 Note-on-Rail テンポ点とその親レールは公式表現のため衝突除外
            if plot_parent.get(id1) == id2 or plot_parent.get(id2) == id1:
                continue
            if plot_parent.get(id1) is not None and plot_parent.get(id1) == plot_parent.get(id2):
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

    pose_impact_count = diag_split_pose_count + len(safe_cross_ts) + dynamic_yellow_poses

    # 7. パターン多様性（9大カテゴリの網羅度：v15 大空間決めポーズ＆対角スラッシュ・緑＆黄色スペシャルを含む！）
    pattern_cats = {
        "long_rails": rail_count >= 10,
        "safe_cross": len(safe_cross_ts) >= max(4, int(th["min_safe_crosses"])),
        "parallel_wiper": wiper_sways >= max(3, int(th["min_wiper_sways"])),
        "wide_split": wide_split_count >= 6,
        "hand_independence": rail_plus_hit_count >= max(2, int(th["min_rail_plus_hits"])),
        "space_snap_pose": diagonal_slash_count >= int(th["min_diagonal_slashes"]) and pose_impact_count >= int(th["min_pose_impacts"]),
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

    # v20 は全テンポで絶対拍の16分グリッドを必須とする。旧解析は従来の許容範囲を維持。
    off_16th = sum(abs(b * 4 - round(b * 4)) > 1e-5 for b in beats)
    off_32nd = sum(
        1
        for n in notes
        if min(
            abs(float(n["beat"]) * 8.0 - round(float(n["beat"]) * 8.0)),
            abs(float(n["beat"]) * 6.0 - round(float(n["beat"]) * 6.0)),
        ) > 0.035
    )
    rhythm_prof = (analysis or {}).get("rhythm_profile", {})
    has_32nd_in_song = bool(rhythm_prof.get("has_32nd_notes", False))
    song_has_16th_groove = float(rhythm_prof.get("ratio_16th_offbeat", 0.20)) >= 0.16
    # 高BPM(>=115)では曲にない32分(<65ms)を厳格禁止。低BPM(<115)のExpert/Masterでは0.125拍(>=65ms)のストリームのみ24%上限で許可
    is_high_diff = diff_name in ("Expert", "Master")
    max_32nd_pct = 100.0 if has_32nd_in_song else (24.0 if (bpm < 115.0 and is_high_diff) else 4.0)

    music = _measure_music_alignment(notes, bpm, offset_ms, analysis)
    avg_nps = len(notes) / dur_sec

    failures: list[str] = []
    if flow["both_transition_overspeed"]:
        failures.append(f"両手ノートへの移行・復帰で速度超過または同時拘束が {flow['both_transition_overspeed']} 件あります")
    if flow["rail_curve_overspeed"]:
        failures.append(f"補間後に速度超過または時刻逆転があるレールが {flow['rail_curve_overspeed']} 本あります")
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
    if flow_moves_cnt >= 10 and reversal_pct > th["max_reversal_pct"]:
        failures.append(
            f"急折り返し・往復振動過多(>125°): {reversal_pct:.1f}% > {th['max_reversal_pct']:.1f}% (滑らかな曲線フローへ改善が必要)"
        )
    if flow_moves_cnt >= 10 and fast_y_vib_pct > th["max_fast_y_vib_pct"]:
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
    if vmode_g == "vocal_musical_grid_v20" and off_16th:
        failures.append(f"v20 の16分グリッドから外れたノーツが {off_16th} 件あります")
    elif off_32nd > 0:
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
    if max_dense_dot_run_len > int(th["max_dense_dot_run_len"]):
        failures.append(
            f"点線レール化(長尺連拍ドット塊): 最長 {max_dense_dot_run_len} 連 > {int(th['max_dense_dot_run_len'])} 連 (点を追うだけの連拍を廃止し間と空間切替へ)"
        )
    if dense_dot_share_pct > th["max_dense_dot_share_pct"]:
        failures.append(
            f"点線レール化(連拍ドット塊占有率過多): {dense_dot_share_pct:.1f}% > {th['max_dense_dot_share_pct']:.1f}%"
        )
    if clear_breath_ratio_pct < th["min_clear_breath_ratio_pct"]:
        failures.append(
            f"拍合わせの明確な「間」不足(>=0.24s率): {clear_breath_ratio_pct:.1f}% < {th['min_clear_breath_ratio_pct']:.1f}%"
        )
    if space_snap_rate_pct < th["min_space_snap_rate_pct"]:
        failures.append(
            f"大空間切り替え率不足(Space-Snap): {space_snap_rate_pct:.1f}% < {th['min_space_snap_rate_pct']:.1f}%"
        )
    if diagonal_slash_count < int(th["min_diagonal_slashes"]):
        failures.append(
            f"対角スラッシュ・急位置切り替え不足: {diagonal_slash_count} < {int(th['min_diagonal_slashes'])} 回"
        )
    if pose_impact_count < int(th["min_pose_impacts"]):
        failures.append(
            f"空間決めポーズ不足: {pose_impact_count} < {int(th['min_pose_impacts'])} 回"
        )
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
    if walls_per_min > th.get("max_walls_per_min", 99.0):
        failures.append(f"壁頻度過多(非現実的スパム): {walls_per_min:.2f}/分 > {th['max_walls_per_min']:.1f}/分")
    if playability["wall_missing_offset_count"] > 0:
        failures.append(f"壁オフセットキー欠落(x/y未設定): {playability['wall_missing_offset_count']} 件")
    if playability["wall_rapid_lr_flip_count"] > 0:
        failures.append(
            f"短時間での左右反転壁(非現実的切替): {playability['wall_rapid_lr_flip_count']} 組 (<{th.get('min_wall_lr_flip_sec', 4.2):.1f}s)"
        )
    if playability["wall_rapid_crouch_count"] > 0:
        failures.append(
            f"短時間での連続しゃがみ壁: {playability['wall_rapid_crouch_count']} 組 (<{th.get('min_wall_crouch_gap_sec', 4.5):.1f}s)"
        )
    if playability["wall_opposite_side_notes"] > 0:
        failures.append(f"壁通過前後(±0.68s)の回避逆側/しゃがみ高位置ノーツ: {playability['wall_opposite_side_notes']} 件")
    if playability["sustained_cross_runs"] > int(th.get("max_sustained_cross_runs", 0)):
        failures.append(
            f"不格好な持続クロス追従検出: {playability['sustained_cross_runs']} 区間 (最長 {playability['max_cross_duration_sec']:.2f}s > {th.get('max_cross_duration_sec', 0.65):.2f}s)"
        )
    if len(safe_cross_ts) > int(th.get("max_safe_crosses", 999)):
        failures.append(f"クロス過多(アクセント逸脱): {len(safe_cross_ts)} > {int(th['max_safe_crosses'])} 回")
    if playability["rail_time_coverage_pct"] < th.get("min_rail_time_coverage_pct", 0.0):
        failures.append(
            f"ライン(レール)活用不足(ドット偏重): 時間カバー率 {playability['rail_time_coverage_pct']:.1f}% < {th['min_rail_time_coverage_pct']:.1f}%"
        )
    if playability["long_rail_plot_pct"] < th.get("min_long_rail_plot_pct", 0.0):
        failures.append(
            f"長尺ライン上のテンポ同期点不足: {playability['long_rail_plot_pct']:.1f}% < {th['min_long_rail_plot_pct']:.1f}%"
        )
    if playability["rail_plot_off_curve_count"] > 0:
        failures.append(f"ライン軌道からズレた同色点: {playability['rail_plot_off_curve_count']} 件")
    if playability["quiet_rest_intrusion_pct"] > th.get("max_quiet_rest_intrusion_pct", 100.0):
        failures.append(
            f"無音・休符ブレイク拍への誤配置過多: {playability['quiet_rest_intrusion_pct']:.1f}% > {th['max_quiet_rest_intrusion_pct']:.1f}%"
        )
    if motif_stats["chorus_rhythm_sim"] is not None and motif_stats["chorus_rhythm_sim"] < th.get("min_motif_rhythm_sim", 0.0):
        failures.append(
            f"サビ間リズム再現性不足: {motif_stats['chorus_rhythm_sim']*100:.1f}% < {th['min_motif_rhythm_sim']*100:.1f}%"
        )
    if motif_stats["chorus_pose_sim"] is not None and motif_stats["chorus_pose_sim"] < th.get("min_motif_pose_sim", 0.0):
        failures.append(
            f"サビ間振り付け軌道再現性不足: 相関 {motif_stats['chorus_pose_sim']:+.2f} < +{th['min_motif_pose_sim']:.2f}"
        )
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
    if arrangement_sync["checked"] >= 3 and arrangement_sync["sync_pct"] is not None and arrangement_sync["sync_pct"] < 65.0:
        failures.append(
            f"編曲イベント同期率不足(v13): {arrangement_sync['sync_pct']:.1f}% < 65.0% ({arrangement_sync['hits']}/{arrangement_sync['checked']})"
        )
    if (
        saliency_sync["mode"] == "demucs_6stem"
        and saliency_sync["salient_note_prec_pct"] is not None
        and saliency_sync["salient_note_prec_pct"] < 55.0
    ):
        failures.append(
            f"6ステム主役発音同期率不足(v14): {saliency_sync['salient_note_prec_pct']:.1f}% < 55.0%"
        )
    # v16 ボーカル強弱ダイナミクス同期＆フィニッシュ品質ゲート
    if not ending_quality["ending_clean_finish"]:
        failures.append(
            f"フィニッシュが片手単発ポツン終了になっています(v16): last_end_beat={ending_quality['last_end_beat']} (両手決めポーズまたは両手/黄色フィニッシュ必須)"
        )
    if (
        ending_quality["ending_timing_diff_sec"] is not None
        and ending_quality["ending_timing_diff_sec"] > 1.8
    ):
        failures.append(
            f"フィニッシュ終端タイミングが曲の終わりとズレています(v16): 差 {ending_quality['ending_timing_diff_sec']:.2f}s > 1.80s"
        )
    if (
        ending_quality["ending_type"] in ("power_sustain", "fade_out")
        and not ending_quality["ending_has_rail"]
    ):
        failures.append(
            f"余韻・残響型エンディング({ending_quality['ending_type']})にフィニッシュ・ロングレールがありません(v16)"
        )
    if (
        vocal_dyn_sync["mode"] in ("demucs_6stem", "vocal_pcenter_v17", "vocal_attack_multigrid_v18", "vocal_musical_grid_v20")
        and vocal_dyn_sync["vocal_peak_hit_pct"] is not None
        and vocal_dyn_sync["vocal_peak_hit_pct"] < th.get("min_vocal_peak_hit_pct", 40.0)
    ):
        failures.append(
            f"本命ボーカル強拍ヒット率不足(v18+v20): {vocal_dyn_sync['vocal_peak_hit_pct']:.1f}% < {th.get('min_vocal_peak_hit_pct', 40.0):.1f}%"
        )
    if (
        vocal_dyn_sync["mode"] in ("demucs_6stem", "vocal_pcenter_v17", "vocal_attack_multigrid_v18", "vocal_musical_grid_v20")
        and vocal_dyn_sync["vocal_dynamics_ratio"] is not None
        and vocal_dyn_sync["vocal_dynamics_ratio"] < th.get("min_vocal_dynamics_ratio", 1.10)
    ):
        failures.append(
            f"ボーカル強弱ダイナミクス差不足(v18+v20): 強/弱インパクト比={vocal_dyn_sync['vocal_dynamics_ratio']:.2f} < {th.get('min_vocal_dynamics_ratio', 1.10):.2f} (強両手={vocal_dyn_sync['vocal_strong_dbl_pct']}%, 弱両手={vocal_dyn_sync['vocal_soft_dbl_pct']}%)"
        )
    if vocal_dyn_sync["mode"] in ("vocal_pcenter_v17", "vocal_attack_multigrid_v18", "vocal_musical_grid_v20"):
        min_real_atk = 86.0 if vocal_dyn_sync["mode"] == "vocal_musical_grid_v20" else 82.0
        if (
            vocal_dyn_sync["vocal_syllable_prec_pct"] is not None
            and vocal_dyn_sync["vocal_syllable_prec_pct"] < th.get("min_vocal_syllable_prec_pct", 76.0)
        ):
            failures.append(
                f"ボーカル音節同期適合率不足(v18+v20): {vocal_dyn_sync['vocal_syllable_prec_pct']:.1f}% < {th.get('min_vocal_syllable_prec_pct', 76.0):.1f}% (純音節={vocal_dyn_sync['vocal_exact_onset_prec_pct']}%)"
            )
        if (
            vocal_dyn_sync["vocal_syllable_recall_pct"] is not None
            and vocal_dyn_sync["vocal_syllable_recall_pct"] < th.get("min_vocal_syllable_recall_pct", 40.0)
        ):
            failures.append(
                f"ボーカル音節再現率不足(v18+v20): {vocal_dyn_sync['vocal_syllable_recall_pct']:.1f}% < {th.get('min_vocal_syllable_recall_pct', 40.0):.1f}%"
            )
        if (
            vocal_dyn_sync["vocal_silence_intrusion_pct"] is not None
            and vocal_dyn_sync["vocal_silence_intrusion_pct"] > th.get("max_vocal_silence_intrusion_pct", 4.5)
        ):
            failures.append(
                f"ボーカル無音部への空打ち誤配置過多(v18+v20): {vocal_dyn_sync['vocal_silence_intrusion_pct']:.1f}% > {th.get('max_vocal_silence_intrusion_pct', 4.5):.1f}%"
            )
        if (
            vocal_dyn_sync.get("real_attack_hit_pct") is not None
            and vocal_dyn_sync["real_attack_hit_pct"] < min_real_atk
        ):
            failures.append(
                f"全曲実物理アタック一致率不足(v18+v20空打ち検出): {vocal_dyn_sync['real_attack_hit_pct']:.1f}% < {min_real_atk:.1f}%"
            )

    # 総合スコア (100点満点: v15 点線禁止＋大空間切り替え・対角スラッシュ・決めポーズ重視)
    e_val = max(0.0, float(music["energy_corr"] or 0.0))
    on_val = float(music["honest_onset_prec_pct"] or 70.0)
    punch_space_ok = (
        0.45 * min(1.0, space_snap_rate_pct / max(1.0, th["min_space_snap_rate_pct"] * 1.15))
        + 0.30 * min(1.0, diagonal_slash_count / max(1.0, th["min_diagonal_slashes"] * 1.15))
        + 0.25 * max(0.0, min(1.0, (th["max_dense_dot_share_pct"] + 15.0 - dense_dot_share_pct) / max(1.0, th["max_dense_dot_share_pct"] + 15.0)))
    )
    special_ok = (
        0.5 * min(1.0, len(green_notes) / max(1, th["min_green_notes"]))
        + 0.25 * min(1.0, yellow_x_span_cm / max(1.0, th["min_yellow_x_span_cm"]))
        + 0.25 * max(0.0, min(1.0, (100.0 - yellow_center_dot_pct) / max(1.0, 100.0 - th["max_yellow_center_dot_pct"])))
    )
    flow_smooth_ok = 1.0 if flow_moves_cnt < 10 else max(0.0, min(1.0, (50.0 - reversal_pct) / max(1.0, 50.0 - th["max_reversal_pct"] * 0.75)))
    body_dance_ok = (
        0.5 * max(0.0, min(1.0, (85.0 - center_static_pct) / max(1.0, 85.0 - th["max_center_static_pct"] * 0.85)))
        + 0.25 * min(1.0, body_sway_x_std / max(0.1, th["min_body_sway_x_std"] * 1.15))
        + 0.25 * min(1.0, macro_y_std / max(0.1, th["min_macro_y_std"] * 1.15))
    )
    score_parts = [
        min(1.0, e_val / max(0.1, th["min_energy_corr"] * 1.25)) * 12,
        min(1.0, on_val / max(50.0, th["min_honest_onset_pct"] * 1.15)) * 11,
        min(1.0, effective_gesture_eps / max(0.5, th["min_effective_eps"] * 1.12)) * 9,
        min(1.0, peak_4s_nps / max(1.0, th["min_peak_4s_nps"] * 1.12)) * 6,
        punch_space_ok * 12,
        min(1.0, ioi_entropy / (th["min_ioi_entropy"] * 1.12)) * 6,
        flow_smooth_ok * 11,
        body_dance_ok * 11,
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
        + (flow["both_transition_overspeed"] + flow["rail_curve_overspeed"]) * 5
        + unsafe_collisions * 15
        + spatial_collisions * 8
        + same_hand_micro_overlap * 8
        + special_hand_conflicts * 10
        + wall_conflicts * 10
        + playability["sustained_cross_runs"] * 8
        + playability["wall_opposite_side_notes"] * 4
        + playability["wall_rapid_lr_flip_count"] * 6
        + playability["wall_rapid_crouch_count"] * 6
        + playability["rail_plot_off_curve_count"] * 5
        + (15 if max_dense_dot_run_len > int(th["max_dense_dot_run_len"]) else 0)
        + (15 if dense_dot_share_pct > th["max_dense_dot_share_pct"] else 0)
        + (15 if (flow_moves_cnt >= 10 and reversal_pct > th["max_reversal_pct"]) else 0)
        + (12 if (flow_moves_cnt >= 10 and fast_y_vib_pct > th["max_fast_y_vib_pct"]) else 0)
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
            "rail_beat_plots": len(plot_parent),
            "rail_time_coverage_pct": playability["rail_time_coverage_pct"],
            "long_rail_plot_pct": playability["long_rail_plot_pct"],
            "rail_plot_off_curve_count": playability["rail_plot_off_curve_count"],
            "walls": len(walls),
            "wall_types": dict(wall_type_counts),
            "wall_missing_offset_count": playability["wall_missing_offset_count"],
            "wall_rapid_lr_flip_count": playability["wall_rapid_lr_flip_count"],
            "wall_rapid_crouch_count": playability["wall_rapid_crouch_count"],
            "wall_opposite_side_notes": playability["wall_opposite_side_notes"],
            "sustained_cross_runs": playability["sustained_cross_runs"],
            "max_cross_duration_sec": playability["max_cross_duration_sec"],
            "quiet_rest_intrusion_pct": playability["quiet_rest_intrusion_pct"],
            "motif_chorus_rhythm_sim": motif_stats["chorus_rhythm_sim"],
            "motif_chorus_pose_sim": motif_stats["chorus_pose_sim"],
            "arrangement_events_checked": arrangement_sync["checked"],
            "arrangement_sync_hits": arrangement_sync["hits"],
            "arrangement_sync_pct": arrangement_sync["sync_pct"],
            "arrangement_sync_by_type": arrangement_sync["by_type"],
            "avg_nps": round(avg_nps, 2),
            "peak_4s_nps": round(peak_4s_nps, 2),
            "effective_gesture_eps": round(effective_gesture_eps, 2),
            "smh_warnings": dict(smh_warn_counts),
            "max_speed_sq_s": round(max_speed, 1),
            "p90_speed_sq_s": round(p90_speed, 1),
            "p95_speed_sq_s": round(p95_speed, 1),
            "over_speed_count": over_speed_count,
            **flow,
            "off_16th_grid_notes": off_16th,
            "spatial_collisions": spatial_collisions,
            "unsafe_cross_collisions": unsafe_collisions,
            "wall_conflicts": wall_conflicts,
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
            "dense_dot_runs": len(dense_dot_runs),
            "max_dense_dot_run_len": max_dense_dot_run_len,
            "dense_dot_share_pct": round(dense_dot_share_pct, 1),
            "clear_breath_ratio_pct": round(clear_breath_ratio_pct, 1),
            "space_snap_rate_pct": round(space_snap_rate_pct, 1),
            "diagonal_slash_count": diagonal_slash_count,
            "pose_impact_count": pose_impact_count,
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
            "saliency_mode": saliency_sync["mode"],
            "salient_note_prec_pct": saliency_sync["salient_note_prec_pct"],
            "salient_peak_recall_pct": saliency_sync["salient_peak_recall_pct"],
            "vocal_sustain_rail_pct": saliency_sync["vocal_sustain_rail_pct"],
            "stem_hit_share_pct": saliency_sync["stem_hit_share_pct"],
            "ending_type": ending_quality["ending_type"],
            "ending_clean_finish": ending_quality["ending_clean_finish"],
            "ending_has_rail": ending_quality["ending_has_rail"],
            "ending_timing_diff_sec": ending_quality["ending_timing_diff_sec"],
            "vocal_sync_mode": vocal_dyn_sync["mode"],
            "vocal_syllable_prec_pct": vocal_dyn_sync["vocal_syllable_prec_pct"],
            "vocal_exact_onset_prec_pct": vocal_dyn_sync["vocal_exact_onset_prec_pct"],
            "vocal_syllable_recall_pct": vocal_dyn_sync["vocal_syllable_recall_pct"],
            "real_attack_hit_pct": vocal_dyn_sync.get("real_attack_hit_pct"),
            "vocal_silence_intrusion_pct": vocal_dyn_sync["vocal_silence_intrusion_pct"],
            "vocal_peak_hit_pct": vocal_dyn_sync["vocal_peak_hit_pct"],
            "vocal_strong_dbl_pct": vocal_dyn_sync["vocal_strong_dbl_pct"],
            "vocal_soft_dbl_pct": vocal_dyn_sync["vocal_soft_dbl_pct"],
            "vocal_strong_mean_d": vocal_dyn_sync["vocal_strong_mean_d"],
            "vocal_soft_mean_d": vocal_dyn_sync["vocal_soft_mean_d"],
            "vocal_dynamics_ratio": vocal_dyn_sync["vocal_dynamics_ratio"],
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
        if eps2 <= eps1 + 0.35:
            errs.append(f"難易度階段の破綻(実質EPS差不足): {d2}({eps2:.2f}) <= {d1}({eps1:.2f}) + 0.35")
        if nps2 <= nps1 + 0.45:
            errs.append(f"難易度階段の破綻(NPS差不足): {d2}({nps2:.2f}) <= {d1}({nps1:.2f}) + 0.45")
        if pk2 <= pk1 + 0.55:
            errs.append(f"難易度階段の破綻(ピーク爆発力停滞): {d2}({pk2:.2f}) <= {d1}({pk1:.2f}) + 0.55")
        if v2 <= v1 + 1.5:
            errs.append(f"難易度階段の破綻(手速度p90停滞): {d2}({v2:.1f}) <= {d1}({v1:.1f}) + 1.5 sq/s")
    if "Normal" in diff_results and "Expert" in diff_results:
        en = float(diff_results["Normal"]["metrics"].get("effective_gesture_eps", 1.0))
        ex = float(diff_results["Expert"]["metrics"].get("effective_gesture_eps", 0.0))
        if en > 0 and (ex / en) < 1.65:
            errs.append(f"Expertの実質難度不足: Expert/Normal EPS比 = {ex/en:.2f} < 1.65")
    if "Expert" in diff_results and "Master" in diff_results:
        ex = float(diff_results["Expert"]["metrics"].get("effective_gesture_eps", 1.0))
        ma = float(diff_results["Master"]["metrics"].get("effective_gesture_eps", 0.0))
        if ex > 0 and (ma / ex) < 1.18:
            errs.append(f"MasterのExpert超過幅不足: Master/Expert EPS比 = {ma/ex:.2f} < 1.18")
    if "Normal" in diff_results and "Master" in diff_results:
        en = float(diff_results["Normal"]["metrics"].get("effective_gesture_eps", 1.0))
        ma = float(diff_results["Master"]["metrics"].get("effective_gesture_eps", 0.0))
        if en > 0 and (ma / en) < 2.15:
            errs.append(f"Masterの実質難度不足: Master/Normal EPS比 = {ma/en:.2f} < 2.15")
    return errs


def main() -> int:
    parser = argparse.ArgumentParser(description="SMH公式物理・実質難易度・連打バランス・黄色/緑スペシャル多彩展開・音楽完全一致の総合監査")
    parser.add_argument("chart", type=Path, help="検査対象の .chart.json")
    parser.add_argument("--analysis", type=Path, default=None, help="対応する .analysis.json")
    args = parser.parse_args()
    if args.analysis and not args.analysis.is_file():
        parser.error(f"解析 JSON が見つかりません: {args.analysis}")

    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    analysis = (
        json.loads(args.analysis.read_text(encoding="utf-8"))
        if args.analysis
        else None
    )
    bpm = float(chart["bpm"])
    offset_ms = int(chart.get("offset_ms", 0))

    report: dict[str, Any] = {
        "song": f"{chart.get('artist', '')} - {chart.get('name', '')}",
        "bpm": bpm,
        "difficulties": {},
        "cross_difficulty_failures": [],
        "passed": bool(chart.get("difficulties")),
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
