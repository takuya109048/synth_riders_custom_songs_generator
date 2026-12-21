"""SMH公式物理基準(analysis.py)とスプライン連打(rails.py)＋HPSS音楽解析(beat_features)を融合した譜面生成スクリプト。"""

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

# SMH 公式安全エリア内での難易度プロファイル
DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "max_speed": 16.5,
        "stream_interval": 0.25,
        "stream_len_beats": 1.0,      # 5連打 (0.25拍刻み)
        "onset_thresh": 0.44,
        "wall_min_gap_beats": 12.0,
        "reach_scale": 0.86,
        "burst_prob_verse": 0.35,
        "burst_prob_chorus": 0.70,
    },
    "Hard": {
        "max_speed": 20.5,
        "stream_interval": 0.25,
        "stream_len_beats": 1.25,     # 6連打 (0.25拍刻み)
        "onset_thresh": 0.32,
        "wall_min_gap_beats": 10.0,
        "reach_scale": 0.96,
        "burst_prob_verse": 0.55,
        "burst_prob_chorus": 0.90,
    },
    "Expert": {
        "max_speed": 24.5,
        "stream_interval": 0.125,     # 32分スワイプ連打解禁！
        "stream_len_beats": 0.75,     # 7連打 (0.125拍刻み)
        "onset_thresh": 0.24,
        "wall_min_gap_beats": 9.0,
        "reach_scale": 0.98,
        "burst_prob_verse": 0.70,
        "burst_prob_chorus": 1.00,
    },
    "Master": {
        "max_speed": 28.5,
        "stream_interval": 0.125,
        "stream_len_beats": 0.875,    # 8連打 (0.125拍刻み)
        "onset_thresh": 0.19,
        "wall_min_gap_beats": 8.0,
        "reach_scale": 1.00,
        "burst_prob_verse": 0.85,
        "burst_prob_chorus": 1.00,
    },
}

# SMH 公式安全上限（SPIRAL_APEX = 4.76 から余裕を持たせて 4.45 以内、HEAD=(0,2.0) 半径 1.68 回避）
SAFE_APEX_MARGIN = smh_analysis.SPIRAL_APEX - 0.32  # 4.44 グリッド
HEAD_X, HEAD_Y = float(smh_analysis.HEAD_POSITION[0]), float(smh_analysis.HEAD_POSITION[1])
HEAD_KEEPOUT_R = math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.22  # 1.72 グリッド


def _sanitize_smh_xy(ntype: str, x: float, y: float) -> tuple[float, float]:
    """SMH公式の spiral_distortion / spiral_breakdown / head_area を100%回避する安全座標へ収める。"""
    neutral = smh_analysis.SPIRAL_NEUTRAL_OFFSET[ntype]
    nx, ny = float(neutral[0]), float(neutral[1])
    # ニュートラル位置から SAFE_APEX_MARGIN 以内に厳密クランプ
    x = float(np.clip(x, nx - SAFE_APEX_MARGIN, nx + SAFE_APEX_MARGIN))
    y = float(np.clip(y, max(-2.7, ny - SAFE_APEX_MARGIN), min(3.4, ny + SAFE_APEX_MARGIN)))
    # 顔面視界ブロック領域 (0, +2.0) 半径 1.72 以内を押し出す
    dx, dy = x - HEAD_X, y - HEAD_Y
    d = math.hypot(dx, dy)
    if d < HEAD_KEEPOUT_R:
        if d < 1e-4:
            dx = 1.0 if ntype == "right" else (-1.0 if ntype == "left" else 0.0)
            dy = -1.0 if dx == 0.0 else 0.0
            d = math.hypot(dx, dy)
        # both / single は上か下へ、左右手は自分の手側へ綺麗に逃がす
        if ntype in ("both", "single"):
            y = HEAD_Y + (HEAD_KEEPOUT_R + 0.05 if dy >= 0 else -(HEAD_KEEPOUT_R + 0.05))
            if y > 3.4:
                y = HEAD_Y - (HEAD_KEEPOUT_R + 0.05)
        else:
            push_x = (HEAD_KEEPOUT_R + 0.08) * (dx / d)
            push_y = (HEAD_KEEPOUT_R + 0.08) * (dy / d)
            x = HEAD_X + push_x
            y = HEAD_Y + push_y
        x = float(np.clip(x, nx - SAFE_APEX_MARGIN, nx + SAFE_APEX_MARGIN))
        y = float(np.clip(y, max(-2.7, ny - SAFE_APEX_MARGIN), min(3.4, ny + SAFE_APEX_MARGIN)))
    return x, y


def generate_difficulty_from_analysis(analysis: dict[str, Any], diff: str) -> dict[str, Any]:
    """SMHスプライン連打・滑らかレール・ワイパー・安全クロス・音楽疎密を統合した譜面を生成する。"""
    prof = DIFF_PROFILES[diff]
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

    notes: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    used_slots: set[tuple[str, float]] = set()
    used_wall_beats: list[float] = []

    def wall_safe_xy(ntype: str, beat: float, x: float, y: float) -> tuple[float, float]:
        for w in walls:
            db = beat - w["beat"]
            if -1.5 <= db <= 0.6:
                wt = w["type"]
                if wt == "crouch" and y > 0.3:
                    y = -1.9 * sc
                elif wt == "wall_left" and x < 1.2:
                    x = max(2.2, abs(x))
                elif wt == "wall_right" and x > -1.2:
                    x = -max(2.2, abs(x))
                elif wt == "angle_left" and x < 0.6 and y > 0.2:
                    x = max(2.0, x + 2.2)
                elif wt == "angle_right" and x > -0.6 and y > 0.2:
                    x = min(-2.0, x - 2.2)
                elif wt == "center" and abs(x) < 2.0:
                    x = 2.6 if x >= 0 else -2.6
        return _sanitize_smh_xy(ntype, x, y)

    def near_any_wall(beat: float, margin_beats: float = 1.25) -> bool:
        return any(abs(beat - wb) <= margin_beats for wb in used_wall_beats)

    def add_wall(wtype: str, beat: float) -> bool:
        b = round(beat * 4.0) / 4.0
        min_gap = max(prof["wall_min_gap_beats"], math.ceil(3.4 / spb))
        if b < 14.0 or b > end_beat - 12.0:
            return False
        if any(abs(b - wb) < min_gap for wb in used_wall_beats):
            return False
        used_wall_beats.append(b)
        rx, ry = WALL_COMFORT[wtype]
        walls.append({"type": wtype, "beat": round(b, 4), "x": rx, "y": ry, "angle": 0.0})
        return True

    def add_note(ntype: str, beat: float, x: float, y: float, rail: list[list[float]] | None = None) -> bool:
        b = round(beat * 8.0) / 8.0
        if b < 0.0 or b > end_beat or (ntype, b) in used_slots:
            return False
        x, y = wall_safe_xy(ntype, b, x, y)
        used_slots.add((ntype, b))
        item: dict[str, Any] = {"type": ntype, "beat": round(b, 4), "x": round(x, 3), "y": round(y, 3)}
        if rail:
            # SMH の RAIL_NODE_DIST (2.0拍) を確実に下回るよう 0.5拍刻みでスプライン補間する！
            raw_pts = np.array([[x, y, b]] + [[rx, ry, round(rb * 8.0) / 8.0] for rx, ry, rb in rail], dtype=float)
            if raw_pts.shape[0] >= 2 and raw_pts[-1, 2] > raw_pts[0, 2]:
                interp = smh_rails.interpolate_nodes(raw_pts, mode="spline", interval=0.5)
                clean: list[list[float]] = []
                prev_b = b
                for row in interp[1:]:
                    rb_r = round(float(row[2]) * 8.0) / 8.0
                    if rb_r <= prev_b or rb_r > end_beat + 4.0:
                        continue
                    rx_c, ry_c = wall_safe_xy(ntype, rb_r, float(row[0]), float(row[1]))
                    clean.append([round(rx_c, 3), round(ry_c, 3), round(rb_r, 4)])
                    prev_b = rb_r
                if clean:
                    item["rail"] = clean
        notes.append(item)
        return True

    def add_spline_stream(
        ntype: str,
        ctrl_pts: list[tuple[float, float, float]],
        interval: float | None = None,
    ) -> None:
        """SMH rails.interpolate_nodes(spline) を使い、滑らかな大弧上に連打ノートスタックを生成する。"""
        if len(ctrl_pts) < 2:
            return
        iv = interval if interval is not None else float(prof["stream_interval"])
        arr = np.array(ctrl_pts, dtype=float)
        if arr[-1, 2] <= arr[0, 2]:
            return
        interp = smh_rails.interpolate_nodes(arr, mode="spline", interval=iv)
        for row in interp:
            add_note(ntype, float(row[2]), float(row[0]), float(row[1]))

    def melody_y(b: int) -> float:
        bf = bf_map.get(b)
        mh = float(bf["melody_h"]) if bf else 0.0
        return float(np.clip((0.3 + 2.0 * mh) * sc, -2.2, 3.0))

    # =========================================================================
    # Phase 1: 音楽のキック強拍に「避けやすい快適壁」を厳選配置
    # =========================================================================
    # center 壁は Expert/Master のみ（Normal/Hard は直感的な crouch / wall_left / wall_right / angle に絞る）
    wall_cycle = (
        ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right"]
        if diff in ("Normal", "Hard")
        else ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right", "center"]
    )
    w_idx = 0
    for sec in sections:
        role = sec["role"]
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - 8)
        if role in ("intro", "break", "outro") or sec["energy"] < 0.42:
            continue
        cands = [
            (bf_map[b]["kick"] + 0.4 * bf_map[b]["energy"], b)
            for b in range(b0 + 2, b1 - 2, 2)
            if b in bf_map and bf_map[b]["kick"] >= 0.38
        ]
        cands.sort(reverse=True)
        for _, wb in cands[:2]:
            wt = "crouch" if (role == "pre_chorus" and wb >= b1 - 6) else wall_cycle[w_idx % len(wall_cycle)]
            if add_wall(wt, float(wb)):
                w_idx += 1

    walls.sort(key=lambda w: w["beat"])
    wall_by_beat: dict[int, dict[str, Any]] = {int(round(w["beat"])): w for w in walls}

    # =========================================================================
    # Phase 2: SMH 公式技法ベースの振付プリミティブ（連打スタック・ワイパー・X字交差）
    # =========================================================================
    def place_squat_sequence(wb: float):
        """1拍前から下降誘導 → 頭上crouch壁くぐり → 低段両手 → 上昇(顔面回避)"""
        add_note("right", wb - 1.0, 3.6 * sc, 0.8)
        add_note("left", wb - 1.0, -3.6 * sc, 0.8)
        add_note("right", wb + 0.5, 3.8 * sc, -2.2 * sc)
        add_note("left", wb + 0.5, -3.8 * sc, -2.2 * sc)
        # 立ち上がりは両手ハイウィングまたは顔面上のboth(+3.4には届かないので安全下端/左右大開き)
        add_note("right", wb + 1.5, 4.4 * sc, 2.8 * sc)
        add_note("left", wb + 1.5, -4.4 * sc, 2.8 * sc)
        if diff in ("Expert", "Master"):
            add_note("both", wb + 2.0, 0.0, 0.1)  # 胸前ど真ん中パワーフィニッシュ(頭回避)

    def place_side_dodge_arc(wtype: str, wb: float):
        """wall_left / wall_right / center の1.5拍前から回避側へ導き、美しい縦アーチで通過"""
        side = 1.0 if wtype in ("wall_left", "center") else -1.0
        hand = "right" if side > 0 else "left"
        add_note(hand, wb - 1.5, side * 2.6 * sc, 0.6)
        add_note(hand, wb - 0.5, side * 3.8 * sc, -1.2 * sc)
        # 壁通過中に回避側で滑らかな縦レール（連打は重ねず視認性を確保！）
        add_note(hand, wb, side * 4.4 * sc, -1.6 * sc, [
            [side * 4.6 * sc, 0.6, wb + 0.75],
            [side * 3.2 * sc, 2.8 * sc, wb + 1.5],
        ])

    def place_x_cross_rail(b0: float, dur: float = 2.0, right_over: bool = True):
        """SMH安全エリア内で美しくX字交差するツインレール（顔面(0,2)回避！）"""
        # 上ラインは y=0.6〜0.0 (顔より下) または y=+3.2 (顔より上ではなく外から斜め) → 顔(0,2.0)半径1.72を完全回避！
        # 右手: (+4.6, +2.6) -> (-0.2, +0.1) -> (-2.4, -0.6) / 左手: (-4.6, -2.2) -> (+0.2, -1.8) -> (+2.4, -2.0)
        if right_over:
            add_note("right", b0, 4.6 * sc, 2.6 * sc, [[1.6 * sc, 0.4, b0 + dur * 0.5], [-2.2 * sc, 0.0, b0 + dur]])
            add_note("left", b0, -4.6 * sc, -2.0 * sc, [[-1.6 * sc, -2.2 * sc, b0 + dur * 0.5], [2.2 * sc, -2.2 * sc, b0 + dur]])
        else:
            add_note("left", b0, -4.6 * sc, 2.6 * sc, [[-1.6 * sc, 0.4, b0 + dur * 0.5], [2.2 * sc, 0.0, b0 + dur]])
            add_note("right", b0, 4.6 * sc, -2.0 * sc, [[1.6 * sc, -2.2 * sc, b0 + dur * 0.5], [-2.2 * sc, -2.2 * sc, b0 + dur]])

    def place_wiper_stream(b0: float, dur: float = 1.5, go_left: bool = True, as_stream: bool = True):
        """SMH sine_sway 黄金幅のパラレル・ワイパー（下弧で顔面(0,2)を綺麗に回避しながら大スイング！）"""
        # 両手の平行幅 = 2.4、中心 x = +2.6 <-> -2.6 (R: +3.8 <-> -1.4, L: +1.4 <-> -3.8 → SPIRAL_APEX完全内！)
        x0, x1 = (2.5 * sc, -2.5 * sc) if go_left else (-2.5 * sc, 2.5 * sc)
        # U字の下弧 (y: +1.6 -> -1.4 -> +1.6) で顔面(0, 2.0)を完璧に避けつつ腰を落とす大スウェイ！
        r_ctrl = [(x0 + 1.25, 1.4 * sc, b0), (1.25, -1.6 * sc, b0 + dur * 0.5), (x1 + 1.25, 1.4 * sc, b0 + dur)]
        l_ctrl = [(x0 - 1.25, 1.4 * sc, b0), (-1.25, -1.6 * sc, b0 + dur * 0.5), (x1 - 1.25, 1.4 * sc, b0 + dur)]
        if as_stream:
            iv = 0.25 if diff in ("Normal", "Hard") else 0.125
            add_spline_stream("right", r_ctrl, interval=iv)
            add_spline_stream("left", l_ctrl, interval=iv)
        else:
            add_note("right", r_ctrl[0][2], r_ctrl[0][0], r_ctrl[0][1], [[p[0], p[1], p[2]] for p in r_ctrl[1:]])
            add_note("left", l_ctrl[0][2], l_ctrl[0][0], l_ctrl[0][1], [[p[0], p[1], p[2]] for p in l_ctrl[1:]])

    def place_slash_stream(hand: str, b0: float, dur: float, rising: bool = True, cross_end: bool = False):
        """片手で大弧を描きながら「ザザザザッ！」と一気に振り抜くスプライン連打ストリーム"""
        s = 1.0 if hand == "right" else -1.0
        if cross_end:
            # 外側から中央下を通って反対側へ大きくクロススラッシュ連打！
            pts = [
                (s * 4.6 * sc, -1.8 * sc, b0),
                (s * 2.2 * sc, -0.6 * sc, b0 + dur * 0.5),
                (-s * 2.0 * sc, 0.2 * sc if hand == "right" else -1.8 * sc, b0 + dur),
            ]
        elif rising:
            # 下外 → 外側中段 → 上外へ大きく駆け上がる弧（70cm大スイング！）
            pts = [
                (s * 2.0 * sc, -2.2 * sc, b0),
                (s * 4.7 * sc, 0.2 * sc, b0 + dur * 0.5),
                (s * 2.4 * sc, 3.0 * sc, b0 + dur),
            ]
        else:
            # 上外 → 外側中段 → 下内へ豪快に斬り下ろす弧！
            pts = [
                (s * 2.6 * sc, 3.0 * sc, b0),
                (s * 4.7 * sc, 0.2 * sc, b0 + dur * 0.5),
                (s * 1.6 * sc, -2.2 * sc, b0 + dur),
            ]
        add_spline_stream(hand, pts, interval=float(prof["stream_interval"]))

    def place_cross_burst(b0: float, right_over: bool = True):
        """安全クロスヒット（顔面回避・上下差2.4）→ 0.5〜1拍後にフルウィング解放"""
        # 右手 (-2.0, +0.2) × 左手 (+2.0, -2.2) → どちらも顔(0,2)から遠く安全＆明確なX字交差！
        ry, ly = (0.3, -2.1 * sc) if right_over else (-2.1 * sc, 0.3)
        add_note("right", b0, -2.0 * sc, ry)
        add_note("left", b0, 2.0 * sc, ly)
        # 解放は 0.75〜1.0 拍後に左右外側 (+4.5, +2.4) / (-4.5, +2.4) へ爽快スイング
        dt_open = 1.0 if diff == "Normal" else 0.75
        add_note("right", b0 + dt_open, 4.5 * sc, 2.4 * sc)
        add_note("left", b0 + dt_open, -4.5 * sc, 2.4 * sc)

    # =========================================================================
    # Phase 3: セクション役割 × 音楽疎密（連打・レール・休符・大振り）のドラマチック展開
    # =========================================================================
    verse_idx = 0
    chorus_idx = 0

    for sec in sections:
        role = sec["role"]
        b0 = int(sec["beat_start"])
        b1 = min(int(sec["beat_end"]), end_beat)
        if b0 >= b1:
            continue

        # --- INTRO / BREAK / OUTRO: 雄大な滑らかレール＋余白（静のコントラスト） ---
        if role in ("intro", "break", "outro"):
            if role == "outro" and b1 >= end_beat - 4:
                add_note("right", float(b0), 4.6 * sc, 2.4 * sc, [[4.2 * sc, -1.6 * sc, b0 + 2.0], [2.2 * sc, 0.4, b0 + 4.0]])
                add_note("left", float(b0), -4.6 * sc, 2.4 * sc, [[-4.2 * sc, -1.6 * sc, b0 + 2.0], [-2.2 * sc, 0.4, b0 + 4.0]])
                fin_b = min(float(b0 + 6), float(end_beat - 4))
                add_note("both", fin_b, 0.0, 0.2, [[0.0, -1.2 * sc, fin_b + 2.0], [0.0, -0.2, fin_b + 3.5]])
                continue

            for sb in range(b0, b1, 4):
                bf = bf_map.get(sb)
                if not bf or (bf["is_quiet"] and not (role == "intro" and sb == 0)):
                    continue
                side = 1.0 if ((sb // 4) % 2 == 0) else -1.0
                if role == "break":
                    # 大きく優雅な single S字レール（顔回避）
                    add_note("single", float(sb), 0.0, -0.2, [
                        [side * 3.4 * sc, -1.6 * sc, sb + 1.0],
                        [-side * 3.4 * sc, 0.2, sb + 2.5],
                    ])
                else:
                    hand = "right" if side > 0 else "left"
                    add_note(hand, float(sb), side * 2.2 * sc, 2.6 * sc, [
                        [side * 4.6 * sc, 0.2, sb + 1.5],
                        [side * 2.0 * sc, -2.0 * sc, sb + 3.0],
                    ])
            continue

        # --- VERSE: 「片手メロディ＋スプライン連打アクセント」×「ワイパー連打」×「レール＋ドラム」 ---
        if role == "verse":
            vmode = verse_idx % 3
            verse_idx += 1
            b = b0
            while b < b1:
                if b in wall_by_beat:
                    wt = wall_by_beat[b]["type"]
                    if wt == "crouch":
                        place_squat_sequence(float(b))
                    elif wt in ("wall_left", "wall_right", "center"):
                        place_side_dodge_arc(wt, float(b))
                    b += 3
                    continue
                bf = bf_map.get(b)
                if not bf:
                    b += 1
                    continue
                rel = b - b0

                # Verse では「4小節(16拍)に2回」のキメ箇所(rel=6, 14)にだけスプライン連打を挿入して疎密のドラマを作る！
                if not near_any_wall(float(b), 1.5) and rel in (6, 14) and b + 2 <= b1:
                    hand = "right" if (rel < 8) else "left"
                    if vmode == 1 and rel == 14:
                        place_wiper_stream(float(b), dur=1.25 if diff in ("Normal", "Hard") else 0.75, go_left=True, as_stream=True)
                    else:
                        place_slash_stream(hand, float(b), dur=float(prof["stream_len_beats"]), rising=(rel == 6), cross_end=(rel == 14))
                    b += 2
                    continue

                # 伸びるメロディ(sustain高)または4拍頭は滑らかロングレール（1.5〜2.5拍の余韻！）
                if (bf["sustain"] >= 0.42 or rel in (0, 8)) and b + 2 <= b1 and not near_any_wall(b + 1.0, 1.2):
                    hand = "right" if (rel < 8) else "left"
                    s = 1.0 if hand == "right" else -1.0
                    my = melody_y(b)
                    rlen = 2.0 if (rel % 8 == 0) else 1.5
                    add_note(hand, float(b), s * 2.2 * sc, my, [
                        [s * 4.5 * sc, float(np.clip(my + 1.4, -2.2, 3.0)), b + rlen * 0.5],
                        [s * 2.2 * sc, float(np.clip(my - 1.4, -2.2, 3.0)), b + rlen],
                    ])
                    b += 2
                    continue

                # Master: Verse の rel=2, 10 にもワイパー/クロス解放を入れて全身運動量を確保！
                if diff == "Master" and rel == 2 and not near_any_wall(float(b), 1.4) and b + 2 <= b1:
                    place_wiper_stream(float(b), dur=0.75, go_left=(verse_idx % 2 == 0), as_stream=True)
                    b += 2
                    continue
                if diff == "Master" and rel == 10 and not near_any_wall(float(b), 1.4) and b + 2 <= b1:
                    place_cross_burst(float(b), right_over=(verse_idx % 2 == 0))
                    b += 2
                    continue

                # 単発メロディ（実オンセットの0.0 / 0.5拍＋強拍で反対手カウンター：0.5/1.0/1.5拍の豊かなリズム！）
                hand = "right" if (rel < 8) else "left"
                s = 1.0 if hand == "right" else -1.0
                placed_any = False
                for o in bf["onsets"]:
                    sub, st = float(o["sub"]), float(o["str"])
                    if sub in (0.25, 0.75) and diff in ("Normal", "Hard"):
                        continue
                    if st >= prof["onset_thresh"]:
                        up = ((rel + int(sub * 4)) % 2 == 0)
                        gx = s * (4.5 if up else 2.0) * sc
                        gy = float(np.clip(melody_y(b) + (1.5 if up else -1.5), -2.4 * sc, 3.1 * sc))
                        add_note(hand, b + sub, gx, gy)
                        placed_any = True
                if not placed_any and bf["kick"] >= 0.50:
                    add_note(hand, float(b), s * 3.6 * sc, melody_y(b))
                b += 1
            continue

        # --- PRE-CHORUS: クロスレール → 連打ストリーム駆け上がり → サビ爆発！ ---
        if role == "pre_chorus":
            b = b0
            while b < b1:
                if b in wall_by_beat:
                    wt = wall_by_beat[b]["type"]
                    if wt == "crouch":
                        place_squat_sequence(float(b))
                    elif wt in ("wall_left", "wall_right", "center"):
                        place_side_dodge_arc(wt, float(b))
                    b += 3
                    continue
                rel = b - b0
                if b >= b1 - 4:
                    # サビ直前：左右連続スプライン連打駆け上がり → フィニッシュ！
                    place_slash_stream("right", float(b1 - 4), dur=1.25, rising=True)
                    place_slash_stream("left", float(b1 - 2.5), dur=1.25, rising=True)
                    add_note("right", float(b1 - 0.5), 4.6 * sc, 3.0 * sc)
                    add_note("left", float(b1 - 0.5), -4.6 * sc, 3.0 * sc)
                    break
                if rel == 0 and b + 2 <= b1 and not near_any_wall(float(b), 1.0):
                    place_x_cross_rail(float(b), dur=2.0, right_over=True)
                    b += 2
                    continue
                if rel % 4 == 2 and not near_any_wall(float(b), 1.2):
                    place_cross_burst(float(b), right_over=(rel % 8 == 2))
                    b += 2
                    continue
                if not near_any_wall(float(b), 1.2):
                    place_slash_stream("right" if rel % 8 < 4 else "left", float(b), dur=float(prof["stream_len_beats"]), rising=(rel % 2 == 0))
                    if diff == "Master":
                        place_slash_stream("left" if rel % 8 < 4 else "right", float(b + 0.5), dur=float(prof["stream_len_beats"]), rising=(rel % 2 == 1))
                    b += 2
                else:
                    b += 1
            continue

        # --- CHORUS: サビ爆発（X字クロスレール × ワイパー連打 × スプライン連打 × クロス解放） ---
        if role == "chorus":
            c_style = chorus_idx % 3
            chorus_idx += 1
            b = b0
            while b < b1:
                if b in wall_by_beat:
                    wt = wall_by_beat[b]["type"]
                    if wt == "crouch":
                        place_squat_sequence(float(b))
                    elif wt in ("wall_left", "wall_right", "center"):
                        place_side_dodge_arc(wt, float(b))
                    b += 3
                    continue
                rel = b - b0
                bf = bf_map.get(b)
                if not bf:
                    b += 1
                    continue

                # サビ頭と折り返し(rel=0, 8): 堂々たるビッグX字クロスレール！
                if rel in (0, 8) and b + 2 <= b1 and not near_any_wall(float(b + 1), 1.0):
                    place_x_cross_rail(float(b), dur=2.0, right_over=(rel == 0))
                    b += 2
                    continue

                # 4拍ごとに「ワイパー連打」「クロス解放＋スラッシュ連打」「両手スプライン連打＋大スイング」を切替！
                blk = (rel // 4) % 4
                if (blk + c_style) % 3 == 0 and not near_any_wall(float(b + 0.5), 1.3):
                    # 前半2拍：両手ワイパー連打、後半2拍：反対方向へスウェイ（Expert/Masterは連打＆クロス強化！）
                    if rel % 4 == 0:
                        dur_w = 1.0 if diff in ("Normal", "Hard") else 0.75
                        place_wiper_stream(float(b), dur=dur_w, go_left=True, as_stream=True)
                        if diff in ("Expert", "Master"):
                            place_wiper_stream(float(b + 1.0), dur=0.75, go_left=False, as_stream=True)
                    else:
                        if diff == "Master":
                            place_cross_burst(float(b), right_over=True)
                            place_wiper_stream(float(b + 1.0), dur=0.75, go_left=False, as_stream=True)
                        elif diff == "Expert":
                            place_cross_burst(float(b), right_over=True)
                            add_note("both", b + 1.5, 0.0, 0.2)
                        else:
                            place_wiper_stream(float(b), dur=1.5, go_left=False, as_stream=False)
                    b += 2
                    continue
                elif (blk + c_style) % 3 == 1 and not near_any_wall(float(b + 0.5), 1.3):
                    # 前半2拍：ビッグX字クロス解放、後半2拍：クロススラッシュ連打！
                    if rel % 4 == 0:
                        place_cross_burst(float(b), right_over=(rel % 8 == 0))
                        if diff in ("Expert", "Master"):
                            place_cross_burst(float(b + 1.0), right_over=(rel % 8 != 0))
                        b += 2
                    else:
                        hand = "right" if (rel % 8 < 4) else "left"
                        other = "left" if hand == "right" else "right"
                        place_slash_stream(hand, float(b), dur=float(prof["stream_len_beats"]), rising=True, cross_end=True)
                        if diff == "Master":
                            place_slash_stream(other, float(b + 0.875), dur=0.875, rising=False, cross_end=True)
                        else:
                            osign = 1.0 if other == "right" else -1.0
                            add_note(other, b + 0.5, osign * 4.4 * sc, -2.0 * sc)
                            add_note(other, b + 1.5, osign * 4.4 * sc, 2.8 * sc)
                        b += 2
                    continue
                else:
                    # 両手対称スプライン連打＋大開きスイング（Masterは1拍往復連打で超爽快HIIT！）
                    if not near_any_wall(float(b + 0.5), 1.3):
                        dur_s = float(prof["stream_len_beats"])
                        rising = (rel % 4 == 0)
                        place_slash_stream("right", float(b), dur=dur_s, rising=rising)
                        place_slash_stream("left", float(b), dur=dur_s, rising=rising)
                        if diff == "Master":
                            place_slash_stream("right", float(b + 1.0), dur=0.75, rising=not rising)
                            place_slash_stream("left", float(b + 1.0), dur=0.75, rising=not rising)
                        elif diff in ("Hard", "Expert") and b + 1.5 < b1:
                            add_note("right", b + 1.5, 4.6 * sc, (-2.2 if rising else 2.8) * sc)
                            add_note("left", b + 1.5, -4.6 * sc, (-2.2 if rising else 2.8) * sc)
                        b += 2
                    else:
                        add_note("right", float(b), 3.6 * sc, 0.4)
                        add_note("left", float(b), -3.6 * sc, 0.4)
                        b += 1

    # =========================================================================
    # Phase 4: SMH公式物理安全保証パス（最大手速度上限＋衝突ゼロ＋顔面/Spiral回避）
    # =========================================================================
    notes.sort(key=lambda n: n["beat"])
    max_v = float(prof["max_speed"])

    # 0. Rail-Overlap Guard: 同一手のレール走行中 [start, end + 0.25] に割り込む別ノーツ/別レールを完全除去！
    notes.sort(key=lambda n: n["beat"])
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

    # 1. スプライン補間時に顔面(0, 2.0)半径1.65をかすめるレール節・ヘッドがあれば外側へ押し出す
    for n in notes:
        if "rail" not in n:
            continue
        nt = n["type"]
        pts = np.array([[n["x"], n["y"], n["beat"]]] + n["rail"], dtype=float)
        crv = smh_rails.interpolate_nodes(pts, mode="spline", interval=1 / 32)
        hd = np.hypot(crv[:, 0] - HEAD_X, crv[:, 1] - HEAD_Y)
        if float(np.min(hd)) <= math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.08:
            if n["y"] > 0.2 and abs(n["x"]) < 2.2:
                n["x"], n["y"] = [round(v, 3) for v in wall_safe_xy(nt, n["beat"], n["x"], 0.1)]
            for seg in n["rail"]:
                if seg[1] > 0.2 and abs(seg[0]) < 2.2:
                    sx, sy = wall_safe_xy(nt, seg[2], seg[0], 0.1)
                    seg[0], seg[1] = round(sx, 3), round(sy, 3)

    # 2. 同時刻(±0.14s)クロス近接衝突の完全解消（全ヘッド＆レール節）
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
                nrx, nry = wall_safe_xy("right", rb, rx, 0.3)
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

    # 3. 最終物理速度リミッタ（全押し出し後に実行し、同一手の速度超過を100% 0件に収束させる！）
    for _ in range(15):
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
                max_dist = max_v * dt * 0.90
                if dist > max_dist:
                    if idx1 != idx2 and dt < 0.45:
                        # 別オブジェクト間の超接近ワープは単発側（なければ後続側）を綺麗に除去
                        if "rail" not in n2:
                            to_drop.add(idx2)
                        elif "rail" not in n1:
                            to_drop.add(idx1)
                        else:
                            to_drop.add(idx2)
                    else:
                        ratio = max_dist / dist
                        nx, ny = wall_safe_xy(hand, b2, x1 + (x2 - x1) * ratio, y1 + (y2 - y1) * ratio)
                        if math.hypot(nx - x1, ny - y1) > max_v * dt * 0.98 and idx1 != idx2:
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
        "mapper": "AI SMH-Stream Exercise Mapper",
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
    parser = argparse.ArgumentParser(description="SMH公式基準＋スプライン連打＋HPSS音楽解析から譜面JSONを生成")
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
