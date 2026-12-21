"""トップダウン難易度設計 × 外部リファレンス16大コレオグラフィ(4色フル活用: 青/ピンク+緑5種+黄5種) × SMH pattern_generation/rails × HPSS 16分サブビート解析で譜面を生成するスクリプト (v8)。"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from synth_mapping_helper import analysis as smh_analysis
from synth_mapping_helper import pattern_generation as smh_pat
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

# トップダウン難易度プロファイル（Master基準から Expert → Hard → Normal へ階段状にスケールダウン）
DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "level": 1,
        "max_speed": 17.5,
        "reach_scale": 0.90,
        "wall_min_gap_beats": 12.0,
        "target_fill_bursts": 6,
        "fill_burst_notes": 4,        # 16分 4連 (0.75拍)
        "sub_thresh_main": 0.44,
        "sub_thresh_sync16": 0.99,
        "indep_sub_step": 1.0,
        "verse_counter_thresh": 0.99,
    },
    "Hard": {
        "level": 2,
        "max_speed": 21.5,
        "reach_scale": 0.96,
        "wall_min_gap_beats": 10.0,
        "target_fill_bursts": 9,
        "fill_burst_notes": 5,        # 16分 5連 (1.0拍)
        "sub_thresh_main": 0.34,
        "sub_thresh_sync16": 0.56,
        "indep_sub_step": 0.5,
        "verse_counter_thresh": 0.66,
    },
    "Expert": {
        "level": 3,
        "max_speed": 25.5,
        "reach_scale": 0.99,
        "wall_min_gap_beats": 9.0,
        "target_fill_bursts": 13,
        "fill_burst_notes": 5,        # 16分 5連 (1.0拍)
        "sub_thresh_main": 0.22,
        "sub_thresh_sync16": 0.34,
        "indep_sub_step": 0.5,
        "verse_counter_thresh": 0.44,
    },
    "Master": {
        "level": 4,
        "max_speed": 29.5,
        "reach_scale": 1.00,
        "wall_min_gap_beats": 8.0,
        "target_fill_bursts": 21,
        "fill_burst_notes": 5,        # 16分 5連 (1.0拍)
        "sub_thresh_main": 0.12,
        "sub_thresh_sync16": 0.19,
        "indep_sub_step": 0.25,
        "verse_counter_thresh": 0.26,
    },
}

# SMH 公式安全上限（|x - nx| <= 4.52 かつ |x| <= 4.54 でスプライン補間も含め spiral_distortion=0 を保証）
SAFE_APEX_RADIUS = smh_analysis.SPIRAL_APEX - 0.24  # 4.52 グリッド
SAFE_ABS_X_MAX = smh_analysis.SPIRAL_APEX - 0.22    # 4.54 グリッド
HEAD_X, HEAD_Y = float(smh_analysis.HEAD_POSITION[0]), float(smh_analysis.HEAD_POSITION[1])
HEAD_KEEPOUT_R = math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.25  # 1.75 グリッド


def _sanitize_smh_xy(ntype: str, x: float, y: float) -> tuple[float, float]:
    """SMH公式の spiral_distortion / spiral_breakdown / head_area を100%回避する安全座標へ収める。"""
    neutral = smh_analysis.SPIRAL_NEUTRAL_OFFSET[ntype]
    nx, ny = float(neutral[0]), float(neutral[1])

    def _clamp_safe(cx: float, cy: float) -> tuple[float, float]:
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        cy = float(np.clip(cy, -2.60, 3.30))
        dx, dy = cx - nx, cy - ny
        dist = math.hypot(dx, dy)
        if dist > SAFE_APEX_RADIUS:
            scale = SAFE_APEX_RADIUS / dist
            cx = nx + dx * scale
            cy = ny + dy * scale
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        return cx, cy

    x, y = _clamp_safe(x, y)
    dx, dy = x - HEAD_X, y - HEAD_Y
    d = math.hypot(dx, dy)
    if d < HEAD_KEEPOUT_R:
        if d < 1e-4:
            dx = 1.0 if ntype == "right" else (-1.0 if ntype == "left" else 0.0)
            dy = -1.0 if dx == 0.0 else 0.0
            d = math.hypot(dx, dy)
        if ntype in ("both", "single"):
            # 緑・黄色が顔面にかかったら、左右位置を保ちつつ顔の下側または外側へ綺麗に逃がす
            if abs(dx) >= 0.9:
                x = HEAD_X + math.copysign(HEAD_KEEPOUT_R + 0.14, dx)
                y = min(y, HEAD_Y - 0.25)
            else:
                y = HEAD_Y - (HEAD_KEEPOUT_R + 0.14)
        else:
            if dy > -0.3 and abs(dx) < 1.2:
                dy = -1.0
                dx = 0.8 if ntype == "right" else -0.8
                d = math.hypot(dx, dy)
            x = HEAD_X + (HEAD_KEEPOUT_R + 0.12) * (dx / d)
            y = HEAD_Y + (HEAD_KEEPOUT_R + 0.12) * (dy / d)
        x, y = _clamp_safe(x, y)
    return x, y


def _get_sub_events(bf: dict[str, Any] | None) -> list[dict[str, float]]:
    if not bf:
        return [
            {"sub": s, "kick": 0.0, "snare": 0.0, "hat": 0.0, "melody": 0.0, "pitch": 0.0, "str": 0.0}
            for s in (0.0, 0.25, 0.5, 0.75)
        ]
    if bf.get("sub_events"):
        return bf["sub_events"]
    on_map = {round(float(o["sub"]) * 4.0) / 4.0: float(o["str"]) for o in bf.get("onsets", [])}
    out = []
    for s in (0.0, 0.25, 0.5, 0.75):
        st = on_map.get(s, 0.0)
        out.append(
            {
                "sub": s,
                "kick": float(bf.get("kick", 0.0)) * (1.0 if s == 0.0 else 0.5) if st > 0 else 0.0,
                "snare": float(bf.get("snare", 0.0)) * (1.0 if s in (0.0, 0.5) else 0.4) if st > 0 else 0.0,
                "hat": st * 0.5,
                "melody": st,
                "pitch": float(bf.get("melody_h", 0.0)),
                "str": st,
            }
        )
    return out


def generate_difficulty_from_analysis(analysis: dict[str, Any], diff: str) -> dict[str, Any]:
    """トップダウン設計 × 外部リファレンス16パターン(4色フル活用) × 16分サブビート同期 × SMH安全保証。"""
    prof = DIFF_PROFILES[diff]
    lvl = int(prof["level"])
    bpm = float(analysis["bpm"])
    spb = 60.0 / bpm
    beat_features: list[dict[str, Any]] = analysis["beat_features"]
    sections: list[dict[str, Any]] = analysis["sections"]

    if not beat_features:
        raise ValueError("analysis.json に beat_features がありません。最新の analyze_audio.py で再解析してください。")

    bf_map: dict[int, dict[str, Any]] = {int(bf["beat"]): bf for bf in beat_features}
    max_beat = max(bf_map.keys())
    # 終端 1.0s 以上（SMH END_PADDING）の安全余白を確保しつつ、爆音アウトロも最後まで弾き切る
    end_pad_beats = max(4, int(math.ceil(2.4 / spb)))
    end_beat = max(16, max_beat - end_pad_beats)
    sc = float(prof["reach_scale"])

    all_e = [float(bf["energy"]) for bf in beat_features if not bf.get("is_quiet")]
    e_p20 = float(np.percentile(all_e, 20)) if all_e else 0.38
    e_p35 = float(np.percentile(all_e, 35)) if all_e else 0.48
    e_p55 = float(np.percentile(all_e, 55)) if all_e else 0.58
    e_p70 = float(np.percentile(all_e, 70)) if all_e else 0.66
    # 曲長スケール係数（270秒基準。短めの曲でも壁・フィルが緑/黄色/クロス枠を圧迫しないように調整）
    song_dur_min = max(1.5, (end_beat * spb) / 60.0)

    rhythm_prof = analysis.get("rhythm_profile", {})
    use_32nd = bool(rhythm_prof.get("has_32nd_notes", False)) and lvl >= 3
    grid_step = 0.125 if use_32nd else 0.25

    notes: list[dict[str, Any]] = []
    walls: list[dict[str, Any]] = []
    used_slots: set[tuple[str, float]] = set()
    used_wall_beats: list[float] = []
    fill_protected_ranges: list[tuple[float, float]] = []

    def snap_beat(beat: float) -> float:
        div = 1.0 / grid_step
        return round(beat * div) / div

    def wall_safe_xy(ntype: str, beat: float, x: float, y: float) -> tuple[float, float]:
        for w in walls:
            db = beat - w["beat"]
            if -1.5 <= db <= 0.65:
                wt = w["type"]
                if wt == "crouch" and y > 0.2:
                    y = -2.0 * sc
                elif wt == "wall_left" and x < 1.2:
                    x = max(2.2, abs(x))
                elif wt == "wall_right" and x > -1.2:
                    x = -max(2.2, abs(x))
                elif wt == "angle_left" and x < 0.7 and y > 0.2:
                    x = max(2.0, x + 2.2)
                elif wt == "angle_right" and x > -0.7 and y > 0.2:
                    x = min(-2.0, x - 2.2)
                elif wt == "center" and abs(x) < 2.0:
                    x = 2.6 if x >= 0 else -2.6
        return _sanitize_smh_xy(ntype, x, y)

    def near_any_wall(beat: float, margin_beats: float = 1.35) -> bool:
        return any(abs(beat - wb) <= margin_beats for wb in used_wall_beats)

    def add_wall(wtype: str, beat: float) -> bool:
        b = round(beat * 4.0) / 4.0
        min_gap = max(float(prof["wall_min_gap_beats"]), math.ceil(3.4 / spb))
        if b < 14.0 or b > end_beat - 12.0:
            return False
        if any(abs(b - wb) < min_gap for wb in used_wall_beats):
            return False
        used_wall_beats.append(b)
        rx, ry = WALL_COMFORT[wtype]
        walls.append({"type": wtype, "beat": round(b, 4), "x": rx, "y": ry, "angle": 0.0})
        return True

    def add_note(
        ntype: str,
        beat: float,
        x: float,
        y: float,
        rail: list[list[float]] | None = None,
        *,
        is_fill: bool = False,
        musical_score: float = 0.5,
        rail_interval: float = 0.5,
    ) -> bool:
        b = snap_beat(beat)
        if b < 0.0 or b > end_beat or (ntype, b) in used_slots:
            return False
        x, y = wall_safe_xy(ntype, b, x, y)
        used_slots.add((ntype, b))
        item: dict[str, Any] = {
            "type": ntype,
            "beat": round(b, 4),
            "x": round(x, 3),
            "y": round(y, 3),
            "_fill": is_fill,
            "_score": round(musical_score, 3),
        }
        if rail:
            raw_pts = np.array([[x, y, b]] + [[rx, ry, snap_beat(rb)] for rx, ry, rb in rail], dtype=float)
            if raw_pts.shape[0] >= 2 and raw_pts[-1, 2] > raw_pts[0, 2]:
                interp = smh_rails.interpolate_nodes(raw_pts, mode="spline", interval=rail_interval)
                clean: list[list[float]] = []
                prev_b = b
                for row in interp[1:]:
                    rb_r = snap_beat(float(row[2]))
                    if rb_r <= prev_b or rb_r > end_beat + 4.0:
                        continue
                    rx_c, ry_c = wall_safe_xy(ntype, rb_r, float(row[0]), float(row[1]))
                    clean.append([round(rx_c, 3), round(ry_c, 3), round(rb_r, 4)])
                    prev_b = rb_r
                if clean:
                    item["rail"] = clean
        notes.append(item)
        return True

    def pitch_y(pitch_val: float, bias: float = 0.2) -> float:
        return float(np.clip((bias + 2.15 * pitch_val) * sc, -2.4 * sc, 3.05 * sc))

    def event_score_at(b_float: float) -> float:
        b_int = int(math.floor(b_float + 1e-6))
        sub = round((b_float - b_int) * 4.0) / 4.0
        if sub >= 1.0:
            b_int += 1
            sub = 0.0
        for se in _get_sub_events(bf_map.get(b_int)):
            if abs(se["sub"] - sub) < 0.05:
                return max(se["str"], se["kick"], se["snare"], se["melody"])
        return 0.25

    def active_slots_in_beat(
        b: int,
        *,
        include_16th: bool = True,
        max_hits: int = 3,
        main_thr: float | None = None,
        sync_thr: float | None = None,
    ) -> list[dict[str, float]]:
        bf = bf_map.get(b)
        if not bf or bf.get("is_quiet"):
            return []
        m_thr = float(prof["sub_thresh_main"]) if main_thr is None else main_thr
        s_thr = float(prof["sub_thresh_sync16"]) if sync_thr is None else sync_thr
        evs = _get_sub_events(bf)
        picked: list[dict[str, float]] = []
        for se in evs:
            sub = se["sub"]
            val = max(se["str"], se["kick"], se["snare"], se["melody"] * 0.95)
            if sub in (0.0, 0.5):
                if val >= m_thr:
                    picked.append({**se, "_val": val})
            elif include_16th and val >= s_thr:
                picked.append({**se, "_val": val})
        if len(picked) > max_hits:
            picked.sort(key=lambda x: x["_val"], reverse=True)
            picked = sorted(picked[:max_hits], key=lambda x: x["sub"])
        return picked

    # =========================================================================
    # Phase 1: 音楽のキック強拍へ「快適マージン付き壁」を厳選配置
    # =========================================================================
    wall_cycle = (
        ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right"]
        if lvl <= 2
        else ["wall_left", "crouch", "wall_right", "angle_left", "crouch", "angle_right", "center"]
    )
    w_idx = 0
    for sec in sections:
        role = sec["role"]
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - 8)
        if role in ("intro", "break", "outro") or sec["energy"] < 0.42:
            continue
        cands = []
        for b in range(b0 + 2, b1 - 2, 2):
            bf = bf_map.get(b)
            if not bf:
                continue
            kp = float(bf.get("kick_peak", bf.get("kick", 0.0)))
            if kp >= 0.36 or bf.get("kick", 0.0) >= 0.60:
                cands.append((kp + 0.35 * bf["energy"], b))
        cands.sort(reverse=True)
        for _, wb in cands[:2]:
            wt = "crouch" if (role == "pre_chorus" and wb >= b1 - 6) else wall_cycle[w_idx % len(wall_cycle)]
            if add_wall(wt, float(wb)):
                w_idx += 1

    walls.sort(key=lambda w: w["beat"])
    wall_by_beat: dict[int, dict[str, Any]] = {int(round(w["beat"])): w for w in walls}

    # =========================================================================
    # Phase 2: 真のドラムフィル＆サビ突入連打スポットの厳選（曲長比例で連打偏重＆枠圧迫を防止！）
    # =========================================================================
    selected_fill_beats: set[int] = set()
    len_scale = float(np.clip(song_dur_min / 4.2, 0.55, 1.15))
    target_fills = max(4 if lvl == 1 else (6 if lvl == 2 else (9 if lvl == 3 else 11)), int(round(int(prof["target_fill_bursts"]) * len_scale)))
    fill_min_gap = max(8 if lvl == 4 else 10, int(end_beat / max(1, target_fills + 4)))

    def try_add_fill(fb: int, sec_b1: int) -> bool:
        if fb < 16 or fb > min(end_beat - 6, sec_b1 - 2):
            return False
        if (fb % 4) == 3:
            fb -= 1
            if fb < 16:
                return False
        if near_any_wall(float(fb), 1.75) or near_any_wall(float(fb + 1.25), 1.5):
            return False
        if any(abs(fb - ex) < fill_min_gap for ex in selected_fill_beats):
            return False
        selected_fill_beats.add(fb)
        return True

    for sec in sections:
        if sec["role"] == "pre_chorus":
            b_end = min(int(sec["beat_end"]), end_beat - 4)
            for cand_b in (b_end - 2, b_end - 4):
                if try_add_fill(cand_b, b_end):
                    break

    fill_candidates: list[tuple[float, int, int]] = []
    for sec in sections:
        role = sec["role"]
        if role in ("intro", "break", "outro"):
            continue
        b0, b1 = int(sec["beat_start"]), min(int(sec["beat_end"]), end_beat - 4)
        role_bonus = 0.35 if role == "chorus" else (0.20 if role == "pre_chorus" else (0.0 if sec["energy"] >= e_p35 else -0.25))
        for b in range(b0 + 2, b1 - 1):
            if (b % 4) == 3:
                continue
            bf = bf_map.get(b)
            if not bf or bf.get("is_quiet"):
                continue
            fs = float(bf.get("fill_score", 0.35))
            phrase_bonus = 0.16 if (b - b0) in (6, 12, 14) else 0.0
            fill_candidates.append((fs + role_bonus + phrase_bonus + 0.30 * bf["energy"], b, b1))
    fill_candidates.sort(reverse=True)
    for _, fb, sb1 in fill_candidates:
        if len(selected_fill_beats) >= target_fills:
            break
        try_add_fill(fb, sb1)

    # =========================================================================
    # Phase 3: 外部リファレンス準拠の 16 大コレオグラフィ・プリミティブ
    #   [A] 緑 (single) One-Hand Special 5種
    #   [B] 黄色 (both) Two-Hand Special 5種（ど真ん中1点ポツン完全廃止！）
    #   [C] 青/ピンク 曲線・幾何学・技巧・壁・フィル 10種
    # =========================================================================

    # -------------------------------------------------------------------------
    # [A] 緑 (single = One-Hand Special: 任意の手で開始し同チェーンを美しく描き切る！)
    # -------------------------------------------------------------------------
    def place_green_figure8_rail(b0: int, dur_beats: int = 4, start_left: bool = True) -> None:
        """[G1] 片手リボン 8の字(Figure-8 / Infinity) 滑らかロングレール＋キメアクセント"""
        s = -1.0 if start_left else 1.0
        # Expert: 2.0拍 / Master: 1.5拍のキレのあるリボン8の字レール＋後半で緑アクセント解放！(トップダウン設計)
        dur_r = 3.0 if lvl <= 2 else (2.0 if lvl == 3 else 1.5)
        ctrl = [
            [s * 3.1 * sc, 1.3 * sc, b0 + 0.0],
            [s * 2.5 * sc, -2.0 * sc, b0 + dur_r * 0.25],
            [0.0, -0.5 * sc, b0 + dur_r * 0.5],
            [-s * 2.7 * sc, 1.4 * sc, b0 + dur_r * 0.75],
            [-s * 3.1 * sc, -1.7 * sc, b0 + dur_r],
        ]
        add_note("single", float(b0), ctrl[0][0], ctrl[0][1], ctrl[1:], musical_score=0.95)
        if dur_beats >= 4 and b0 >= 16:
            if lvl == 1:
                add_note("single", b0 + 3.5, -s * 1.4 * sc, -2.1 * sc, musical_score=0.85)
            elif lvl == 2:
                add_note("single", b0 + 3.5, -s * 1.4 * sc, -2.1 * sc, musical_score=0.85)
            elif lvl == 3:
                add_note("single", b0 + 2.5, -s * 2.6 * sc, 2.0 * sc, musical_score=0.85)
                add_note("single", b0 + 3.0, s * 2.4 * sc, -1.9 * sc, musical_score=0.85)
                add_note("single", b0 + 3.5, s * 2.9 * sc, 1.9 * sc, musical_score=0.85)
            elif lvl == 4:
                add_note("single", b0 + 2.0, -s * 2.8 * sc, 2.0 * sc, musical_score=0.85)
                add_note("single", b0 + 2.5, s * 2.4 * sc, -1.9 * sc, musical_score=0.85)
                add_note("single", b0 + 2.75, 0.0, -0.6 * sc, musical_score=0.8)
                add_note("single", b0 + 3.0, s * 3.0 * sc, 2.0 * sc, musical_score=0.85)
                add_note("single", b0 + 3.5, -s * 2.6 * sc, -1.8 * sc, musical_score=0.85)
                add_note("single", b0 + 3.75, -s * 1.6 * sc, 0.3 * sc, musical_score=0.8)

    def place_green_vocal_chain(b0: int, dur_beats: int = 4, start_left: bool = True, is_high_energy: bool = False) -> None:
        """[G2] 片手ボーカルソロ 3〜6連スペシャルチェーン＋末尾の滑らか歌い上げ緑レール！"""
        s = -1.0 if start_left else 1.0
        arc_pts = [
            (s * 3.3 * sc, 2.1 * sc),
            (s * 3.5 * sc, -0.5 * sc),
            (s * 1.6 * sc, -2.2 * sc),
            (-s * 1.6 * sc, -2.2 * sc),
            (-s * 3.5 * sc, -0.4 * sc),
            (-s * 3.2 * sc, 2.2 * sc),
        ]
        idx = 0
        chain_beats = max(1, dur_beats - 1) if dur_beats >= 4 else dur_beats
        for db in range(chain_beats):
            cur_b = b0 + db
            max_h = 1 if (lvl == 1 and not is_high_energy) else (2 if lvl <= 2 else 3)
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 3 and (is_high_energy or lvl == 4)), max_hits=max_h)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.5, "snare": 0.5, "melody": 0.6, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
            if (lvl == 4 or (lvl == 3 and is_high_energy)) and len(slots) < 2:
                ev2 = _get_sub_events(bf_map.get(cur_b))[2 if slots[0]["sub"] != 0.5 else 0]
                slots = sorted(slots + [{**ev2, "_val": max(0.45, ev2["str"])}], key=lambda x: x["sub"])
            if lvl == 4 and is_high_energy and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                best16 = max((ev_all[1], ev_all[3]), key=lambda e: e["str"])
                if best16["sub"] not in {x["sub"] for x in slots}:
                    slots = sorted(slots + [{**best16, "_val": max(0.45, best16["str"])}], key=lambda x: x["sub"])
            for se in slots:
                bt = cur_b + se["sub"]
                ax, ay = arc_pts[idx % len(arc_pts)]
                gy = float(np.clip(ay * 0.72 + pitch_y(se["pitch"], bias=-0.1) * 0.35, -2.35 * sc, 2.8 * sc))
                add_note("single", bt, ax, gy, musical_score=max(0.6, se.get("_val", 0.6)))
                idx += 1
        # 4拍目：歌い上げの緑カーブレール（0.75拍）で滑らかに締め！
        if dur_beats >= 4:
            x0, y0 = arc_pts[idx % len(arc_pts)]
            add_note("single", float(b0 + 3), x0, y0, [[0.0, -1.9 * sc, b0 + 3.5], [-x0 * 0.8, 1.8 * sc, b0 + 3.75]], musical_score=0.9)

    def place_green_triangle_box(b0: int, dur_beats: int = 4, shape: str = "triangle") -> None:
        """[G3] 外部リファレンス: 片手幾何学トライアングル / ボックス・トレース"""
        if shape == "triangle":
            # 逆三角形（顔面(0, 2.0)を確実に外した3頂点: 左上(-3.2,+2.2) → 右上(+3.2,+2.2) → 中央下(0.0,-2.2)）
            verts = [
                (-3.15 * sc, 2.15 * sc),
                (3.15 * sc, 2.15 * sc),
                (0.0, -2.25 * sc),
                (-3.15 * sc, 2.15 * sc),
            ]
        else:
            # 4隅ボックス（左下 → 左上 → 右上 → 右下）
            verts = [
                (-3.1 * sc, -2.05 * sc),
                (-3.1 * sc, 2.15 * sc),
                (3.1 * sc, 2.15 * sc),
                (3.1 * sc, -2.05 * sc),
            ]
        # 実音拍に頂点をシャープに刻み、最後の1拍で次頂点へ滑らかな緑ショートレール！
        v_i = 0
        for db in range(min(dur_beats, 3)):
            cur_b = b0 + db
            slots = [0.0] if lvl == 1 else ([0.0, 0.5] if lvl <= 3 else [0.0, 0.5, 0.75 if db == 1 else 0.0])
            slots = sorted(set(slots))
            for sub in slots:
                bt = cur_b + sub
                vx, vy = verts[v_i % len(verts)]
                add_note("single", bt, vx, vy, musical_score=max(0.6, event_score_at(bt)))
                v_i += 1
        if dur_beats >= 4:
            # 4拍目：最後の頂点から次辺へキレのある1拍緑レールでフィニッシュ！
            x0, y0 = verts[v_i % len(verts)]
            x1, y1 = verts[(v_i + 1) % len(verts)]
            mx = (x0 + x1) * 0.5
            my = -1.6 * sc if (y0 > 0.5 and y1 > 0.5) else (y0 + y1) * 0.5
            add_note("single", float(b0 + 3), x0, y0, [[mx, my, b0 + 3.5], [x1, y1, b0 + 3.75]], musical_score=0.9)

    def place_green_helix_spiral_rail(b0: int, dur_beats: int = 4, direction: int = 1) -> None:
        """[G4] SMH pattern_generation.add_spiral() を直接用いた片手らせん(Helix Spiral)レール！"""
        dur_r = 2.5 if lvl <= 2 else (2.0 if lvl == 3 else 1.5)
        n_nodes = 6 if lvl <= 2 else (5 if lvl == 3 else 4)
        z_arr = np.linspace(float(b0), float(b0) + dur_r, n_nodes)
        x_axis = np.linspace(-2.0 * direction * sc, 2.0 * direction * sc, n_nodes)
        y_axis = np.full(n_nodes, -0.75 * sc)
        base = np.column_stack([x_axis, y_axis, z_arr])
        sp_nodes = smh_pat.add_spiral(base, fidelity=float(n_nodes - 1), radius=1.35 * sc, start_angle=180.0, direction=direction)
        rail_pts = [[float(r[0]), float(r[1]), float(r[2])] for r in sp_nodes[1:]]
        add_note("single", float(sp_nodes[0, 2]), float(sp_nodes[0, 0]), float(sp_nodes[0, 1]), rail_pts, musical_score=0.95)
        if dur_beats >= 4:
            ex = 2.7 * direction * sc
            if lvl <= 2:
                add_note("single", b0 + 3.0, ex, 2.1 * sc, musical_score=0.9)
                if lvl == 2:
                    add_note("single", b0 + 3.5, -ex * 0.6, -1.9 * sc, musical_score=0.85)
            elif lvl == 3:
                add_note("single", b0 + 2.5, ex, 2.1 * sc, musical_score=0.9)
                add_note("single", b0 + 3.0, -ex, -1.95 * sc, musical_score=0.9)
                add_note("single", b0 + 3.5, -ex * 0.85, 2.0 * sc, musical_score=0.85)
            else:
                add_note("single", b0 + 2.0, ex, 2.1 * sc, musical_score=0.9)
                add_note("single", b0 + 2.5, -ex, -1.95 * sc, musical_score=0.9)
                add_note("single", b0 + 2.75, 0.0, -0.6 * sc, musical_score=0.8)
                add_note("single", b0 + 3.0, -ex * 0.85, 2.0 * sc, musical_score=0.85)
                add_note("single", b0 + 3.5, ex * 0.85, -1.8 * sc, musical_score=0.85)
                add_note("single", b0 + 3.75, ex * 0.6, 1.4 * sc, musical_score=0.85)

    def place_green_s_wave_accent(b0: int, dur_beats: int = 4, start_right: bool = True) -> None:
        """[G5] 片手 S字大波レール ＋ リズミカルな緑アクセント連繋"""
        s = 1.0 if start_right else -1.0
        dur_r = 2.0 if lvl <= 3 else 1.5
        add_note(
            "single",
            float(b0),
            s * 3.3 * sc,
            2.2 * sc,
            [
                [s * 2.4 * sc, -1.6 * sc, b0 + dur_r * 0.35],
                [-s * 1.4 * sc, -0.3 * sc, b0 + dur_r * 0.7],
                [-s * 3.3 * sc, -2.0 * sc, b0 + dur_r],
            ],
            musical_score=0.95,
        )
        if dur_beats >= 4:
            hits = (
                [(b0 + 2.5, -s * 3.2 * sc, 2.1 * sc), (b0 + 3.5, s * 2.6 * sc, -1.7 * sc)]
                if lvl == 1
                else (
                    [
                        (b0 + 2.5, -s * 3.2 * sc, 2.1 * sc),
                        (b0 + 3.0, 0.0, -2.1 * sc),
                        (b0 + 3.5, s * 3.1 * sc, 2.1 * sc),
                    ]
                    if lvl <= 3
                    else [
                        (b0 + 2.0, -s * 3.2 * sc, 2.1 * sc),
                        (b0 + 2.5, 0.0, -2.1 * sc),
                        (b0 + 2.75, s * 1.6 * sc, -0.4 * sc),
                        (b0 + 3.0, s * 3.1 * sc, 2.1 * sc),
                        (b0 + 3.5, -s * 2.8 * sc, -1.8 * sc),
                        (b0 + 3.75, -s * 1.8 * sc, 0.8 * sc),
                    ]
                )
            )
            for bt, hx, hy in hits:
                add_note("single", bt, hx, hy, musical_score=max(0.65, event_score_at(bt)))

    # -------------------------------------------------------------------------
    # [B] 黄色 (both = Two-Hand Special: ど真ん中1点を廃止し、空間全体を両手でダイナミックに振る！)
    # -------------------------------------------------------------------------
    def place_yellow_rainbow_arc_rail(b0: int, dur_beats: int = 4, left_to_right: bool = True) -> None:
        """[Y1] 両手レインボー大弧レール(幅90cm)＋後半ダイナミックステップ解放！"""
        s = -1.0 if left_to_right else 1.0
        dur_r = 2.0 if lvl <= 3 else 1.5
        add_note(
            "both",
            float(b0),
            s * 3.35 * sc,
            1.65 * sc,
            [
                [0.0, -2.15 * sc, b0 + dur_r * 0.5],
                [-s * 3.35 * sc, 1.85 * sc, b0 + dur_r],
            ],
            musical_score=1.0,
        )
        if dur_beats >= 4:
            if lvl <= 3:
                add_note("both", b0 + 2.5, s * 2.9 * sc, -1.8 * sc, musical_score=0.9)
                if lvl >= 2:
                    add_note("both", b0 + 3.0, -s * 3.0 * sc, 1.95 * sc, musical_score=0.9)
                if lvl >= 3:
                    add_note("both", b0 + 3.5, s * 3.1 * sc, 1.95 * sc, musical_score=0.9)
            else:
                add_note("both", b0 + 2.0, s * 2.9 * sc, -1.8 * sc, musical_score=0.95)
                add_note("both", b0 + 2.25, 1.3 * s * sc, -0.3 * sc, musical_score=0.85)
                add_note("both", b0 + 2.5, -s * 3.0 * sc, 1.95 * sc, musical_score=0.95)
                add_note("both", b0 + 3.0, s * 3.1 * sc, 1.95 * sc, musical_score=0.95)
                add_note("both", b0 + 3.5, -s * 2.8 * sc, -1.85 * sc, musical_score=0.95)
                add_note("both", b0 + 3.75, -s * 1.6 * sc, 0.4 * sc, musical_score=0.85)

    def place_yellow_infinity_rail(b0: int, dur_beats: int = 4, start_left: bool = True, is_finale: bool = False) -> None:
        """[Y2] 両手 8の字・インフィニティ(∞) レール（Masterサビは1.5拍高速∞＋後半ステップ連撃！）"""
        s = -1.0 if start_left else 1.0
        dur_r = 3.0 if (is_finale or lvl == 1) else (2.0 if lvl <= 3 else 1.5)
        add_note(
            "both",
            float(b0),
            s * 3.2 * sc,
            1.1 * sc,
            [
                [s * 2.2 * sc, -2.1 * sc, b0 + dur_r * 0.25],
                [0.0, -0.45 * sc, b0 + dur_r * 0.5],
                [-s * 2.6 * sc, 1.3 * sc, b0 + dur_r * 0.75],
                [-s * 3.1 * sc, -1.8 * sc, b0 + dur_r],
            ],
            musical_score=1.0,
        )
        if dur_beats >= 4 and not is_finale and dur_r <= 2.0:
            if lvl <= 3:
                add_note("both", b0 + 2.5, -s * 2.8 * sc, 2.0 * sc, musical_score=0.95)
                add_note("both", b0 + 3.0, s * 3.0 * sc, -1.85 * sc, musical_score=0.95)
                if lvl >= 3:
                    add_note("both", b0 + 3.5, s * 2.9 * sc, 2.05 * sc, musical_score=0.9)
            else:
                add_note("both", b0 + 2.0, -s * 2.9 * sc, 2.0 * sc, musical_score=0.95)
                add_note("both", b0 + 2.25, -s * 1.4 * sc, 0.2 * sc, musical_score=0.85)
                add_note("both", b0 + 2.5, s * 3.0 * sc, -1.85 * sc, musical_score=0.95)
                add_note("both", b0 + 3.0, s * 2.9 * sc, 2.05 * sc, musical_score=0.95)
                add_note("both", b0 + 3.5, -s * 2.7 * sc, -1.8 * sc, musical_score=0.95)
                add_note("both", b0 + 3.75, -s * 2.2 * sc, 1.5 * sc, musical_score=0.85)

    def place_yellow_diagonal_slash_chain(b0: int, dur_beats: int = 4, from_right: bool = True) -> None:
        """[Y3] 両手斜め大斬り 3〜6連スペシャルチェーン（空間を対角に斬り裂く爽快アクション！）"""
        s = 1.0 if from_right else -1.0
        # ど真ん中1点ではなく、右上(+3.3,+2.2)→右中→左下(-3.2,-2.1)→左上(-3.0,+2.1)→右下(+3.1,-2.0)と大きく斬り抜く！
        slash_pts = [
            (s * 3.3 * sc, 2.2 * sc),
            (s * 1.6 * sc, -0.3 * sc),
            (-s * 3.2 * sc, -2.1 * sc),
            (-s * 3.0 * sc, 2.1 * sc),
            (s * 3.1 * sc, -2.0 * sc),
            (s * 2.9 * sc, 2.2 * sc),
        ]
        idx = 0
        for db in range(dur_beats):
            cur_b = b0 + db
            if lvl == 1:
                subs = [0.0] if db in (0, 2, 3) else [0.0]
            elif lvl == 2:
                subs = [0.0, 0.5] if db in (0, 2) else [0.0]
            elif lvl == 3:
                subs = [0.0, 0.5, 0.75] if db in (0, 2) else [0.0, 0.5]
            else:
                subs = [0.0, 0.25, 0.5] if db % 2 == 1 else [0.0, 0.5, 0.75]
            for sub in subs:
                bt = cur_b + sub
                sx, sy = slash_pts[idx % len(slash_pts)]
                add_note("both", bt, sx, sy, musical_score=max(0.7, event_score_at(bt)))
                idx += 1

    def place_yellow_pendulum_box(b0: int, dur_beats: int = 4) -> None:
        """[Y4] 両手左右振り子＆ボックス・ステップ（幅85cm！体幹を大きく左右上下に振る！）"""
        pts = [
            (-3.1 * sc, -1.9 * sc),
            (3.1 * sc, -1.9 * sc),
            (3.1 * sc, 2.05 * sc),
            (-3.1 * sc, 2.05 * sc),
        ]
        idx = 0
        for db in range(min(dur_beats, 3)):
            cur_b = b0 + db
            if lvl == 1:
                subs = [0.0]
            elif lvl == 2:
                subs = [0.0, 0.5]
            elif lvl == 3:
                subs = [0.0, 0.5, 0.75] if db in (0, 2) else [0.0, 0.5]
            else:
                subs = [0.0, 0.25, 0.5] if db == 1 else [0.0, 0.5, 0.75]
            for sub in sorted(set(subs)):
                bt = cur_b + sub
                px, py = pts[idx % len(pts)]
                add_note("both", bt, px, py, musical_score=max(0.7, event_score_at(bt)))
                idx += 1
        # 4拍目：左下→右下へダイナミックな1拍黄色スイングレールで締める！
        if dur_beats >= 4:
            add_note("both", float(b0 + 3), -2.8 * sc, -1.8 * sc, [[0.0, -2.2 * sc, b0 + 3.5], [2.9 * sc, 1.8 * sc, b0 + 3.75]], musical_score=0.95)

    def place_yellow_helix_vortex_rail(b0: int, dur_beats: int = 4, direction: int = 1) -> None:
        """[Y5] SMH pattern_generation.add_spiral() を用いた両手らせん渦(Helix Vortex)レール＋後半ステップ解放！"""
        dur_r = 2.0 if lvl <= 3 else 1.5
        n_nodes = 5 if lvl <= 3 else 4
        z_arr = np.linspace(float(b0), float(b0) + dur_r, n_nodes)
        x_axis = np.linspace(-1.7 * direction * sc, 1.7 * direction * sc, n_nodes)
        y_axis = np.full(n_nodes, -0.75 * sc)
        base = np.column_stack([x_axis, y_axis, z_arr])
        sp_nodes = smh_pat.add_spiral(base, fidelity=float(n_nodes - 1), radius=1.30 * sc, start_angle=0.0, direction=direction)
        rail_pts = [[float(r[0]), float(r[1]), float(r[2])] for r in sp_nodes[1:]]
        add_note("both", float(sp_nodes[0, 2]), float(sp_nodes[0, 0]), float(sp_nodes[0, 1]), rail_pts, musical_score=1.0)
        if dur_beats >= 4:
            if lvl <= 3:
                add_note("both", b0 + 2.5, 2.9 * direction * sc, 2.0 * sc, musical_score=0.95)
                add_note("both", b0 + 3.0, -2.9 * direction * sc, -1.85 * sc, musical_score=0.95)
                if lvl >= 3:
                    add_note("both", b0 + 3.5, -2.8 * direction * sc, 2.0 * sc, musical_score=0.9)
            else:
                add_note("both", b0 + 2.0, 2.9 * direction * sc, 2.0 * sc, musical_score=0.95)
                add_note("both", b0 + 2.25, 1.3 * direction * sc, 0.2 * sc, musical_score=0.85)
                add_note("both", b0 + 2.5, -2.9 * direction * sc, -1.85 * sc, musical_score=0.95)
                add_note("both", b0 + 3.0, -2.8 * direction * sc, 2.0 * sc, musical_score=0.95)
                add_note("both", b0 + 3.5, 2.6 * direction * sc, -1.7 * sc, musical_score=0.95)
                add_note("both", b0 + 3.75, 2.2 * direction * sc, 1.5 * sc, musical_score=0.85)

    # -------------------------------------------------------------------------
    # [C] 青・ピンク（壁・フィル・両手独立・クロス・風車・ワイパー・スプリット・幾何学）
    # -------------------------------------------------------------------------
    def place_squat_sequence(wb: float) -> None:
        """[P10] 壁一体型スクワット回避フロー（立ち上がりはワイドウィング大解放！）"""
        add_note("right", wb - 1.0, 3.8 * sc, 1.2 * sc, musical_score=0.9)
        add_note("left", wb - 1.0, -3.8 * sc, 1.2 * sc, musical_score=0.9)
        if lvl >= 3:
            add_note("right", wb - 0.5, 4.1 * sc, -1.0 * sc, musical_score=0.8)
            add_note("left", wb - 0.5, -4.1 * sc, -1.0 * sc, musical_score=0.8)
        add_note("right", wb + 0.5, 3.8 * sc, -2.35 * sc, musical_score=0.95)
        add_note("left", wb + 0.5, -3.8 * sc, -2.35 * sc, musical_score=0.95)
        if lvl == 4:
            add_note("right", wb + 1.0, 4.4 * sc, -0.4 * sc, musical_score=0.85)
            add_note("left", wb + 1.0, -4.4 * sc, -0.4 * sc, musical_score=0.85)
        add_note("right", wb + 1.5, 4.5 * sc, 2.85 * sc, musical_score=0.95)
        add_note("left", wb + 1.5, -4.5 * sc, 2.85 * sc, musical_score=0.95)
        if lvl >= 3:
            add_note("right", wb + 2.0, 2.8 * sc, -1.6 * sc, musical_score=0.85)
            add_note("left", wb + 2.0, -2.8 * sc, -1.6 * sc, musical_score=0.85)
            if lvl == 4:
                add_note("right", wb + 2.5, 4.4 * sc, 1.8 * sc, musical_score=0.85)
                add_note("left", wb + 2.5, -4.4 * sc, 1.8 * sc, musical_score=0.85)

    def place_side_dodge_arc(wtype: str, wb: float) -> None:
        side = 1.0 if wtype in ("wall_left", "center") else -1.0
        hand = "right" if side > 0 else "left"
        other = "left" if hand == "right" else "right"
        add_note(hand, wb - 1.5, side * 2.4 * sc, 1.0 * sc, musical_score=0.85)
        add_note(hand, wb - 0.5, side * 4.0 * sc, -1.6 * sc, musical_score=0.85)
        add_note(
            hand,
            wb,
            side * 4.4 * sc,
            -2.0 * sc,
            [[side * 4.5 * sc, 0.5, wb + 0.75], [side * 2.8 * sc, 2.9 * sc, wb + 1.5]],
            musical_score=0.95,
        )
        if lvl >= 3:
            add_note(other, wb + 0.5, side * 1.9 * sc, -2.0 * sc, musical_score=0.85)
            add_note(other, wb + 1.0, side * 2.2 * sc, 0.25 * sc, musical_score=0.85)
            if lvl == 4:
                add_note(other, wb + 1.25, side * 1.6 * sc, -1.4 * sc, musical_score=0.8)

    def place_drum_fill_16th_burst(b0: float, hand: str, rising: bool = True, cross_end: bool = False) -> None:
        """[P9] 真のドラムフィル限定・16分 4〜5連スプライン大弧バースト"""
        n_hits = int(prof["fill_burst_notes"])
        dur = (n_hits - 1) * 0.25
        fill_protected_ranges.append((b0 - 0.15, b0 + dur + 0.15))
        s = 1.0 if hand == "right" else -1.0
        if cross_end:
            ctrl = [
                (s * 4.4 * sc, -1.8 * sc, b0),
                (s * 1.9 * sc, -0.4 * sc, b0 + dur * 0.5),
                (-s * 1.9 * sc, 0.25 if hand == "right" else -1.8 * sc, b0 + dur),
            ]
        elif rising:
            ctrl = [
                (s * 1.6 * sc, -2.2 * sc, b0),
                (s * 4.5 * sc, 0.2 * sc, b0 + dur * 0.5),
                (s * 2.2 * sc, 2.8 * sc, b0 + dur),
            ]
        else:
            ctrl = [
                (s * 2.2 * sc, 2.8 * sc, b0),
                (s * 4.5 * sc, 0.2 * sc, b0 + dur * 0.5),
                (s * 1.6 * sc, -2.2 * sc, b0 + dur),
            ]
        arr = np.array(ctrl, dtype=float)
        interp = smh_rails.interpolate_nodes(arr, mode="spline", interval=0.25)
        for row in interp:
            add_note(hand, float(row[2]), float(row[0]), float(row[1]), is_fill=True, musical_score=1.0)
        other = "left" if hand == "right" else "right"
        os = -s
        if lvl >= 3:
            add_note(other, b0, os * 3.8 * sc, -1.8 * sc, is_fill=True, musical_score=0.9)
            add_note(other, b0 + dur, os * 4.4 * sc, 2.6 * sc if rising else -2.0 * sc, is_fill=True, musical_score=0.95)
        elif lvl == 2:
            add_note(other, b0 + dur, os * 4.2 * sc, 2.3 * sc, is_fill=True, musical_score=0.9)

    def place_hand_independence(b0: int, dur_beats: int, rail_hand: str, is_high_energy: bool = False) -> None:
        """[P2] 両手独立（片手大弧ロングレール＋反対手が実音の8/16分ドラムを斜め大振りで独立打撃！）"""
        s_r = 1.0 if rail_hand == "right" else -1.0
        hit_hand = "left" if rail_hand == "right" else "right"
        s_h = -s_r
        going_up = (b0 % 4 == 0)
        r_y0 = -2.1 * sc if going_up else 2.85 * sc
        r_ym = 0.45 * sc
        r_y1 = 2.85 * sc if going_up else -2.2 * sc
        add_note(
            rail_hand,
            float(b0),
            s_r * 1.8 * sc,
            r_y0,
            [
                [s_r * 4.5 * sc, r_ym, float(b0) + dur_beats * 0.5],
                [s_r * 2.1 * sc, r_y1, float(b0 + dur_beats) - 0.25],
            ],
            musical_score=0.95,
        )
        step = float(prof["indep_sub_step"])
        hit_idx = 0
        diag_pts = [
            (s_h * 4.5 * sc, 2.8 * sc),
            (s_h * 4.4 * sc, -0.3 * sc),
            (s_h * 1.55 * sc, -2.35 * sc),
            (s_h * 2.45 * sc, 1.45 * sc),
        ]
        for db in range(dur_beats):
            cur_b = b0 + db
            bf = bf_map.get(cur_b)
            if not bf or bf.get("is_quiet"):
                continue
            evs = _get_sub_events(bf)
            if lvl == 1:
                if not is_high_energy and db % 2 == 1:
                    continue
                pick_sub = 0.5 if db == 0 else 0.0
                hx, hy = diag_pts[(hit_idx * 2) % len(diag_pts)]
                add_note(hit_hand, cur_b + pick_sub, hx, hy, musical_score=0.8)
                hit_idx += 1
            else:
                if not is_high_energy and lvl == 2 and db == 1:
                    hx, hy = diag_pts[hit_idx % len(diag_pts)]
                    add_note(hit_hand, cur_b + 0.0, hx, hy, musical_score=0.75)
                    hit_idx += 1
                    continue
                max_h = 2 if lvl == 2 else (3 if is_high_energy else 2)
                cand_slots = active_slots_in_beat(
                    cur_b,
                    include_16th=(lvl >= 3 and is_high_energy and step <= 0.5),
                    max_hits=max_h,
                    main_thr=float(prof["sub_thresh_main"]) * (0.8 if is_high_energy else 1.15),
                    sync_thr=float(prof["sub_thresh_sync16"]) * (0.9 if is_high_energy else 1.25),
                )
                if not cand_slots:
                    cand_slots = [evs[0]] if db > 0 else [evs[2]]
                elif (lvl == 4 or (lvl == 3 and is_high_energy)) and len(cand_slots) < 2:
                    alt_sub = 0.5 if cand_slots[0]["sub"] != 0.5 else 0.0
                    alt_se = evs[2] if alt_sub == 0.5 else evs[0]
                    cand_slots = sorted([cand_slots[0], {**alt_se, "_val": max(0.45, alt_se["str"])}], key=lambda x: x["sub"])
                if lvl == 4 and is_high_energy and len(cand_slots) < 3:
                    best16 = max((evs[1], evs[3]), key=lambda e: e["str"])
                    if best16["sub"] not in {x["sub"] for x in cand_slots}:
                        cand_slots = sorted(cand_slots + [{**best16, "_val": max(0.45, best16["str"])}], key=lambda x: x["sub"])
                for se in cand_slots:
                    bt = cur_b + se["sub"]
                    if bt >= b0 + dur_beats - 0.1:
                        continue
                    hx, hy = diag_pts[hit_idx % len(diag_pts)]
                    if se["snare"] >= 0.50:
                        hx, hy = s_h * 4.5 * sc, 2.85 * sc
                    elif se["kick"] >= 0.55 and se["snare"] < 0.35:
                        hx, hy = s_h * 1.65 * sc, -2.35 * sc
                    add_note(hit_hand, bt, hx, hy, musical_score=max(0.55, se.get("_val", 0.6)))
                    hit_idx += 1

    def place_stay_crossover(b0: int, dur_beats: int = 4, right_over: bool = True) -> None:
        """[P4] ステイ・クロスオーバー＆アン・クロス大解放（ど真ん中1点黄色なし！）"""
        ry_hi, ly_lo = (0.35, -2.15 * sc) if right_over else (-2.15 * sc, 0.35)
        add_note("right", float(b0), 4.5 * sc, 2.7 * sc if right_over else -2.0 * sc, musical_score=0.9)
        add_note("left", float(b0), -4.5 * sc, -2.0 * sc if right_over else 2.7 * sc, musical_score=0.9)
        if lvl >= 3:
            add_note("right", b0 + 0.5, 1.8 * sc, 1.0 * sc if right_over else -1.8 * sc, musical_score=0.8)
            add_note("left", b0 + 0.5, -1.8 * sc, -1.8 * sc if right_over else 1.0 * sc, musical_score=0.8)
            if lvl == 4:
                add_note("right", b0 + 0.75, 0.2 * sc, 0.6 * sc if right_over else -2.0 * sc, musical_score=0.8)
        add_note("right", b0 + 1.0, -2.25 * sc, ry_hi, musical_score=0.95)
        add_note("left", b0 + 1.0, 2.25 * sc, ly_lo, musical_score=0.95)
        if lvl >= 2:
            add_note("right", b0 + 1.5, -2.65 * sc, ry_hi + (0.4 if right_over else -0.3), musical_score=0.85)
            if lvl == 2:
                add_note("left", b0 + 2.0, 2.55 * sc, ly_lo, musical_score=0.85)
                add_note("right", b0 + 2.0, -1.7 * sc, ry_hi, musical_score=0.85)
            if lvl >= 3:
                add_note("left", b0 + 1.75, 2.65 * sc, ly_lo + (-0.3 if right_over else 0.4), musical_score=0.85)
                add_note("right", b0 + 2.0, -1.6 * sc, ry_hi - (0.35 if right_over else -0.35), musical_score=0.9)
                add_note("left", b0 + 2.0, 1.6 * sc, ly_lo + (0.35 if right_over else -0.35), musical_score=0.9)
                if lvl == 4:
                    add_note("right", b0 + 2.5, -2.5 * sc, ry_hi + (0.35 if right_over else -0.25), musical_score=0.85)
                    add_note("left", b0 + 2.5, 2.5 * sc, ly_lo, musical_score=0.85)
                    add_note("right", b0 + 2.75, 0.8 * sc, 0.25, musical_score=0.8)
        rel_b = b0 + 2.5 if lvl == 1 else b0 + 3.0
        if rel_b < b0 + dur_beats:
            add_note("right", rel_b, 4.5 * sc, 2.85 * sc, musical_score=1.0)
            add_note("left", rel_b, -4.5 * sc, 2.85 * sc, musical_score=1.0)
            if lvl >= 2 and rel_b + 0.5 < b0 + dur_beats:
                if lvl == 4:
                    # Master: 大解放から逆X字クロスへ一瞬切り返す上級ムーブ！
                    add_note("right", rel_b + 0.5, -2.05 * sc, -2.05 * sc if right_over else 0.35, musical_score=0.9)
                    add_note("left", rel_b + 0.5, 2.05 * sc, 0.35 if right_over else -2.05 * sc, musical_score=0.9)
                else:
                    add_note("right", rel_b + 0.5, 2.4 * sc, -2.0 * sc, musical_score=0.85)
                    add_note("left", rel_b + 0.5, -2.4 * sc, -2.0 * sc, musical_score=0.85)
            if lvl >= 3 and rel_b + 0.75 < b0 + dur_beats:
                add_note("right", rel_b + 0.75, 4.4 * sc, 0.4 * sc, musical_score=0.85)
                if lvl == 4:
                    add_note("left", rel_b + 0.75, -4.4 * sc, 0.4 * sc, musical_score=0.85)

    def place_x_cross_rail(b0: float, dur: float = 2.0, right_over: bool = True) -> None:
        if right_over:
            add_note("right", b0, 4.5 * sc, 2.7 * sc, [[1.4 * sc, 0.25, b0 + dur * 0.5], [-2.35 * sc, 0.1, b0 + dur]], musical_score=1.0)
            add_note("left", b0, -4.5 * sc, -2.15 * sc, [[-1.4 * sc, -2.3 * sc, b0 + dur * 0.5], [2.35 * sc, -2.15 * sc, b0 + dur]], musical_score=1.0)
        else:
            add_note("left", b0, -4.5 * sc, 2.7 * sc, [[-1.4 * sc, 0.25, b0 + dur * 0.5], [2.35 * sc, 0.1, b0 + dur]], musical_score=1.0)
            add_note("right", b0, 4.5 * sc, -2.15 * sc, [[1.4 * sc, -2.3 * sc, b0 + dur * 0.5], [-2.35 * sc, -2.15 * sc, b0 + dur]], musical_score=1.0)

    def place_windmill_spiral(b0: int, dur_beats: int = 4, clockwise: bool = True, is_high_energy: bool = True) -> None:
        """[P5] スパイラル／風車フロー（位相差180°の大回転）"""
        direction = -1.0 if clockwise else 1.0
        r_cx, r_cy = 1.85 * sc, 0.3 * sc
        l_cx, l_cy = -1.85 * sc, 0.3 * sc
        rx_rad, ry_rad = 2.65 * sc, 2.55 * sc
        for db in range(dur_beats):
            cur_b = b0 + db
            max_h = 1 if (lvl == 1 and not is_high_energy) else (2 if lvl <= 2 else 3)
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 3 and (is_high_energy or lvl == 4)), max_hits=max_h)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.5, "snare": 0.5, "melody": 0.5, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
                if lvl >= 2 and is_high_energy:
                    slots.append({"sub": 0.5, "kick": 0.4, "snare": 0.4, "melody": 0.4, "pitch": 0.0, "str": 0.4, "_val": 0.4})
            elif (lvl == 4 or (lvl == 3 and is_high_energy)) and len(slots) < 2:
                ev2 = _get_sub_events(bf_map.get(cur_b))[2 if slots[0]["sub"] != 0.5 else 0]
                slots = sorted(slots + [{**ev2, "_val": max(0.45, ev2["str"])}], key=lambda x: x["sub"])
            if lvl == 4 and is_high_energy and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                pref16 = ev_all[1] if (cur_b % 2 == 0) else ev_all[3]
                if pref16["sub"] not in {s["sub"] for s in slots}:
                    slots = sorted(slots + [{**pref16, "_val": max(0.45, pref16["str"])}], key=lambda x: x["sub"])

            for idx_s, se in enumerate(slots):
                bt = cur_b + se["sub"]
                t_norm = (bt - b0) / max(1.0, float(dur_beats))
                ang_r = direction * (2.0 * math.pi * t_norm) + math.pi * 0.25
                ang_l = ang_r + math.pi
                xr = r_cx + rx_rad * math.cos(ang_r)
                yr = r_cy + ry_rad * math.sin(ang_r)
                xl = l_cx + rx_rad * math.cos(ang_l)
                yl = l_cy + ry_rad * math.sin(ang_l)
                is_strong = (se["sub"] == 0.0) or (se["snare"] >= 0.46) or (se["kick"] >= 0.52)
                if lvl == 4 or (lvl == 3 and (is_strong or idx_s == 0)) or (lvl == 2 and (is_high_energy or se["sub"] == 0.0)):
                    # Masterサビの2拍目/4拍目頭は安全X字クロス回転でダイナミックな見せ場を追加！
                    if lvl == 4 and is_high_energy and db in (1, 3) and se["sub"] == 0.0:
                        add_note("right", bt, -2.05 * sc, 0.35 if db == 1 else -2.05 * sc, musical_score=0.95)
                        add_note("left", bt, 2.05 * sc, -2.05 * sc if db == 1 else 0.35, musical_score=0.95)
                    else:
                        add_note("right", bt, xr, yr, musical_score=max(0.55, se.get("_val", 0.6)))
                        add_note("left", bt, xl, yl, musical_score=max(0.55, se.get("_val", 0.6)))
                else:
                    if (db + idx_s) % 2 == 0:
                        add_note("right", bt, xr, yr, musical_score=max(0.5, se.get("_val", 0.5)))
                    else:
                        add_note("left", bt, xl, yl, musical_score=max(0.5, se.get("_val", 0.5)))

    def place_sine_wave_wiper(b0: int, dur_beats: int = 4, start_right: bool = True, with_rail_half: bool = True, is_high_energy: bool = True) -> None:
        """[P6] 正弦波パラレル・ワイパー（Aメロはすっきり、サビはフル振幅＆高密度！）"""
        sign = 1.0 if start_right else -1.0
        amp = 1.0 if is_high_energy else 0.82
        for db in range(2):
            cur_b = b0 + db
            if lvl == 1 or (not is_high_energy and lvl == 2):
                sub_list = [0.0] if db == 0 else [0.0, 0.5]
            elif lvl == 2 or (not is_high_energy and lvl == 3):
                sub_list = [0.0, 0.5]
            elif lvl == 3:
                evs = active_slots_in_beat(cur_b, include_16th=True, max_hits=3)
                sub_list = sorted(set([0.0, 0.5] + [e["sub"] for e in evs[:1]]))[:3]
            else:
                evs = active_slots_in_beat(cur_b, include_16th=is_high_energy, max_hits=3 if is_high_energy else 2)
                sub_list = sorted(set([0.0, 0.5] + ([0.75 if db == 0 else 0.25] if is_high_energy else []) + [e["sub"] for e in evs]))[:3]
            for sub in sub_list:
                bt = cur_b + sub
                u = (bt - b0) / 2.0
                cx = sign * 2.8 * sc * amp * math.cos(math.pi * u)
                cy = (1.6 - 3.6 * math.sin(math.pi * u)) * sc * amp
                add_note("right", bt, cx + 1.3, cy, musical_score=max(0.6, event_score_at(bt)))
                add_note("left", bt, cx - 1.3, cy, musical_score=max(0.6, event_score_at(bt)))

        if dur_beats >= 4:
            if with_rail_half and (lvl <= 3 or not is_high_energy):
                x0 = -sign * 2.8 * sc * amp
                x1 = sign * 2.8 * sc * amp
                r_pts = [[1.3, -2.0 * sc * amp, b0 + 3.0], [x1 + 1.3, 1.6 * sc * amp, b0 + 3.75]]
                l_pts = [[-1.3, -2.0 * sc * amp, b0 + 3.0], [x1 - 1.3, 1.6 * sc * amp, b0 + 3.75]]
                add_note("right", float(b0 + 2), x0 + 1.3, 1.6 * sc * amp, r_pts, musical_score=0.9)
                add_note("left", float(b0 + 2), x0 - 1.3, 1.6 * sc * amp, l_pts, musical_score=0.9)
            else:
                for db in range(2, dur_beats):
                    cur_b = b0 + db
                    sub_list = [0.0] if lvl == 1 else ([0.0, 0.5] if lvl <= 3 else ([0.0, 0.5, 0.75] if db == 2 else [0.0, 0.25, 0.5]))
                    for sub in sub_list:
                        bt = cur_b + sub
                        u = (bt - (b0 + 2)) / max(1.0, float(dur_beats - 2))
                        cx = -sign * 2.8 * sc * amp * math.cos(math.pi * u)
                        cy = (1.6 - 3.6 * math.sin(math.pi * u)) * sc * amp
                        add_note("right", bt, cx + 1.3, cy, musical_score=max(0.6, event_score_at(bt)))
                        add_note("left", bt, cx - 1.3, cy, musical_score=max(0.6, event_score_at(bt)))

    def place_wide_split_wings(b0: int, dur_beats: int = 4, is_high_energy: bool = True) -> None:
        """[P7] ワイド・スプリット＆対角ウィング（サビは両手フル開放＆クロス連繋！）"""
        poses = [
            ((4.5 * sc, 2.85 * sc), (-4.5 * sc, 2.85 * sc)),
            ((4.4 * sc, -0.2 * sc), (-4.4 * sc, -0.2 * sc)),
            ((1.5 * sc, -2.35 * sc), (-1.5 * sc, -2.35 * sc)),
            ((4.5 * sc, 2.85 * sc), (-4.4 * sc, -2.2 * sc)),
            ((4.4 * sc, -2.2 * sc), (-4.5 * sc, 2.85 * sc)),
        ]
        if lvl >= 2:
            poses.append(((-2.05 * sc, 0.35), (2.05 * sc, -2.1 * sc)))
        if lvl == 4:
            poses.append(((-2.05 * sc, -2.1 * sc), (2.05 * sc, 0.35)))
        p_idx = 0
        for db in range(dur_beats):
            cur_b = b0 + db
            max_h = 1 if (lvl == 1 and not is_high_energy) else (3 if (lvl >= 2 and is_high_energy) else 2)
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 2 and is_high_energy), max_hits=max_h)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.6, "snare": 0.4, "melody": 0.4, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
            if is_high_energy and lvl >= 2:
                evs_b = _get_sub_events(bf_map.get(cur_b))
                for req_sub, ev_i in ((0.0, 0), (0.5, 2)):
                    if req_sub not in {s["sub"] for s in slots}:
                        slots = sorted(slots + [{**evs_b[ev_i], "_val": max(0.45, evs_b[ev_i]["str"])}], key=lambda x: x["sub"])
            if is_high_energy and lvl == 4 and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                pref16 = ev_all[1] if (cur_b % 2 == 0) else ev_all[3]
                if pref16["sub"] not in {s["sub"] for s in slots}:
                    slots = sorted(slots + [{**pref16, "_val": max(0.45, pref16["str"])}], key=lambda x: x["sub"])
            for se in slots:
                bt = cur_b + se["sub"]
                (rx, ry), (lx, ly) = poses[p_idx % len(poses)]
                if se["sub"] in (0.25, 0.75) and lvl < 4:
                    if p_idx % 2 == 0:
                        add_note("right", bt, rx, ry, musical_score=max(0.55, se.get("_val", 0.6)))
                    else:
                        add_note("left", bt, lx, ly, musical_score=max(0.55, se.get("_val", 0.6)))
                else:
                    add_note("right", bt, rx, ry, musical_score=max(0.6, se.get("_val", 0.6)))
                    if (is_high_energy and lvl >= 2) or se["sub"] == 0.0:
                        add_note("left", bt, lx, ly, musical_score=max(0.6, se.get("_val", 0.6)))
                p_idx += 1

    def place_diamond_chevron(b0: int, dur_beats: int = 4, ascending: bool = True) -> None:
        """[P8] 幾何学ダイアモンド＆V字シェブロン（ど真ん中1点黄色なし！）"""
        verts = (
            [
                (1.5 * sc, -2.35 * sc),
                (3.7 * sc, -0.8 * sc),
                (4.5 * sc, 1.0 * sc),
                (3.1 * sc, 2.75 * sc),
                (4.45 * sc, 2.9 * sc),
            ]
            if ascending
            else [
                (4.45 * sc, 2.85 * sc),
                (4.5 * sc, 0.8 * sc),
                (3.3 * sc, -1.1 * sc),
                (1.5 * sc, -2.35 * sc),
                (4.4 * sc, 0.6 * sc),
            ]
        )
        step_slots = (
            [(0.0,), (0.0,), (0.0, 0.5), (0.0,)]
            if lvl == 1
            else (
                [(0.0, 0.5), (0.0, 0.5), (0.0, 0.5), (0.0,)]
                if lvl == 2
                else (
                    [(0.0, 0.5), (0.0, 0.5, 0.75), (0.0, 0.5), (0.0, 0.5)]
                    if lvl == 3
                    else [(0.0, 0.5, 0.75), (0.0, 0.25, 0.5), (0.0, 0.5, 0.75), (0.0, 0.5, 0.75)]
                )
            )
        )
        v_i = 0
        for db in range(min(dur_beats, 4)):
            cur_b = b0 + db
            for sub in step_slots[db]:
                bt = cur_b + sub
                vx, vy = verts[v_i % len(verts)]
                if sub in (0.25, 0.75) and lvl < 4:
                    h = "right" if (v_i % 2 == 0) else "left"
                    add_note(h, bt, vx if h == "right" else -vx, vy, musical_score=max(0.55, event_score_at(bt)))
                else:
                    add_note("right", bt, vx, vy, musical_score=max(0.6, event_score_at(bt)))
                    add_note("left", bt, -vx, vy, musical_score=max(0.6, event_score_at(bt)))
                v_i += 1

    def place_dual_triangles(b0: int, dur_beats: int = 4, is_high_energy: bool = True) -> None:
        """[P11] 外部リファレンス: 青・ピンク反転トライアングル（エネルギー連動密度！）"""
        r_tri = [(1.6 * sc, -2.2 * sc), (4.5 * sc, -1.8 * sc), (3.4 * sc, 2.8 * sc)]
        l_tri = [(-4.5 * sc, 2.6 * sc), (-1.9 * sc, 2.5 * sc), (-3.1 * sc, -2.25 * sc)]
        idx = 0
        for db in range(dur_beats):
            cur_b = b0 + db
            max_h = 1 if (lvl == 1 or (not is_high_energy and lvl == 2)) else (2 if (lvl == 2 or not is_high_energy) else 3)
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 3 and is_high_energy), max_hits=max_h)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.5, "snare": 0.5, "melody": 0.5, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
            if is_high_energy and lvl >= 3 and len(slots) < 2:
                ev2 = _get_sub_events(bf_map.get(cur_b))[2 if slots[0]["sub"] != 0.5 else 0]
                slots = sorted(slots + [{**ev2, "_val": max(0.45, ev2["str"])}], key=lambda x: x["sub"])
            if is_high_energy and lvl == 4 and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                best16 = ev_all[1] if (cur_b % 2 == 0) else ev_all[3]
                if best16["sub"] not in {x["sub"] for x in slots}:
                    slots = sorted(slots + [{**best16, "_val": max(0.45, best16["str"])}], key=lambda x: x["sub"])
            for se in slots:
                bt = cur_b + se["sub"]
                if lvl >= 3 and db == 3 and se["sub"] == 0.0:
                    add_note("right", bt, -2.1 * sc, 0.35, musical_score=0.95)
                    add_note("left", bt, 2.1 * sc, -2.1 * sc, musical_score=0.95)
                    idx += 1
                    continue
                rx, ry = r_tri[idx % 3]
                lx, ly = l_tri[idx % 3]
                if (is_high_energy and (se["sub"] == 0.0 or lvl == 4)) or (not is_high_energy and db % 2 == 0 and se["sub"] == 0.0):
                    add_note("right", bt, rx, ry, musical_score=max(0.6, se.get("_val", 0.6)))
                    add_note("left", bt, lx, ly, musical_score=max(0.6, se.get("_val", 0.6)))
                elif idx % 2 == 0:
                    add_note("right", bt, rx, ry, musical_score=max(0.55, se.get("_val", 0.55)))
                else:
                    add_note("left", bt, lx, ly, musical_score=max(0.55, se.get("_val", 0.55)))
                idx += 1

    def place_box_corners(b0: int, dur_beats: int = 4, is_high_energy: bool = True) -> None:
        """[P12] 外部リファレンス: ボックス4隅ステップ打ち（エネルギー連動密度！）"""
        r_box = [(1.8 * sc, -2.2 * sc), (4.45 * sc, -2.0 * sc), (4.45 * sc, 2.75 * sc), (2.2 * sc, 2.6 * sc)]
        l_box = [(-1.8 * sc, -2.2 * sc), (-4.45 * sc, -2.0 * sc), (-4.45 * sc, 2.75 * sc), (-2.2 * sc, 2.6 * sc)]
        idx = 0
        for db in range(dur_beats):
            cur_b = b0 + db
            max_h = 1 if (lvl == 1 or (not is_high_energy and lvl == 2)) else (2 if (lvl == 2 or not is_high_energy) else 3)
            slots = active_slots_in_beat(cur_b, include_16th=(lvl >= 3 and is_high_energy), max_hits=max_h)
            if not slots:
                slots = [{"sub": 0.0, "kick": 0.5, "snare": 0.5, "melody": 0.5, "pitch": 0.0, "str": 0.5, "_val": 0.5}]
            if is_high_energy and lvl >= 3 and len(slots) < 2:
                ev2 = _get_sub_events(bf_map.get(cur_b))[2 if slots[0]["sub"] != 0.5 else 0]
                slots = sorted(slots + [{**ev2, "_val": max(0.45, ev2["str"])}], key=lambda x: x["sub"])
            if is_high_energy and lvl == 4 and len(slots) < 3:
                ev_all = _get_sub_events(bf_map.get(cur_b))
                best16 = ev_all[1] if (cur_b % 2 == 0) else ev_all[3]
                if best16["sub"] not in {x["sub"] for x in slots}:
                    slots = sorted(slots + [{**best16, "_val": max(0.45, best16["str"])}], key=lambda x: x["sub"])
            for se in slots:
                bt = cur_b + se["sub"]
                if lvl >= 3 and db == 2 and se["sub"] == 0.0:
                    add_note("right", bt, -2.1 * sc, -2.05 * sc, musical_score=0.95)
                    add_note("left", bt, 2.1 * sc, 0.35, musical_score=0.95)
                    idx += 1
                    continue
                rx, ry = r_box[idx % 4]
                lx, ly = l_box[(idx + 2) % 4]
                if is_high_energy and lvl >= 3 and (se["sub"] == 0.0 or lvl == 4):
                    add_note("right", bt, rx, ry, musical_score=max(0.6, se.get("_val", 0.6)))
                    add_note("left", bt, lx, ly, musical_score=max(0.6, se.get("_val", 0.6)))
                elif idx % 2 == 0:
                    add_note("right", bt, rx, ry, musical_score=max(0.55, se.get("_val", 0.55)))
                else:
                    add_note("left", bt, lx, ly, musical_score=max(0.55, se.get("_val", 0.55)))
                idx += 1

    def place_vocal_sync_groove(b0: int, dur_beats: int, lead_hand: str, add_counter: bool = True, sec_energy: float = 0.55) -> None:
        """[P1 & P3] 片手ボーカル歌い切り＋左右掛け合い＋エネルギー連動16分シンコペーション"""
        s = 1.0 if lead_hand == "right" else -1.0
        other = "left" if lead_hand == "right" else "right"
        os = -s
        is_calm = sec_energy < e_p35
        is_hot = sec_energy >= e_p70
        lead_arc = [
            (s * 1.45 * sc, -2.35 * sc),
            (s * 4.5 * sc, -0.45 * sc),
            (s * 4.45 * sc, 2.8 * sc),
            (s * 2.15 * sc, 1.05 * sc),
        ]
        hit_n = 0
        b = b0
        while b < b0 + dur_beats:
            if b in wall_by_beat:
                wt = wall_by_beat[b]["type"]
                if wt == "crouch":
                    place_squat_sequence(float(b))
                elif wt in ("wall_left", "wall_right", "center"):
                    place_side_dodge_arc(wt, float(b))
                b += 3
                continue
            if b in selected_fill_beats and b + 2 <= b0 + dur_beats:
                place_drum_fill_16th_burst(float(b), lead_hand, rising=(hit_n % 2 == 0), cross_end=(lvl >= 3 and (b % 4 == 2)))
                b += 2
                continue
            bf = bf_map.get(b)
            if not bf or bf.get("is_quiet"):
                b += 1
                continue

            if bf["sustain"] >= 0.36 and b + 2 <= b0 + dur_beats and not near_any_wall(b + 0.75, 1.3):
                if not any(fb in selected_fill_beats for fb in (b, b + 1)):
                    place_hand_independence(b, 2, lead_hand, is_high_energy=is_hot)
                    b += 2
                    continue

            # 拍単位のエネルギー連動：本当に静かに落ちた拍(e < e_p20)は思い切って余白を作り、サビ爆発との抑揚を鮮明にする！
            beat_e = float(bf["energy"])
            if beat_e < min(0.42, e_p20):
                if b % 2 == 1:
                    b += 1
                    continue
                ax, ay = lead_arc[hit_n % len(lead_arc)]
                add_note(lead_hand, float(b), ax, pitch_y(bf.get("melody_h", 0.0), bias=0.1), musical_score=0.55)
                hit_n += 1
                b += 1
                continue

            if is_calm or beat_e < e_p35:
                if lvl == 1 and (b % 2 == 1) and beat_e < e_p35:
                    b += 1
                    continue
                max_h = 1 if lvl <= 2 else 2
                m_thr = float(prof["sub_thresh_main"]) + (0.12 if lvl >= 3 else 0.14)
                s_thr = float(prof["sub_thresh_sync16"]) + (0.16 if lvl >= 3 else 0.18)
            else:
                max_h = 1 if lvl == 1 else (2 if lvl == 2 else 3)
                m_thr = float(prof["sub_thresh_main"])
                s_thr = float(prof["sub_thresh_sync16"])

            slots = active_slots_in_beat(
                b,
                include_16th=(lvl >= 2 and not (is_calm and lvl == 2)),
                max_hits=max_h,
                main_thr=m_thr,
                sync_thr=s_thr,
            )
            if not slots and bf["energy"] >= 0.36:
                evs = _get_sub_events(bf)
                slots = [{**evs[0], "_val": max(0.36, evs[0]["str"])}]
            if lvl == 3 and not is_calm and bf["energy"] >= e_p70 and len(slots) < 3:
                evs = _get_sub_events(bf)
                best16 = max((evs[1], evs[3]), key=lambda e: e["str"])
                if best16["str"] >= 0.34 and best16["sub"] not in {x["sub"] for x in slots}:
                    slots = sorted(slots + [{**best16, "_val": best16["str"]}], key=lambda x: x["sub"])
            if lvl == 4 and not is_calm and len(slots) < 3 and bf["energy"] >= 0.52:
                evs = _get_sub_events(bf)
                # 偶数拍は0.25・奇数拍は0.75を優先することで隣接拍の偶発4連打合体を防ぎ、跳ねる16分グルーヴを保護！
                pref_sub = 0.25 if (b % 2 == 0) else 0.75
                cand16 = evs[1] if pref_sub == 0.25 else evs[3]
                if cand16["sub"] not in {x["sub"] for x in slots}:
                    slots = sorted(slots + [{**cand16, "_val": max(0.45, cand16["str"])}], key=lambda x: x["sub"])

            for se in slots:
                bt = b + se["sub"]
                ax, ay = lead_arc[hit_n % len(lead_arc)]
                gy = float(np.clip(ay * 0.65 + pitch_y(se["pitch"], bias=0.2) * 0.45, -2.4 * sc, 3.0 * sc))
                add_note(lead_hand, bt, ax, gy, musical_score=max(0.5, se.get("_val", 0.55)))

                if add_counter and not is_calm:
                    c_thr = float(prof["verse_counter_thresh"])
                    if se["snare"] >= c_thr and se["sub"] in (0.0, 0.5):
                        add_note(other, bt, os * 4.45 * sc, 2.55 * sc, musical_score=se["snare"])
                    elif se["kick"] >= c_thr + 0.06 and se["sub"] in (0.0, 0.5) and lvl >= 3:
                        add_note(other, bt, os * 3.6 * sc, -2.2 * sc, musical_score=se["kick"])
                    elif lvl == 4 and se["sub"] in (0.0, 0.5) and se["str"] >= 0.30:
                        add_note(other, bt, os * (4.35 if hit_n % 2 == 0 else 2.6) * sc, (2.4 if hit_n % 2 == 0 else -2.0) * sc, musical_score=se["str"])
                    elif lvl == 4 and se["sub"] in (0.25, 0.75) and se["str"] >= 0.34:
                        add_note(other, bt, os * 4.1 * sc, -1.6 * sc, musical_score=se["str"])
                hit_n += 1
            b += 1

    # =========================================================================
    # Phase 4: 全セクションの4色フル展開ストーリー（曲長や高音圧ロックでも緑・黄・クロスと抑揚を確実に両立！）
    # =========================================================================
    verse_idx = 0
    chorus_idx = 0
    pre_idx = 0
    green_blocks_placed = 0
    yellow_blocks_placed = 0
    cross_blocks_placed = 0
    # 曲長に依らず必ず達成すべきブロック目標数（緑・黄・クロス不足を自動補正！）
    target_green_blocks = 5 if lvl <= 2 else 6
    target_yellow_blocks = 5 if lvl <= 2 else 7
    target_cross_blocks = 3 if lvl == 1 else (5 if lvl == 2 else (6 if lvl == 3 else 8))

    def _place_green_varied(b_start: int, dur_b: int, is_hot: bool, idx_seed: int) -> None:
        nonlocal green_blocks_placed
        mode = green_blocks_placed % 5
        green_blocks_placed += 1
        if mode == 0:
            if lvl == 1:
                place_green_vocal_chain(b_start, dur_b, start_left=(idx_seed % 2 == 0), is_high_energy=is_hot)
            else:
                place_green_figure8_rail(b_start, dur_b, start_left=(idx_seed % 2 == 0))
        elif mode == 1:
            place_green_vocal_chain(b_start, dur_b, start_left=(idx_seed % 2 == 1), is_high_energy=is_hot)
        elif mode == 2:
            place_green_triangle_box(b_start, dur_b, shape="triangle" if idx_seed % 2 == 0 else "box")
        elif mode == 3:
            place_green_helix_spiral_rail(b_start, dur_b, direction=1 if idx_seed % 2 == 0 else -1)
        else:
            place_green_s_wave_accent(b_start, dur_b, start_right=(idx_seed % 2 == 0))

    def _place_yellow_varied(b_start: int, dur_b: int, idx_seed: int) -> None:
        nonlocal yellow_blocks_placed
        # 5種中4種がレール付き（rainbow / infinity / vortex / pendulum_box）＋斜め大斬りチェーンで短尺曲でも黄色レール>=5本＆多様性保証！
        mode = yellow_blocks_placed % 5
        yellow_blocks_placed += 1
        if mode == 0:
            place_yellow_rainbow_arc_rail(b_start, dur_b, left_to_right=(idx_seed % 2 == 0))
        elif mode == 1:
            place_yellow_pendulum_box(b_start, dur_b)
        elif mode == 2:
            place_yellow_infinity_rail(b_start, dur_b, start_left=(idx_seed % 2 == 0))
        elif mode == 3:
            place_yellow_diagonal_slash_chain(b_start, dur_b, from_right=(idx_seed % 2 == 1))
        else:
            place_yellow_helix_vortex_rail(b_start, dur_b, direction=1 if idx_seed % 2 == 0 else -1)

    for sec_i, sec in enumerate(sections):
        role = sec["role"]
        sec_e = float(sec["energy"])
        b0 = int(sec["beat_start"])
        b1 = min(int(sec["beat_end"]), end_beat)
        if b0 >= b1:
            continue

        # --- INTRO / BREAK / OUTRO: 静と余白の美しいコントラスト（爆音アウトロはしっかり演出！） ---
        if role in ("intro", "break", "outro"):
            if role == "outro" and b1 >= end_beat - 4:
                # 終盤が高エネルギー(爆音ロックのフィナーレ)なら前半に熱量を残し、ラスト6拍で壮大に締める！
                if sec_e >= e_p55 and b1 - b0 >= 10:
                    place_wide_split_wings(b0, 4)
                    if b0 + 4 + 4 <= b1 - 4:
                        _place_yellow_varied(b0 + 4, 4, sec_i)
                else:
                    add_note("right", float(b0), 4.45 * sc, 2.5 * sc, [[4.1 * sc, -1.8 * sc, b0 + 2.0], [2.0 * sc, 0.3, b0 + 4.0]], musical_score=0.9)
                    add_note("left", float(b0), -4.45 * sc, 2.5 * sc, [[-4.1 * sc, -1.8 * sc, b0 + 2.0], [-2.0 * sc, 0.3, b0 + 4.0]], musical_score=0.9)
                fin_b = int(max(b0 + 4, min(b1 - 4, end_beat - 5)))
                if fin_b + 3 <= end_beat:
                    place_yellow_infinity_rail(fin_b, dur_beats=4, start_left=True, is_finale=True)
                    yellow_blocks_placed += 1
                continue

            if role == "intro":
                if sec_e >= 0.45:
                    # 高音圧イントロ：前半は控えめな片手レール＋ドラム、後半でAメロに向けて緩やかに上げる（サビより抑えて抑揚維持！）
                    if b0 + 4 <= b1:
                        add_note("right", float(b0), 2.0 * sc, 2.6 * sc, [[4.45 * sc, 0.2, b0 + 1.5], [1.8 * sc, -2.1 * sc, b0 + 2.5]], musical_score=0.9)
                        if lvl >= 3:
                            add_note("left", b0 + 1.0, -4.4 * sc, -2.0 * sc, musical_score=0.85)
                            add_note("left", b0 + 2.0, -4.4 * sc, 2.5 * sc, musical_score=0.85)
                    if b0 + 4 + 4 <= b1:
                        place_vocal_sync_groove(b0 + 4, 4, "left", add_counter=False, sec_energy=min(sec_e, e_p35 - 0.01))
                    if b0 + 8 + 4 <= b1:
                        place_green_figure8_rail(b0 + 8, dur_beats=4, start_left=True)
                        green_blocks_placed += 1
                    if b0 + 12 + 4 <= b1:
                        place_vocal_sync_groove(b0 + 12, 4, "right", add_counter=(lvl >= 3), sec_energy=sec_e)
                else:
                    # 静かな導入イントロ（ポップス/バラード）：余白を活かして優雅な片手大弧＋緑リボン8の字レール！
                    if b0 in bf_map:
                        add_note("right", float(b0), 2.0 * sc, 2.6 * sc, [[4.45 * sc, 0.2, b0 + 1.5], [1.8 * sc, -2.1 * sc, b0 + 3.0]], musical_score=0.9)
                    if b0 + 4 < b1 and not bf_map.get(b0 + 4, {}).get("is_quiet"):
                        add_note("left", float(b0 + 4), -2.0 * sc, 2.6 * sc, [[-4.45 * sc, 0.2, b0 + 5.5], [-1.8 * sc, -2.1 * sc, b0 + 7.0]], musical_score=0.9)
                    if b0 + 8 + 4 <= b1:
                        place_green_figure8_rail(b0 + 8, dur_beats=4, start_left=True)
                        green_blocks_placed += 1
                continue

            for sb in range(b0, b1, 4):
                bf = bf_map.get(sb)
                if not bf or bf["is_quiet"]:
                    continue
                if sb + 4 <= b1:
                    if (sb // 4) % 2 == 0:
                        place_green_figure8_rail(sb, dur_beats=4, start_left=True)
                    else:
                        place_green_helix_spiral_rail(sb, dur_beats=3, direction=-1)
                    green_blocks_placed += 1
            continue

        # --- VERSE: エネルギー連動の緩急 × 6パターンローテ ＋ 緑/黄/クロス不足の自動バランス配分 ---
        if role == "verse":
            vstyle = verse_idx % 6
            verse_idx += 1
            is_calm_v = sec_e < e_p35
            is_mid_low_v = sec_e < e_p55
            is_hot_v = sec_e >= e_p70
            b = b0
            blk = 0
            while b < b1:
                rem = min(4, b1 - b)
                if any(wb in wall_by_beat for wb in range(b, b + rem)):
                    place_vocal_sync_groove(b, rem, "right" if blk % 2 == 0 else "left", add_counter=(not is_calm_v), sec_energy=sec_e)
                    b += rem
                    blk += 1
                    continue
                fill_in_blk = [fb for fb in range(b, b + rem - 1) if fb in selected_fill_beats]
                if fill_in_blk and rem >= 2:
                    fb = fill_in_blk[0]
                    if fb > b:
                        place_vocal_sync_groove(b, fb - b, "right" if blk % 2 == 0 else "left", add_counter=(not is_calm_v), sec_energy=sec_e)
                    place_drum_fill_16th_burst(float(fb), "right" if blk % 2 == 0 else "left", rising=(blk % 2 == 0), cross_end=(lvl >= 3 and blk % 2 == 1))
                    if fb + 2 < b + rem:
                        place_vocal_sync_groove(fb + 2, (b + rem) - (fb + 2), "left" if blk % 2 == 0 else "right", add_counter=(not is_calm_v), sec_energy=sec_e)
                    b += rem
                    blk += 1
                    continue

                if is_calm_v:
                    # 静かな落ちA/Bメロ: 余白と優雅な緑でサビ爆発とのコントラストを全難易度で鮮明にする！
                    if blk == 1 and rem >= 4:
                        if lvl == 1:
                            place_green_vocal_chain(b, 4, start_left=(verse_idx % 2 == 0), is_high_energy=False)
                        else:
                            place_green_figure8_rail(b, 4, start_left=(verse_idx % 2 == 0))
                        green_blocks_placed += 1
                    elif blk == 3 and rem >= 3:
                        place_hand_independence(b, 3, "left" if verse_idx % 2 == 0 else "right", is_high_energy=False)
                    else:
                        place_vocal_sync_groove(b, rem, "right" if blk < 2 else "left", add_counter=False, sec_energy=sec_e)
                elif is_mid_low_v:
                    # 中低エネルギーVerse: 片手ボーカル・緑・両手独立でスッキリ鳴らし、サビ爆発とのコントラストを際立たせる！
                    if blk == 1 and rem >= 4 and green_blocks_placed < target_green_blocks:
                        _place_green_varied(b, 4, is_hot=False, idx_seed=verse_idx + blk)
                    elif blk == 2 and rem >= 3:
                        place_hand_independence(b, 3, "right" if verse_idx % 2 == 0 else "left", is_high_energy=False)
                    else:
                        # Hard/Masterは中低Verseで少し引き算してサビ爆発とのエネルギー相関を明確化
                        e_pass = min(sec_e, e_p35 - 0.01) if lvl in (2, 4) else sec_e
                        place_vocal_sync_groove(b, rem, "right" if blk < 2 else "left", add_counter=False, sec_energy=e_pass)
                elif blk == 1 and rem >= 4 and green_blocks_placed < target_green_blocks and (sec_i >= len(sections) // 3 or verse_idx % 2 == 1):
                    _place_green_varied(b, 4, is_hot=is_hot_v, idx_seed=verse_idx + blk)
                elif blk == 3 and rem >= 4 and cross_blocks_placed < target_cross_blocks:
                    place_stay_crossover(b, 4, right_over=(cross_blocks_placed % 2 == 0))
                    cross_blocks_placed += 1
                elif blk == 2 and rem >= 4 and yellow_blocks_placed < target_yellow_blocks:
                    _place_yellow_varied(b, 4, idx_seed=verse_idx + blk)
                elif vstyle == 0:
                    if blk == 2 and rem >= 4:
                        _place_green_varied(b, 4, is_hot=is_hot_v, idx_seed=verse_idx)
                    else:
                        place_vocal_sync_groove(b, rem, "right" if blk < 2 else "left", add_counter=(not is_mid_low_v or lvl >= 3), sec_energy=sec_e)
                elif vstyle == 1:
                    if blk == 0 and rem >= 3:
                        place_hand_independence(b, 3, "right", is_high_energy=is_hot_v)
                        if rem == 4:
                            place_vocal_sync_groove(b + 3, 1, "left", add_counter=True, sec_energy=sec_e)
                    elif blk == 2 and rem >= 4:
                        place_green_triangle_box(b, 4, shape="triangle")
                        green_blocks_placed += 1
                    elif blk == 3 and rem >= 4:
                        place_stay_crossover(b, 4, right_over=(verse_idx % 2 == 0))
                        cross_blocks_placed += 1
                    else:
                        place_vocal_sync_groove(b, rem, "left", add_counter=True, sec_energy=sec_e)
                elif vstyle == 2:
                    if blk == 1 and rem >= 4:
                        place_sine_wave_wiper(b, 4, start_right=(verse_idx % 2 == 0), with_rail_half=True, is_high_energy=is_hot_v)
                    elif blk == 2 and rem >= 3:
                        place_hand_independence(b, 3, "left", is_high_energy=is_hot_v)
                        if rem == 4:
                            place_vocal_sync_groove(b + 3, 1, "right", add_counter=is_hot_v, sec_energy=sec_e)
                    elif blk == 3 and rem >= 4:
                        _place_yellow_varied(b, 4, idx_seed=verse_idx)
                    else:
                        place_vocal_sync_groove(b, rem, "right", add_counter=is_hot_v, sec_energy=sec_e)
                elif vstyle == 3:
                    if blk == 0 and rem >= 4:
                        place_dual_triangles(b, 4, is_high_energy=is_hot_v)
                    elif blk == 1 and rem >= 4:
                        place_windmill_spiral(b, 4, clockwise=(verse_idx % 2 == 0), is_high_energy=is_hot_v)
                    elif blk == 2 and rem >= 4:
                        place_green_helix_spiral_rail(b, 4, direction=1 if verse_idx % 2 == 0 else -1)
                        green_blocks_placed += 1
                    else:
                        place_wide_split_wings(b, rem, is_high_energy=is_hot_v)
                elif vstyle == 4:
                    if blk == 1 and rem >= 4:
                        place_box_corners(b, 4, is_high_energy=is_hot_v)
                    elif blk == 2 and rem >= 4:
                        place_green_s_wave_accent(b, 4, start_right=(verse_idx % 2 == 0))
                        green_blocks_placed += 1
                    elif blk == 3 and rem >= 4:
                        _place_yellow_varied(b, 4, idx_seed=verse_idx + 1)
                    else:
                        place_vocal_sync_groove(b, rem, "right" if blk == 0 else "left", add_counter=is_hot_v, sec_energy=sec_e)
                else:
                    if blk == 0 and rem >= 4:
                        place_green_triangle_box(b, 4, shape="box")
                        green_blocks_placed += 1
                    elif blk == 1 and rem >= 3:
                        place_hand_independence(b, 3, "right", is_high_energy=is_hot_v)
                        if rem == 4:
                            place_vocal_sync_groove(b + 3, 1, "left", add_counter=True, sec_energy=sec_e)
                    elif blk == 2 and rem >= 4:
                        place_stay_crossover(b, 4, right_over=False)
                        cross_blocks_placed += 1
                    else:
                        place_vocal_sync_groove(b, rem, "left", add_counter=True, sec_energy=sec_e)
                b += rem
                blk += 1
            continue

        # --- PRE-CHORUS: 落ちBメロ(低エネルギー)は前半抜いて後半から急上昇ビルドアップ！ ---
        if role == "pre_chorus":
            p_idx = pre_idx
            pre_idx += 1
            is_quiet_pre = sec_e < e_p35
            b = b0
            blk = 0
            while b < b1:
                rem = min(4, b1 - b)
                if b >= b1 - 4:
                    if any(wb in wall_by_beat for wb in range(b, b1)):
                        place_vocal_sync_groove(b, b1 - b, "right", add_counter=True, sec_energy=max(sec_e, 0.62))
                    else:
                        fb_list = [fb for fb in range(b, b1 - 1) if fb in selected_fill_beats]
                        if fb_list:
                            fb = fb_list[0]
                            if fb > b:
                                place_diamond_chevron(b, fb - b, ascending=True)
                            place_drum_fill_16th_burst(float(fb), "right" if p_idx % 2 == 0 else "left", rising=True)
                        else:
                            _place_yellow_varied(b, b1 - b, idx_seed=p_idx)
                    break
                if any(wb in wall_by_beat for wb in range(b, b + rem)):
                    place_vocal_sync_groove(b, rem, "right" if blk % 2 == 0 else "left", add_counter=(not is_quiet_pre), sec_energy=sec_e)
                elif is_quiet_pre and blk in (0, 1) and rem >= 4:
                    # 落ちBメロ前半：優雅な緑レール＆静かなボーカルで呼吸を落とし、サビとの落差を最大化！
                    if blk == 0:
                        place_green_figure8_rail(b, 4, start_left=(p_idx % 2 == 0))
                        green_blocks_placed += 1
                    else:
                        place_vocal_sync_groove(b, 4, "left", add_counter=False, sec_energy=sec_e)
                elif blk == 0 and rem >= 4:
                    if p_idx % 3 == 0:
                        place_diamond_chevron(b, 4, ascending=True)
                    elif p_idx % 3 == 1:
                        place_box_corners(b, 4, is_high_energy=(sec_e >= e_p55))
                    else:
                        place_dual_triangles(b, 4, is_high_energy=(sec_e >= e_p55))
                elif blk == 1 and rem >= 4:
                    if p_idx % 2 == 0 or cross_blocks_placed < target_cross_blocks:
                        place_stay_crossover(b, 4, right_over=(p_idx % 3 == 0))
                        cross_blocks_placed += 1
                    else:
                        place_green_helix_spiral_rail(b, 4, direction=1)
                        green_blocks_placed += 1
                elif blk == 2 and rem >= 4:
                    _place_yellow_varied(b, 4, idx_seed=p_idx + 2)
                else:
                    place_vocal_sync_groove(b, rem, "right", add_counter=True, sec_energy=sec_e)
                b += rem
                blk += 1
            continue

        # --- CHORUS: サビ爆発！ 1セクションにロングレール過密を避け、最高熱量と多彩パターンを両立！ ---
        if role == "chorus":
            c_idx = chorus_idx
            chorus_idx += 1
            chorus_scripts = [
                ["stay_cross", "yellow_pendulum", "wide_split", "windmill"],
                ["xcross_split", "green_vocal_hot", "wide_split", "wiper"],
                ["yellow_rainbow", "indep_rail", "dual_triangles", "stay_cross"],
                ["wide_split", "wiper", "yellow_slash", "windmill"],
                ["yellow_vortex", "stay_cross", "green_s_wave", "box_corners"],
                ["xcross_split", "windmill", "yellow_infinity", "wide_split"],
            ]
            script = chorus_scripts[c_idx % len(chorus_scripts)]
            b = b0
            blk = 0
            while b < b1:
                rem = min(4, b1 - b)
                wall_in_blk = [wb for wb in range(b, b + rem) if wb in wall_by_beat]
                if wall_in_blk:
                    wb = wall_in_blk[0]
                    if wb > b:
                        place_wide_split_wings(b, wb - b, is_high_energy=True)
                    wt = wall_by_beat[wb]["type"]
                    if wt == "crouch":
                        place_squat_sequence(float(wb))
                    elif wt in ("wall_left", "wall_right", "center"):
                        place_side_dodge_arc(wt, float(wb))
                    else:
                        place_wide_split_wings(wb, min(2, (b + rem) - wb), is_high_energy=True)
                    if wb + 3 < b + rem:
                        place_wide_split_wings(wb + 3, (b + rem) - (wb + 3), is_high_energy=True)
                    b += rem
                    blk += 1
                    continue

                fill_in_blk = [fb for fb in range(b, b + rem - 1) if fb in selected_fill_beats]
                if fill_in_blk and rem >= 2:
                    fb = fill_in_blk[0]
                    if fb > b:
                        place_wide_split_wings(b, fb - b)
                    place_drum_fill_16th_burst(
                        float(fb),
                        "right" if (c_idx + blk) % 2 == 0 else "left",
                        rising=(blk % 2 == 0),
                        cross_end=(blk % 2 == 1 and lvl >= 3),
                    )
                    after_b = fb + 2
                    if after_b < b + rem:
                        place_wide_split_wings(after_b, (b + rem) - after_b)
                    b += rem
                    blk += 1
                    continue

                pat = script[blk % len(script)]
                # サビ終盤で緑・黄・クロスが目標未達なら優先的に織り込む（短尺曲対策！）
                if rem >= 4 and blk == 3 and cross_blocks_placed < target_cross_blocks:
                    pat = "stay_cross"
                elif rem >= 4 and blk == 0 and lvl == 4 and cross_blocks_placed < target_cross_blocks:
                    pat = "stay_cross"
                elif rem >= 4 and blk == 2 and green_blocks_placed < target_green_blocks:
                    pat = "green_s_wave" if c_idx % 2 == 0 else "green_vocal_hot"
                elif rem >= 4 and blk == 1 and yellow_blocks_placed < target_yellow_blocks:
                    pat = ["yellow_rainbow", "yellow_pendulum", "yellow_infinity", "yellow_vortex", "yellow_slash"][yellow_blocks_placed % 5]

                if pat == "xcross_split" and rem >= 4:
                    if lvl == 4:
                        place_x_cross_rail(float(b), dur=1.5, right_over=(c_idx % 2 == 0))
                        place_wide_split_wings(b + 2, 2)
                        add_note("right", b + 1.75, -1.9 * sc, 0.35 if c_idx % 2 == 0 else -1.9 * sc, musical_score=0.85)
                        add_note("left", b + 1.75, 1.9 * sc, -1.9 * sc if c_idx % 2 == 0 else 0.35, musical_score=0.85)
                    else:
                        place_x_cross_rail(float(b), dur=2.0, right_over=(c_idx % 2 == 0))
                        place_wide_split_wings(b + 2, 2)
                    cross_blocks_placed += 1
                elif pat == "stay_cross" and rem >= 4:
                    place_stay_crossover(b, 4, right_over=((c_idx + blk) % 2 == 0))
                    cross_blocks_placed += 1
                elif pat == "wiper" and rem >= 4:
                    place_sine_wave_wiper(b, 4, start_right=((c_idx + blk) % 2 == 0), with_rail_half=(lvl <= 2 or (lvl == 3 and blk % 2 == 0)))
                elif pat == "windmill" and rem >= 4:
                    place_windmill_spiral(b, 4, clockwise=((c_idx + blk) % 2 == 0), is_high_energy=True)
                elif pat == "indep_rail" and rem >= 3:
                    r_hand = "right" if (c_idx + blk) % 2 == 0 else "left"
                    place_hand_independence(b, 3, r_hand, is_high_energy=True)
                    if rem == 4:
                        place_wide_split_wings(b + 3, 1)
                elif pat == "dual_triangles" and rem >= 4:
                    place_dual_triangles(b, 4)
                elif pat == "box_corners" and rem >= 4:
                    place_box_corners(b, 4)
                elif pat == "yellow_rainbow" and rem >= 4:
                    place_yellow_rainbow_arc_rail(b, 4, left_to_right=(c_idx % 2 == 0))
                    yellow_blocks_placed += 1
                elif pat == "yellow_infinity" and rem >= 4:
                    place_yellow_infinity_rail(b, 4, start_left=(c_idx % 2 == 0))
                    yellow_blocks_placed += 1
                elif pat == "yellow_slash" and rem >= 4:
                    place_yellow_diagonal_slash_chain(b, 4, from_right=(c_idx % 2 == 1))
                    yellow_blocks_placed += 1
                elif pat == "yellow_pendulum" and rem >= 4:
                    place_yellow_pendulum_box(b, 4)
                    yellow_blocks_placed += 1
                elif pat == "yellow_vortex" and rem >= 4:
                    place_yellow_helix_vortex_rail(b, 4, direction=1 if c_idx % 2 == 0 else -1)
                    yellow_blocks_placed += 1
                elif pat == "green_s_wave" and rem >= 4:
                    place_green_s_wave_accent(b, 4, start_right=(c_idx % 2 == 1))
                    green_blocks_placed += 1
                elif pat == "green_vocal_hot" and rem >= 4:
                    place_green_vocal_chain(b, 4, start_left=(c_idx % 2 == 0), is_high_energy=True)
                    green_blocks_placed += 1
                else:
                    place_wide_split_wings(b, rem)
                b += rem
                blk += 1

    # =========================================================================
    # Phase 5: SMH公式物理安全・4色速度・スペシャル無混在・連打秩序の最終保証パス
    # =========================================================================
    notes.sort(key=lambda n: (n["beat"], 0 if n["type"] in ("single", "both") else (1 if n["type"] == "right" else 2)))
    max_v = float(prof["max_speed"])

    # 1. Rail-Overlap Guard（同一色チャンネル内のレール重複除去）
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

    # 2. Special Isolation Guard（緑/黄色スペシャルと青/ピンクの同時混在衝突を100% 0件にする！）
    special_ranges: list[tuple[float, float]] = []
    special_points: list[float] = []
    for n in notes:
        if n["type"] in ("single", "both"):
            nb = float(n["beat"])
            special_points.append(nb)
            if n.get("rail"):
                special_ranges.append((nb - 0.12, float(n["rail"][-1][2]) + 0.12))
    isolated_notes: list[dict[str, Any]] = []
    for n in notes:
        if n["type"] in ("right", "left"):
            nb = float(n["beat"])
            n_end = float(n["rail"][-1][2]) if n.get("rail") else nb
            # 青/ピンクのノーツやレールが緑/黄色の区間と重なる場合は青/ピンク側を綺麗に退避
            if any(r0 <= nb <= r1 or r0 <= n_end <= r1 or (nb <= r0 and n_end >= r1) for r0, r1 in special_ranges):
                continue
            if any(abs(nb - sp) <= 0.14 or (nb - 0.05 <= sp <= n_end + 0.05) for sp in special_points):
                continue
        isolated_notes.append(n)
    notes = isolated_notes

    # 3. Non-Fill Burst Guard（厳選フィル外での偶発4連打以上を分割）
    def in_fill_zone(b_val: float) -> bool:
        return any(r0 <= b_val <= r1 for r0, r1 in fill_protected_ranges)

    for _ in range(12):
        uniq_b = sorted(set(round(float(n["beat"]) * 8.0) / 8.0 for n in notes))
        if len(uniq_b) < 4:
            break
        drop_beats: set[float] = set()
        cur_run: list[float] = [uniq_b[0]]
        for bn in uniq_b[1:]:
            if bn - cur_run[-1] <= 0.28:
                cur_run.append(bn)
            else:
                if len(cur_run) >= 4 and not any(in_fill_zone(x) for x in cur_run):
                    cands = [
                        x for x in cur_run[1:-1]
                        if not any("rail" in n and abs(float(n["beat"]) - x) < 0.02 for n in notes)
                    ]
                    if cands:
                        def _drop_key(x: float) -> tuple[int, float]:
                            is_off16 = 0 if round((x % 1.0) * 4.0) / 4.0 in (0.25, 0.75) else 1
                            sc_min = min((float(n.get("_score", 0.5)) for n in notes if abs(float(n["beat"]) - x) < 0.02), default=0.5)
                            return (is_off16, sc_min)
                        cands.sort(key=_drop_key)
                        drop_beats.add(cands[0])
                cur_run = [bn]
        if len(cur_run) >= 4 and not any(in_fill_zone(x) for x in cur_run):
            cands = [x for x in cur_run[1:-1] if not any("rail" in n and abs(float(n["beat"]) - x) < 0.02 for n in notes)]
            if cands:
                drop_beats.add(cands[len(cands) // 2])
        if not drop_beats:
            break
        notes = [n for n in notes if round(float(n["beat"]) * 8.0) / 8.0 not in drop_beats]

    # 4. 同時刻(±0.14s)クロス近接衝突の完全解消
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
                nrx, nry = wall_safe_xy("right", rb, rx, 0.35)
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

    # 5. 最終物理速度リミッタ（青・ピンク・緑・黄色の全4チャンネルで速度超過を100% 0件に収束！）
    for _ in range(20):
        to_drop: set[int] = set()
        changed = False
        for hand in ("right", "left", "single", "both"):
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
                    if idx1 != idx2 and dt < 0.35 and dist > max_v * dt * 1.55 and not n2.get("_fill") and hand in ("right", "left"):
                        if "rail" not in n2:
                            to_drop.add(idx2)
                        elif "rail" not in n1 and not n1.get("_fill"):
                            to_drop.add(idx1)
                        else:
                            to_drop.add(idx2)
                    else:
                        ratio = max_dist / dist
                        nx, ny = wall_safe_xy(hand, b2, x1 + (x2 - x1) * ratio, y1 + (y2 - y1) * ratio)
                        if math.hypot(nx - x1, ny - y1) > max_v * dt * 0.98 and idx1 != idx2 and not n2.get("_fill"):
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

    # 6. 最終 SMH ゼロ警告ガード（全4色のレール補間曲線で head_area / spiral_distortion を 0件に確定！）
    for n in notes:
        if "rail" not in n:
            continue
        nt = n["type"]
        neutral_x = float(smh_analysis.SPIRAL_NEUTRAL_OFFSET[nt][0])
        for _ in range(8):
            pts = np.array([[n["x"], n["y"], n["beat"]]] + n["rail"], dtype=float)
            crv = smh_rails.interpolate_nodes(pts, mode="spline", interval=1 / 32)
            hd = np.hypot(crv[:, 0] - HEAD_X, crv[:, 1] - HEAD_Y)
            max_abs_x = float(np.max(np.abs(crv[:, 0])))
            max_dx_n = float(np.max(np.abs(crv[:, 0] - neutral_x)))
            head_bad = float(np.min(hd)) <= math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.10
            spiral_bad = (max_abs_x > smh_analysis.SPIRAL_APEX - 0.06) or (max_dx_n > smh_analysis.SPIRAL_APEX - 0.06)
            if not head_bad and not spiral_bad:
                break
            if spiral_bad:
                n["x"] = round(float(n["x"]) * 0.92, 3)
                for seg in n["rail"]:
                    seg[0] = round(float(seg[0]) * 0.92, 3)
            if head_bad:
                min_i = int(np.argmin(hd))
                bad_b = float(crv[min_i, 2])
                if abs(float(n["beat"]) - bad_b) <= 1.25 and n["y"] > -0.35:
                    n["y"] = round(min(n["y"] - 0.85, -0.35), 3)
                for seg in n["rail"]:
                    if abs(float(seg[2]) - bad_b) <= 1.25 and seg[1] > -0.35:
                        seg[1] = round(min(seg[1] - 0.85, -0.35), 3)

    clean_notes: list[dict[str, Any]] = [
        {k: v for k, v in n.items() if not k.startswith("_")} for n in notes
    ]
    walls.sort(key=lambda w: w["beat"])
    return {"notes": clean_notes, "walls": walls}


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
        "mapper": "AI Musical Choreography Mapper v8",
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
    parser = argparse.ArgumentParser(description="トップダウン16パターン(4色フル活用)＋16分サブビート解析＋SMH安全保証から譜面JSONを生成")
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
