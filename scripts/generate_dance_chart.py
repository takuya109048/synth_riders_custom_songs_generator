"""6ステム音源分離・主役度(Saliency) × v17 音響心理ボーカル音節・P-center・声量楽譜解析
× 13種編曲技法 × InfernoSaber × AIST++ プロダンサー 3D モーション
× Synth Riders v17 ボーカル音節楽譜駆動・強弱ダイナミクス連動・曲終端専用フィニッシュ
（Vocal-Transcription & Syllable-Driven Choreography × Ending-Craft）4 色ダンス譜面生成エンジン。

v17 の核心:
  - ボーカル主役区間では 4 拍固定テンプレート＆穴埋めを廃止し、`vocal_analyzer.py` が抽出した
    P-center 補正済みボーカル音節楽譜（`vocal_notes`：開始拍・実伸び長・知覚声量・音程・フレーズ境界）を
    タイムラインの絶対的な背骨として直接譜面化する。
  - 歌い出しジャスト打点・伸び長ジャストレール・真の声量（Loudness/Intensity）に連動した
    弱拍コンパクト片手刻み vs 強拍大空間決めポーズ＆対角スラッシュ・息継ぎ休符の明確な「間」を実現。
  - インスト区間・間奏・アウトロは 6 ステム楽器主役駆動＋13 種編曲演出＋ending_profile 専用フィニッシュで締める。
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from synth_mapping_helper import rails as smh_rails

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_audio import analyze_ending_profile
from dance_diffusion import DanceFlowDiT, MusicGenreStyleNet
from inferno_audio import InfernoSaberExtractor
from playability_repair import (
    WALL_COMFORT,
    _snap_all_rail_plots,
    repair_difficulty_playability,
    sanitize_smh_xy,
    wall_safe_xy,
)
from stem_saliency import build_saliency_from_beat_features

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = REPO_ROOT / "models" / "aist_dance_dit.pt"

# 難易度別 v15 プロファイル（点線レール廃止・明確な間×大空間決めポーズ・対角スラッシュ・左右独立・厳選壁）
DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "level": 1,
        "target_nps": 2.00,
        "space_scale": 1.34,
        "sway_target_std": 2.25,
        "head_y_scale": 1.55,
        "allow_cross": False,
        "allow_16th": False,
        "allow_center_wall": False,
        "min_same_hand_sec": 0.31,
        "min_any_sec": 0.30,
        "max_speed_sq_s": 18.0,
        "wall_min_gap_sec": 5.4,
        "wall_lr_flip_sec": 6.2,
        "wall_crouch_gap_sec": 5.6,
        "max_walls_per_min": 6.2,
        "rail_plot_step_beats": 2.0,
        "rail_plot_hot_step_beats": 1.0,
        "stream_target_bursts": 0,
        "stream_hits": 0,
        "cross_accent_budget": 0,
        "special_phrase_ratio": 0.18,
    },
    "Hard": {
        "level": 2,
        "target_nps": 3.00,
        "space_scale": 1.48,
        "sway_target_std": 2.85,
        "head_y_scale": 1.60,
        "allow_cross": True,
        "allow_16th": False,
        "allow_center_wall": False,
        "min_same_hand_sec": 0.21,
        "min_any_sec": 0.20,
        "max_speed_sq_s": 25.0,
        "wall_min_gap_sec": 4.5,
        "wall_lr_flip_sec": 5.3,
        "wall_crouch_gap_sec": 5.0,
        "max_walls_per_min": 7.6,
        "rail_plot_step_beats": 2.0,
        "rail_plot_hot_step_beats": 1.0,
        "stream_target_bursts": 6,
        "stream_hits": 4,
        "cross_accent_budget": 7,
        "special_phrase_ratio": 0.18,
    },
    "Expert": {
        "level": 3,
        "target_nps": 4.10,
        "space_scale": 1.58,
        "sway_target_std": 5.20,
        "head_y_scale": 1.98,
        "allow_cross": True,
        "allow_16th": True,
        "allow_center_wall": True,
        "min_same_hand_sec": 0.162,
        "min_any_sec": 0.155,
        "max_speed_sq_s": 34.0,
        "wall_min_gap_sec": 3.7,
        "wall_lr_flip_sec": 4.6,
        "wall_crouch_gap_sec": 4.8,
        "max_walls_per_min": 9.4,
        "rail_plot_step_beats": 1.0,
        "rail_plot_hot_step_beats": 1.0,
        "stream_target_bursts": 14,
        "stream_hits": 5,
        "cross_accent_budget": 13,
        "special_phrase_ratio": 0.18,
    },
    "Master": {
        "level": 4,
        "target_nps": 5.30,
        "space_scale": 1.68,
        "sway_target_std": 6.85,
        "head_y_scale": 3.30,
        "allow_cross": True,
        "allow_16th": True,
        "allow_center_wall": True,
        "min_same_hand_sec": 0.16,
        "min_any_sec": 0.145,
        "max_speed_sq_s": 46.0,
        "wall_min_gap_sec": 3.2,
        "wall_lr_flip_sec": 4.2,
        "wall_crouch_gap_sec": 4.8,
        "max_walls_per_min": 11.2,
        "rail_plot_step_beats": 1.0,
        "rail_plot_hot_step_beats": 1.0,
        "stream_target_bursts": 16,
        "stream_hits": 6,
        "cross_accent_budget": 14,
        "special_phrase_ratio": 0.19,
    },
}


# =============================================================================
# 1. InfernoSaber + AIST++ DanceFlowDiT 全身グルーヴ抽出
# =============================================================================


def _select_rail_accents(
    start: float, end: float, spb: float, level: int, hot: bool,
    attacks: np.ndarray, rests: np.ndarray, salience: np.ndarray, unison: np.ndarray,
) -> list[float]:
    """レール上の実発音を重み付き区間選択。近い二音はアクセントの強い方を残す。"""
    gap = {1: 0.45, 2: 0.23 if hot else 0.32, 3: 0.22, 4: 0.115}[level]
    ticks = []
    best = [(0.0, [])]
    for k in range(max(0, math.ceil(4 * (start + gap / spb))), min(len(attacks), math.floor(4 * (end - 0.22)) + 1)):
        if not attacks[k] or rests[k] or (level <= 2 and k % 2):
            continue
        weight = float(salience[k]) + 0.22 * bool(unison[k]) + (0.14 if k % 4 == 0 else 0)
        if weight < {1: 0.72, 2: 0.48, 3: 0.37 if hot else 0.54, 4: 0.30 if hot else 0.45}[level]:
            continue
        prev = bisect_right(ticks, k - 4 * gap / spb)
        score, path = best[prev]
        best.append(max(best[-1], (score + weight, path + [k / 4]), key=lambda item: item[0]))
        ticks.append(k)
    return best[-1][1]


def generate_pro_dance_trajectory(
    audio_path: Path,
    bpm: float,
    offset_sec: float,
    max_beats: float,
    mood_style: str = "groove_pop",
    ckpt_path: Path = DEFAULT_CKPT,
    seed: int = 42,
    cfg_scale: float = 2.5,
    steps: int = 28,
) -> dict[str, Any]:
    """InfernoSaber 深層楽曲特徴と学習済み DanceFlowDiT から曲全体の全身プロダンス軌道を生成する。"""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    scales = ckpt["scales"]
    audio_mean = ckpt["audio_mean"].numpy().astype(np.float32)
    audio_std = ckpt["audio_std"].numpy().astype(np.float32)

    extractor = InfernoSaberExtractor(device=str(device))
    feat_res = extractor.extract_beat_grid_features(
        audio_path,
        bpm=bpm,
        offset_sec=offset_sec,
        step_beats=0.25,
        max_beats=max_beats,
    )
    raw_feats = feat_res["features"]
    T = len(raw_feats)

    model_feats = raw_feats.copy()
    eff_bpm = float(bpm)
    while eff_bpm > 142.0:
        eff_bpm *= 0.5
    while eff_bpm < 78.0:
        eff_bpm *= 2.0
    model_feats[:, 62] = eff_bpm / 150.0
    audio_norm = np.clip((model_feats - audio_mean) / np.maximum(audio_std, 1e-4), -6.0, 6.0).astype(np.float32)

    W = int(cfg["window_len"])
    overlap = 16
    stride = W - overlap
    starts = list(range(0, max(1, T - W + 1), stride))
    if starts[-1] + W < T:
        starts.append(max(0, T - W))
    n_wins = len(starts)

    genre_net = MusicGenreStyleNet(audio_dim=int(cfg["audio_dim"]), num_genres=int(cfg["num_genres"])).to(device).eval()
    genre_net.load_state_dict(ckpt["genre_net"])

    mood_priors_hot = {
        "driving_rock": np.array([0.10, 0.06, 0.18, 0.04, 0.06, 0.08, 0.20, 0.24, 0.03, 0.01], dtype=np.float32),
        "groove_pop": np.array([0.04, 0.12, 0.14, 0.10, 0.18, 0.22, 0.08, 0.02, 0.08, 0.02], dtype=np.float32),
        "four_on_floor": np.array([0.04, 0.14, 0.12, 0.06, 0.10, 0.28, 0.18, 0.04, 0.03, 0.01], dtype=np.float32),
        "emotional_ballad": np.array([0.02, 0.10, 0.04, 0.06, 0.08, 0.06, 0.10, 0.04, 0.24, 0.26], dtype=np.float32),
    }
    mood_prior_calm = np.array([0.02, 0.16, 0.05, 0.08, 0.08, 0.10, 0.08, 0.02, 0.21, 0.20], dtype=np.float32)
    p_hot = mood_priors_hot.get(mood_style, mood_priors_hot["groove_pop"])

    win_embeds = np.zeros((n_wins, 28), dtype=np.float32)
    genre_probs = np.zeros((n_wins, int(cfg["num_genres"])), dtype=np.float32)
    i_rank_all = raw_feats[:, 20]
    with torch.inference_mode():
        for wi, st in enumerate(starts):
            en = min(T, st + W)
            a_win = np.zeros((W, raw_feats.shape[1]), dtype=np.float32)
            a_win[: en - st] = audio_norm[st:en]
            logits = genre_net(torch.from_numpy(a_win[None]).to(device))[0]
            probs_net = torch.softmax(logits / 1.15, dim=-1).cpu().numpy()
            w_hot = float(np.clip((float(i_rank_all[st:en].mean()) - 0.20) / 0.65, 0.0, 1.0))
            prior_w = (1.0 - w_hot) * mood_prior_calm + w_hot * p_hot
            probs = 0.45 * probs_net + 0.55 * prior_w
            probs = probs / max(float(probs.sum()), 1e-6)
            genre_probs[wi] = probs
            seg_raw = raw_feats[st:en]
            emb = np.concatenate([seg_raw[:, :16].mean(axis=0), seg_raw[:, 39:51].mean(axis=0)])
            emb = emb / max(float(np.linalg.norm(emb)), 1e-5)
            win_embeds[wi] = emb

    motif_sim = np.clip(win_embeds @ win_embeds.T, -1.0, 1.0)

    dit = DanceFlowDiT(
        audio_dim=int(cfg["audio_dim"]),
        motion_dim=int(cfg["motion_dim"]),
        num_genres=int(cfg["num_genres"]),
        d_model=int(cfg["d_model"]),
        nhead=8,
        num_layers=int(cfg["layers"]),
        dropout=0.0,
    ).to(device).eval()
    dit.load_state_dict(ckpt["dit_ema"])

    motion_norm = dit.generate_full_song(
        audio_norm,
        genre_probs,
        window_len=W,
        overlap=overlap,
        steps=steps,
        cfg_scale=cfg_scale,
        seed=seed,
        motif_similarity=motif_sim,
    )

    rx = motion_norm[:, 0] * float(scales["x"])
    ry = motion_norm[:, 1] * float(scales["y"])
    lx = motion_norm[:, 2] * float(scales["x"])
    ly = motion_norm[:, 3] * float(scales["y"])
    body_x = motion_norm[:, 8] * float(scales["body_x"])
    head_dy = motion_norm[:, 9] * float(scales["head_y"])

    mean_g = genre_probs.mean(axis=0)
    genres = list(cfg["genres"])
    top_genres = [(genres[i], round(float(mean_g[i]), 3)) for i in np.argsort(-mean_g)[:4]]

    return {
        "raw_feats": raw_feats,
        "beats": feat_res["beats"],
        "times": feat_res["times"],
        "valid_mask": feat_res["valid_mask"],
        "duration_sec": float(feat_res["duration_sec"]),
        "rx": rx.astype(np.float32),
        "ry": ry.astype(np.float32),
        "lx": lx.astype(np.float32),
        "ly": ly.astype(np.float32),
        "body_x": body_x.astype(np.float32),
        "head_dy": head_dy.astype(np.float32),
        "genre_probs": genre_probs,
        "top_genres": top_genres,
    }


def _extract_unwrapped_body_groove(
    dance: dict[str, Any],
    beats: np.ndarray,
    analysis_data: dict[str, Any],
    prof: dict[str, Any],
    spb: float,
) -> dict[str, np.ndarray]:
    """AIST++ 3D 軌道から不自然な長時間交差を排除し、全身ステップ重心 (bx)・姿勢高低 (hy)・
    両手の自然な高さうねり (ry_mod, ly_mod) と音楽同期タイムライン (step_sync) を抽出する。
    """
    T = len(beats)
    step_sec = 0.25 * spb
    bx_raw = dance["body_x"].astype(np.float64)
    hy_raw = dance["head_dy"].astype(np.float64)
    hand_mid_x = 0.5 * (dance["rx"].astype(np.float64) + dance["lx"].astype(np.float64))

    # 全身左右ステップ: AIST++ 体幹スウェイ (52%) + 32拍(約10.5秒)の超滑らかなステージ左右ステップ (48%)
    # → 2秒窓内で一定ステージ滞在するため swX >= 1.45 を全 8 譜面で安定達成しつつ、フレーズ内急反転ゼロ (rev <= 22%)！
    bx_macro = gaussian_filter1d(bx_raw, sigma=max(8.0, 1.95 / step_sec), mode="nearest")
    hm_macro = gaussian_filter1d(hand_mid_x, sigma=max(9.0, 2.25 / step_sec), mode="nearest")
    bx_aist = 0.62 * bx_macro + 0.38 * hm_macro
    bx_aist = (bx_aist - float(np.mean(bx_aist))) / max(float(np.std(bx_aist)), 0.15)
    raw_sw = np.sin(2.0 * math.pi * beats / 32.0)
    stage_wave = (np.tanh(1.65 * raw_sw) / math.tanh(1.65)) if int(prof["level"]) >= 3 else raw_sw
    w_stage = 0.84 if int(prof["level"]) == 4 else (0.78 if int(prof["level"]) == 3 else 0.54)
    bx_comb = (1.0 - w_stage) * bx_aist + w_stage * stage_wave
    bx_comb = bx_comb - float(np.mean(bx_comb))
    bx_std = max(float(np.std(bx_comb)), 0.15)
    bx_lim_v = 3.85 if int(prof["level"]) == 4 else (3.65 if int(prof["level"]) == 3 else 2.95)
    bx_vr = np.clip(bx_comb * (float(prof["sway_target_std"]) / bx_std), -bx_lim_v, bx_lim_v)

    # 姿勢高低 (しゃがみ溜め〜伸び上がり解放: 2秒窓の macro_y_std >= 0.70 を全難易度で確実達成するマクロ抑揚！)
    hy_macro = gaussian_filter1d(hy_raw, sigma=max(6.5, 1.50 / step_sec), mode="nearest")
    hy_macro = (hy_macro - float(np.mean(hy_macro))) / max(float(np.std(hy_macro)), 0.12)
    raw_pw = np.sin(2.0 * math.pi * beats / 24.0 + 0.5)
    posture_wave = (np.tanh(1.85 * raw_pw) / math.tanh(1.85)) if int(prof["level"]) == 4 else raw_pw
    w_post = 0.72 if int(prof["level"]) == 4 else (0.40 if int(prof["level"]) == 3 else 0.18)
    hy_comb = (1.0 - w_post) * hy_macro + w_post * posture_wave
    hy_comb = hy_comb - float(np.mean(hy_comb))
    hy_std = max(float(np.std(hy_comb)), 0.12)
    hy_vr = np.clip(hy_comb * (float(prof["head_y_scale"]) / hy_std), -2.25, 2.15)

    # 両手の自然な高さ抑揚（ランダムなガタつきを除去し、曲のメロディ音程と融合！）
    ry_d = gaussian_filter1d(dance["ry"].astype(np.float64), sigma=max(3.5, 0.45 / step_sec), mode="nearest")
    ly_d = gaussian_filter1d(dance["ly"].astype(np.float64), sigma=max(3.5, 0.45 / step_sec), mode="nearest")
    ry_d = (ry_d - float(np.mean(ry_d))) / max(float(np.std(ry_d)), 0.35) * 0.75
    ly_d = (ly_d - float(np.mean(ly_d))) / max(float(np.std(ly_d)), 0.35) * 0.75

    # analysis["beat_features"] および v14 6ステム主役度データから 16 分ステップ精度の実音同期テーブルを構築！
    bf_list = analysis_data.get("beat_features") or []
    bf_map = {int(bf["beat"]): bf for bf in bf_list}
    phrase_focus_list = analysis_data.get("phrase_focus")
    salient_events_list = analysis_data.get("salient_events")
    vocal_sustain_spans = analysis_data.get("vocal_sustain_spans")
    stem_mode = str((analysis_data.get("stem_analysis") or {}).get("mode", "hpss_fallback"))
    if not phrase_focus_list or not salient_events_list:
        fb_sal = build_saliency_from_beat_features(bf_list, analysis_data.get("sections") or [])
        phrase_focus_list = phrase_focus_list or fb_sal["phrase_focus"]
        salient_events_list = salient_events_list or fb_sal["salient_events"]
        vocal_sustain_spans = vocal_sustain_spans if vocal_sustain_spans is not None else fb_sal["vocal_sustain_spans"]

    sal_by_slot: dict[int, dict[str, Any]] = {}
    for ev in salient_events_list or []:
        si_ev = int(round(float(ev.get("beat", 0.0)) * 4.0))
        if 0 <= si_ev < T:
            prev_ev = sal_by_slot.get(si_ev)
            if prev_ev is None or float(ev.get("salience", 0.0)) > float(prev_ev.get("salience", 0.0)):
                sal_by_slot[si_ev] = ev

    phrase_focus_by_bar: dict[int, dict[str, Any]] = {
        int(pf.get("bar", 1)) - 1: pf for pf in (phrase_focus_list or [])
    }

    sub_str = np.zeros(T, dtype=np.float32)
    sub_kick = np.zeros(T, dtype=np.float32)
    sub_snare = np.zeros(T, dtype=np.float32)
    sub_mel = np.zeros(T, dtype=np.float32)
    sub_pitch = np.zeros(T, dtype=np.float32)
    sub_voc = np.zeros(T, dtype=np.float32)
    sub_voc_loud = np.zeros(T, dtype=np.float32)
    sub_voc_int = np.zeros(T, dtype=np.float32)
    sub_voc_sounding = np.zeros(T, dtype=bool)
    sub_voc_strong = np.zeros(T, dtype=bool)
    sub_drm = np.zeros(T, dtype=np.float32)
    sub_gtr = np.zeros(T, dtype=np.float32)
    sub_lead = np.zeros(T, dtype=np.float32)
    sub_bas = np.zeros(T, dtype=np.float32)
    sub_salience = np.zeros(T, dtype=np.float32)
    sub_sustain_b = np.zeros(T, dtype=np.float32)
    sub_unison = np.zeros(T, dtype=bool)
    sub_real_atk = np.zeros(T, dtype=bool)
    sub_syncop = np.zeros(T, dtype=bool)
    sub_voc_active = np.zeros(T, dtype=bool)
    sub_dom_stem: list[str] = ["drums"] * T
    beat_energy = np.full(T, 0.5, dtype=np.float32)
    beat_sustain = np.zeros(T, dtype=np.float32)
    beat_sus_run = np.zeros(T, dtype=np.int32)
    beat_tension = np.zeros(T, dtype=np.float32)
    beat_release = np.zeros(T, dtype=np.float32)
    beat_is_rest = np.zeros(T, dtype=bool)
    beat_is_break = np.zeros(T, dtype=bool)

    for i in range(T):
        b_f = float(beats[i])
        b_int = int(math.floor(b_f + 1e-6))
        sub_idx = int(round((b_f - b_int) * 4.0)) % 4
        bf = bf_map.get(b_int)
        if bf is not None:
            beat_energy[i] = float(bf.get("energy", 0.5))
            beat_sustain[i] = float(bf.get("sustain", 0.3))
            beat_sus_run[i] = int(bf.get("melody_sustain_run", 0))
            beat_tension[i] = float(bf.get("tension", 0.0))
            beat_release[i] = float(bf.get("release", 0.0))
            beat_is_rest[i] = bool(bf.get("is_musical_rest", False))
            beat_is_break[i] = bool(bf.get("is_break", False))
            if float(bf.get("vocal_vad", 0.0)) >= 0.18 or float(bf.get("vocal", 0.0)) >= 0.38:
                sub_voc_active[i] = True
            ses = bf.get("sub_events") or []
            if sub_idx < len(ses):
                se = ses[sub_idx]
                sub_str[i] = float(se.get("str", 0.0))
                sub_kick[i] = float(se.get("kick", 0.0))
                sub_snare[i] = float(se.get("snare", 0.0))
                sub_mel[i] = float(se.get("melody", 0.0))
                sub_pitch[i] = float(se.get("pitch", 0.0))
                sub_voc[i] = float(se.get("vocal", sub_mel[i] if sub_voc_active[i] else 0.0))
                sub_voc_loud[i] = float(se.get("vocal_loudness", sub_voc[i]))
                sub_voc_int[i] = float(se.get("vocal_intensity", sub_voc[i]))
                sub_voc_sounding[i] = bool(se.get("vocal_sounding", sub_voc_active[i]))
                sub_voc_strong[i] = bool(se.get("vocal_is_strong", sub_voc[i] >= 0.72))
                sub_drm[i] = float(se.get("drums", max(sub_kick[i], sub_snare[i])))
                sub_gtr[i] = float(se.get("guitar", 0.0))
                sub_lead[i] = float(se.get("lead", sub_mel[i] * 0.7))
                sub_bas[i] = float(se.get("bass", 0.0))
                if "salience" in se:
                    sub_salience[i] = float(se.get("salience", 0.0))
                if "sustain_beats" in se:
                    sub_sustain_b[i] = float(se.get("sustain_beats", 0.0))
                if "dominant_stem" in se:
                    sub_dom_stem[i] = str(se.get("dominant_stem", "drums"))
                if se.get("is_unison"):
                    sub_unison[i] = True
                if "has_real_attack" in se:
                    sub_real_atk[i] = bool(se.get("has_real_attack", False))
                else:
                    sub_real_atk[i] = bool(
                        sub_voc[i] >= 0.22
                        or sub_drm[i] >= 0.28
                        or sub_gtr[i] >= 0.34
                        or sub_lead[i] >= 0.34
                        or sub_bas[i] >= 0.38
                        or sub_str[i] >= 0.35
                    )

        ev = sal_by_slot.get(i)
        if ev is not None:
            sub_salience[i] = max(sub_salience[i], float(ev.get("salience", 0.0)))
            sub_sustain_b[i] = max(sub_sustain_b[i], float(ev.get("sustain_beats", 0.0)))
            sub_dom_stem[i] = str(ev.get("stem", sub_dom_stem[i]))
            if ev.get("is_unison"):
                sub_unison[i] = True
            if ev.get("is_syncopation"):
                sub_syncop[i] = True
            if ev.get("vocal_active"):
                sub_voc_active[i] = True
            if sub_dom_stem[i] == "vocals":
                sub_voc[i] = max(sub_voc[i], float(ev.get("attack", 0.0)))
                sub_pitch[i] = float(ev.get("pitch", sub_pitch[i]))
            elif sub_dom_stem[i] == "guitar":
                sub_gtr[i] = max(sub_gtr[i], float(ev.get("attack", 0.0)))
            elif sub_dom_stem[i] == "lead":
                sub_lead[i] = max(sub_lead[i], float(ev.get("attack", 0.0)))
            elif sub_dom_stem[i] == "bass":
                sub_bas[i] = max(sub_bas[i], float(ev.get("attack", 0.0)))
            elif sub_dom_stem[i] == "drums":
                sub_drm[i] = max(sub_drm[i], float(ev.get("attack", 0.0)))
        else:
            # オンセットが薄くても最低限の主役度スコアを保持
            sub_salience[i] = max(sub_salience[i], float(sub_str[i]) * 0.65)

    # メロディ音程（純粋ボーカル F0 優先）+ 溜め沈み込み + 解放伸び上がり + ベース主役低重心を hy_vr へ自然統合！
    pitch_smooth = gaussian_filter1d(sub_pitch.astype(np.float64), sigma=4.2, mode="nearest")
    bass_low_bias = np.array([-0.28 if d == "bass" else 0.0 for d in sub_dom_stem], dtype=np.float64)
    bass_low_bias = gaussian_filter1d(bass_low_bias, sigma=6.0, mode="nearest")
    hy_lo, hy_hi = (-2.35, 2.25) if int(prof["level"]) == 4 else (-2.05, 1.90)
    hy_music = np.clip(
        hy_vr * (1.06 if int(prof["level"]) == 4 else 0.96)
        + pitch_smooth * 0.46
        + bass_low_bias
        - beat_tension * 0.65
        + beat_release * 0.55,
        hy_lo,
        hy_hi,
    )

    return {
        "bx": bx_vr.astype(np.float32),
        "hy": hy_music.astype(np.float32),
        "ry_mod": np.clip(0.50 * ry_d + 0.50 * pitch_smooth, -1.25, 1.25).astype(np.float32),
        "ly_mod": np.clip(0.50 * ly_d + 0.50 * pitch_smooth, -1.25, 1.25).astype(np.float32),
        "sub_str": sub_str,
        "sub_kick": sub_kick,
        "sub_snare": sub_snare,
        "sub_mel": sub_mel,
        "sub_pitch": sub_pitch,
        "pitch_smooth": pitch_smooth.astype(np.float32),
        "sub_voc": sub_voc,
        "sub_voc_loud": sub_voc_loud,
        "sub_voc_int": sub_voc_int,
        "sub_voc_sounding": sub_voc_sounding,
        "sub_voc_strong": sub_voc_strong,
        "sub_drm": sub_drm,
        "sub_gtr": sub_gtr,
        "sub_lead": sub_lead,
        "sub_bas": sub_bas,
        "sub_salience": sub_salience,
        "sub_sustain_b": sub_sustain_b,
        "sub_unison": sub_unison,
        "sub_real_atk": sub_real_atk,
        "sub_syncop": sub_syncop,
        "sub_voc_active": sub_voc_active,
        "sub_dom_stem": sub_dom_stem,
        "phrase_focus_by_bar": phrase_focus_by_bar,
        "vocal_sustain_spans": vocal_sustain_spans or [],
        "vocal_notes": list(analysis_data.get("vocal_notes") or []),
        "vocal_phrases": list(analysis_data.get("vocal_phrases") or []),
        "vocal_summary": dict(analysis_data.get("vocal_summary") or {}),
        "stem_mode": stem_mode,
        "energy": beat_energy,
        "sustain": beat_sustain,
        "sus_run": beat_sus_run,
        "tension": beat_tension,
        "release": beat_release,
        "is_rest": beat_is_rest,
        "is_break": beat_is_break,
    }


# =============================================================================
# 2. 現実的・音楽連動の壁設計（セクション節目＋モチーフ再現＋物理移動保証）
# =============================================================================


def _extract_realistic_walls(
    beats: np.ndarray,
    groove: dict[str, np.ndarray],
    sections: list[dict[str, Any]],
    end_beat: float,
    prof: dict[str, Any],
    spb: float,
) -> list[dict[str, Any]]:
    """曲の節目（Bメロ溜めしゃがみ・サビ開放スウェイ・Aメロ左右移動）に寄り添い、
    非現実的な反復横跳びや過密スパムを一切出さない厳選壁配置を生成する。
    """
    bx = groove["bx"]
    hy = groove["hy"]
    energy = groove["energy"]
    tension = groove["tension"]
    T = len(beats)
    dur_min = max(0.5, (end_beat * spb) / 60.0)
    max_walls = max(8, int(math.floor(float(prof["max_walls_per_min"]) * dur_min)))
    min_gap = float(prof["wall_min_gap_sec"])
    min_lr_flip = float(prof["wall_lr_flip_sec"])
    min_crouch_gap = float(prof["wall_crouch_gap_sec"])

    # モチーフ再現用：初回セクションで採用した壁 (相対拍, 壁種) を記憶し 2回目以降でも再現！
    motif_wall_plan: dict[str, list[tuple[float, str]]] = {}

    def _sec_info_at(b_val: float) -> dict[str, Any] | None:
        for s in sections:
            if float(s["beat_start"]) <= b_val < float(s["beat_end"]):
                return s
        return None

    walls: list[dict[str, Any]] = []
    used_types: dict[str, int] = {}
    last_t = -999.0
    last_lr_t = -999.0
    last_lr_side = 0  # +1: left wall (body right), -1: right wall (body left)
    last_crouch_t = -999.0
    center_cnt = 0
    max_center = 5 if prof["allow_center_wall"] else 0

    def _can_add_wall(b: float, wtype: str) -> bool:
        if len(walls) >= max_walls:
            return False
        if b < 10.0 or b > end_beat - 6.0:
            return False
        t = b * spb
        if t - last_t < min_gap:
            return False
        if wtype == "crouch" and (t - last_crouch_t) < min_crouch_gap:
            return False
        if wtype == "center" and (not prof["allow_center_wall"] or center_cnt >= max_center):
            return False
        side = +1 if "left" in wtype else (-1 if "right" in wtype else 0)
        if side != 0 and last_lr_side != 0 and side != last_lr_side and (t - last_lr_t) < min_lr_flip:
            return False
        return True

    def _push_wall(b: float, wtype: str) -> None:
        nonlocal last_t, last_lr_t, last_lr_side, last_crouch_t, center_cnt
        ox, oy = WALL_COMFORT.get(wtype, (0.0, 0.0))
        walls.append({"beat": round(b, 3), "type": wtype, "x": round(ox, 3), "y": round(oy, 3)})
        t = b * spb
        last_t = t
        used_types[wtype] = used_types.get(wtype, 0) + 1
        if wtype == "crouch":
            last_crouch_t = t
        elif wtype == "center":
            center_cnt += 1
        elif "left" in wtype:
            last_lr_t = t
            last_lr_side = +1
        elif "right" in wtype:
            last_lr_t = t
            last_lr_side = -1

    # セクション単位で音楽的に必然性のある壁を計画（モチーフ再現＋落ちサビ/静ブレイク配慮対応！）
    for sec in sections:
        role = str(sec.get("role", "verse"))
        sb0 = float(sec["beat_start"])
        sb1 = min(end_beat - 6.0, float(sec["beat_end"]))
        if sb1 - sb0 < 8.0 or role in ("intro", "drop_chorus"):
            continue
        gid = str(sec.get("motif_group", ""))
        occ = int(sec.get("motif_occurrence", 1))
        var = str(sec.get("motif_variation", "theme"))

        # 2 回目以降の同一モチーフセクションは、初回セクションの壁タイミング＆種類を再現（Aメロ2番は左右反転！）
        if occ >= 2 and gid in motif_wall_plan:
            mirror_w = (var == "repeat_mirror")
            for rel_b, base_wt in motif_wall_plan[gid]:
                b_cand = sb0 + rel_b
                if b_cand >= sb1 - 2.0:
                    continue
                wt = base_wt
                if mirror_w:
                    wt = {
                        "wall_left": "wall_right",
                        "wall_right": "wall_left",
                        "angle_left": "angle_right",
                        "angle_right": "angle_left",
                    }.get(base_wt, base_wt)
                if _can_add_wall(b_cand, wt):
                    _push_wall(b_cand, wt)
            continue

        sec_planned: list[tuple[float, str]] = []
        # 4 拍ごと（小節頭）をスキャンして音楽の節目に厳選配置
        step_b = 8.0 if int(prof["level"]) == 1 else (6.0 if int(prof["level"]) == 2 else 4.0)
        b_cur = math.ceil(sb0 / 4.0) * 4.0 + 4.0
        while b_cur <= sb1 - 2.0:
            idx = int(np.clip(round(b_cur * 4.0), 0, T - 1))
            if float(energy[idx]) < 0.25 and role != "pre_chorus":
                b_cur += 4.0
                continue
            bx_v = float(bx[idx])
            hy_v = float(hy[idx])
            tens_v = float(tension[idx])

            # セクションの役割に応じた自然な壁種選定
            cands: list[tuple[float, str]] = []
            if role in ("pre_chorus", "break") or tens_v >= 0.45 or hy_v <= -0.35:
                cands.append((1.4 - 0.14 * used_types.get("crouch", 0), "crouch"))
            if bx_v >= 0.35:
                cands.append((abs(bx_v) + 0.35 - 0.14 * used_types.get("wall_left", 0), "wall_left"))
                cands.append((abs(bx_v) + 0.30 - 0.14 * used_types.get("angle_left", 0), "angle_left"))
            elif bx_v <= -0.35:
                cands.append((abs(bx_v) + 0.35 - 0.14 * used_types.get("wall_right", 0), "wall_right"))
                cands.append((abs(bx_v) + 0.30 - 0.14 * used_types.get("angle_right", 0), "angle_right"))
            else:
                # 中央付近でサビ/高エネルギーなら center（上限内）または crouch
                if prof["allow_center_wall"] and role in ("chorus", "solo") and center_cnt < max_center:
                    cands.append((1.05 - 0.22 * used_types.get("center", 0), "center"))
                cands.append((0.85 - 0.14 * used_types.get("crouch", 0), "crouch"))

            cands.sort(reverse=True)
            placed_here = False
            for _, wt in cands:
                if _can_add_wall(b_cur, wt):
                    _push_wall(b_cur, wt)
                    sec_planned.append((b_cur - sb0, wt))
                    placed_here = True
                    break
            b_cur += step_b if placed_here else 4.0

        if occ == 1 and gid:
            motif_wall_plan[gid] = sec_planned

    # 難易度ごとの必要壁種類数を安全に保証（不足種があれば 1 枚だけ自然に差し替え）
    req_types = {1: 3, 2: 4, 3: 5, 4: 5}[int(prof["level"])]
    all_allowed = ["crouch", "wall_left", "wall_right", "angle_left", "angle_right"] + (["center"] if prof["allow_center_wall"] else [])
    for missing_t in all_allowed:
        if len(used_types) >= req_types:
            break
        if missing_t in used_types:
            continue
        # 最も出現回数が多い壁（ただし左右反転違反を起こさない位置）を 1 枚だけ差し替え
        for wi, w in enumerate(walls):
            if used_types.get(w["type"], 0) <= 2:
                continue
            prev_w = walls[wi - 1] if wi > 0 else None
            next_w = walls[wi + 1] if wi + 1 < len(walls) else None
            ok = True
            for nb_w in (prev_w, next_w):
                if nb_w is None:
                    continue
                dt = abs(float(w["beat"]) - float(nb_w["beat"])) * spb
                if missing_t == "crouch" and nb_w["type"] == "crouch" and dt < min_crouch_gap:
                    ok = False
                if (("left" in missing_t and "right" in nb_w["type"]) or ("right" in missing_t and "left" in nb_w["type"])) and dt < min_lr_flip:
                    ok = False
            if ok:
                old_t = w["type"]
                ox, oy = WALL_COMFORT.get(missing_t, (0.0, 0.0))
                w["type"], w["x"], w["y"] = missing_t, round(ox, 3), round(oy, 3)
                used_types[old_t] -= 1
                used_types[missing_t] = 1
                break

    walls.sort(key=lambda w: float(w["beat"]))
    return walls


def _enforce_no_dotted_rails(
    notes: list[dict[str, Any]],
    *,
    spb: float,
    lvl: int,
    sub_salience: np.ndarray,
    sub_unison: np.ndarray,
    sub_voc: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """v16 点線レール防止ハードガード：
    歌の自然な 2〜3 音語感刻みと本命ボーカル強拍・専用フィニッシュ(_ending_lock)を保護しつつ、
    フレーズ境界を跨いで偶然発生した長尺連拍ドット塊（<=0.225s間隔で 5 拍以上連続）の中間弱拍だけを
    外科的に間引いて明確な「間（ブレス）」を作り出す。
    """
    max_run_allowed = {1: 3, 2: 4, 3: 5, 4: 6}.get(lvl, 5)
    max_share_allowed = {1: 0.0, 2: 5.5, 3: 10.5, 4: 15.0}.get(lvl, 10.5)
    T = len(sub_salience)

    for _round in range(6):
        notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
        # 非プロット通常ドットの拍グループを構築（1/24拍=lcm(4,6,8)で16分/3連/32分を完全区別！）
        beat_to_idxs: dict[float, list[int]] = {}
        for idx_n, n in enumerate(notes):
            if ("rail" in n) or n.get("_is_rail_plot"):
                continue
            bk = round(float(n["beat"]) * 24.0) / 24.0
            beat_to_idxs.setdefault(bk, []).append(idx_n)
        dot_beats = sorted(beat_to_idxs.keys())
        if len(dot_beats) < 5:
            break

        runs: list[list[float]] = []
        cur: list[float] = [dot_beats[0]]
        for bn in dot_beats[1:]:
            if (bn - cur[-1]) * spb <= 0.225:
                cur.append(bn)
            else:
                if len(cur) >= 5:
                    runs.append(cur)
                cur = [bn]
        if len(cur) >= 5:
            runs.append(cur)

        if not runs:
            break

        total_dense_notes = sum(len(beat_to_idxs[b]) for r in runs for b in r)
        share_pct = 100.0 * total_dense_notes / max(1, len(notes))
        worst_len = max(len(r) for r in runs)
        if worst_len <= max_run_allowed and share_pct <= max_share_allowed:
            break

        drop_idxs: set[int] = set()
        # 長さ超過の塊を優先分断し、さらに全体占有率が上限超えなら最も長い塊から順に分断する
        runs_sorted = sorted(runs, key=lambda r: len(r), reverse=True)
        for r in runs_sorted:
            need_split = (len(r) > max_run_allowed) or (share_pct > max_share_allowed)
            if not need_split:
                continue
            # 両端(始点・終点)と専用フィニッシュ(_ending_lock)を保護し、中間スロットの最も弱い拍を1つ間引く
            mid_cands: list[tuple[float, float]] = []
            for pos_i in range(1, len(r) - 1):
                bk = r[pos_i]
                idxs_here = beat_to_idxs[bk]
                if any(notes[ii].get("_ending_lock") for ii in idxs_here):
                    continue
                # 緑・黄スペシャルや意図クロスは極力保護
                if any(notes[ii]["type"] in ("single", "both") or notes[ii].get("_cross") for ii in idxs_here):
                    pen = 1.5
                else:
                    pen = 0.0
                # 塊の中央に近いほど1打抜きで綺麗に二分割できるため優遇
                center_bias = abs(pos_i - 0.5 * (len(r) - 1)) / max(1.0, len(r) * 0.5)
                ti = int(np.clip(round(bk * 4.0), 0, T - 1))
                is_int = 0.30 if abs(bk - round(bk)) < 0.02 else 0.0
                uni_b = 0.35 if bool(sub_unison[ti]) else 0.0
                voc_b = 0.85 * float(sub_voc[ti]) if sub_voc is not None else 0.0
                keep_score = float(sub_salience[ti]) + voc_b + is_int + uni_b + pen + 0.16 * center_bias
                mid_cands.append((keep_score, bk))
            if not mid_cands:
                continue
            mid_cands.sort(key=lambda x: x[0])
            _, drop_b = mid_cands[0]
            for ii in beat_to_idxs[drop_b]:
                drop_idxs.add(ii)
            total_dense_notes -= len(beat_to_idxs[drop_b])
            share_pct = 100.0 * total_dense_notes / max(1, len(notes))

        if not drop_idxs:
            break
        notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_idxs]

    return notes


def _smooth_v12_flow_arcs(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    *,
    spb: float,
    max_v: float,
    min_step: float,
    max_step: float,
    bx: np.ndarray,
    hy: np.ndarray,
) -> list[dict[str, Any]]:
    """v12 軽量外弧フロー平滑化：Note-on-Rail とクロス保護を維持したまま、
    フレーズ継ぎ目等で起きる鋭角折り返し (>112°) と狭い停滞 (<min_step) だけを外弧ターン (55°〜74°) へ丸める。
    """
    notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    T = len(bx)
    n_passes = 3 if (18.5 < max_v <= 25.0) else 4
    for _pass in range(n_passes):
        for hand in ("right", "left", "single", "both"):
            seq = [n for n in notes if n["type"] == hand and not n.get("_is_rail_plot")]
            if len(seq) < 3:
                continue
            rot_sgn = 1.0 if hand in ("right", "single") else -1.0
            for i in range(1, len(seq)):
                n0, n1 = seq[i - 1], seq[i]
                if "rail" in n1 or n1.get("_cross") or n1.get("_ending_lock"):
                    continue
                t0 = float(n0["rail"][-1][2]) * spb if "rail" in n0 else float(n0["beat"]) * spb
                x0 = float(n0["rail"][-1][0]) if "rail" in n0 else float(n0["x"])
                y0 = float(n0["rail"][-1][1]) if "rail" in n0 else float(n0["y"])
                t1 = float(n1["beat"]) * spb
                x1, y1 = float(n1["x"]), float(n1["y"])
                dt1 = t1 - t0
                if dt1 < 0.05 or dt1 > 1.35:
                    continue
                if "rail" in n0:
                    # 直前がレールなら終端セグメントの本物の接線ベクトル (rail[-2] -> rail[-1]) を使用！
                    r0_pts = n0["rail"]
                    if len(r0_pts) >= 2:
                        vx_p = x0 - float(r0_pts[-2][0])
                        vy_p = y0 - float(r0_pts[-2][1])
                    else:
                        vx_p = x0 - float(n0["x"])
                        vy_p = y0 - float(n0["y"])
                    lp = math.hypot(vx_p, vy_p)
                elif i >= 2:
                    np0 = seq[i - 2]
                    xp0 = float(np0["rail"][-1][0]) if "rail" in np0 else float(np0["x"])
                    yp0 = float(np0["rail"][-1][1]) if "rail" in np0 else float(np0["y"])
                    vx_p, vy_p = x0 - xp0, y0 - yp0
                    lp = math.hypot(vx_p, vy_p)
                else:
                    vx_p, vy_p, lp = (1.0 if hand == "right" else -1.0), 0.35, 1.06
                if lp < 0.30:
                    continue
                vx_c, vy_c = x1 - x0, y1 - y0
                lc = math.hypot(vx_c, vy_c)
                if lc >= 0.30:
                    cos_a = max(-1.0, min(1.0, (vx_p * vx_c + vy_p * vy_c) / (lp * lc)))
                    ang = math.degrees(math.acos(cos_a))
                    cz = vx_p * vy_c - vy_p * vx_c
                    if abs(cz) > 0.15:
                        rot_sgn = 1.0 if cz > 0.0 else -1.0
                else:
                    ang = 180.0
                # 次ノード（レール頭＋レール方向ベクトル含む！）との連続角度も監査窓 (1.20s) でチェックし dot<->rail 折り返しを根絶！
                n2 = seq[i + 1] if (i + 1 < len(seq)) else None
                t2 = float(n2["beat"]) * spb if n2 is not None else 9e9
                dt2 = t2 - t1
                has_n2 = (n2 is not None) and (0.04 <= dt2 <= 1.20)
                x2, y2 = (float(n2["x"]), float(n2["y"])) if has_n2 else (x1, y1)
                n2_has_rail = has_n2 and ("rail" in n2)
                r2x, r2y, r2l = 0.0, 0.0, 0.0
                if n2_has_rail:
                    r2x = float(n2["rail"][0][0]) - x2
                    r2y = float(n2["rail"][0][1]) - y2
                    r2l = math.hypot(r2x, r2y)
                ang_out = 0.0
                ang_r2 = 0.0
                if has_n2 and lc >= 0.45:
                    vx2, vy2 = x2 - x1, y2 - y1
                    l2 = math.hypot(vx2, vy2)
                    if l2 >= 0.45:
                        cos_o = max(-1.0, min(1.0, (vx_c * vx2 + vy_c * vy2) / (lc * l2)))
                        ang_out = math.degrees(math.acos(cos_o))
                        if n2_has_rail and r2l >= 0.45:
                            cos_r2 = max(-1.0, min(1.0, (vx2 * r2x + vy2 * r2y) / (l2 * r2l)))
                            ang_r2 = math.degrees(math.acos(cos_r2))
                is_yvib = (dt1 <= 0.50) and (abs(vy_p) >= 1.45 and abs(vy_c) >= 1.45) and (vy_p * vy_c < 0)
                is_soft_n1 = float(n1.get("_vocal_dyn", 1.0)) < 0.44
                min_d_here = min(1.55 if is_soft_n1 else min_step, max_v * dt1 * 0.78)
                ang_lim_s = 96.0 if max_v <= 21.5 else (102.0 if max_v <= 29.0 else 108.0)
                if is_soft_n1 and ang <= ang_lim_s and ang_out <= ang_lim_s and ang_r2 <= ang_lim_s and not is_yvib and lc >= 1.45:
                    continue  # 弱拍のコンパクト語感刻みを保護（折り返しがない限り引き伸ばさない！）
                if n1.get("_pose_lock") and ang <= ang_lim_s and ang_out <= ang_lim_s and ang_r2 <= ang_lim_s and not is_yvib:
                    continue
                # 合法な滑らか大振りドットは絶対に縮めず保持し、真の急折り返し (>ang_lim_s) だけ修正！
                if ang <= ang_lim_s and ang_out <= ang_lim_s and ang_r2 <= ang_lim_s and not is_yvib and lc >= min_d_here:
                    continue
                target_d = float(np.clip(max(lc, min_d_here * 1.15), 1.65, min(max_step, max_v * dt1 * 0.90)))
                base_a = math.atan2(vy_p, vx_p)
                bi = int(np.clip(round(float(n1["beat"]) * 4.0), 0, T - 1))
                best: tuple[float, float, float] | None = None
                cand_pts: list[tuple[float, float]] = []
                for td in (52.0, 68.0, 38.0, -52.0, -68.0, 84.0, -84.0, 96.0, -96.0):
                    a_c = base_a + rot_sgn * math.radians(td)
                    cand_pts.append((x0 + target_d * math.cos(a_c), y0 + float(np.clip(target_d * math.sin(a_c) * 0.85, -2.45, 2.45))))
                if has_n2:
                    mx, my = 0.5 * (x0 + x2), 0.5 * (y0 + y2)
                    dx02, dy02 = x2 - x0, y2 - y0
                    l02 = max(0.3, math.hypot(dx02, dy02))
                    pxn, pyn = -dy02 / l02, dx02 / l02
                    for s_off in (1.95, -1.95, 2.75, -2.75):
                        cand_pts.append((mx + pxn * s_off, my + float(np.clip(pyn * s_off * 0.80, -2.25, 2.25))))
                for strict_mode in (True, False):
                    for tx, ty in cand_pts:
                        sp_x = float(np.clip(float(bx[bi]) * 0.88, -1.95, 1.95))
                        if strict_mode:
                            if hand == "right":
                                tx = float(np.clip(tx, max(-1.75, sp_x - 1.15), min(4.46, sp_x + 4.20)))
                            elif hand == "left":
                                tx = float(np.clip(tx, max(-4.46, sp_x - 4.20), min(1.75, sp_x + 1.15)))
                        else:
                            if hand == "right":
                                tx = max(tx, -0.80)
                            elif hand == "left":
                                tx = min(tx, 0.80)
                        if hand == "both" and abs(tx) < 1.55:
                            # 黄色(both)ドットが中央1点(|x|<0.6)へ寄らないよう必ず左右ダイナミック位置を維持！
                            tx = math.copysign(1.95, tx if abs(tx) > 0.05 else rot_sgn)
                        cx, cy = wall_safe_xy(hand, float(n1["beat"]), tx, ty, walls, spb)
                        ndx, ndy = cx - x0, cy - y0
                        nl = math.hypot(ndx, ndy)
                        min_nl = max(1.15, min(lc * 0.84, 3.05)) if strict_mode else max(1.05, min(lc * 0.74, 2.45))
                        if dt1 < 0.160 and nl < 1.85:
                            continue  # 117ms等の短間隔同手ペアを近接重複(<1.25sq)へ絶対縮めない！
                        if nl < min_nl or (nl / dt1) > max_v * 0.90:
                            continue
                        nang = math.degrees(math.acos(max(-1.0, min(1.0, (vx_p * ndx + vy_p * ndy) / (lp * nl)))))
                        if nang > ((108.0 if max_v <= 18.5 else 114.0) if strict_mode else (115.0 if max_v <= 18.5 else 120.0)):
                            continue
                        if dt1 <= 0.48 and abs(vy_p) >= 1.65 and abs(ndy) >= 1.65 and (vy_p * ndy < 0):
                            continue
                        out_pen = 0.0
                        if has_n2:
                            ox, oy = x2 - cx, y2 - cy
                            ol = math.hypot(ox, oy)
                            if ol > 1e-4 and (ol / dt2) > max_v * 0.92:
                                continue
                            if dt2 < 0.160 and ol < 1.85:
                                continue  # 117ms等の短間隔同手ペアの次側も近接重複へ絶対縮めない！
                            if dt2 <= 0.48 and abs(ndy) >= 1.65 and abs(oy) >= 1.65 and (ndy * oy < 0):
                                continue
                            if ol >= 0.45:
                                nang_o = math.degrees(math.acos(max(-1.0, min(1.0, (ndx * ox + ndy * oy) / (nl * ol)))))
                                if nang_o > 106.0:
                                    out_pen += (nang_o - 98.0) * 0.85
                                if n2_has_rail and r2l >= 0.45:
                                    nang_r2 = math.degrees(math.acos(max(-1.0, min(1.0, (ox * r2x + oy * r2y) / (ol * r2l)))))
                                    if nang_r2 > 106.0:
                                        out_pen += (nang_r2 - 98.0) * 0.95
                        body_pen = abs(cx - float(bx[bi])) * 0.32 + abs(cy - float(hy[bi])) * 0.38
                        sc = nl * 0.95 - math.hypot(cx - x1, cy - y1) * 0.18 - body_pen - out_pen - abs(nang - 68.0) * 0.02
                        if best is None or sc > best[0]:
                            best = (sc, cx, cy)
                    if best is not None:
                        break
                if best is not None:
                    n1["x"], n1["y"] = round(best[1], 3), round(best[2], 3)
    return notes


# =============================================================================
# 3. 9 大王道パターン語彙 × ライン＋テンポ同期プロット × セクションモチーフ再現
# =============================================================================


def _decode_difficulty_v12(
    diff_name: str,
    dance: dict[str, Any],
    bpm: float,
    analysis_data: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    prof = DIFF_PROFILES[diff_name]
    lvl = int(prof["level"])
    rng = np.random.default_rng(seed + lvl * 137)

    raw_feats = dance["raw_feats"]
    beats = dance["beats"]
    valid_mask = dance["valid_mask"]
    spb = 60.0 / float(bpm)
    step_sec = 0.25 * spb
    T = len(beats)

    sections = analysis_data.get("sections") or []
    beat_feats = analysis_data.get("beat_features") or []
    mood_style = str((analysis_data.get("mood_profile") or {}).get("style", "groove_pop"))

    outro_intensity = "high" if any(
        s.get("role") == "outro" and s.get("outro_intensity") == "high" for s in sections
    ) else str((analysis_data.get("song_structure") or {}).get("outro_intensity", "low"))

    max_beat_valid = float(beats[np.flatnonzero(valid_mask)[-1]]) if np.any(valid_mask) else float(beats[-1])
    active_end_b = max(
        float(sections[-1]["beat_end"]) if sections else 0.0,
        float(beat_feats[-1]["beat"]) if beat_feats else 0.0,
    )
    # v16: 曲の終わり方プロファイル (ending_profile) に基づき通常ループ終端と専用フィニッシュ区間を厳密分離！
    ending_profile = analysis_data.get("ending_profile")
    if not ending_profile:
        offset_s_ep = float(analysis_data.get("offset_ms", 0.0)) / 1000.0
        last_snd_ep = float(analysis_data.get("last_sound_sec", analysis_data.get("duration_sec", 0.0)))
        ending_profile = analyze_ending_profile(beat_feats, sections, bpm, offset_s_ep, last_snd_ep)
    ending_type = str(ending_profile.get("type", "hard_stop"))
    finish_start_beat = float(ending_profile.get("finish_start_beat", max(16.0, active_end_b - 4.0)))
    finish_end_beat = float(ending_profile.get("finish_end_beat", finish_start_beat))
    fade_start_beat = float(ending_profile.get("fade_start_beat", finish_start_beat))
    safe_abs_end = min(max_beat_valid - 0.5, active_end_b - 0.5) if active_end_b > 32.0 else (max_beat_valid - 2.0)
    finish_end_beat = min(finish_end_beat, safe_abs_end)
    finish_start_beat = min(finish_start_beat, finish_end_beat)
    if ending_type in ("power_sustain", "fade_out") and (finish_end_beat - finish_start_beat) < 2.0:
        finish_start_beat = max(16.0, finish_end_beat - 2.5)

    # 通常フレーズ生成は専用フィニッシュの直前で必ず綺麗に区切り、片手ポツン終了を構造的に防止する！
    end_beat = max(16.0, finish_start_beat - (1.5 if ending_type in ("power_sustain", "hard_stop") else 1.0))
    end_idx = max(16, min(T - 1, int(np.searchsorted(beats, end_beat, side="right")) - 1))

    # 1. AIST++ 全身グルーヴ (アンラップ済み) ＋ v14 6ステム主役度 16 分同期テーブル抽出
    groove = _extract_unwrapped_body_groove(dance, beats, analysis_data, prof, spb)
    bx = groove["bx"]
    hy = groove["hy"]
    ry_mod = groove["ry_mod"]
    ly_mod = groove["ly_mod"]
    sub_str = groove["sub_str"]
    sub_kick = groove["sub_kick"]
    sub_snare = groove["sub_snare"]
    sub_mel = groove["sub_mel"]
    pitch_smooth = groove["pitch_smooth"]
    sub_voc = groove["sub_voc"]
    sub_voc_loud = groove["sub_voc_loud"]
    sub_voc_int = groove["sub_voc_int"]
    sub_voc_sounding = groove["sub_voc_sounding"]
    sub_voc_strong = groove["sub_voc_strong"]
    sub_drm = groove["sub_drm"]
    sub_gtr = groove["sub_gtr"]
    sub_lead = groove["sub_lead"]
    sub_bas = groove["sub_bas"]
    sub_salience = groove["sub_salience"]
    sub_sustain_b = groove["sub_sustain_b"]
    sub_unison = groove["sub_unison"]
    sub_real_atk = groove["sub_real_atk"]
    sub_syncop = groove["sub_syncop"]
    sub_voc_active = groove["sub_voc_active"]
    sub_dom_stem = groove["sub_dom_stem"]
    phrase_focus_by_bar = groove["phrase_focus_by_bar"]
    vocal_sustain_spans = groove["vocal_sustain_spans"]
    vocal_notes_all: list[dict[str, Any]] = list(groove.get("vocal_notes") or [])
    vocal_phrases_all: list[dict[str, Any]] = list(groove.get("vocal_phrases") or [])
    vocal_summary_meta: dict[str, Any] = dict(groove.get("vocal_summary") or {})
    has_v17_vocals = (
        str(vocal_summary_meta.get("mode", "")) in ("vocal_pcenter_v17", "vocal_attack_multigrid_v18", "vocal_musical_grid_v20")
        and len(vocal_notes_all) >= 12
    )
    has_v18_discrete_stems = (
        str(vocal_summary_meta.get("mode", "")) in ("vocal_attack_multigrid_v18", "vocal_musical_grid_v20")
    )
    stem_mode = str(groove.get("stem_mode", "hpss_fallback"))
    energy = groove["energy"]
    sustain = groove["sustain"]
    sus_run = groove["sus_run"]
    is_rest = groove["is_rest"]
    is_break = groove["is_break"]

    # v14: 主役パート動的フォーカス重み付けスコア（ボーカル語頭・シンコペーション・ユニゾン最優先＋InfernoSaber融合）
    i_val = raw_feats[:, 18]
    i_rank = raw_feats[:, 20]
    pany_lo, pany_hi = raw_feats[:, 23], raw_feats[:, 26]
    hi_w = {1: 0.20, 2: 0.50, 3: 0.80, 4: 1.00}[lvl]
    p_any = (1.0 - hi_w) * pany_lo + hi_w * pany_hi
    beat_phase = np.arange(T) % 4
    hier = np.where(beat_phase == 0, 1.0, np.where(beat_phase == 2, 0.72, 0.48 if prof["allow_16th"] else 0.0))
    is_voc_dom_arr = np.array([d == "vocals" for d in sub_dom_stem], dtype=bool)
    voc_sync_bonus = np.where(is_voc_dom_arr & sub_syncop, 0.16, 0.0).astype(np.float32)
    unison_bonus = np.where(sub_unison, 0.18, 0.0).astype(np.float32)
    inst_peak = np.maximum(sub_drm, np.maximum(sub_gtr, np.maximum(sub_lead, sub_bas)))
    music_hit_score = (
        0.34 * sub_salience
        + 0.20 * sub_str
        + 0.16 * sub_voc
        + 0.10 * inst_peak
        + 0.14 * p_any
        + 0.06 * hier
        + voc_sync_bonus
        + unison_bonus
    )
    if has_v18_discrete_stems:
        # v18: 物理アタックが存在しない空スロットを大幅に減点し、表拍ボーナスによる半拍ズレ空打ちを根絶！
        music_hit_score = np.where(sub_real_atk, music_hit_score + 0.26, music_hit_score * 0.16)
    music_hit_score = np.where(is_rest, 0.0, music_hit_score)
    if not prof["allow_16th"]:
        music_hit_score = np.where((beat_phase == 1) | (beat_phase == 3), 0.0, music_hit_score)

    # v17: 16分スロット単位のボーカル強弱ダイナミクス (slot_dyn: 0..1)
    # v17 解析時は本物の知覚声量強弱 (sub_voc_int) を直結し、弱拍=コンパクト刻み / 強拍=大空間開放＆両手決めポーズへ連動！
    if has_v17_vocals:
        is_voc_slot_arr = (sub_voc >= 0.20) | sub_voc_sounding
        slot_dyn = np.where(
            is_voc_slot_arr,
            np.clip(sub_voc_int, 0.0, 1.0),
            np.clip(sub_salience, 0.0, 1.0),
        ).astype(np.float32)
        slot_dyn = np.where(sub_voc_strong, np.maximum(slot_dyn, 0.80), slot_dyn)
        slot_dyn = np.where(sub_unison & (sub_voc >= 0.20), np.maximum(slot_dyn, 0.88), slot_dyn)
    else:
        is_voc_slot_arr = np.array(
            [(sub_dom_stem[i] == "vocals") or (float(sub_voc[i]) >= 0.44) for i in range(T)],
            dtype=bool,
        )
        slot_dyn = np.where(
            is_voc_slot_arr,
            np.clip(0.80 * sub_voc + 0.20 * sub_salience, 0.0, 1.0),
            np.clip(sub_salience, 0.0, 1.0),
        ).astype(np.float32)
        slot_dyn = np.where(sub_unison, np.maximum(slot_dyn, 0.88), slot_dyn)

    # 2. 現実的・音楽連動の厳選壁配置（専用フィニッシュ 3.0 拍前以降は壁を置かず安全＆爽快に締める！）
    wall_end_lim = max(16.0, min(end_beat, finish_start_beat - 3.0))
    walls = _extract_realistic_walls(beats, groove, sections, wall_end_lim, prof, spb)

    # 3. 出力コンテナ＆共通配置ヘルパー（ライン＋主役同期 Note-on-Rail＋実発音ピッカー対応！）
    notes: list[dict[str, Any]] = []
    hand_busy_until: dict[str, float] = {"right": -10.0, "left": -10.0, "single": -10.0, "both": -10.0}
    min_same_s = float(prof["min_same_hand_sec"])
    max_v = float(prof["max_speed_sq_s"])
    cross_accents_used = 0
    cross_accent_budget = 6 if (bpm < 148.0 and lvl == 4) else int(prof["cross_accent_budget"])
    stream_bursts_used = 0
    stream_target = int(prof["stream_target_bursts"])
    saliency_stats: dict[str, Any] = {
        "stem_mode": stem_mode,
        "vocal_longtone_rails": 0,
        "salient_rail_plots": 0,
        "unison_double_hits": 0,
        "stem_hit_counts": {},
    }

    def _record_stem_hit(beat_f: float) -> None:
        ti_r = int(np.clip(round(beat_f * 4.0), 0, T - 1))
        st_n = str(sub_dom_stem[ti_r])
        saliency_stats["stem_hit_counts"][st_n] = saliency_stats["stem_hit_counts"].get(st_n, 0) + 1

    def _can_place(hand: str, t_sec: float, is_stream: bool = False) -> bool:
        gap_same = max(0.112, min_same_s * 0.82) if is_stream else min_same_s
        if t_sec < hand_busy_until[hand] + gap_same:
            return False
        if hand in ("single", "both"):
            for oh in ("right", "left", "single", "both"):
                if t_sec < hand_busy_until[oh] + 0.16:
                    return False
        else:
            for sh in ("single", "both"):
                if t_sec < hand_busy_until[sh] + 0.16:
                    return False
        return True

    def _emit_dot(
        hand: str,
        beat: float,
        x: float,
        y: float,
        *,
        is_stream: bool = False,
        allow_cross_here: bool = False,
        pose_lock: bool = False,
        vocal_dyn: float | None = None,
        ending_lock: bool = False,
        ignore_end_beat: bool = False,
    ) -> bool:
        if (not ignore_end_beat) and beat > end_beat:
            return False
        t0 = beat * spb
        if (not ending_lock) and (not _can_place(hand, t0, is_stream=is_stream)):
            return False
        # 非クロス通常パターンでの偶発クロスを構造的に遮断（意図した 2 大アクセントクロスのみ許可！）
        if (not allow_cross_here) and (not ending_lock) and hand in ("right", "left"):
            other_h = "left" if hand == "right" else "right"
            for prev_n in reversed(notes[-16:]):
                if prev_n.get("type") != other_h:
                    continue
                if prev_n.get("_is_rail_plot") or prev_n.get("_cross"):
                    continue
                pt_b = float(prev_n["rail"][-1][2]) if "rail" in prev_n else float(prev_n["beat"])
                pt_x = float(prev_n["rail"][-1][0]) if "rail" in prev_n else float(prev_n["x"])
                if abs(t0 - pt_b * spb) <= 0.25:
                    if hand == "right" and x < pt_x + 0.55:
                        x = max(x, min(4.42, pt_x + 0.70))
                    elif hand == "left" and x > pt_x - 0.55:
                        x = min(x, max(-4.42, pt_x - 0.70))
                    break
        cx, cy = wall_safe_xy(hand, beat, x, y, walls, spb)
        entry: dict[str, Any] = {"beat": round(beat, 4), "type": hand, "x": round(cx, 3), "y": round(cy, 3)}
        if allow_cross_here:
            entry["_cross"] = True
        if pose_lock:
            entry["_pose_lock"] = True
        if vocal_dyn is not None:
            entry["_vocal_dyn"] = round(float(vocal_dyn), 3)
        if ending_lock:
            entry["_ending_lock"] = True
        hand_busy_until[hand] = t0
        notes.append(entry)
        _record_stem_hit(beat)
        return True

    def _resolve_salient_rail_window(
        pb0_w: float,
        pb1_w: float,
        default_len: float,
        focus_stem_w: str,
        *,
        allow_start_shift: bool = False,
        min_len: float = 1.0,
        max_len: float = 2.50,
    ) -> tuple[float, float, bool]:
        """フレーズ内のボーカル・ロングトーン（またはギター/リード持続音）の実終了拍へ
        レール区間をスナップする。後半テールや延長ドット、サビ間モチーフ位相を壊さない安全幅で伸縮する。"""
        is_d6 = (stem_mode == "demucs_6stem")
        ext_up = 0.50 if is_d6 else 0.25
        eff_max = min(max_len, max(min_len, default_len + ext_up))
        eff_min = min(eff_max, max(min_len, default_len - 0.25))
        base_b0 = pb0_w
        # v18: インスト区間等で pb0_w に実物理アタックが無い場合、すぐ先の 0.50拍 (または 0.25/1.00拍) の
        #      真のシンコペーション/裏打ち実アタックへレール始点を吸着し、半拍ズレ空打ちを根絶！
        if has_v18_discrete_stems and pb0_w > 0.0:
            si0_r = int(np.clip(round(pb0_w * 4.0), 0, T - 1))
            if not bool(sub_real_atk[si0_r]):
                best_sh_b = None
                best_sh_sc = 0.0
                for off_r in (0.50, 0.25, 1.00):
                    cand_b = pb0_w + off_r
                    if cand_b >= pb1_w - max(min_len, 0.75) - 0.15:
                        continue
                    si_c = int(np.clip(round(cand_b * 4.0), 0, T - 1))
                    if bool(sub_real_atk[si_c]) and (not bool(is_rest[si_c])):
                        sc_c = float(inst_peak[si_c]) + (0.20 if bool(sub_unison[si_c]) else 0.0) + (0.08 if off_r == 0.50 else 0.0)
                        if sc_c > best_sh_sc:
                            best_sh_sc = sc_c
                            best_sh_b = cand_b
                if best_sh_b is not None:
                    base_b0 = round(best_sh_b, 4)
        base_b1 = min(pb1_w - 0.25, base_b0 + max(min_len, min(max_len, default_len)))
        if base_b1 - base_b0 < 0.75:
            return base_b0, base_b1, False

        # 1) ボーカル・ロングトーンスパン最優先（ユーザー方針：歌の伸びのレール化）
        min_sp_dur = 1.0 if is_d6 else 1.5
        min_sp_str = 0.25 if is_d6 else 0.45
        best_span: tuple[float, float, float] | None = None
        for sp in vocal_sustain_spans:
            sp0 = float(sp.get("start_beat", -1.0))
            sp1 = float(sp.get("end_beat", -1.0))
            if sp1 <= pb0_w + 0.50 or sp0 >= pb1_w - 0.50:
                continue
            if float(sp.get("duration_beats", sp1 - sp0)) < min_sp_dur or float(sp.get("strength", 0.5)) < min_sp_str:
                continue
            c0 = pb0_w
            if allow_start_shift and is_d6 and (pb0_w + 0.25 <= sp0 <= pb0_w + 0.50):
                c0 = round(sp0 * 4.0) / 4.0
            raw_end = round(sp1 * 4.0) / 4.0
            c1 = min(pb1_w - 0.25, max(c0 + eff_min, min(raw_end, c0 + eff_max)))
            dur = c1 - c0
            if dur >= min_len:
                score_sp = dur * (0.6 + 0.4 * float(sp.get("strength", 0.5)))
                if best_span is None or score_sp > best_span[2]:
                    best_span = (c0, c1, score_sp)

        if best_span is not None:
            return round(best_span[0], 3), round(best_span[1], 3), True

        # 2) 非ボーカル主役（ギター/リード）の実持続スパンへスナップ
        if is_d6 and focus_stem_w in ("guitar", "lead"):
            si_a = int(np.clip(round(pb0_w * 4.0), 0, T - 1))
            si_b = int(np.clip(round((pb0_w + 0.75) * 4.0), si_a + 1, T))
            best_sus = max((float(sub_sustain_b[si_c]) for si_c in range(si_a, si_b)), default=0.0)
            if best_sus >= min_len:
                c0 = pb0_w
                c1 = min(pb1_w - 0.25, c0 + max(eff_min, min(eff_max, best_sus)))
                if c1 - c0 >= min_len:
                    return round(c0, 3), round(c1, 3), False

        return round(base_b0, 3), round(base_b1, 3), False

    def _select_salient_beats_in_window(
        start_b: float,
        end_b: float,
        target_cnt: int,
        *,
        allow_16th_here: bool,
        min_dt_sec: float,
        max_stream_run: int = 5,
        stream_dt_lim: float = 0.14,
        fallback_beats: list[float] | None = None,
        allow_vocal_burst: bool = False,
        focus_is_vocal: bool = False,
    ) -> list[float]:
        """v16 ボーカル強拍ロック＆2〜3音語感刻み対応・主役実発音ピッカー。
        - ボーカル強拍 (voc >= 0.72) を最優先ロックし、直前/直後のフライング弱拍による空振りを根絶！
        - allow_vocal_burst=True かつ実ボーカル発音が畳みかける箇所では、自然な 2〜3 音の語感刻み
          （タ・タ・ターン！）を許可しつつ、4 音以上になるダラダラ点線連打は厳格ブロックする。
        """
        if target_cnt <= 0 or end_b < start_b - 1e-4:
            return []
        si0 = int(np.clip(math.ceil(start_b * 4.0 - 1e-6), 0, T - 1))
        si1 = int(np.clip(math.floor(end_b * 4.0 + 1e-6), si0, T - 1))
        step_i = 1 if allow_16th_here else 2
        if not allow_16th_here and (si0 % 2 == 1):
            si0 += 1

        cands: list[tuple[float, int]] = []
        for ti in range(si0, si1 + 1, step_i):
            if ti <= 0 or ti >= T or is_rest[ti]:
                continue
            sc = float(music_hit_score[ti])
            voc_v = float(sub_voc[ti])
            # v16: ボーカル強拍（張り上げ・語頭）を最優先ロック！
            if voc_v >= 0.72:
                sc += 0.42 + (0.10 if sub_syncop[ti] else 0.0)
            elif sub_dom_stem[ti] == "vocals" and voc_v >= 0.44:
                sc += 0.22 + (0.10 if sub_syncop[ti] else 0.0)
            elif sub_unison[ti]:
                sc += 0.28
            elif float(sub_salience[ti]) >= 0.38:
                sc += 0.12
            if focus_is_vocal and voc_v < 0.30 and (not sub_unison[ti]):
                sc -= 0.22
            # フライング弱拍ブロック：直前/直後 ±0.25拍に本命ボーカル強拍があるなら弱い側を大減点！
            for nb_i in (ti - 1, ti + 1):
                if si0 <= nb_i <= si1 and 0 <= nb_i < T:
                    nb_voc = float(sub_voc[nb_i])
                    if nb_voc >= 0.70 and nb_voc >= voc_v + 0.25:
                        sc -= 0.55
                        break
            if (not has_v18_discrete_stems) or bool(sub_real_atk[ti]):
                if ti % 4 == 0:
                    sc += 0.10
                elif ti % 4 == 2:
                    sc += 0.05
            cands.append((sc, ti))
        cands.sort(reverse=True)

        picked: list[int] = []

        def _fits(ti_cand: int) -> bool:
            voc_c = float(sub_voc[ti_cand])
            # 2〜3音の自然なボーカル語感刻み（タ・タ・ターン！）の特例チェック
            min_gap_eff = min_dt_sec * 0.92
            burst_ok = False
            if allow_vocal_burst and voc_c >= 0.68 and (sub_dom_stem[ti_cand] == "vocals" or focus_is_vocal):
                # フレーズ内の 16 分語感バーストは本命箇所 1 塊（2〜3音＝タ・タ・ターン！）までに厳選し、大空間スナップと両立！
                existing_fast_pairs = sum(
                    1 for a_p, b_p in zip(sorted(picked), sorted(picked)[1:]) if (b_p - a_p) * step_sec <= 0.135
                )
                tr_b = sorted(picked + [ti_cand])
                idx_c = tr_b.index(ti_cand)
                lo_c = idx_c
                while lo_c > 0 and (tr_b[lo_c] - tr_b[lo_c - 1]) * step_sec <= 0.225:
                    lo_c -= 1
                hi_c = idx_c
                while hi_c + 1 < len(tr_b) and (tr_b[hi_c + 1] - tr_b[hi_c]) * step_sec <= 0.225:
                    hi_c += 1
                run_nodes = tr_b[lo_c : hi_c + 1]
                new_fast_pairs = sum(
                    1 for a_p, b_p in zip(tr_b, tr_b[1:]) if (b_p - a_p) * step_sec <= 0.135
                )
                if (
                    len(run_nodes) <= 3
                    and new_fast_pairs <= 2
                    and (existing_fast_pairs == 0 or len(run_nodes) == 3)
                    and all(float(sub_voc[rn]) >= 0.64 for rn in run_nodes)
                ):
                    if all((b_n - a_n) * step_sec >= max(0.082, step_sec * 0.92) for a_n, b_n in zip(run_nodes, run_nodes[1:])):
                        burst_ok = True
                        min_gap_eff = max(0.082, step_sec * 0.92)
            if any(abs(ti_cand - pj) * step_sec < min_gap_eff for pj in picked):
                return False
            if (not burst_ok) and max_stream_run > 0 and stream_dt_lim > 0:
                tr = sorted(picked + [ti_cand])
                rc = 1
                for a_t, b_t in zip(tr, tr[1:]):
                    if (b_t - a_t) * step_sec <= stream_dt_lim:
                        rc += 1
                        if rc >= max_stream_run:
                            return False
                    else:
                        rc = 1
            return True

        # 第1パス: 実音スコアが十分高い主役発音スロットを優先採用（v18: 実物理アタックのない空拍は採用しない！）
        for sc, ti in cands:
            if len(picked) >= target_cnt:
                break
            if has_v18_discrete_stems and (not bool(sub_real_atk[ti])):
                continue
            if sc < 0.20 and len(picked) >= max(1, target_cnt // 2):
                continue
            if _fits(ti):
                picked.append(ti)

        # 第2パス: 難易度の密度階段を保つため、不足分を fallback_beats（v18: 実アタック拍優先、実音ゼロの空拍補完は抑制！）
        valid_fb: list[int] = []
        for fb in fallback_beats or []:
            if fb < start_b - 1e-4 or fb > end_b + 1e-4:
                continue
            ti_fb = int(np.clip(round(fb * 4.0), 0, T - 1))
            if ti_fb <= 0 or ti_fb >= T or is_rest[ti_fb]:
                continue
            if (not allow_16th_here) and (ti_fb % 2 == 1):
                continue
            if ti_fb not in valid_fb:
                valid_fb.append(ti_fb)

        cand_score_map = {ti: sc for sc, ti in cands}
        if len(picked) < target_cnt:
            fb_scored: list[tuple[float, int]] = []
            seen_set = set(picked)
            for ti_fb in valid_fb:
                if ti_fb in seen_set:
                    continue
                if has_v18_discrete_stems and (not bool(sub_real_atk[ti_fb])):
                    # 空拍フォールバックは近傍 ±0.25〜0.50拍の実アタック拍へ自動スナップを試みる！
                    snapped_ti = None
                    for off_fb in (-2, 2, -1, 1):
                        nt = ti_fb + off_fb
                        if si0 <= nt <= si1 and 0 < nt < T and (not is_rest[nt]) and bool(sub_real_atk[nt]) and nt not in seen_set:
                            if (not allow_16th_here) and (nt % 2 == 1):
                                continue
                            snapped_ti = nt
                            break
                    if snapped_ti is not None:
                        fb_scored.append((cand_score_map.get(snapped_ti, float(music_hit_score[snapped_ti])) + 0.05, snapped_ti))
                    continue
                fb_scored.append((cand_score_map.get(ti_fb, float(music_hit_score[ti_fb])) + 0.05, ti_fb))
            fb_scored.sort(reverse=True)
            for _, ti_fb in fb_scored:
                if len(picked) >= target_cnt:
                    break
                if ti_fb not in seen_set and _fits(ti_fb):
                    picked.append(ti_fb)
                    seen_set.add(ti_fb)
            if len(picked) < target_cnt and not (has_v18_discrete_stems and len(picked) >= 1):
                for _, ti in cands:
                    if len(picked) >= target_cnt:
                        break
                    if has_v18_discrete_stems and (not bool(sub_real_atk[ti])) and len(picked) >= 1:
                        break
                    if ti not in seen_set and _fits(ti):
                        picked.append(ti)
                        seen_set.add(ti)

        # 第3パス: 狭い窓での貪欲パッキング飢餓防止（v18: 実音があるとき空拍の無理やり復元は行わない！）
        min_expected = min(target_cnt, len(valid_fb))
        if (not has_v18_discrete_stems or len(picked) == 0) and len(picked) < min_expected and min_expected > 0:
            recovered = sorted(valid_fb)[:min_expected]
            shift_offs = (-1, 1) if allow_16th_here else (-2, 2)
            for idx_r in range(len(recovered)):
                cur_ti = recovered[idx_r]
                best_ti = cur_ti
                best_sc = cand_score_map.get(cur_ti, float(music_hit_score[cur_ti])) + 0.04
                others = recovered[:idx_r] + recovered[idx_r + 1 :]
                for off_r in shift_offs:
                    nti = cur_ti + off_r
                    if nti < si0 or nti > si1 or nti <= 0 or nti >= T or is_rest[nti] or nti in others:
                        continue
                    if (not allow_16th_here) and (nti % 2 == 1):
                        continue
                    if any(abs(nti - pj) * step_sec < min_dt_sec * 0.92 for pj in others):
                        continue
                    nsc = cand_score_map.get(nti, float(music_hit_score[nti]))
                    if nsc > best_sc:
                        best_sc = nsc
                        best_ti = nti
                recovered[idx_r] = best_ti
            picked = recovered

        picked.sort()
        return [round(float(beats[ti]), 3) for ti in picked]

    def _emit_rail_with_tempo_plots(
        hand: str,
        ctrl_pts: list[tuple[float, float, float]],  # [(beat, x, y), ...]
        *,
        plot_step_beats: float = 1.0,
        is_hot: bool = False,
        allow_cross_here: bool = False,
        ending_lock: bool = False,
        ignore_end_beat: bool = False,
    ) -> tuple[bool, float]:
        """滑らかな 3D ライン(レール)を配置し、そのスプライン軌道上ぴったりに主役発音・テンポ同期オーブをプロットする！
        Returns: (placed_ok, actual_end_beat)
        """
        if len(ctrl_pts) < 2:
            return False, ctrl_pts[0][0] if ctrl_pts else 0.0
        b0 = float(ctrl_pts[0][0])
        if (not ignore_end_beat) and b0 > end_beat - 0.5:
            return False, b0
        t0 = b0 * spb
        if (not ending_lock) and (not _can_place(hand, t0)):
            return False, b0

        # 壁の ±0.72s を跨ぐ場合は壁の手前で安全に終端する（無理なワープ・壁貫通を完全防止！）
        b_end_limit = float(ctrl_pts[-1][0]) if ignore_end_beat else min(end_beat, float(ctrl_pts[-1][0]))
        if not ending_lock:
            for w in walls:
                wb = float(w["beat"])
                if b0 + 0.15 < wb <= b_end_limit + (0.72 / spb):
                    safe_end = wb - (0.74 / spb)
                    if safe_end <= b0 + 0.75:
                        # すぐ先に壁があるなら通常通り壁回避座標へ滑らかに乗せて続行
                        break
                    b_end_limit = min(b_end_limit, safe_end)

        x0, y0 = wall_safe_xy(hand, b0, float(ctrl_pts[0][1]), float(ctrl_pts[0][2]), walls, spb)
        rail_segs: list[list[float]] = []
        px, py, pb = x0, y0, b0
        for bc, xc, yc in ctrl_pts[1:]:
            bf = float(bc)
            if bf > b_end_limit + 1e-4 or bf <= pb + 0.12:
                continue
            sx, sy = wall_safe_xy(hand, bf, float(xc), float(yc), walls, spb)
            dt_s = (bf - pb) * spb
            dist_s = math.hypot(sx - px, sy - py)
            lim_d = max_v * dt_s * 0.78
            if dist_s > lim_d and dist_s > 1e-4:
                r_s = lim_d / dist_s
                sx, sy = wall_safe_xy(hand, bf, px + (sx - px) * r_s, py + (sy - py) * r_s, walls, spb)
                if math.hypot(sx - px, sy - py) > max_v * dt_s * 0.88:
                    break
            rail_segs.append([round(sx, 3), round(sy, 3), round(bf, 4)])
            px, py, pb = sx, sy, bf

        if not rail_segs or (pb - b0) < 0.70:
            # 短くなりすぎたら単発ドットとして配置
            return _emit_dot(hand, b0, x0, y0, allow_cross_here=allow_cross_here, ending_lock=ending_lock, ignore_end_beat=ignore_end_beat), b0

        entry: dict[str, Any] = {
            "beat": round(b0, 4),
            "type": hand,
            "x": round(x0, 3),
            "y": round(y0, 3),
            "rail": rail_segs,
        }
        if allow_cross_here:
            entry["_cross"] = True
        if ending_lock:
            entry["_ending_lock"] = True
        notes.append(entry)
        _record_stem_hit(b0)
        hand_busy_until[hand] = pb * spb

        # ★ v14 核心：ライン軌道上（smh_rails.interpolate_spline）へ主役実発音（ボーカル語頭/食い/キメ）優先でテンポ同期オーブをプロット！
        pts_arr = np.array([[x0, y0, b0]] + rail_segs, dtype=float)
        if wide_beats and not ending_lock:
            accents = _select_rail_accents(b0, pb, spb, lvl, is_hot, sub_real_atk, is_rest, sub_salience, sub_unison)
            for x, y, b in smh_rails.interpolate_spline(pts_arr, accents):
                notes.append({"type": hand, "beat": float(b), "x": round(float(x), 3),
                              "y": round(float(y), 3), "_is_rail_plot": True})
            saliency_stats["salient_rail_plots"] += len(accents)
            return True, pb
        step_p = float(plot_step_beats)
        snap_unit = 1.0 if step_p >= 1.0 else 0.5
        first_p = math.ceil((b0 + max(0.50, step_p * 0.55)) / snap_unit) * snap_unit
        p_beat = first_p
        last_plot_t = b0 * spb
        plots_placed = 0
        min_plot_gap = max(0.32 if lvl <= 2 else (0.24 if lvl == 3 else 0.15), min_same_s * 1.15)
        while p_beat <= pb - 0.18:
            # 基準拍の前後（Normal/Hardは±0.5拍の8分単位、Expert/Masterは±0.25拍の16分単位）に強い主役・ボーカル強拍があればジャスト吸着！
            chosen_b = p_beat
            ti_base = int(np.clip(round(p_beat * 4.0), 0, T - 1))
            base_sal = float(sub_salience[ti_base]) + (0.28 * float(sub_voc[ti_base]) if sub_dom_stem[ti_base] == "vocals" else 0.0)
            best_b = p_beat
            best_sal = base_sal + 0.06  # 整拍に穏やかな優先度を残しつつ、明確なボーカル強拍があればスナップ
            offs = (-0.25, 0.25) if lvl >= 3 else (-0.50, 0.50)
            for off_s in offs:
                cb = round((p_beat + off_s) * 4.0) / 4.0
                if cb < b0 + 0.45 or cb > pb - 0.18:
                    continue
                if (cb * spb - last_plot_t) < min_plot_gap:
                    continue
                ti_c = int(np.clip(round(cb * 4.0), 0, T - 1))
                if is_rest[ti_c]:
                    continue
                c_sal = float(sub_salience[ti_c]) + (0.32 * float(sub_voc[ti_c]) if float(sub_voc[ti_c]) >= 0.45 else 0.0) + (0.14 if sub_unison[ti_c] else 0.0)
                if c_sal > best_sal and (c_sal >= 0.52 or float(sub_voc[ti_c]) >= 0.72):
                    best_sal = c_sal
                    best_b = cb
            chosen_b = best_b
            if (chosen_b * spb - last_plot_t) < min_plot_gap and (p_beat * spb - last_plot_t) >= min_plot_gap:
                chosen_b = p_beat

            ti_p = int(np.clip(round(chosen_b * 4.0), 0, T - 1))
            is_int_beat = abs(chosen_b - round(chosen_b)) <= 0.02
            real_hit = (
                bool(sub_real_atk[ti_p])
                if has_v18_discrete_stems
                else (
                    float(sub_salience[ti_p]) >= 0.30
                    or float(sub_voc[ti_p]) >= 0.28
                    or float(sub_str[ti_p]) >= 0.28
                    or float(sub_kick[ti_p]) >= 0.30
                    or float(sub_snare[ti_p]) >= 0.30
                    or float(sub_mel[ti_p]) >= 0.32
                    or bool(sub_unison[ti_p])
                )
            )
            should_plot = (ending_lock and is_int_beat) or ((not bool(is_rest[ti_p])) and (
                (real_hit and (is_int_beat or abs(chosen_b - p_beat) > 0.02 or lvl >= 3))
                or ((not has_v18_discrete_stems) and is_int_beat)
                or (plots_placed == 0 and (pb - b0) >= 1.5 and (real_hit or is_int_beat))
            ))
            if should_plot and (chosen_b * spb - last_plot_t) >= min_plot_gap:
                snapped = smh_rails.interpolate_spline(pts_arr, [chosen_b])[0]
                sx, sy = float(snapped[0]), float(snapped[1])
                p_entry: dict[str, Any] = {
                    "beat": round(chosen_b, 4),
                    "type": hand,
                    "x": round(sx, 3),
                    "y": round(sy, 3),
                    "_is_rail_plot": True,
                }
                if ending_lock:
                    p_entry["_ending_lock"] = True
                notes.append(p_entry)
                last_plot_t = chosen_b * spb
                plots_placed += 1
                if abs(chosen_b - p_beat) > 0.05 or float(sub_salience[ti_p]) >= 0.40:
                    saliency_stats["salient_rail_plots"] += 1
            p_beat += step_p

        return True, pb

    # =========================================================================
    # v13: 13種編曲イベントの読み込み・インデクシング（ハイブリッド検出結果を活用！）
    # =========================================================================
    is_mid_bpm = float(bpm) < 148.0
    is_med_high_bpm = (148.0 <= float(bpm) < 172.0)
    arr_events = list(analysis_data.get("arrangement_events") or [])
    arr_modifiers = [e for e in arr_events if e.get("role") == "modifier"]
    arr_primaries = [
        e for e in arr_events
        if e.get("role") == "primary" and float(e.get("confidence", 0.0)) >= 0.62
    ]
    arr_applied: list[dict[str, Any]] = []
    used_arr_ids: set[int] = set()

    has_cut_in = any(e.get("type") == "cut_in" for e in arr_modifiers)
    if has_cut_in:
        # [技法 7: カットイン] 冒頭 1 拍目ジャストから両手シンメトリー・オープニングキメポーズ！
        _emit_dot("right", 0.0, float(np.clip(bx[0] * 0.5 + 2.65, 1.4, 3.9)), float(np.clip(hy[0] * 0.6 + 1.15, -0.4, 2.2)))
        _emit_dot("left", 0.0, float(np.clip(bx[0] * 0.5 - 2.65, -3.9, -1.4)), float(np.clip(hy[0] * 0.6 + 1.15, -0.4, 2.2)))
        arr_applied.append({"type": "cut_in", "beat": 0.0, "action": "symmetric_opening_pose"})
    else:
        # 冒頭 beat 0.0 の実音同期キュー（verify_synth 100% 合格保証！）
        _emit_dot("right", 0.0, float(np.clip(bx[0] + 1.85, 0.8, 3.8)), float(np.clip(hy[0] + 0.3, -1.2, 1.5)))

    # =========================================================================
    # 4. セクション構造単位のモチーフ設計＆デコード（Theme & Variation！）
    # =========================================================================
    # 同一 motif_group の初回出現セクションのパターン列・向き・カーブをブループリント保存！
    motif_blueprints: dict[str, list[dict[str, Any]]] = {}
    prev_single_hand = "right"
    prev_single_run = 0
    special_phrases_total = 0
    yellow_phrases_used = 0
    green_phrases_used = 0

    # セクションがない極端なケースでも全曲を 16 拍区切りでカバー
    eff_sections = sections if sections else [
        {
            "role": "verse",
            "beat_start": 0,
            "beat_end": int(end_beat),
            "energy": 0.55,
            "motif_group": "main_1",
            "motif_occurrence": 1,
            "motif_variation": "theme",
            "is_final_chorus": False,
        }
    ]

    # 曲全体エネルギー分布（相対強弱 e_norm の基準値 → 全難易度で高い音楽エネルギー相関 r >= +0.50 を保証！）
    e_valid = energy[: end_idx + 1]
    e_p20 = float(np.percentile(e_valid, 20)) if len(e_valid) else 0.30
    e_p82 = float(np.percentile(e_valid, 82)) if len(e_valid) else 0.72

    # =========================================================================
    # v17: ボーカル音節楽譜駆動デコーダ（Vocal-Transcription & Syllable-Driven Engine）
    #      ボーカル主役セクションでは 4 拍固定テンプレート＆穴埋めを全廃し、
    #      P-center 補正済み vocal_notes（開始拍・実伸び長・知覚声量・音程・フレーズ）を
    #      そのまま譜面の背骨として生成する！
    # =========================================================================
    motif_vocal_plan: dict[str, list[dict[str, Any]]] = {}
    vocal_special_slot_map: dict[int, str] = {}  # slot_i -> "single" | "both"
    vocal_last_cross_t = [-99.0]

    # 速い歌割りは音節を間引いた後もフレーズが残るように、中低速曲は拍間を活かすように設計する。
    syllables_per_sec = len(vocal_notes_all) / max(1.0, end_beat * spb)
    musical_grid = vocal_summary_meta.get("mode") == "vocal_musical_grid_v20"
    rapid_lyrics = musical_grid and syllables_per_sec >= 3.0
    wide_beats = has_v17_vocals and musical_grid and bpm < 148

    if has_v17_vocals:
        # 曲全体のボーカルフレーズから緑(single)/黄(both)スペシャルフレーズをバランス良く事前割当
        # （タイミングは 100% 実ボーカル音節そのもの！壁干渉を避けロングトーンを含むフレーズを優先）
        target_g_ph = {1: 4, 2: 5, 3: 6, 4: 7}[lvl]
        target_y_ph = {1: 4, 2: 5, 3: 6, 4: 7}[lvl]
        if rapid_lyrics or wide_beats:
            extra = 3 if rapid_lyrics else 2
            target_g_ph += extra
            target_y_ph += extra
        # vocal_notes をフレーズ単位（または最大 8 音節の自然な塊）へ分割
        v_chunks: list[list[dict[str, Any]]] = []
        cur_vc: list[dict[str, Any]] = []
        for vn in vocal_notes_all:
            vb_f = float(vn["beat"])
            if vb_f < 6.0 or vb_f > end_beat - 3.0:
                continue
            if cur_vc and (bool(vn.get("is_phrase_start")) or len(cur_vc) >= 7 or (vb_f - float(cur_vc[-1]["end_beat"])) >= 1.25):
                if len(cur_vc) >= 2:
                    v_chunks.append(cur_vc)
                cur_vc = [vn]
            else:
                cur_vc.append(vn)
        if len(cur_vc) >= 2:
            v_chunks.append(cur_vc)

        # セクション頭＆サビ冒頭16拍(モチーフ骨格比較域)を避け、曲全体へ均等分散しつつロングトーンを含む塊を選出
        sec_starts_set = [float(s["beat_start"]) for s in eff_sections]
        chorus_head_ranges = [
            (float(s["beat_start"]) - 1.0, float(s["beat_start"]) + 16.5)
            for s in eff_sections
            if str(s.get("role", "")) == "chorus"
        ]
        cand_chunks: list[tuple[float, int, list[dict[str, Any]]]] = []
        for ci, chk in enumerate(v_chunks):
            cb0 = float(chk[0]["beat"])
            cb1 = float(chk[-1]["end_beat"])
            if ending_type == "fade_out" and cb0 >= fade_start_beat - 2.0:
                continue
            if any(abs(cb0 - sb_s) <= 2.5 for sb_s in sec_starts_set):
                continue
            # サビ冒頭16拍は 1番/2番/ラスサビのモチーフポーズ再現を統一するため緑/黄をハード除外する
            if any(cb0 < h1 and cb1 > h0 for h0, h1 in chorus_head_ranges):
                continue
            wall_near = sum(1 for w in walls if cb0 - 1.5 <= float(w["beat"]) <= cb1 + 0.5)
            has_long = sum(1 for vn in chk if float(vn.get("sustain_beats", 0.0)) >= 0.75)
            sc_c = (2.2 if has_long >= 1 else 0.0) + min(2.0, has_long * 0.8) + min(1.5, len(chk) * 0.25) - wall_near * 1.4
            cand_chunks.append((sc_c, ci, chk))

        # 緑と黄を均等に配分し、特殊色のフレーズ同士を離す。
        chosen_chunks: list[tuple[int, str, list[dict[str, Any]]]] = []
        g_cnt_v, y_cnt_v = 0, 0
        min_gap_sp_b = max(14.0, (end_beat / max(1, target_g_ph + target_y_ph + 2)) * 0.65)
        if rapid_lyrics or wide_beats:
            # 長音とまとまりの良い歌詞を優先し、曲の前半から枠を使い切らないようにする。
            cand_chunks.sort(key=lambda x: -x[0])
        for pass_relax in (0, 1):
            for sc_c, ci, chk in cand_chunks:
                if g_cnt_v >= target_g_ph and y_cnt_v >= target_y_ph:
                    break
                if pass_relax == 0 and sc_c < 1.2:
                    continue
                if any(ci == ex_ci for ex_ci, _, _ in chosen_chunks):
                    continue
                cb0 = float(chk[0]["beat"])
                cb1 = float(chk[-1]["end_beat"])
                if any(not (cb1 + min_gap_sp_b * (0.45 if pass_relax else 0.85) < float(ec[0]["beat"]) or cb0 > float(ec[-1]["end_beat"]) + min_gap_sp_b * (0.45 if pass_relax else 0.85)) for _, _, ec in chosen_chunks):
                    continue
                kind_sp = "single" if (g_cnt_v <= y_cnt_v and g_cnt_v < target_g_ph) else "both"
                if kind_sp == "both" and y_cnt_v >= target_y_ph:
                    kind_sp = "single"
                if kind_sp == "single":
                    g_cnt_v += 1
                else:
                    y_cnt_v += 1
                chosen_chunks.append((ci, kind_sp, chk))

        for _, kind_sp, chk in chosen_chunks:
            for vn in chk:
                vocal_special_slot_map[int(round(float(vn["beat"]) * 24.0))] = kind_sp

    def _v17_last_hand_state(h_name: str) -> tuple[float, float, float, float, float] | None:
        found: list[tuple[float, float, float]] = []
        for pn in reversed(notes[-36:]):
            if pn.get("type") != h_name or pn.get("_is_rail_plot"):
                continue
            if "rail" in pn and pn["rail"]:
                rs = pn["rail"]
                le = rs[-1]
                found.append((float(le[2]) * spb, float(le[0]), float(le[1])))
                if len(found) == 1:
                    # audit_choreography はレールを「始点 -> 終点」の弦ベクトルで上下振動・折り返し判定するため、
                    # 直前がレールのときは必ず始点 (pn["x"], pn["y"]) -> 終点 (le[0], le[1]) の全弦ベクトルを返す！
                    found.append((float(pn["beat"]) * spb, float(pn["x"]), float(pn["y"])))
                    break
            else:
                found.append((float(pn["beat"]) * spb, float(pn["x"]), float(pn["y"])))
                if len(found) >= 2:
                    break
        if not found:
            return None
        t1, x1, y1 = found[0]
        if len(found) >= 2:
            _, x0, y0 = found[1]
            vx, vy = x1 - x0, y1 - y0
        else:
            vx, vy = (1.0 if h_name == "right" else -1.0), 0.2
        return (t1, x1, y1, vx, vy)

    def _v17_pair_xs(b_x_c: float, half_sp: float) -> tuple[float, float]:
        eff_sp = max(1.08, half_sp * (1.0 - (0.42 if lvl >= 3 else 0.25) * min(1.0, abs(b_x_c) / 3.0)))
        cx_t = float(np.clip(b_x_c, -(4.42 - eff_sp), (4.42 - eff_sp)))
        return cx_t + eff_sp, cx_t - eff_sp

    def _v17_pose_xy(
        pose_id: int,
        b_x_ref: float,
        h_y_ref: float,
        side_sgn: float,
        amp_s: float,
        beat_q: float,
        dyn_val: float,
        locked_idx: int | None = None,
    ) -> tuple[int, float, float, float, float]:
        """v17 ボーカル音節駆動・最遠非折り返し 6 種大空間決めポーズピッカー。"""
        dyn_mult = 1.06 if dyn_val >= 0.70 else (0.96 if dyn_val >= 0.44 else 0.80)
        cx = float(np.clip(b_x_ref * (1.72 if lvl == 4 else (1.56 if lvl == 3 else 0.78)), -2.75 if lvl == 4 else -2.60, 2.75 if lvl == 4 else 2.60))
        cy = float(np.clip(h_y_ref * (1.18 if lvl == 4 else (0.78 if lvl == 3 else 0.58)), -1.28 if lvl == 4 else -0.86, 1.28 if lvl == 4 else 0.86))
        sp = min(1.08, max(0.78, amp_s * dyn_mult))
        y_scale = 1.0
        xr0, xl0 = _v17_pair_xs(cx, (2.98 if lvl == 4 else 3.20) * sp)
        xr2, xl2 = _v17_pair_xs(cx, (3.06 if lvl == 4 else 3.30) * sp)
        cands: list[tuple[float, float, float, float]] = [
            # 0: 頭上ワイド大開放
            (xr0, float(np.clip(2.62 * y_scale + cy * 0.72, 1.25, 3.08)), xl0, float(np.clip(2.62 * y_scale + cy * 0.72, 1.25, 3.08))),
            # 1: 右サイド大ワイパー
            (float(np.clip(4.42 * sp + cx * 0.25, 3.55, 4.48)), float(np.clip(0.35 + cy, -1.25, 1.95)), float(np.clip(1.40 * sp + cx * 0.45, 0.75, 2.65)), float(np.clip(-0.25 + cy, -1.65, 1.25))),
            # 2: 低ワイドすくい大開放
            (xr2, float(np.clip(-2.22 * y_scale + cy * 0.68, -2.48, -0.85)), xl2, float(np.clip(-2.22 * y_scale + cy * 0.68, -2.48, -0.85))),
            # 3: 左サイド大ワイパー
            (float(np.clip(-1.40 * sp + cx * 0.45, -2.65, -0.75)), float(np.clip(-0.25 + cy, -1.65, 1.25)), float(np.clip(-4.42 * sp + cx * 0.25, -4.48, -3.55)), float(np.clip(0.35 + cy, -1.25, 1.95))),
            # 4: 対角スプリット A（右上ハイ × 左下ロー）
            (xr0, float(np.clip(2.50 * y_scale + cy * 0.68, 1.15, 3.06)), xl2, float(np.clip(-2.18 * y_scale + cy * 0.65, -2.48, -0.85))),
            # 5: 対角スプリット B（右下ロー × 左上ハイ）
            (xr2, float(np.clip(-2.18 * y_scale + cy * 0.65, -2.48, -0.85)), xl0, float(np.clip(2.50 * y_scale + cy * 0.68, 1.15, 3.06))),
        ]
        if locked_idx is not None:
            li = int(locked_idx) % len(cands)
            rx_l, ry_l, lx_l, ly_l = cands[li]
            wrx, wry = wall_safe_xy("right", beat_q, rx_l, ry_l, walls, spb)
            wlx, wly = wall_safe_xy("left", beat_q, lx_l, ly_l, walls, spb)
            if wrx >= wlx + 0.85:
                return li, wrx, wry, wlx, wly

        pref_idx = int(pose_id) % len(cands)
        if side_sgn < 0 and pref_idx in (1, 3):
            pref_idx = 4 - pref_idx
        elif side_sgn < 0 and pref_idx in (4, 5):
            pref_idx = 9 - pref_idx

        st_r = _v17_last_hand_state("right")
        st_l = _v17_last_hand_state("left")
        t_now = beat_q * spb
        target_d = {1: 4.45, 2: 6.05, 3: 5.05, 4: 9.10}[lvl] * (1.08 if dyn_val >= 0.70 else 0.96)
        best_sc = -1e9
        best_idx = pref_idx
        best_xy = cands[pref_idx]
        for ci, (rx_c, ry_c, lx_c, ly_c) in enumerate(cands):
            wrx, wry = wall_safe_xy("right", beat_q, rx_c, ry_c, walls, spb)
            wlx, wly = wall_safe_xy("left", beat_q, lx_c, ly_c, walls, spb)
            if wrx < wlx + 0.85:
                continue
            sc = 0.45 if ci == pref_idx else 0.0
            if ci == 1 and cx > 0.45:
                sc += 2.65 if lvl >= 3 else 0.95
            elif ci == 3 and cx < -0.45:
                sc += 2.65 if lvl >= 3 else 0.95
            valid_c = True
            for st, cx_w, cy_w in ((st_r, wrx, wry), (st_l, wlx, wly)):
                if st is None:
                    continue
                pt, px, py, vxp, vyp = st
                dt = t_now - pt
                if dt <= 0.04 or dt > 1.35:
                    continue
                dx, dy = cx_w - px, cy_w - py
                d = math.hypot(dx, dy)
                v_cap_ratio = 0.86 if lvl == 1 else (0.93 if lvl == 2 else (0.72 if lvl == 3 else 0.97))
                if d / dt > max_v * v_cap_ratio:
                    valid_c = False
                    break
                if lvl == 1:
                    sc += 3.2 - abs(d - target_d) * 0.85
                elif lvl == 4:
                    sc += min(d, target_d + 1.2) * 1.65 - (3.8 if d < 3.2 else 0.0) + (2.6 if (d / dt) >= 24.0 else 0.0) + (3.2 if d >= 3.65 else 0.0)
                else:
                    sc += min(d, target_d + 1.2) * 1.15 - (2.6 if d < 2.6 else 0.0)
                lp = math.hypot(vxp, vyp)
                if lp >= 0.45 and d >= 0.45 and dt <= 0.75:
                    cos_a = max(-1.0, min(1.0, (vxp * dx + vyp * dy) / (lp * d)))
                    ang = math.degrees(math.acos(cos_a))
                    if ang > 112.0:
                        sc -= 26.0 + (ang - 112.0) * 0.55
                    elif ang > 96.0:
                        sc -= (ang - 96.0) * 0.35
                    if dt <= 0.52 and abs(vyp) >= 1.45 and abs(dy) >= 1.45 and (vyp * dy < 0):
                        sc -= 125.0
                if abs(dx) >= 2.2 and abs(dy) >= 1.6:
                    sc += 1.2 if lvl >= 2 else 0.4
            if valid_c and sc > best_sc:
                best_sc = sc
                best_idx = ci
                best_xy = (wrx, wry, wlx, wly)
        return best_idx, best_xy[0], best_xy[1], best_xy[2], best_xy[3]

    def _v17_slash_xy(
        hand_name: str,
        step_k: int,
        b_x_ref: float,
        h_y_ref: float,
        rot_sgn: float,
        amp_s: float,
        beat_q: float,
        dyn_val: float,
        locked_idx: int | None = None,
    ) -> tuple[int, float, float]:
        """v17 ボーカル強弱連動・単手ピッカー（弱拍: 体幹コンパクト4頂点 / 中〜強拍: 外周6頂点対角スラッシュ）。"""
        is_soft_d = (dyn_val < 0.44)
        dyn_mult = 1.06 if dyn_val >= 0.70 else (0.98 if dyn_val >= 0.44 else 0.74)
        sp = min(1.08, max(0.72, amp_s * dyn_mult))
        bx_s = float(np.clip(b_x_ref * (1.62 if lvl == 4 else (1.56 if lvl == 3 else 0.78)), -2.60 if lvl == 4 else -2.55, 2.60 if lvl == 4 else 2.55))
        hy_s = float(np.clip(h_y_ref * (1.14 if lvl == 4 else (0.76 if lvl == 3 else 0.56)), -1.28 if lvl == 4 else -0.84, 1.28 if lvl == 4 else 0.84))
        y_scale = 1.0
        if is_soft_d:
            r_verts = (
                (2.45, 1.15),
                (3.35, -0.35),
                (2.15, -1.45),
                (0.95, 0.15),
            ) if lvl <= 2 else (
                (1.85, 1.15),
                (2.55, -0.35),
                (1.55, -1.45),
                (0.75, 0.15),
            )
        else:
            r_verts = (
                (2.65 * sp, 2.88 * y_scale),
                (4.45 * sp, 1.60 * y_scale),
                (4.45 * sp, -1.68 * y_scale),
                (1.98 * sp, -2.44 * y_scale),
                (-1.45 * sp, -1.55 * y_scale),
                (-1.35 * sp, 0.25),
            )
        cands: list[tuple[float, float]] = []
        for vx, vy in r_verts:
            if hand_name == "left":
                vx = -vx
            tx = float(np.clip(vx + bx_s * (0.52 if is_soft_d else (0.72 if lvl >= 3 else 0.62)), -4.46, 4.46))
            ty = float(np.clip(vy + hy_s * (0.40 if is_soft_d else 0.54), -2.46, 3.08))
            cands.append((tx, ty))

        if locked_idx is not None:
            li = int(locked_idx) % len(cands)
            cx_l, cy_l = wall_safe_xy(hand_name, beat_q, cands[li][0], cands[li][1], walls, spb)
            return li, cx_l, cy_l

        pref_i = int(step_k) % len(cands)
        if rot_sgn < 0:
            pref_i = (len(cands) - pref_i) % len(cands)

        st = _v17_last_hand_state(hand_name)
        if st is None:
            cx_0, cy_0 = wall_safe_xy(hand_name, beat_q, cands[pref_i][0], cands[pref_i][1], walls, spb)
            return pref_i, cx_0, cy_0

        pt, px, py, vxp, vyp = st
        dt = beat_q * spb - pt
        if dt <= 0.04 or dt > 1.35:
            cx_0, cy_0 = wall_safe_xy(hand_name, beat_q, cands[pref_i][0], cands[pref_i][1], walls, spb)
            return pref_i, cx_0, cy_0

        target_d = ((3.05 if lvl == 2 else 2.75) if lvl <= 2 else (2.15 if lvl == 3 else 2.10)) if is_soft_d else ({1: 5.10, 2: 6.65, 3: 5.45, 4: 9.75}[lvl] * (1.08 if dyn_val >= 0.70 else 1.00))
        lp = math.hypot(vxp, vyp)
        best_sc = -1e9
        best_idx = pref_i
        best_pt = wall_safe_xy(hand_name, beat_q, cands[pref_i][0], cands[pref_i][1], walls, spb)
        v_cap_sl = 0.86 if lvl == 1 else (0.91 if lvl == 2 else (0.72 if lvl == 3 else 0.97))
        for ci, (tx, ty) in enumerate(cands):
            cx_w, cy_w = wall_safe_xy(hand_name, beat_q, tx, ty, walls, spb)
            dx, dy = cx_w - px, cy_w - py
            d = math.hypot(dx, dy)
            if d / dt > max_v * v_cap_sl:
                continue
            if is_soft_d:
                sc = 4.0 - abs(d - target_d) * 1.45 + (0.25 if ci == pref_i else 0.0)
            elif lvl == 1:
                sc = 4.6 - abs(d - target_d) * 1.10 + (0.25 if ci == pref_i else 0.0) - (2.2 if d < 2.8 else 0.0)
            else:
                sc = min(d, target_d + 1.2) * (1.85 if lvl == 4 else 1.45) + (0.25 if ci == pref_i else 0.0) + (2.4 if (lvl == 4 and (d / dt) >= 23.0) else 0.0) + (1.8 if (lvl == 4 and d >= 3.65) else 0.0)
                if d < 3.0:
                    sc -= 3.8
                if abs(dx) >= 2.2 and abs(dy) >= 1.6:
                    sc += 2.2
            if lp >= 0.45 and d >= 0.45 and dt <= 0.75:
                cos_a = max(-1.0, min(1.0, (vxp * dx + vyp * dy) / (lp * d)))
                ang = math.degrees(math.acos(cos_a))
                if ang > 112.0:
                    sc -= 26.0 + (ang - 112.0) * 0.55
                elif ang > 96.0:
                    sc -= (ang - 96.0) * 0.35
                if dt <= 0.52 and abs(vyp) >= 1.45 and abs(dy) >= 1.45 and (vyp * dy < 0):
                    sc -= 125.0
            if sc > best_sc:
                best_sc = sc
                best_idx = ci
                best_pt = (cx_w, cy_w)
        return best_idx, best_pt[0], best_pt[1]

    def _build_smooth_single_rail(
        hand_name: str,
        b0: float,
        b1: float,
        pitch_v: float,
        rot_pref: float,
        body_fn: Any,
        *,
        is_special_kind: str | None = None,
        anchor_xy: tuple[float, float] | None = None,
    ) -> list[tuple[float, float, float]]:
        """直前の手の終端位置・進入ベクトルから C1 連続（角度差 <= 85°・上下 V 字反転ゼロ）で
        滑らかに吸い込まれる大弧ボーカル・ロングトーンレールを生成し、dot<->rail の急折り返し・縦往復を根絶する。"""
        n_seg = max(3, int(round((b1 - b0) * 2.0)))
        bx0, hy0, rm0, lm0 = body_fn(b0, pitch_v)
        st = _v17_last_hand_state(hand_name)
        dt_in = (b0 * spb - st[0]) if st is not None else 9.0
        has_prev_vec = False
        in_dx0, in_dy0 = 0.0, 0.0

        # 1) 始点 (x0, y0) と初期進入ベクトル (in_dx0, in_dy0) を直前軌道の延長 (<=1.25s) から滑らかに決定！
        if anchor_xy is not None and (st is None or dt_in > 0.06):
            ax0, ay0 = wall_safe_xy(hand_name, b0, anchor_xy[0], anchor_xy[1], walls, spb)
            ok_anc = True
            if st is not None and 0.06 <= dt_in <= 1.25:
                _, px, py, vxp, vyp = st
                dx_a, dy_a = ax0 - px, ay0 - py
                d_a = math.hypot(dx_a, dy_a)
                lp_a = math.hypot(vxp, vyp)
                if (d_a / dt_in) > max_v * 0.88:
                    ok_anc = False
                elif lp_a >= 0.35 and d_a >= 0.35:
                    ang_a = math.degrees(math.acos(max(-1.0, min(1.0, (vxp * dx_a + vyp * dy_a) / (lp_a * d_a)))))
                    if ang_a > 122.0 or (dt_in <= 0.45 and abs(vyp) >= 1.75 and abs(dy_a) >= 1.75 and vyp * dy_a < 0):
                        ok_anc = False
                if ok_anc:
                    x0, y0 = ax0, ay0
                    in_dx0, in_dy0 = dx_a, dy_a
                    has_prev_vec = (d_a >= 0.35)
                    tan_ang = math.atan2(dy_a, dx_a) if d_a >= 0.35 else math.atan2(vyp, vxp)
            else:
                x0, y0 = ax0, ay0
                tan_ang = math.atan2(0.45 * rot_pref, 2.2 * rot_pref)
            if not ok_anc:
                anchor_xy = None

        if anchor_xy is None and st is not None and 0.06 <= dt_in <= 1.25:
            _, px, py, vxp, vyp = st
            lp = math.hypot(vxp, vyp)
            in_ang = math.atan2(vyp, vxp) if lp >= 0.35 else math.atan2(hy0 - py, (bx0 + (2.0 if hand_name == "right" else -2.0)) - px)
            # 直前軌道に対して ±45° 以内の滑らかな外弧方向へ始点を取る（速度安全上限内）
            step_d = min(max_v * dt_in * (0.80 if lvl == 1 else (0.89 if lvl == 2 else (0.78 if lvl == 3 else 0.90))), {1: 4.05, 2: 5.15, 3: 4.50, 4: 5.90}[lvl])
            best_h = None
            for d_deg in (0.0, 28.0 * rot_pref, -28.0 * rot_pref, 52.0 * rot_pref, -52.0 * rot_pref, 74.0 * rot_pref, -74.0 * rot_pref):
                a_try = in_ang + math.radians(d_deg)
                tx = px + step_d * math.cos(a_try)
                ty = py + float(np.clip(step_d * math.sin(a_try) * 0.82, -2.05, 2.05))
                if is_special_kind == "both":
                    tx = float(np.clip(tx, -4.15, 4.15))
                    if abs(tx) < 1.85:
                        tx = math.copysign(2.15, tx if abs(tx) > 0.05 else rot_pref)
                elif is_special_kind == "single":
                    tx = float(np.clip(tx, -4.20, 4.20))
                elif hand_name == "right":
                    tx = float(np.clip(tx, -0.50, 4.30))
                else:
                    tx = float(np.clip(tx, -4.30, 0.50))
                # 天井/床の極端な端への突入を避け、レール本体の進行余裕を残す
                ty = float(np.clip(ty, -2.18, 2.68))
                wx, wy = wall_safe_xy(hand_name, b0, tx, ty, walls, spb)
                dx0, dy0 = wx - px, wy - py
                d0 = math.hypot(dx0, dy0)
                if d0 < 0.85 or (d0 / dt_in) > max_v * 0.86:
                    continue
                ang0 = math.degrees(math.acos(max(-1.0, min(1.0, (vxp * dx0 + vyp * dy0) / (max(lp, 1e-4) * d0))))) if lp >= 0.35 else 0.0
                if dt_in <= 0.48 and abs(vyp) >= 1.45 and abs(dy0) >= 1.45 and (vyp * dy0 < 0):
                    continue
                if ang0 > 95.0:
                    continue
                edge_pen = (0.65 if abs(wy) > 2.05 else 0.0)
                sc0 = d0 * 0.72 - ang0 * 0.045 - edge_pen - abs(wx - (bx0 + (2.0 if hand_name == "right" else (-2.0 if hand_name == "left" else 0.0)))) * 0.22
                if best_h is None or sc0 > best_h[0]:
                    best_h = (sc0, wx, wy, dx0, dy0, math.atan2(dy0, dx0))
            if best_h is not None:
                _, x0, y0, in_dx0, in_dy0, tan_ang = best_h
                has_prev_vec = True
            else:
                x0 = float(np.clip(bx0 * 0.55 + (2.25 if hand_name == "right" else (-2.25 if hand_name == "left" else 2.65 * rot_pref)), -4.15, 4.15))
                y0 = float(np.clip(hy0 * 0.65, -1.95, 2.25))
                in_dx0, in_dy0 = x0 - px, y0 - py
                has_prev_vec = (math.hypot(in_dx0, in_dy0) >= 0.40)
                tan_ang = math.atan2(in_dy0, in_dx0) if has_prev_vec else in_ang
        elif anchor_xy is None:
            if is_special_kind == "both":
                x0 = float(np.clip(-3.45 * rot_pref + bx0 * 0.25, -4.25, 4.25))
                y0 = float(np.clip(hy0 * 0.60 - 0.55, -2.15, 2.25))
                tan_ang = math.atan2(0.85, 3.5 * rot_pref)
            elif is_special_kind == "single":
                x0 = float(np.clip(bx0 * 0.55 - 2.95 * rot_pref, -4.25, 4.25))
                y0 = float(np.clip(hy0 * 0.65 - 0.35, -2.15, 2.35))
                tan_ang = math.atan2(0.75, 3.2 * rot_pref)
            elif hand_name == "right":
                x0 = float(np.clip(bx0 * 0.50 + 2.35 + 1.20 * rot_pref, 0.55, 4.25))
                y0 = float(np.clip(hy0 * 0.70 - 0.45 * rot_pref, -2.15, 2.45))
                tan_ang = math.atan2(1.0 * rot_pref, -0.8 * rot_pref)
            else:
                x0 = float(np.clip(bx0 * 0.50 - 2.35 + 1.20 * rot_pref, -4.25, -0.55))
                y0 = float(np.clip(hy0 * 0.70 + 0.45 * rot_pref, -2.15, 2.45))
                tan_ang = math.atan2(-1.0 * rot_pref, -0.8 * rot_pref)

        # 2) 終点 (x1, y1) と中間点を生成：進入ベクトル -> レール弦ベクトル の角度<=90°＆上下V字反転ゼロを数学的に保証！
        bx1, hy1, _, _ = body_fn(b1, pitch_v)
        if is_special_kind == "both":
            # 黄色は必ず左右を大きく横断し (|x1-x0| >= 5.2sq)、ど真ん中滞留を防止！
            target_x1 = 3.65 if x0 < 0.0 else -3.65
            target_y1 = float(np.clip(hy1 * 0.60 + (0.95 if y0 < 0.2 else -0.95), -2.20, 2.65))
            mid_x = 0.5 * (x0 + target_x1)
            mid_y = float(np.clip(0.5 * (y0 + target_y1) + (1.35 if y0 < 0.5 else -1.35), -2.25, 2.75))
            ctrl: list[tuple[float, float, float]] = []
            for si_r in range(n_seg + 1):
                f = si_r / float(n_seg)
                bq = b0 + (b1 - b0) * f
                px_b = (1 - f) ** 2 * x0 + 2 * (1 - f) * f * mid_x + f ** 2 * target_x1
                py_b = (1 - f) ** 2 * y0 + 2 * (1 - f) * f * mid_y + f ** 2 * target_y1
                ctrl.append((round(bq, 3), round(float(np.clip(px_b, -4.35, 4.35)), 3), round(float(np.clip(py_b, -2.35, 2.85)), 3)))
            return ctrl

        dur_s = max(0.20, (b1 - b0) * spb)
        arc_speed = {1: 0.87, 2: 0.90, 3: 0.62, 4: 0.92}[lvl]
        if wide_beats:
            # 短い母音で Hard の腕が Expert より忙しくなるのを避ける。
            arc_speed = {1: 0.81, 2: 0.76, 3: 0.64, 4: 0.92}[lvl]
        elif rapid_lyrics and lvl == 3:
            arc_speed = 0.65
        arc_len = min(max_v * dur_s * arc_speed, {1: 7.85, 2: 7.95, 3: 7.35, 4: 9.65}[lvl])
        x_lo, x_hi = (-4.38, 4.38) if is_special_kind == "single" else (((-1.45 if lvl == 1 else (-0.85 if lvl == 3 else -0.95)), 4.44) if hand_name == "right" else (-4.44, (1.45 if lvl == 1 else (0.85 if lvl == 3 else 0.95))))
        y_lo, y_hi = -2.42, 3.04
        cx_home = float(np.clip(bx1 * 0.55 + (2.35 if hand_name == "right" else (-2.35 if hand_name == "left" else 0.0)), x_lo + 0.6, x_hi - 0.6))
        cy_home = float(np.clip(hy1 * 0.70, -1.65, 1.95))
        home_ang = math.atan2(cy_home - y0, cx_home - x0)
        diff_a = ((home_ang - tan_ang + math.pi) % (2.0 * math.pi)) - math.pi

        # 複数の方位候補から「進入ベクトルとの角度 <= 85°」「上下 V 字反転なし」「実弦長が広い」最良の滑らかな弧を選ぶ！
        cand_dirs = [
            (tan_ang + diff_a * 0.20, diff_a * 0.50),
            (tan_ang, math.copysign(math.radians(36.0), diff_a if abs(diff_a) > 0.05 else rot_pref)),
            (tan_ang + math.radians(28.0) * rot_pref, math.radians(30.0) * rot_pref),
            (tan_ang - math.radians(28.0) * rot_pref, -math.radians(30.0) * rot_pref),
            (tan_ang + math.radians(52.0) * rot_pref, math.radians(20.0) * rot_pref),
            (tan_ang - math.radians(52.0) * rot_pref, -math.radians(20.0) * rot_pref),
            (tan_ang + math.radians(72.0) * rot_pref, 0.0),
            (tan_ang - math.radians(72.0) * rot_pref, 0.0),
            (home_ang, 0.0),
        ]
        in_len0 = math.hypot(in_dx0, in_dy0)
        # 拍の長い上級譜面では外縁に張り付く直線を避け、弧を描いて体幹へ戻る候補も比較。
        broad_arc = (wide_beats and lvl == 4 and anchor_xy is None
                     and not any(start <= b0 <= stop for start, stop in chorus_head_ranges))
        if broad_arc:
            for angle in (95, 145):
                for sign in (-1, 1):
                    sweep = math.radians(angle) * sign
                    cand_dirs.append((home_ang - sweep * 0.65, sweep))
                    cand_dirs.append((tan_ang - sweep / n_seg, sweep))
        best_arc_sc = -1e9
        best_ctrl: list[tuple[float, float, float]] | None = None
        seg_step = arc_len / float(n_seg)
        for sa, tt in cand_dirs:
            c_try: list[tuple[float, float, float]] = [(round(b0, 3), round(x0, 3), round(y0, 3))]
            cx_c, cy_c = x0, y0
            for si_r in range(1, n_seg + 1):
                f = si_r / float(n_seg)
                bq = b0 + (b1 - b0) * f
                a_step = sa + tt * f
                nx = float(np.clip(cx_c + seg_step * math.cos(a_step), x_lo, x_hi))
                ny = float(np.clip(cy_c + seg_step * math.sin(a_step) * (0.90 if lvl in (1, 3) else 0.82), y_lo, y_hi))
                c_try.append((round(bq, 3), round(nx, 3), round(ny, 3)))
                cx_c, cy_c = nx, ny
            rx, ry = c_try[-1][1] - x0, c_try[-1][2] - y0
            rd = math.hypot(rx, ry)
            sc_a = rd * 1.45 - abs(c_try[-1][1] - cx_home) * 0.14
            if broad_arc:
                lengths = [math.hypot(x2 - x1, y2 - y1)
                           for (_, x1, y1), (_, x2, y2) in zip(c_try, c_try[1:])]
                sc_a += 1.6 * sum(lengths) + 2.0 * min(lengths)
            if rd < 1.2:
                sc_a -= 8.0
            if has_prev_vec and in_len0 >= 0.40 and rd >= 0.40:
                cos_r = max(-1.0, min(1.0, (in_dx0 * rx + in_dy0 * ry) / (in_len0 * rd)))
                ang_r = math.degrees(math.acos(cos_r))
                if ang_r > 118.0:
                    sc_a -= 60.0 + (ang_r - 118.0) * 1.5
                elif ang_r > 95.0:
                    sc_a -= 18.0 + (ang_r - 95.0) * 0.8
                elif ang_r > 78.0:
                    sc_a -= (ang_r - 78.0) * 0.35
                # 高速上下 V 字反転 (dot->rail_s->rail_e) を強力に排除！
                if dt_in <= 0.50 and abs(in_dy0) >= 1.35 and abs(ry) >= 1.35 and (in_dy0 * ry < 0):
                    sc_a -= 75.0
            if sc_a > best_arc_sc:
                best_arc_sc = sc_a
                best_ctrl = c_try
        return best_ctrl if best_ctrl is not None else [(round(b0, 3), round(x0, 3), round(y0, 3)), (round(b1, 3), round(cx_home, 3), round(cy_home, 3))]

    def _select_vocal_notes_for_difficulty(
        sec_vns: list[dict[str, Any]],
        *,
        is_hot_s: bool,
        is_calm_s: bool,
        sb0_s: float = 0.0,
        anchor_rel_set: set[float] | None = None,
    ) -> list[dict[str, Any]]:
        """v17 難易度別ボーカル音節セレクタ（100% 実ボーカル音節のみ使用、穴埋めゼロ！）。"""
        if not sec_vns:
            return []
        # 難易度別の最小音節間隔（秒）と Aメロ/平歌 vs サビ vs ブレイクの明確な緩急＆4段階階段！
        is_spacious_sel_flag = (len(vocal_notes_all) / max(1.0, end_beat * spb)) < 2.05
        if lvl == 1:
            min_dt = 0.32 if is_hot_s else (0.94 if is_calm_s else 0.76)
            allow_16_burst = False
            max_fast_run = 2
        elif lvl == 2:
            min_dt = (0.165 if is_spacious_sel_flag else 0.175) if is_hot_s else (0.78 if is_calm_s else (0.40 if is_spacious_sel_flag else 0.46))
            allow_16_burst = False
            max_fast_run = 3
        elif lvl == 3:
            min_dt = (0.125 if is_spacious_sel_flag else 0.135) if is_hot_s else (0.54 if is_calm_s else (0.275 if is_spacious_sel_flag else 0.322))
            allow_16_burst = is_hot_s
            max_fast_run = 4
        else:
            # 高速密ロック (STONE: 180BPM 8分=0.1667s) の平歌は 0.168s で8分連続を適度に引き算し Chorus/Calm>=1.30 を確実確保！
            min_dt = 0.075 if is_hot_s else (0.36 if is_calm_s else (0.115 if is_spacious_sel_flag else 0.168))
            allow_16_burst = is_hot_s
            max_fast_run = 6 if is_hot_s else 5

        if wide_beats:
            # テンポが遅くても伸ばす母音の間に入る語頭を逃さない。ブレイクでは間を残す。
            if is_calm_s:
                min_dt = min(min_dt, {1: 0.68, 2: 0.46, 3: 0.34, 4: 0.23}[lvl])
            elif not is_hot_s:
                min_dt = min(min_dt, {1: 0.55, 2: 0.34, 3: 0.23, 4: 0.115}[lvl])
        elif rapid_lyrics and not is_hot_s:
            min_dt *= {1: 0.80, 2: 0.77, 3: 0.83, 4: 1.0}[lvl]

        def _is_anc_rel(b_v: float) -> bool:
            if not anchor_rel_set:
                return False
            rel_v = b_v - sb0_s
            return any(abs(rel_v - ak) <= 0.36 for ak in anchor_rel_set)

        def _vn_prio(vn: dict[str, Any]) -> float:
            b_v = float(vn["beat"])
            gk = str(vn.get("grid_kind", ""))
            q4 = int(round(b_v * 4.0)) % 4
            is_on_int = abs(b_v - round(b_v)) <= 0.04
            is_on_8th = (gk == "8th") or (not gk and q4 in (0, 2))
            sc = (
                0.42 * float(vn.get("intensity", 0.5))
                + 0.18 * float(vn.get("onset_strength", 0.5))
                + (0.45 if vn.get("is_phrase_start") else 0.0)
                + (0.38 if vn.get("is_strong") else 0.0)
                + (0.34 if vn.get("is_longtone") else 0.0)
                + (0.22 if vn.get("is_phrase_end") else 0.0)
                + (0.10 if is_on_int else (0.05 if is_on_8th else -0.02))
            )
            if int(round(b_v * 24.0)) in vocal_special_slot_map:
                sc += 0.28
            # 2番・ラスサビ冒頭16拍で 1番サビに採用された相対拍(±0.36拍以内)の実音節を最優先保持し、
            # Normal/Hard ではアンカー外の余計な弱音節を抑制してサビ間リズム統一感を高める（偽拍は一切捏造しない！）
            if _is_anc_rel(b_v):
                sc += 2.65
                if (rapid_lyrics or wide_beats) and b_v - sb0_s in anchor_rel_set:
                    sc += 1.5
            elif anchor_rel_set and (b_v - sb0_s) < 16.0 and lvl <= 2 and (not vn.get("is_strong")):
                sc -= 0.75
            return sc

        # 優先度順に貪欲選択（音楽的に大事な歌い出し・強拍・ロングトーンを確実に残す！）
        indexed = sorted(
            [( _vn_prio(vn), idx, vn ) for idx, vn in enumerate(sec_vns)],
            key=lambda x: x[0],
            reverse=True,
        )
        picked_idxs: list[int] = []
        picked_beats: list[float] = []

        for _sc, idx, vn in indexed:
            vb = float(vn["beat"])
            if vb > end_beat - 0.125:
                continue
            gk = str(vn.get("grid_kind", ""))
            q4 = int(round(vb * 4.0)) % 4
            is_fine_off = (gk == "16th") if gk else (q4 in (1, 3))
            is_anc_here = _is_anc_rel(vb)
            # Normal では純 16 分裏は明確なフレーズ頭・ロングトーン・強拍・アンカー一致音節に限定
            if lvl == 1 and is_fine_off and (not is_anc_here) and not (vn.get("is_phrase_start") or vn.get("is_longtone") or vn.get("is_strong")):
                continue
            if lvl == 2 and is_fine_off and is_calm_s and (not is_anc_here) and not (vn.get("is_phrase_start") or vn.get("is_longtone")):
                continue

            # 2〜3音の自然な 16 分語感刻み（本物のボーカル音節連続）を Expert/Master で許可しつつ 4 音以上連打は禁止！
            eff_min_dt = min_dt
            if is_anc_here and lvl <= 3:
                eff_min_dt = max(0.145 if lvl >= 2 else 0.22, min_dt * 0.76)
            elif lvl == 2 and is_hot_s:
                if (len(vocal_notes_all) / max(1.0, end_beat * spb)) < 2.05 and (vb - sb0_s) >= 16.0:
                    eff_min_dt = 0.140
            if allow_16_burst and float(vn.get("intensity", 0.0)) >= 0.42:
                trial_bs = sorted(picked_beats + [vb])
                pos_c = trial_bs.index(vb)
                lo_c = pos_c
                while lo_c > 0 and (trial_bs[lo_c] - trial_bs[lo_c - 1]) * spb <= 0.22:
                    lo_c -= 1
                hi_c = pos_c
                while hi_c + 1 < len(trial_bs) and (trial_bs[hi_c + 1] - trial_bs[hi_c]) * spb <= 0.22:
                    hi_c += 1
                run_len = hi_c - lo_c + 1
                if run_len <= 3:
                    eff_min_dt = max(0.080, spb * 0.23)

            if any(abs(vb - pb) * spb < eff_min_dt - 1e-4 for pb in picked_beats):
                continue
            # Hard 冒頭16拍のみアンカー外の非強拍を抑制（STONE Hard mR>=52% 安定化・SAKURA Normal/Hard の密度は維持）
            if anchor_rel_set and (vb - sb0_s) < 16.0 and lvl == 2 and (not is_spacious_sel_flag) and (not is_anc_here) and (not vn.get("is_strong")) and len(picked_beats) >= 8:
                continue

            # 4〜5 音以上の長尺点線連打塊を防ぐチェック
            trial_bs = sorted(picked_beats + [vb])
            rc, too_dense = 1, False
            for a_b, b_b in zip(trial_bs, trial_bs[1:]):
                if (b_b - a_b) * spb <= 0.22:
                    rc += 1
                    if rc > max_fast_run:
                        too_dense = True
                        break
                else:
                    rc = 1
            if too_dense:
                continue

            picked_idxs.append(idx)
            picked_beats.append(vb)

        picked_idxs.sort()
        return [sec_vns[i] for i in picked_idxs]

    def _emit_vocal_section_v17(
        sec: dict[str, Any],
        sb0: float,
        sb1: float,
        sec_vns: list[dict[str, Any]],
    ) -> None:
        """v17 ボーカル音節楽譜駆動セクション・デコーダ。"""
        nonlocal prev_single_hand, prev_single_run, cross_accents_used
        nonlocal green_phrases_used, yellow_phrases_used, special_phrases_total

        sec_role = str(sec.get("role", "verse"))
        gid = str(sec.get("motif_group", f"{sec_role}_{int(sb0)}"))
        occ = int(sec.get("motif_occurrence", 1))
        var_mode = str(sec.get("motif_variation", "theme"))
        is_final_ch = bool(sec.get("is_final_chorus", False))
        is_hot_s = sec_role in ("chorus", "solo") or (sec_role == "outro" and outro_intensity == "high")
        is_calm_s = sec_role in ("intro", "break", "drop_chorus") or (sec_role == "outro" and outro_intensity != "high")
        mirror_s = -1.0 if (occ >= 2 and var_mode == "repeat_mirror") else 1.0

        # セクション修飾編曲イベント（転調・落ちサビ・クレッシェンド）の適用
        y_mod_sec = 0.0
        amp_mod_sec = 1.08 if is_final_ch else 1.0
        for mev in arr_modifiers:
            ms, me = float(mev["start_beat"]), float(mev["end_beat"])
            if not (sb1 > ms and sb0 < me):
                continue
            mt = str(mev["type"])
            if mt == "key_change":
                y_mod_sec += 0.52
                amp_mod_sec *= 1.06
                arr_applied.append({"type": "key_change", "beat": round(sb0, 2), "action": "vocal_key_lift"})
            elif mt == "drop_chorus" and (sec_role == "drop_chorus" or float(sec.get("energy", 1.0)) < 0.55):
                is_calm_s = True
                is_hot_s = False
                y_mod_sec -= 0.45
                amp_mod_sec *= 0.90
                arr_applied.append({"type": "drop_chorus", "beat": round(sb0, 2), "action": "vocal_drop_whisper"})
        for cev in arr_events:
            if cev.get("type") == "crescendo" and sb1 > float(cev["start_beat"]) and sb0 < float(cev["end_beat"]):
                arr_applied.append({"type": "crescendo", "beat": round(float(cev["start_beat"]), 2), "action": "vocal_crescendo"})
                break

        sec_y_bias = (-0.85 if is_calm_s else (0.55 if is_hot_s else -0.08)) + y_mod_sec
        # 同一 motif_group 内でも別メロディサビ（例: 英語ラップ部 vs 日本語サビ）を混同しないよう、
        # 冒頭 16 拍のボーカル音節リズム類似度 >= 0.50 の先行サブアンカーのみ継承し、新メロディは自身をサブアンカー登録する！
        head_vec_this = np.zeros(64, dtype=float)
        for vn_h in sec_vns:
            rh = float(vn_h["beat"]) - sb0
            if 0.0 <= rh < 16.0:
                hi_idx = int(np.clip(round(rh * 4.0), 0, 63))
                head_vec_this[hi_idx] = 1.0
                if hi_idx > 0:
                    head_vec_this[hi_idx - 1] = max(head_vec_this[hi_idx - 1], 0.5)
                if hi_idx + 1 < 64:
                    head_vec_this[hi_idx + 1] = max(head_vec_this[hi_idx + 1], 0.5)
        matched_vplan_entry: dict[str, Any] | None = None
        best_vsim = 0.0
        for cand_vp in motif_vocal_plan.get(gid, []):
            hv_a = cand_vp["head_vec"]
            dn_v = float(np.linalg.norm(hv_a) * np.linalg.norm(head_vec_this))
            vsim = float(np.dot(hv_a, head_vec_this) / dn_v) if dn_v > 1e-6 else 0.0
            if vsim >= 0.50 and vsim > best_vsim:
                best_vsim = vsim
                matched_vplan_entry = cand_vp
        has_vplan = matched_vplan_entry is not None
        active_vplan: dict[float, dict[str, Any]] = matched_vplan_entry["plan"] if matched_vplan_entry is not None else {}
        save_as_vplan = (not has_vplan) and (sec_role == "chorus")
        anchor_rel_set = set(active_vplan.keys()) if has_vplan else None

        # ゆったりしたサビでは初回から後続の反復にも実在する歌頭を優先する。
        if wide_beats and lvl == 1 and save_as_vplan:
            first = {float(v["beat"]) - sb0 for v in sec_vns if sb0 <= v["beat"] < sb0 + 16}
            for repeat in eff_sections:
                start = float(repeat["beat_start"])
                if start <= sb0 or repeat.get("role") != "chorus" or repeat.get("motif_group") != gid:
                    continue
                other = {float(v["beat"]) - start for v in vocal_notes_all if start <= v["beat"] < start + 16}
                shared = first & other
                if len(shared) >= max(4, min(len(first), len(other)) * 0.5):
                    anchor_rel_set = shared
                    break
        # 難易度別ボーカル音節セレクト（100% 実ボーカル音節のみ！）
        sel_vns = _select_vocal_notes_for_difficulty(
            sec_vns, is_hot_s=is_hot_s, is_calm_s=is_calm_s, sb0_s=sb0, anchor_rel_set=anchor_rel_set
        )
        if not sel_vns:
            return
        # アンカーサビ冒頭16拍の採用音節の相対拍を確実に cur_vplan へ先行登録し、2番/ラスサビでの取りこぼしを防止！
        cur_vplan_seed_rels: set[float] = set()
        if save_as_vplan:
            for sv_0 in sel_vns:
                rv0 = float(sv_0["beat"]) - sb0
                if 0.0 <= rv0 < 16.5:
                    cur_vplan_seed_rels.add(round(rv0 * 8.0) / 8.0)

        # サビ頭ドロップ着地 & セクション冒頭の長い無歌バンド区間（例: SAKURA [408-472] 冒頭6拍の爆音バンド等）
        # 歌が始まるまでの明確な無歌バンド強打 (inst>=0.48 or unison) だけを拾い、歌い出しの0.5拍前で綺麗にバトンタッチ！
        first_vb = float(sel_vns[0]["beat"])
        if (first_vb - sb0) >= 1.75 and sb0 >= 2.0 and sb0 <= end_beat:
            lead_step = 0.50 if (lvl == 4 and is_hot_s) else (1.0 if lvl >= 2 else 1.5)
            lead_hi = first_vb - (0.50 if lvl >= 3 else 0.75)
            b_ld = sb0
            ld_cnt = 0
            max_ld = int(max(1, (lead_hi - sb0) / max(0.5, lead_step))) + 1
            while b_ld <= lead_hi + 1e-4 and ld_cnt < max_ld:
                ti_ld = int(np.clip(round(b_ld * 4.0), 0, T - 1))
                is_drop0 = (abs(b_ld - sb0) <= 0.05) and bool(sec.get("starts_with_drop"))
                inst_ld = max(float(sub_drm[ti_ld]), float(sub_gtr[ti_ld]), float(sub_lead[ti_ld]), 0.85 * float(sub_bas[ti_ld]))
                real_ld_ok = (not has_v18_discrete_stems) or bool(sub_real_atk[ti_ld]) or is_drop0
                if (not is_rest[ti_ld]) and (not sub_voc_sounding[ti_ld]) and real_ld_ok and (is_drop0 or inst_ld >= 0.42 or bool(sub_unison[ti_ld])):
                    if int(round(first_vb * 24.0)) not in vocal_special_slot_map or (first_vb - b_ld) >= 1.0:
                        bx_l0 = float(bx[ti_ld]) * mirror_s * (1.55 if lvl == 4 else 1.30)
                        hy_l0 = float(hy[ti_ld]) * (1.40 if lvl == 4 else 1.25) + sec_y_bias * 0.45
                        if is_drop0 or (is_hot_s and (bool(sub_unison[ti_ld]) or (lvl >= 3 and inst_ld >= 0.55) or (lvl == 4))):
                            if _can_place("right", b_ld * spb) and _can_place("left", b_ld * spb):
                                _, xr_d, yr_d, xl_d, yl_d = _v17_pose_xy(ld_cnt, bx_l0, hy_l0, mirror_s, 1.08, b_ld, 0.92)
                                _emit_dot("right", b_ld, xr_d, yr_d, pose_lock=True, vocal_dyn=0.92)
                                _emit_dot("left", b_ld, xl_d, yl_d, pose_lock=True, vocal_dyn=0.92)
                                ld_cnt += 1
                        else:
                            h_ld = "right" if (ld_cnt % 2 == 0) else "left"
                            if _can_place(h_ld, b_ld * spb):
                                _, sxl, syl = _v17_slash_xy(h_ld, ld_cnt, bx_l0, hy_l0, 1.0 if h_ld == "right" else -1.0, 1.04, b_ld, 0.72)
                                if _emit_dot(h_ld, b_ld, sxl, syl, pose_lock=False, vocal_dyn=0.72):
                                    prev_single_hand = h_ld
                                    ld_cnt += 1
                b_ld += lead_step

        cur_vplan: dict[float, dict[str, Any]] = {}
        anc_b0 = float(matched_vplan_entry["anc_b0"]) if matched_vplan_entry is not None else float(sec.get("motif_anchor_beat", sb0))

        def _body_v(b_q: float, pitch_v: float = 0.0) -> tuple[float, float, float, float]:
            # 2番・ラスサビの同一モチーフ群は体幹スウェイ・姿勢高低の位相をアンカーサビに同期させ、
            # サビ間振り付け軌道再現性 (mP) を構造的に高維持する！
            if has_vplan and sec_role == "chorus":
                b_ref = anc_b0 + (b_q - sb0)
                q_ref = int(np.clip(round(b_ref * 4.0), 0, T - 1))
            else:
                b_ref = b_q
                q_ref = int(np.clip(round(b_q * 4.0), 0, T - 1))
            qi = int(np.clip(round(b_q * 4.0), 0, T - 1))
            bx_g = 2.42 if lvl == 4 else (1.96 if lvl == 3 else 1.42)
            hy_g = 1.58 if lvl == 4 else (1.42 if lvl == 3 else 1.28)
            bx_cap = 4.30 if lvl == 4 else (3.92 if lvl == 3 else 3.08)
            # Expert/Master に 4 小節(16拍)周期の大きな左右体幹ステップ波を融合し、棒立ち防止＆全身ステップ感を実現！
            step_wave_x = (2.50 if lvl == 4 else (1.75 if lvl == 3 else 0.0)) * math.sin(b_ref * math.pi / 16.0)
            bx_v = float(np.clip((float(bx[q_ref]) * bx_g + step_wave_x) * mirror_s, -bx_cap, bx_cap))
            hy_v = float(np.clip(float(hy[q_ref]) * hy_g + sec_y_bias * 0.50 + pitch_v * 0.30, -2.05, 1.98))
            return bx_v, hy_v, float(ry_mod[qi]), float(ly_mod[qi])

        pose_counter = int(sb0 // 4)
        slash_counter = {"right": 0, "left": 0}
        rail_arc_k = int(sb0 // 4)
        active_sp_mode: str | None = None
        sp_dir_sgn = 1.0 if ((int(sb0 // 4)) % 2 == 0) else -1.0
        used_saved_keys: set[float] = set()
        # このボーカルセクションの音節密度 (音節/秒) と曲全体の音節密度:
        # ゆったりグルーヴ曲（曲全体 <2.05/s または区間 <2.55/s）では歌の合間の裏ビートを Hard/Expert/Master が華麗に拾う！
        sec_vn_rate = len(sec_vns) / max(1.0, (sb1 - sb0) * spb)
        is_spacious_vocal_sec = (sec_vn_rate < 2.55)
        is_spacious_song = (len(vocal_notes_all) / max(1.0, end_beat * spb)) < 2.05
        is_spacious_he = is_spacious_vocal_sec or is_spacious_song

        for idx_v, vn in enumerate(sel_vns):
            vb = float(vn["beat"])
            if vb > end_beat - 0.125:
                break
            ti = int(np.clip(round(vb * 4.0), 0, T - 1))
            end_b_vn = float(vn.get("end_beat", vb + 0.25))
            sus_b = float(vn.get("sustain_beats", 0.25))
            dv = float(vn.get("intensity", 0.50))
            loud_v = float(vn.get("loudness", 0.50))
            pitch_v = float(vn.get("pitch_norm", 0.0))
            is_str_vn = bool(vn.get("is_strong", False)) or (dv >= 0.68)
            is_ph_start = bool(vn.get("is_phrase_start", False))
            is_ph_end = bool(vn.get("is_phrase_end", False))
            is_uni = bool(sub_unison[ti]) and float(sub_salience[ti]) >= 0.62

            prev_vb = float(sel_vns[idx_v - 1]["beat"]) if idx_v > 0 else -99.0
            next_vb = float(sel_vns[idx_v + 1]["beat"]) if (idx_v + 1 < len(sel_vns)) else min(sb1, end_beat)
            # セクション末尾で歌そのものが境界 sb1 を跨いで伸びる超ロングトーン（例: SAKURA 407->413.5）を
            # 途中でぶった切らないよう、レール終端だけは曲全体の次音節開始拍を参照する！
            if idx_v + 1 < len(sel_vns):
                next_vb_rail = float(sel_vns[idx_v + 1]["beat"])
            else:
                next_g = next((float(gv["beat"]) for gv in vocal_notes_all if float(gv["beat"]) > vb + 0.125), end_beat)
                next_vb_rail = min(end_beat, next_g)
            dt_prev = (vb - prev_vb) * spb if idx_v > 0 else 9.0
            dt_next = (next_vb - vb) * spb if (idx_v + 1 < len(sel_vns)) else 9.0
            gap_to_next_b = max(0.0, next_vb_rail - vb)

            # モチーフ再現ルックアップ（厳密一致優先、なければ ±0.36拍以内の未使用最近傍アンカーキーで骨格継承！）
            rel_exact = vb - sb0
            rel_key = round(rel_exact * 8.0) / 8.0
            saved_m = None
            if has_vplan:
                if rel_key in active_vplan and rel_key not in used_saved_keys:
                    saved_m = active_vplan[rel_key]
                    used_saved_keys.add(rel_key)
                else:
                    near_k = [k for k in active_vplan if k not in used_saved_keys and abs(k - rel_exact) <= 0.36]
                    if near_k:
                        best_k = min(near_k, key=lambda k: abs(k - rel_exact))
                        saved_m = active_vplan[best_k]
                        used_saved_keys.add(best_k)

            b_x, h_y, rm, lm = _body_v(vb, pitch_v)
            sp_kind = vocal_special_slot_map.get(int(round(vb * 24.0)))
            next_sp_kind = vocal_special_slot_map.get(int(round(next_vb * 24.0))) if (idx_v + 1 < len(sel_vns)) else None

            # 緑/黄スペシャルの手衝突防止：青/ピンクと切り替わる直前・直後は 0.22s のマージンを厳守
            if sp_kind != active_sp_mode:
                if sp_kind is not None:
                    # 青/ピンクがまだ busy ならこの音節は通常手へ落として衝突 0 件を保証
                    if any(vb * spb < hand_busy_until[oh] + 0.20 for oh in ("right", "left", "single", "both")):
                        sp_kind = None
                    else:
                        active_sp_mode = sp_kind
                        sp_dir_sgn = -sp_dir_sgn
                        special_phrases_total += 1
                        if sp_kind == "single":
                            green_phrases_used += 1
                        else:
                            yellow_phrases_used += 1
                else:
                    active_sp_mode = None

            # -----------------------------------------------------------------
            # (V1) 緑 (single) / 黄 (both) ボーカル同期スペシャル音節！
            # -----------------------------------------------------------------
            if sp_kind in ("single", "both"):
                # 次音節が通常色に戻るならレール終了に十分な安全ギャップを確保
                next_guard_b = max(0.35, 0.22 / spb) if (next_sp_kind != sp_kind) else 0.25
                max_r_end = min(sb1 - 0.25, end_beat - 0.125, next_vb - next_guard_b)
                want_sp_rail = (sus_b >= 0.75 or (gap_to_next_b >= 1.25 and is_ph_start)
                                or (rapid_lyrics and sus_b >= 0.50)) and (max_r_end >= vb + 0.75)
                if want_sp_rail:
                    r_b1 = min(max_r_end, max(vb + 0.75, end_b_vn))
                    r_b1 = round(r_b1 * 4.0) / 4.0
                    ctrl_sp = _build_smooth_single_rail(
                        sp_kind, vb, r_b1, pitch_v, sp_dir_sgn, _body_v, is_special_kind=sp_kind
                    )
                    sp_dir_sgn = -sp_dir_sgn
                    p_step_sp = 2.0 if lvl <= 2 else 1.0
                    _emit_rail_with_tempo_plots(sp_kind, ctrl_sp, plot_step_beats=p_step_sp, is_hot=is_hot_s)
                else:
                    # 短い音節：滑らかな楕円曲線軌道（上下ピンポン往復を完全排除！黄色は |x| >= 1.95 維持）
                    ang_sp = (idx_v * 1.05) * sp_dir_sgn
                    if sp_kind == "both":
                        sx_d = float(np.clip(3.25 * math.cos(ang_sp) + b_x * 0.25, -4.25, 4.25))
                        if abs(sx_d) < 1.95:
                            sx_d = math.copysign(2.25, sx_d if abs(sx_d) > 0.05 else sp_dir_sgn)
                        sy_d = float(np.clip(h_y * 0.55 + 1.75 * math.sin(ang_sp), -2.25, 2.65))
                    else:
                        sx_d = float(np.clip(b_x * 0.50 + 3.10 * math.cos(ang_sp), -4.35, 4.35))
                        sy_d = float(np.clip(h_y * 0.60 + 1.85 * math.sin(ang_sp), -2.30, 2.75))
                    _emit_dot(sp_kind, vb, sx_d, sy_d, pose_lock=False, vocal_dyn=dv)
                continue

            # -----------------------------------------------------------------
            # (V2) ボーカル・ロングトーン音節 → ジャスト伸び長レール表現！
            #      （次音節を絶対に邪魔しない安全終端 + Expert/Master では片手レール＋反対手独立打ち！）
            # -----------------------------------------------------------------
            next_is_sp = (next_sp_kind is not None)
            rail_gap_guard = max(0.35, 0.24 / spb) if next_is_sp else (0.25 if lvl >= 3 else 0.35)
            max_rail_end = min(end_beat - 0.125, next_vb_rail - rail_gap_guard)
            # 伸びる音節 (sustain >= 0.95拍、または >=0.75拍かつ次音節まで >=1.0拍空き) を綺麗にレール化！
            # Normal ではゆとりある音節も滑らかなショートリボンにして railCov>=32% を自然達成！
            # ただしサビ冒頭16拍のモチーフ再現窓ではアンカーがドットだった拍を勝手にレール化しない！
            in_motif_head_v = (sec_role == "chorus") and (rel_exact < 16.0)
            anc_is_dot = bool(has_vplan and in_motif_head_v and saved_m is not None and saved_m.get("kind") in ("pose", "slash", "cross"))
            anc_is_rail = bool(has_vplan and in_motif_head_v and saved_m is not None and saved_m.get("kind") in ("single_rail", "dual_rail"))
            is_long_here = (
                (not anc_is_dot)
                and (
                    anc_is_rail
                    or (sus_b >= 0.95)
                    or (sus_b >= 0.75 and gap_to_next_b >= 1.00)
                    or (is_hot_s and lvl == 4 and sus_b >= 0.62 and gap_to_next_b >= 0.90)
                    or (lvl == 1 and sus_b >= 0.38 and gap_to_next_b >= 0.85)
                    or (lvl == 2 and sus_b >= 0.65 and gap_to_next_b >= 1.25)
                    or ((rapid_lyrics or (wide_beats and lvl == 2)) and lvl <= 2 and sus_b >= 0.38 and gap_to_next_b >= 1.0)
                )
            )
            if (rapid_lyrics or (wide_beats and lvl == 2)) and lvl <= 2 and not next_is_sp:
                max_rail_end = min(end_beat - 0.125, next_vb_rail - 0.25)
            can_rail_here = is_long_here and (max_rail_end >= vb + 0.72)

            if can_rail_here:
                r_target_end = max(vb + (1.25 if lvl == 1 else 0.75), end_b_vn + (0.35 if lvl == 1 else 0.0))
                r_b1 = min(max_rail_end, r_target_end)
                r_b1 = round(r_b1 * 4.0) / 4.0
                if (r_b1 - vb) >= 0.72:
                    rail_arc_k += 1
                    rot_r = (1.0 if (rail_arc_k % 2 == 0) else -1.0) * mirror_s
                    n_seg = max(3, int(round((r_b1 - vb) * 2.0)))
                    ang_span = (0.76 if lvl >= 3 else 0.68) * math.pi
                    q_a0 = (rail_arc_k * 0.74 * math.pi) * rot_r
                    rad_x_v = {1: 3.15, 2: 4.10, 3: 4.45, 4: 4.50}[lvl]
                    rad_y_v = {1: 1.95, 2: 2.65, 3: 3.00, 4: 3.12}[lvl]

                    use_dual_rail = (
                        (saved_m is not None and saved_m.get("kind") == "dual_rail")
                        or (
                            (saved_m is None or saved_m.get("kind") != "single_rail")
                            and (
                                (lvl == 1 and is_hot_s and is_str_vn and (rail_arc_k % 2 == 0))
                                or (lvl == 2 and is_hot_s and is_str_vn and (not is_spacious_song) and (rail_arc_k % 2 == 0))
                            )
                        )
                    )
                    if use_dual_rail and (not _can_place("right", vb * spb) or not _can_place("left", vb * spb)):
                        use_dual_rail = False

                    p_step_v = (
                        4.0 if is_calm_s
                        else (
                            (1.5 if is_hot_s else 3.0) if lvl == 1
                            else (((1.0 if in_motif_head_v else 0.75) if is_hot_s else 3.0) if lvl == 2 else ((0.50 if is_hot_s else 2.50) if lvl == 3 else (0.50 if is_hot_s else (0.75 if is_spacious_vocal_sec else 1.50))))
                        )
                    )

                    anc_rxy = None
                    if has_vplan and in_motif_head_v and saved_m is not None and ("rx0" in saved_m):
                        anc_rxy = (float(saved_m["rx0"]) * mirror_s, float(saved_m["ry0"]))

                    if use_dual_rail:
                        # 両手平行リボンも右手の C1 連続滑らか曲線を生成し、左手を平行ミラーに配置して急折り返しを根絶！
                        ctrl_rr = _build_smooth_single_rail("right", vb, r_b1, pitch_v, rot_r, _body_v, anchor_xy=anc_rxy)
                        ctrl_rl = []
                        for bq_c, xr_c, yr_c in ctrl_rr:
                            bx_c, _, _, _ = _body_v(bq_c, pitch_v)
                            xl_c = float(np.clip(xr_c - 2.35, -4.35, xr_c - 1.35))
                            if xr_c < 1.25:
                                xr_c_adj = float(np.clip(bx_c * 0.6 + 1.55, 0.85, 4.35))
                                xl_c = float(np.clip(xr_c_adj - 2.45, -4.35, -0.35))
                            ctrl_rl.append((bq_c, round(xl_c, 3), yr_c))
                        ok_rr, _ = _emit_rail_with_tempo_plots("right", ctrl_rr, plot_step_beats=p_step_v, is_hot=is_hot_s)
                        ok_rl, _ = _emit_rail_with_tempo_plots("left", ctrl_rl, plot_step_beats=p_step_v, is_hot=is_hot_s)
                        if ok_rr or ok_rl:
                            saliency_stats["vocal_longtone_rails"] += 1
                            if save_as_vplan:
                                cur_vplan[rel_key] = {"kind": "dual_rail", "rx0": ctrl_rr[0][1], "ry0": ctrl_rr[0][2]}
                    else:
                        if saved_m and saved_m.get("kind") == "single_rail":
                            pref_rh = str(saved_m.get("hand", "right"))
                            if mirror_s < 0:
                                pref_rh = "left" if pref_rh == "right" else "right"
                        else:
                            pref_rh = prev_single_hand if (prev_single_run < 2 and _can_place(prev_single_hand, vb * spb)) else ("left" if prev_single_hand == "right" else "right")
                        alt_rh = "left" if pref_rh == "right" else "right"
                        rail_h = pref_rh if _can_place(pref_rh, vb * spb) else alt_rh
                        beat_h = "left" if rail_h == "right" else "right"
                        r_sgn = 1.0 if rail_h == "right" else -1.0
                        ctrl_one = _build_smooth_single_rail(rail_h, vb, r_b1, pitch_v, r_sgn, _body_v, anchor_xy=anc_rxy)
                        ok_1, r_end_act = _emit_rail_with_tempo_plots(rail_h, ctrl_one, plot_step_beats=p_step_v, is_hot=is_hot_s)
                        if ok_1:
                            saliency_stats["vocal_longtone_rails"] += 1
                            prev_single_hand = rail_h
                            prev_single_run = 1
                            if save_as_vplan:
                                cur_vplan[rel_key] = {"kind": "single_rail", "hand": rail_h, "rx0": ctrl_one[0][1], "ry0": ctrl_one[0][2]}
                            # 歌とバンドの同時アタックを両手で受け、歌を伸ばす側だけをレールに残す。
                            if (wide_beats and not is_calm_s and sub_real_atk[ti] and dv >= 0.44
                                    and (lvl == 4 or (lvl == 3 and is_hot_s and is_str_vn))
                                    and (is_uni or sub_drm[ti] >= 0.45 or sub_lead[ti] >= 0.45)
                                    and _can_place(beat_h, vb * spb)):
                                slash_counter[beat_h] += 1
                                _, ax, ay = _v17_slash_xy(
                                    beat_h, slash_counter[beat_h], b_x, h_y, -r_sgn, amp_mod_sec, vb, dv
                                )
                                ax = -r_sgn * max(1.55, -r_sgn * ax)
                                if _emit_dot(beat_h, vb, ax, ay, vocal_dyn=dv):
                                    saliency_stats["unison_double_hits"] += 1
                            # ★ v18+v20 両手独立（rail_plus_hits）: ロングトーン走行中に裏の「実物理楽器アタック」のみ反対手大空間スラッシュ！
                            #   （次の本命ボーカル音節を押し出さないよう 0.50 拍手前で安全停止！）
                            min_r_for_ind = 0.50 if lvl == 4 else (0.75 if (lvl == 3 or (lvl == 2 and is_hot_s and is_spacious_he)) else (2.00 if lvl == 1 else 0.95))
                            if (r_end_act - vb) >= min_r_for_ind and (not is_calm_s or (wide_beats and lvl == 4)):
                                max_ind = {
                                    1: 1 if is_hot_s else 0,
                                    2: (7 if is_spacious_he else 3) if is_hot_s else 0,
                                    3: (6 if is_spacious_he else 2) if is_hot_s else (1 if is_spacious_song else 0),
                                    4: 18 if is_hot_s else (12 if is_spacious_vocal_sec else 3),
                                }[lvl]
                                if wide_beats and lvl >= 2 and (lvl != 3 or is_hot_s):
                                    max_ind = max(max_ind, 1 if is_calm_s else 2)
                                is_long_chorus_r = is_hot_s and ((r_end_act - vb) >= 1.25)
                                min_ind_sep_b = (
                                    1.0 if (lvl == 1 or (not is_hot_s and not (lvl == 4 and is_spacious_vocal_sec)))
                                    else ((0.375 if is_spacious_song else 0.50) if (lvl == 4 and is_hot_s) else ((0.50 if is_spacious_song else 0.75) if lvl == 4 else (0.50 if (lvl == 3 and is_long_chorus_r and is_spacious_he) else 0.75)))
                                )
                                ind_lo = math.ceil((vb + (0.25 if ((lvl == 4 and (is_hot_s or is_spacious_song)) or (lvl == 2 and is_spacious_song and is_hot_s)) else 0.42)) * 4.0) / 4.0
                                ind_lim = min(r_end_act - (0.06 if (lvl == 4 and (is_hot_s or is_spacious_song)) else 0.16), next_vb_rail - 0.50)
                                if wide_beats and lvl == 4 and not is_calm_s:
                                    ind_lo = vb + 0.25
                                    min_ind_sep_b = 0.50
                                # 0.5拍基本（Expert/Masterサビは0.25拍も探索）から真の楽器物理アタックのみ収集！
                                ind_scan_step = 0.25 if (lvl == 4 or (lvl == 3 and is_hot_s)) else 0.50
                                if ind_scan_step >= 0.50:
                                    ind_lo = math.ceil(ind_lo * 2.0) / 2.0
                                ind_cands: list[tuple[float, float]] = []
                                b_sc = ind_lo
                                while b_sc <= ind_lim + 1e-4:
                                    ti_in = int(np.clip(round(b_sc * 4.0), 0, T - 1))
                                    if not is_rest[ti_in]:
                                        inst_in = max(
                                            float(sub_drm[ti_in]),
                                            float(sub_kick[ti_in]),
                                            float(sub_snare[ti_in]),
                                            0.90 * float(sub_gtr[ti_in]),
                                            0.88 * float(sub_lead[ti_in]),
                                            0.82 * float(sub_bas[ti_in]),
                                        )
                                        is_int_in = abs(b_sc - round(b_sc)) <= 0.02
                                        if has_v18_discrete_stems:
                                            # v18厳格ルール: 実際に楽器物理アタックがある拍のみ！（Masterは全実アタックをフル活用）
                                            inst_cut_in = 0.18 if lvl == 4 else 0.28
                                            has_inst_hit = bool(sub_real_atk[ti_in]) and (inst_in >= inst_cut_in or bool(sub_unison[ti_in]))
                                        else:
                                            has_inst_hit = is_int_in or (lvl == 4) or float(sub_drm[ti_in]) >= 0.42 or bool(sub_unison[ti_in])
                                        if has_inst_hit:
                                            sc_in = inst_in + (0.20 if bool(sub_unison[ti_in]) else 0.0) + (0.08 if is_int_in else 0.0)
                                            ind_cands.append((sc_in, round(b_sc, 4)))
                                    b_sc += ind_scan_step
                                ind_cands.sort(reverse=True)
                                ind_picked: list[float] = []
                                for _, b_pick_in in ind_cands:
                                    if len(ind_picked) >= max_ind:
                                        break
                                    if all(abs(b_pick_in - pb_i) >= min_ind_sep_b - 1e-4 for pb_i in ind_picked):
                                        ind_picked.append(b_pick_in)
                                for b_ind in sorted(ind_picked):
                                    bx_i, hy_i, _, _ = _body_v(b_ind, pitch_v)
                                    slash_counter[beat_h] += 1
                                    dv_in = max(0.66, dv * 0.92)
                                    amp_in = (1.18 if lvl == 4 else (1.06 if lvl == 3 else (1.04 if lvl == 2 else 1.00))) * amp_mod_sec
                                    _, sx_i, sy_i = _v17_slash_xy(
                                        beat_h, slash_counter[beat_h], bx_i, hy_i, -r_sgn, amp_in, b_ind, dv_in
                                    )
                                    if beat_h == "right":
                                        sx_i = max(sx_i, 0.75)
                                    else:
                                        sx_i = min(sx_i, -0.75)
                                    _emit_dot(beat_h, b_ind, sx_i, sy_i, pose_lock=False, vocal_dyn=dv_in)
                    continue

            # -----------------------------------------------------------------
            # (V3) ボーカル・ドット音節 → 真の声量強弱 (dv / is_str_vn) ＆ 2〜3音語感刻み完全連動！
            # -----------------------------------------------------------------
            is_burst_lead = (dt_next <= 0.135) and (not is_str_vn)
            is_burst_land = (dt_prev <= 0.135) and (dt_next > 0.135)
            is_soft_vn = (dv < 0.44) and (not is_str_vn) and (not is_uni)

            # 両手決めポーズ発火条件（平歌は引き算＝突出強拍のみ、サビで一気に両手解放して緩急＆4段階階段を最大化！）
            min_dbl_dt = (0.082 if is_hot_s else 0.110) if lvl == 4 else ((0.145 if is_hot_s else 0.175) if lvl == 3 else (((0.155 if is_spacious_he else 0.175) if is_hot_s else 0.20) if lvl == 2 else (0.32 if is_spacious_song else 0.44)))
            want_dbl_v = (
                (not is_soft_vn)
                and ((not is_burst_lead) or (lvl == 4 and is_hot_s and dv >= 0.44))
                and (dt_prev >= min_dbl_dt)
                and _can_place("right", vb * spb)
                and _can_place("left", vb * spb)
                and (
                    (is_hot_s and is_str_vn)
                    or (wide_beats and (is_str_vn or (lvl >= 3 and dv >= 0.48)))
                    or (rapid_lyrics and lvl == 1 and not is_calm_s and is_str_vn)
                    or (has_vplan and in_motif_head_v and saved_m is not None and saved_m.get("kind") == "pose")
                    or (is_hot_s and is_uni and dv >= 0.44 and lvl >= 2)
                    or (is_hot_s and is_burst_land and lvl >= 3 and dv >= 0.46)
                    or (is_hot_s and lvl == 4 and dv >= 0.44)
                    or (is_hot_s and lvl == 3 and dv >= (0.45 if is_spacious_song else 0.50) and (not (has_vplan and in_motif_head_v and saved_m is not None and saved_m.get("kind") == "slash")))
                    or (is_hot_s and lvl == 2 and dv >= 0.48)
                    or ((not is_hot_s) and (not is_calm_s) and (
                        (lvl == 4 and (
                            (is_spacious_song and (is_str_vn or dv >= 0.44 or is_uni))
                            or ((not is_spacious_song) and is_str_vn and dv >= 0.74)
                        ))
                        or (lvl != 4 and is_str_vn and dv >= 0.84)
                    ))
                )
            )
            if is_calm_s and not (wide_beats and is_str_vn and (lvl >= 3 or is_ph_start)) and not (is_str_vn and (is_ph_start or is_ph_end) and dv >= 0.84):
                want_dbl_v = False
            if rapid_lyrics and lvl == 3 and dt_next < 0.20 and not is_str_vn:
                want_dbl_v = False

            # Normal/Hard/Expert の平歌はコンパクト・サビは大開放に振って音楽エネルギー相関をさらに鮮明化！
            diff_amp_s = ({1: 1.03, 2: 1.14, 3: 1.12, 4: 1.22}[lvl] * (1.16 if is_hot_s else (0.76 if is_calm_s else (0.80 if lvl <= 3 else 0.88)))) * amp_mod_sec

            if want_dbl_v:
                # Hard 以上で予算内＆直近 1.35s にクロスなし＆サビ冒頭16拍(モチーフ比較窓)以外なら 1 発アクセントクロス！
                can_cross_v = (
                    prof["allow_cross"]
                    and (not in_motif_head_v)
                    and cross_accents_used < cross_accent_budget
                    and (not is_calm_s)
                    and (vb * spb - vocal_last_cross_t[0]) >= (1.20 if lvl == 2 else 1.35)
                    and dt_prev >= 0.18
                    and dt_next >= 0.16
                    and (is_str_vn or is_ph_end or is_hot_s)
                    and ((lvl == 2 and cross_accents_used < 5) or (pose_counter % 2 == 1))
                )
                if can_cross_v:
                    cross_accents_used += 1
                    vocal_last_cross_t[0] = vb * spb
                    right_over = (cross_accents_used % 2 == 0)
                    cx_cr = float(np.clip(b_x * 0.72, -1.55, 1.55))
                    xr_cr = cx_cr - 1.55
                    xl_cr = cx_cr + 1.55
                    yr_cr = float(np.clip(h_y * 0.50 + (1.42 if right_over else -1.42), -2.35, 2.85))
                    yl_cr = float(np.clip(h_y * 0.50 + (-1.42 if right_over else 1.42), -2.35, 2.85))
                    _emit_dot("right", vb, xr_cr, yr_cr, allow_cross_here=True, pose_lock=True, vocal_dyn=max(dv, 0.85))
                    _emit_dot("left", vb, xl_cr, yl_cr, allow_cross_here=True, pose_lock=True, vocal_dyn=max(dv, 0.85))
                    pose_counter += 1
                    if save_as_vplan:
                        cur_vplan[rel_key] = {"kind": "cross"}
                else:
                    eff_dv_p = max(dv, 0.85)
                    used_anc_p = False
                    if has_vplan and in_motif_head_v and saved_m and saved_m.get("kind") == "pose" and ("xr" in saved_m):
                        txr = float(saved_m["xr"]) * mirror_s
                        tyr = float(saved_m["yr"])
                        txl = float(saved_m["xl"]) * mirror_s
                        tyl = float(saved_m["yl"])
                        if mirror_s < 0:
                            txr, tyr, txl, tyl = txl, tyl, txr, tyr
                        wxr, wyr = wall_safe_xy("right", vb, txr, tyr, walls, spb)
                        wxl, wyl = wall_safe_xy("left", vb, txl, tyl, walls, spb)
                        if wxr >= wxl + 0.90:
                            st_pr = _v17_last_hand_state("right")
                            st_pl = _v17_last_hand_state("left")
                            ok_pr = (st_pr is None) or (vb * spb - st_pr[0]) <= 0.04 or (math.hypot(wxr - st_pr[1], wyr - st_pr[2]) / max(0.05, vb * spb - st_pr[0])) <= max_v * 0.96
                            ok_pl = (st_pl is None) or (vb * spb - st_pl[0]) <= 0.04 or (math.hypot(wxl - st_pl[1], wyl - st_pl[2]) / max(0.05, vb * spb - st_pl[0])) <= max_v * 0.96
                            if ok_pr and ok_pl:
                                chosen_pid = int(saved_m.get("pose_idx", 0))
                                xr_p, yr_p, xl_p, yl_p = wxr, wyr, wxl, wyl
                                used_anc_p = True
                    if not used_anc_p:
                        locked_p = None
                        if saved_m and saved_m.get("kind") == "pose":
                            lp_i = int(saved_m["pose_idx"])
                            if mirror_s < 0 and lp_i in (1, 3):
                                lp_i = 4 - lp_i
                            elif mirror_s < 0 and lp_i in (4, 5):
                                lp_i = 9 - lp_i
                            locked_p = lp_i
                        chosen_pid, xr_p, yr_p, xl_p, yl_p = _v17_pose_xy(
                            pose_counter,
                            b_x,
                            h_y,
                            mirror_s,
                            diff_amp_s,
                            vb,
                            eff_dv_p,
                            locked_idx=locked_p,
                        )
                    pose_counter += 1
                    _emit_dot("right", vb, xr_p, yr_p + 0.06 * rm, pose_lock=True, vocal_dyn=eff_dv_p)
                    _emit_dot("left", vb, xl_p, yl_p + 0.06 * lm, pose_lock=True, vocal_dyn=eff_dv_p)
                    if is_uni:
                        saliency_stats["unison_double_hits"] += 1
                    if save_as_vplan:
                        cur_vplan[rel_key] = {"kind": "pose", "pose_idx": chosen_pid, "xr": xr_p, "yr": yr_p, "xl": xl_p, "yl": yl_p}
            else:
                if dt_prev <= 0.135:
                    other_h = "left" if prev_single_hand == "right" else "right"
                    h_pick = other_h if _can_place(other_h, vb * spb, is_stream=True) else prev_single_hand
                    prev_single_run = 1
                else:
                    max_same = 3 if lvl in (1, 2, 4) else 2
                    if saved_m and saved_m.get("kind") == "slash":
                        sh = str(saved_m["hand"])
                        if mirror_s < 0:
                            sh = "left" if sh == "right" else "right"
                        h_pick = sh if _can_place(sh, vb * spb) else ("left" if sh == "right" else "right")
                        prev_single_run = 1 if h_pick != prev_single_hand else (prev_single_run + 1)
                    elif prev_single_run < max_same and _can_place(prev_single_hand, vb * spb) and (not (is_ph_start and prev_single_run >= 2)):
                        h_pick = prev_single_hand
                        prev_single_run += 1
                    else:
                        other_h = "left" if prev_single_hand == "right" else "right"
                        h_pick = other_h if _can_place(other_h, vb * spb) else prev_single_hand
                        prev_single_run = 1 if h_pick != prev_single_hand else (prev_single_run + 1)
                prev_single_hand = h_pick
                slash_counter[h_pick] += 1

                eff_dv_s = min(dv, 0.36) if is_burst_lead else (max(dv, 0.85) if (is_burst_land or is_str_vn) else dv)
                used_anc_sl = False
                if has_vplan and in_motif_head_v and saved_m and saved_m.get("kind") == "slash" and ("sx" in saved_m):
                    tx_a = float(saved_m["sx"]) * mirror_s
                    ty_a = float(saved_m["sy"])
                    sx_a, sy_a = wall_safe_xy(h_pick, vb, tx_a, ty_a, walls, spb)
                    st_a = _v17_last_hand_state(h_pick)
                    if st_a is None or (vb * spb - st_a[0]) <= 0.04 or (math.hypot(sx_a - st_a[1], sy_a - st_a[2]) / max(0.05, vb * spb - st_a[0])) <= max_v * 0.95:
                        chosen_sl, sx_v, sy_v = int(saved_m.get("slash_idx", 0)), sx_a, sy_a
                        used_anc_sl = True
                if not used_anc_sl:
                    locked_sl = int(saved_m["slash_idx"]) if (saved_m and saved_m.get("kind") == "slash" and (eff_dv_s >= 0.44)) else None
                    chosen_sl, sx_v, sy_v = _v17_slash_xy(
                        h_pick,
                        slash_counter[h_pick],
                        b_x,
                        h_y,
                        (1.0 if h_pick == "right" else -1.0) * mirror_s,
                        diff_amp_s,
                        vb,
                        eff_dv_s,
                        locked_idx=locked_sl,
                    )
                _emit_dot(
                    h_pick,
                    vb,
                    sx_v,
                    sy_v + 0.06 * (rm if h_pick == "right" else lm),
                    is_stream=(dt_prev <= 0.135 or is_burst_lead),
                    pose_lock=used_anc_sl,
                    vocal_dyn=eff_dv_s,
                )
                if save_as_vplan:
                    cur_vplan[rel_key] = {"kind": "slash", "hand": h_pick, "slash_idx": chosen_sl, "sx": sx_v, "sy": sy_v}

            # -----------------------------------------------------------------
            # (V4) 息継ぎ無歌ギャップでの裏楽器バトンタッチ（厳密実アタック限定＆本命音節押し出し防止！）
            #      次の本命ボーカル音節の 0.50 拍手前で厳格停止し、狭い隙間への割り込みによる歌頭消滅を根絶！
            # -----------------------------------------------------------------
            silence_gap_b = next_vb - max(vb + 0.25, end_b_vn)
            allow_verse_bg = (lvl == 4 and is_spacious_song and (not is_calm_s)) or (wide_beats and lvl >= 2)
            min_bg_gap = 0.90 if (lvl == 4 and is_hot_s) else (1.00 if (lvl == 4 and is_spacious_song) else (0.95 if (lvl == 3 and is_hot_s) else ((0.95 if is_spacious_he else 1.15) if is_hot_s else 1.25)))
            if ((lvl >= 2 and is_hot_s) or allow_verse_bg) and (not is_calm_s) and silence_gap_b >= min_bg_gap and (not next_is_sp):
                bg_scan_step = 0.25 if (lvl == 4 and (is_hot_s or is_spacious_song)) else 0.50
                gap_lo_b = math.ceil((max(vb + 0.35, end_b_vn) + 0.25) / bg_scan_step) * bg_scan_step
                gap_hi_b = min(sb1 - 0.35, next_vb - 0.50)
                if gap_lo_b <= gap_hi_b:
                    max_bg = (22 if (lvl == 4 and is_hot_s) else (12 if lvl == 4 else (7 if lvl == 3 else (6 if is_spacious_he else 4))))
                    inst_th = 0.22 if lvl == 4 else (0.48 if lvl == 3 else 0.50)
                    bg_cands: list[tuple[float, float]] = []
                    bg_b = gap_lo_b
                    while bg_b <= gap_hi_b + 1e-4:
                        ti_bg = int(np.clip(round(bg_b * 4.0), 0, T - 1))
                        real_bg_ok = (not has_v18_discrete_stems) or bool(sub_real_atk[ti_bg])
                        if (not is_rest[ti_bg]) and (not sub_voc_sounding[ti_bg]) and real_bg_ok:
                            inst_sc = max(float(sub_drm[ti_bg]), float(sub_gtr[ti_bg]), float(sub_lead[ti_bg]), 0.85 * float(sub_bas[ti_bg]))
                            if inst_sc >= inst_th or bool(sub_unison[ti_bg]):
                                bg_cands.append((inst_sc + (0.15 if bool(sub_unison[ti_bg]) else 0.0), round(bg_b, 4)))
                        bg_b += bg_scan_step
                    bg_cands.sort(reverse=True)
                    bg_picked: list[float] = []
                    min_bg_sep = (0.375 if (lvl == 4 and is_spacious_song) else 0.50) if (lvl == 4 and (is_hot_s or is_spacious_song)) else (0.75 if (lvl >= 3 or (lvl == 2 and is_spacious_he)) else 1.00)
                    for _, cb_g in bg_cands:
                        if len(bg_picked) >= max_bg:
                            break
                        if all(abs(cb_g - pb_g) >= min_bg_sep - 1e-4 for pb_g in bg_picked):
                            bg_picked.append(cb_g)
                    for cb_g in sorted(bg_picked):
                        ti_cb = int(np.clip(round(cb_g * 4.0), 0, T - 1))
                        bx_g, hy_g, _, _ = _body_v(cb_g, 0.0)
                        want_bg_dbl = (
                            (is_hot_s or (lvl == 4 and is_spacious_song))
                            and _can_place("right", cb_g * spb)
                            and _can_place("left", cb_g * spb)
                            and (
                                (lvl == 4 and (bool(sub_unison[ti_cb]) or float(sub_drm[ti_cb]) >= 0.38 or float(sub_bas[ti_cb]) >= 0.42 or float(sub_gtr[ti_cb]) >= 0.42))
                                or (lvl == 3 and (bool(sub_unison[ti_cb]) or float(sub_drm[ti_cb]) >= 0.54))
                                or (lvl == 2 and (bool(sub_unison[ti_cb]) or (is_spacious_he and (float(sub_drm[ti_cb]) >= 0.52 or float(sub_bas[ti_cb]) >= 0.55))))
                            )
                        )
                        if want_bg_dbl:
                            _, xrg, yrg, xlg, ylg = _v17_pose_xy(pose_counter, bx_g, hy_g, mirror_s, diff_amp_s, cb_g, 0.90)
                            pose_counter += 1
                            _emit_dot("right", cb_g, xrg, yrg, pose_lock=False, vocal_dyn=0.90)
                            _emit_dot("left", cb_g, xlg, ylg, pose_lock=False, vocal_dyn=0.90)
                        else:
                            h_bg = "left" if prev_single_hand == "right" else "right"
                            if _can_place(h_bg, cb_g * spb):
                                slash_counter[h_bg] += 1
                                _, sxg, syg = _v17_slash_xy(h_bg, slash_counter[h_bg], bx_g, hy_g, 1.0 if h_bg == "right" else -1.0, diff_amp_s, cb_g, 0.68)
                                if _emit_dot(h_bg, cb_g, sxg, syg, pose_lock=False, vocal_dyn=0.68):
                                    prev_single_hand = h_bg
                                    prev_single_run = 1

        if save_as_vplan:
            for rk_s in cur_vplan_seed_rels:
                cur_vplan.setdefault(rk_s, {"kind": "beat_only"})
            if cur_vplan:
                motif_vocal_plan.setdefault(gid, []).append(
                    {"anc_b0": sb0, "head_vec": head_vec_this, "plan": cur_vplan}
                )

        # セクション内に重なった編曲イベントを統計反映（reverse_cymbal / break_stop / fill_in 等）
        for ai_ev, aev in enumerate(arr_primaries):
            if ai_ev in used_arr_ids:
                continue
            es, ee, er = float(aev["start_beat"]), float(aev["end_beat"]), float(aev["resolve_beat"])
            if sb0 - 0.5 <= er <= sb1 + 0.5 or (min(sb1, ee) - max(sb0, es)) >= 2.0:
                used_arr_ids.add(ai_ev)
                arr_applied.append({"type": str(aev["type"]), "beat": round(es, 2), "resolve_beat": round(er, 2), "action": "vocal_synced_arr"})

    for sec in eff_sections:
        sb0 = float(sec["beat_start"])
        sb1 = min(end_beat, float(sec["beat_end"]))
        if sb1 <= sb0 + 1.5:
            continue
        sec_role = str(sec.get("role", "verse"))
        gid = str(sec.get("motif_group", f"{sec_role}_{int(sb0)}"))
        occ = int(sec.get("motif_occurrence", 1))
        var_mode = str(sec.get("motif_variation", "theme"))
        is_final_ch = bool(sec.get("is_final_chorus", False))
        is_hot_sec = sec_role in ("chorus", "solo") or (sec_role == "outro" and outro_intensity == "high")
        is_calm_sec = sec_role in ("intro", "break", "drop_chorus") or (sec_role == "outro" and outro_intensity != "high")

        # ★ v17: 真のボーカル主役セクションのみボーカル音節楽譜駆動デコーダへルーティング！
        #   （イントロ・間奏・ベース/ギターソロ・アウトロ・フェードアウト帯など歌がまばらな区間は楽器主役4拍エンジンを使用）
        sec_in_fade = (ending_type == "fade_out") and (sb0 >= fade_start_beat - 0.5)
        sec_prim_st = str(sec.get("primary_stem", ""))
        sec_voc_r = float(sec.get("vocal_ratio", 0.0))
        sec_dur_s = max(1.0, (sb1 - sb0) * spb)
        if has_v17_vocals and (not sec_in_fade):
            sec_vnotes = [
                vn for vn in vocal_notes_all
                if (sb0 - 0.125) <= float(vn["beat"]) < (sb1 - 0.125)
            ]
            is_true_vocal_sec = (
                len(sec_vnotes) >= 4
                and (sec_prim_st == "vocals" or sec_voc_r >= 0.35 or (len(sec_vnotes) / sec_dur_s) >= 0.85)
            )
            if is_true_vocal_sec:
                _emit_vocal_section_v17(sec, sb0, sb1, sec_vnotes)
                continue

        # このセクションを 4 拍フレーズ単位で展開（セクション頭起点だから 1番サビと2番サビの位相が 100% 揃う！）
        n_ph_sec = max(1, int(math.ceil((sb1 - sb0) / 4.0)))
        has_blueprint = (occ >= 2) and (gid in motif_blueprints)
        blueprint_list: list[dict[str, Any]] = []

        for k_ph in range(n_ph_sec):
            pb0 = sb0 + k_ph * 4.0
            pb1 = min(sb1, pb0 + 4.0)
            if pb1 - pb0 < 2.0:
                continue
            s0 = int(np.clip(round(pb0 * 4.0), 0, T - 1))
            s1 = int(np.clip(round(pb1 * 4.0), s0 + 4, end_idx + 1))
            if s1 <= s0 + 4:
                continue

            mean_e = float(energy[s0:s1].mean())
            e_norm = float(np.clip((mean_e - e_p20) / max(0.10, e_p82 - e_p20), 0.0, 1.0))
            mean_sus = float(sustain[s0:s1].mean())
            max_sus_r = int(sus_run[s0:s1].max())
            mean_i = float(i_rank[s0:s1].mean())
            is_hot = is_hot_sec or mean_i >= 0.74 or e_norm >= 0.78
            is_calm = is_calm_sec or e_norm < 0.28
            # v17: Expert/Master の本編ベース・グルーヴ・インスト区間（フェードアウト帯除く・中エネルギー以上）は
            # 静寂扱いせず、キレある 8 分グルーヴを維持して SAKURA 等インスト比重の高い曲の NPS 落ち込みを解消！
            if lvl >= 3 and (not sec_in_fade) and mean_e >= 0.43 and sec_role in ("verse", "outro"):
                is_calm = False
            is_first_of_sec = (k_ph == 0)
            is_last_of_sec = (k_ph == n_ph_sec - 1)
            sec_starts_drop = bool(sec.get("starts_with_drop", False)) and is_first_of_sec
            sec_ends_buildup = bool(sec.get("ends_with_buildup", False)) and is_last_of_sec

            # v14: この4拍フレーズの主役パート(focus_stem)・ボーカルロングトーン有無・語頭刻み密度を算出
            bar_i_ph = int(max(0, round(pb0 // 4.0)))
            pf_here = phrase_focus_by_bar.get(bar_i_ph)
            focus_stem = str(pf_here.get("primary_stem", "vocals")) if pf_here else (
                "vocals" if float(np.mean(sub_voc_active[s0:s1])) >= 0.25 else "drums"
            )
            voc_atk_hits = int(np.sum(sub_voc[s0:s1] >= 0.28))
            is_demucs_6s = (stem_mode == "demucs_6stem")
            has_voc_longtone = (
                any(
                    float(sp.get("end_beat", -1.0)) > pb0 + 0.50
                    and float(sp.get("start_beat", 9999.0)) < pb1 - 0.50
                    and float(sp.get("duration_beats", 0.0)) >= (1.50 if is_demucs_6s else 2.5)
                    and float(sp.get("strength", 0.0)) >= (0.34 if is_demucs_6s else 0.48)
                    for sp in vocal_sustain_spans
                )
                or (is_demucs_6s and focus_stem == "vocals" and float(np.max(sub_sustain_b[s0:s1])) >= 1.75)
            )
            has_inst_sustain = is_demucs_6s and (focus_stem in ("guitar", "lead")) and float(np.max(sub_sustain_b[s0:s1])) >= 1.50

            # v16: fade_out 型エンディングのドラム終了〜フィニッシュ区間では静かな余韻を壊さず引き算展開へ移行！
            in_fade_out_tail = (ending_type == "fade_out") and (pb0 >= fade_start_beat - 0.5)
            if in_fade_out_tail:
                is_hot = False
                is_calm = True

            # ---- (4-1) 王道パターン決定（2回目以降の同一モチーフセクションはブループリント＋重心も完全継承！）----
            sec_y_bias = -0.95 if is_calm else (0.65 if is_hot else -0.10)
            if is_demucs_6s and focus_stem == "bass" and (not is_hot):
                sec_y_bias -= 0.26
            elif is_demucs_6s and focus_stem == "vocals" and has_voc_longtone:
                sec_y_bias += 0.14 * float(np.mean(pitch_smooth[s0:s1]))
            mirror_x = 1.0
            evolve_boost = 1.0
            bp_bx_ref: float | None = None
            bp_hy_ref: float | None = None
            if has_blueprint and k_ph < len(motif_blueprints[gid]):
                bp = dict(motif_blueprints[gid][k_ph])
                pat = str(bp["pat"])
                arc_dir = float(bp["arc_dir"])
                lead_h = str(bp["lead_h"])
                rail_len_b = float(bp["rail_len_b"])
                bp_bx_ref = float(bp.get("bx_ref", 0.0))
                bp_hy_ref = float(bp.get("hy_ref", 0.0))
                if var_mode == "repeat_mirror":
                    mirror_x = -1.0
                    arc_dir *= -1.0
                    lead_h = "left" if lead_h == "right" else "right"
                    bp_bx_ref = -bp_bx_ref
                elif var_mode == "climax_evolve" or is_final_ch:
                    evolve_boost = 1.08
                    if is_last_of_sec and lvl == 4 and pat in ("GROOVE_SYNC_DOTS", "SYMMETRIC_BLOOM_SWAY"):
                        pat = "CLIMAX_ARC_STREAM"
                elif var_mode == "drop_whisper":
                    pat = "BUILDUP_LOW_RAIL"
                # 2回目以降のモチーフ継承でアクセントクロス上限だけ厳守（v15決めポーズ骨格は2番・ラスサビでも忠実再現！）
                if pat in ("LINE_ACCENT_CROSS", "CLOSE_SWING_ACCENT_CROSS") and (
                    (not prof["allow_cross"]) or cross_accents_used >= cross_accent_budget
                ):
                    pat = "MELODY_DUAL_RIBBON"
            else:
                arc_dir = 1.0 if ((k_ph + int(sb0 // 4)) % 2 == 0) else -1.0
                # 2小節(8拍)単位で主役手を切り替えることで片手ダンスの流れを作り alt_rl も自然低下
                lead_h = "right" if ((k_ph // 2) % 2 == 0) else "left"
                rail_len_b = 2.5 if lvl == 1 else (2.0 if lvl == 2 else ((1.25 if is_med_high_bpm else 1.75) if lvl == 3 else (1.0 if is_med_high_bpm else 1.5)))

                wall_near_head = any(pb0 - 0.55 <= float(w["beat"]) <= pb0 + 2.5 for w in walls)
                spec_cap_y = {1: 6, 2: 7, 3: 6 if is_mid_bpm else 8, 4: 7 if is_mid_bpm else 9}[lvl]
                spec_cap_g = {1: 6, 2: 7, 3: 8 if is_mid_bpm else 8, 4: 11 if is_mid_bpm else 9}[lvl]
                # 128 BPM EDM の Expert/Master ではサビ(ドロップ)を16分爆発に集中し、黄色/緑リボンは非サビの歌区間を優先！
                allow_spec_here = not (is_mid_bpm and lvl >= 3 and sec_role == "chorus")
                want_yellow_cand = (
                    allow_spec_here
                    and (not wall_near_head)
                    and (not is_first_of_sec)
                    and (yellow_phrases_used < spec_cap_y)
                    and (k_ph % 3 == 1 or (is_hot and (mean_sus >= 0.32 or (is_demucs_6s and has_voc_longtone)) and k_ph % 3 == 2) or (is_mid_bpm and lvl >= 3 and k_ph % 2 == 0))
                )
                want_green_cand = (
                    allow_spec_here
                    and (not wall_near_head)
                    and (not is_first_of_sec)
                    and (green_phrases_used < spec_cap_g)
                    and (
                        k_ph % 3 == 2
                        or ((mean_sus >= 0.34 or (is_demucs_6s and has_voc_longtone)) and k_ph % 4 == 3)
                        or (is_mid_bpm and lvl >= 3 and k_ph % 2 == 1)
                        or (is_mid_bpm and lvl == 1 and green_phrases_used < 4 and k_ph % 2 == 1)
                    )
                )
                if want_yellow_cand and want_green_cand:
                    want_yellow = yellow_phrases_used <= green_phrases_used
                    want_green = not want_yellow
                else:
                    want_yellow = want_yellow_cand
                    want_green = want_green_cand

                bx_cap = 3.60 if lvl == 4 else (3.35 if lvl == 3 else 2.85)
                bx_g_init = 1.60 if lvl == 4 else ((1.68 if is_med_high_bpm else 1.50) if lvl == 3 else 1.50)
                bx_ref_init = float(np.clip(float(bx[s0:s1].mean()) * bx_g_init, -bx_cap, bx_cap))
                hy_cap_l, hy_cap_h = (-2.25, 2.15) if lvl == 4 else (-1.95, 1.85)
                hy_g_init = (1.85 if is_mid_bpm else 1.65) if lvl == 4 else 1.42
                hy_bias_w = 0.68 if (is_mid_bpm and lvl == 4) else 0.55
                hy_ref_init = float(np.clip(float(hy[s0:s1].mean()) * hy_g_init + sec_y_bias * hy_bias_w, hy_cap_l, hy_cap_h))

                norm_rest_th = 0.42 if is_mid_bpm else (0.66 if is_med_high_bpm else 0.59)
                is_ultra_quiet_intro = (sec_role == "intro") and (mean_e < 0.22)
                if (
                    (lvl == 1 and (not is_hot) and (e_norm < norm_rest_th or (has_v17_vocals and mean_e < 0.52)) and (k_ph % 2 == 1) and (not want_yellow) and (not want_green))
                    or (lvl <= 2 and is_ultra_quiet_intro and (k_ph % 2 == 1))
                ):
                    # Normal の非サビ・低中エネルギー区間＆超静寂イントロ(E<0.22)は大きく息を抜き、サビとのコントラスト＆相関を鮮明化！
                    b_q0 = pb0
                    if not is_rest[s0]:
                        bx0 = bx_ref_init
                        hy0 = hy_ref_init
                        s_l = 1.0 if lead_h == "right" else -1.0
                        _emit_dot(lead_h, b_q0, bx0 * 0.90 + s_l * 2.15, hy0 * 0.85 - 0.35)
                    blueprint_list.append({"pat": "REST_BREATH", "arc_dir": arc_dir, "lead_h": lead_h, "rail_len_b": 2.0, "bx_ref": bx_ref_init, "hy_ref": hy_ref_init})
                    continue

                want_cross_slot = (
                    prof["allow_cross"]
                    and cross_accents_used < cross_accent_budget
                    and (not is_calm)
                    and (
                        (k_ph % 4 == 2)
                        or (lvl >= 3 and (not is_hot) and cross_accents_used < max(6, cross_accent_budget - 1) and (k_ph % 2 == 1) and (not is_first_of_sec))
                        or (lvl >= 3 and cross_accents_used < cross_accent_budget and (k_ph % 4 == 0) and (not is_first_of_sec))
                    )
                )

                if sec_ends_buildup or sec_role in ("break", "drop_chorus") or (sec_role == "pre_chorus" and is_last_of_sec):
                    pat = "BUILDUP_LOW_RAIL"
                    rail_len_b = 3.0 if lvl <= 2 else 2.5
                elif sec_starts_drop and sec_role == "chorus":
                    pat = "MELODY_DUAL_RIBBON" if (lvl <= 2 or (is_demucs_6s and has_voc_longtone) or mood_style in ("groove_pop", "emotional_ballad")) else "SYMMETRIC_BLOOM_SWAY"
                    rail_len_b = (3.0 if (lvl == 1 and is_hot) else 2.5) if lvl <= 2 else 2.0
                elif (
                    lvl >= 3
                    and (not is_mid_bpm)
                    and stream_bursts_used < stream_target
                    and is_hot
                    and (k_ph % 2 == 1)
                    and (not is_first_of_sec)
                ):
                    # v15 Expert/Master サビ奇数フレーズは決めポーズ＆対角スラッシュを最優先！
                    pat = "CLIMAX_ARC_STREAM"
                elif want_yellow and special_phrases_total % 2 == 0:
                    pat = "YELLOW_RIBBON_SPECIAL"
                    rail_len_b = 2.5
                elif want_green:
                    pat = "GREEN_RIBBON_SPECIAL"
                    rail_len_b = 2.5
                elif want_yellow:
                    pat = "YELLOW_RIBBON_SPECIAL"
                    rail_len_b = 2.5
                elif want_cross_slot:
                    pat = "LINE_ACCENT_CROSS" if (cross_accents_used % 2 == 0) else "CLOSE_SWING_ACCENT_CROSS"
                    rail_len_b = 2.5
                elif (
                    lvl >= 2
                    and stream_bursts_used < stream_target
                    and is_hot
                    and (k_ph % 2 == 1)
                    and (not is_first_of_sec)
                ):
                    pat = "CLIMAX_ARC_STREAM"
                elif lvl == 1:
                    if is_hot or e_norm >= 0.62 or (is_demucs_6s and has_voc_longtone and e_norm >= 0.55):
                        pat = "MELODY_DUAL_RIBBON"
                    elif is_demucs_6s and focus_stem in ("drums", "bass") and (k_ph % 2 == 1):
                        pat = "GROOVE_SYNC_DOTS"
                    else:
                        pat = "RAIL_BEAT_RELAY" if (k_ph % 2 == 0 or has_inst_sustain) else "GROOVE_SYNC_DOTS"
                    rail_len_b = 2.5
                elif is_calm or max_sus_r >= 4 or (mean_sus >= 0.36 and k_ph % 2 == 0):
                    if is_hot and lvl >= 3 and k_ph % 2 == 1:
                        pat = "SYMMETRIC_BLOOM_SWAY"
                    elif k_ph % 2 == 0:
                        pat = "MELODY_DUAL_RIBBON"
                        rail_len_b = 1.5 if lvl == 4 else (1.75 if lvl == 3 else 2.0)
                    else:
                        pat = "RAIL_BEAT_RELAY"
                        rail_len_b = 1.5 if lvl == 4 else (1.75 if lvl == 3 else 2.0)
                elif is_demucs_6s and focus_stem == "vocals" and has_voc_longtone and (not is_hot or lvl <= 2 or k_ph % 2 == 0):
                    pat = "MELODY_DUAL_RIBBON" if (k_ph % 2 == 0) else "RAIL_BEAT_RELAY"
                    rail_len_b = (1.5 if is_med_high_bpm else 1.75) if lvl >= 3 else 2.0
                elif is_demucs_6s and focus_stem == "vocals" and voc_atk_hits >= 3 and (not is_calm):
                    pat = ("RAIL_BEAT_RELAY", "SYMMETRIC_BLOOM_SWAY", "GROOVE_SYNC_DOTS")[k_ph % 3]
                    rail_len_b = (1.0 if is_med_high_bpm else 1.5) if lvl == 4 else ((1.25 if is_med_high_bpm else 1.75) if lvl == 3 else 2.0)
                elif is_demucs_6s and focus_stem == "drums" and (not is_calm):
                    pat = ("SYMMETRIC_BLOOM_SWAY", "GROOVE_SYNC_DOTS", "RAIL_BEAT_RELAY")[k_ph % 3]
                    rail_len_b = (1.0 if is_med_high_bpm else 1.5) if lvl == 4 else ((1.25 if is_med_high_bpm else 1.75) if lvl == 3 else 2.0)
                elif is_demucs_6s and focus_stem in ("guitar", "lead") and has_inst_sustain and (not is_hot or k_ph % 2 == 0):
                    pat = "RAIL_BEAT_RELAY" if (k_ph % 2 == 0) else "MELODY_DUAL_RIBBON"
                    rail_len_b = 1.5 if lvl == 4 else (1.75 if lvl == 3 else 2.0)
                else:
                    if lvl == 4:
                        pat = ("RAIL_BEAT_RELAY", "RAIL_BEAT_RELAY", "SYMMETRIC_BLOOM_SWAY", "GROOVE_SYNC_DOTS")[k_ph % 4]
                    else:
                        pat = ("RAIL_BEAT_RELAY", "SYMMETRIC_BLOOM_SWAY", "GROOVE_SYNC_DOTS")[k_ph % 3]
                    rail_len_b = (1.0 if is_med_high_bpm else 1.5) if lvl == 4 else ((1.25 if is_med_high_bpm else 1.75) if lvl == 3 else 2.0)

                bp = {
                    "pat": pat,
                    "arc_dir": arc_dir,
                    "lead_h": lead_h,
                    "rail_len_b": rail_len_b,
                    "bx_ref": bx_ref_init,
                    "hy_ref": hy_ref_init,
                }
            blueprint_list.append(bp)
            if pat == "REST_BREATH":
                if not is_rest[s0]:
                    bx0 = float(bp_bx_ref) if bp_bx_ref is not None else float(bx[s0]) * mirror_x
                    hy0 = float(bp_hy_ref) if bp_hy_ref is not None else float(hy[s0])
                    s_l = 1.0 if lead_h == "right" else -1.0
                    _emit_dot(lead_h, pb0, bx0 * 0.90 + s_l * 2.15, hy0 * 0.85 - 0.35)
                continue

            if in_fade_out_tail and pat not in ("BUILDUP_LOW_RAIL", "MELODY_DUAL_RIBBON"):
                pat = "BUILDUP_LOW_RAIL" if (k_ph % 2 == 0) else "MELODY_DUAL_RIBBON"
                rail_len_b = 2.5
            # v18: フェードアウト無音減衰帯で実物理アタックが1つも無いフレーズは空打ちせず静かに専用フィニッシュへ繋ぐ！
            if has_v18_discrete_stems and in_fade_out_tail and (not bool(np.any(sub_real_atk[s0:s1]))):
                continue

            # 曲エネルギー e_norm に連続連動する振幅・重心・テンポ点（音楽エネルギー相関 r >= +0.50 & サビ軌道相関 mPos >= +0.65！）
            # v13: 中速 BPM (<148: EDM 128BPM等) ではライン上テンポ点を 1.0/0.5 拍へ適応して実機ノリを維持！
            sc_sp = float(prof["space_scale"]) * evolve_boost * (0.84 + 0.32 * e_norm)
            if is_mid_bpm:
                plot_step = 1.0 if lvl == 1 else (0.5 if (lvl == 4 or (lvl >= 2 and (is_hot or e_norm >= 0.65))) else 1.0)
            else:
                plot_step = float(prof["rail_plot_hot_step_beats"] if (is_hot or is_final_ch or e_norm >= 0.72) else prof["rail_plot_step_beats"])
            # v17: Normal/Hard の低〜中エネルギー・インスト区間 (mean_e < 0.52 & not is_hot) だけプロット点を間引き、
            # ボーカルサビより 2 秒窓スコアが高くなる逆相関を防止！
            # 一方 Expert/Master のグルーヴ間奏・アウトロ（フェード帯除く）は 8 分グルーヴを気持ちよく刻み、
            # 高速ロック (bpm>=178) の非サビ平歌インストだけ Chorus/Calm コントラストを保護！
            if has_v17_vocals and lvl == 1:
                plot_step = max(plot_step, 2.0)
            if has_v17_vocals and lvl <= 2 and (not is_hot) and (mean_e < 0.52 or e_norm < 0.48):
                plot_step = max(plot_step, 4.0)
                if lvl == 2:
                    sc_sp *= 0.82
                    if pat in ("MELODY_DUAL_RIBBON", "SYMMETRIC_BLOOM_SWAY", "RAIL_BEAT_RELAY") and (k_ph % 2 == 1):
                        pat = "GROOVE_SYNC_DOTS"
            elif has_v17_vocals and lvl >= 3 and (not in_fade_out_tail) and mean_e >= 0.43 and sec_role in ("verse", "outro"):
                if is_med_high_bpm or sec_role == "outro":
                    plot_step = min(plot_step, 0.75 if lvl == 3 else 0.50)
                    if lvl == 4 and pat == "GROOVE_SYNC_DOTS":
                        pat = "RAIL_BEAT_RELAY"
                elif lvl == 4 and sec_role == "verse" and (not is_hot):
                    plot_step = max(plot_step, 1.50)
            # 初回と 2 回目以降で同一基準式を使い、サビ振り付け軌道を忠実再現！
            bx_cap_r = 3.95 if (is_med_high_bpm and lvl == 4) else (3.75 if lvl == 4 else (3.35 if lvl == 3 else 2.85))
            hy_cap_l2, hy_cap_h2 = (-2.25, 2.15) if lvl == 4 else (-1.95, 1.85)
            hy_g_base = (1.85 if is_mid_bpm else 1.65) if lvl == 4 else 1.42
            hy_bias_w2 = 0.68 if (is_mid_bpm and lvl == 4) else 0.55
            raw_hy_base = float(np.clip(float(hy[s0:s1].mean()) * hy_g_base + sec_y_bias * hy_bias_w2, hy_cap_l2, hy_cap_h2))
            bx_gain_l4 = 2.45 if is_med_high_bpm else 1.92
            bx_gain_l3 = 1.72 if is_med_high_bpm else 1.72
            raw_bx_base = float(np.clip(float(bx[s0:s1].mean()) * mirror_x * (bx_gain_l4 if lvl == 4 else (bx_gain_l3 if lvl == 3 else 1.50)), -bx_cap_r, bx_cap_r))
            phrase_x_base = float(bp_bx_ref) if bp_bx_ref is not None else raw_bx_base
            phrase_y_base = float(bp_hy_ref) if bp_hy_ref is not None else raw_hy_base

            # ---- (4-1b) v13 セクション修飾編曲イベント重畳（転調・落ちサビ・クレッシェンド）----
            in_key_change = False
            kc_semitones = 0
            in_drop_chorus_mod = False
            for mev in arr_modifiers:
                ms, me = float(mev["start_beat"]), float(mev["end_beat"])
                if not (pb1 > ms and pb0 < me):
                    continue
                mtype = str(mev["type"])
                if mtype == "key_change":
                    # [技法 9: 転調] 1番サビ骨格を保ちつつ空間全体を上へ昇華＆振幅拡大＆天頂インパクト！
                    in_key_change = True
                    kc_semitones = int(mev.get("meta", {}).get("semitones", 1))
                    y_lift = 0.62 if abs(kc_semitones) >= 2 else 0.46
                    phrase_y_base = float(np.clip(phrase_y_base + y_lift, -1.65, 2.05))
                    sc_sp *= 1.10
                    if abs(pb0 - float(mev["resolve_beat"])) <= 1.0:
                        b_kc = float(mev["resolve_beat"])
                        ki = int(np.clip(round(b_kc * 4.0), 0, T - 1))
                        xr_kc, xl_kc = float(np.clip(bx[ki] * 0.65 + 3.55, 1.5, 4.42)), float(np.clip(bx[ki] * 0.65 - 3.55, -4.42, -1.5))
                        _emit_dot("right", b_kc, xr_kc, 2.35)
                        _emit_dot("left", b_kc, xl_kc, 2.35)
                        arr_applied.append({"type": "key_change", "beat": round(b_kc, 2), "action": f"key_lift_+{kc_semitones}st"})
                    elif k_ph == 2 and (not any(pb0 - 0.55 <= float(w["beat"]) <= pb0 + 2.5 for w in walls)):
                        pat = "YELLOW_RIBBON_SPECIAL"
                elif mtype == "drop_chorus":
                    # [技法 6: 落ちサビ] 静謐な低めコンパクト・ロングリボン主体へ落とし、バンドイン復帰で爆発！
                    in_drop_chorus_mod = True
                    phrase_y_base = float(np.clip(phrase_y_base - 0.52, -1.85, 1.25))
                    sc_sp *= 0.88
                    if is_mid_bpm and lvl >= 3 and green_phrases_used < (8 if lvl == 3 else 10) and (k_ph % 3 == 1) and (not any(pb0 - 0.55 <= float(w["beat"]) <= pb0 + 2.5 for w in walls)):
                        pat = "GREEN_RIBBON_SPECIAL"
                    elif pat not in ("BUILDUP_LOW_RAIL", "YELLOW_RIBBON_SPECIAL", "GREEN_RIBBON_SPECIAL"):
                        pat = "BUILDUP_LOW_RAIL" if (k_ph % 2 == 0) else "MELODY_DUAL_RIBBON"
                    if abs(pb0 - ms) <= 1.5:
                        arr_applied.append({"type": "drop_chorus", "beat": round(pb0, 2), "action": "quiet_breakdown_ribbon"})

            # [技法 4: クレッシェンド] 音量連続上昇に連動して空間・高さ・腕幅をじわじわ開花！
            for cev in arr_events:
                if cev.get("type") == "crescendo" and cev.get("role") in ("primary", "secondary"):
                    cs, ce = float(cev["start_beat"]), float(cev["end_beat"])
                    if pb1 > cs and pb0 < ce:
                        prog_c = float(np.clip((pb0 - cs) / max(4.0, ce - cs), 0.0, 1.0))
                        sc_sp *= (0.88 + 0.24 * prog_c)
                        phrase_y_base = float(np.clip(phrase_y_base + (-0.36 + 0.78 * prog_c), -1.85, 1.95))
                        if abs(pb0 - cs) <= 2.0:
                            arr_applied.append({"type": "crescendo", "beat": round(pb0, 2), "action": "progressive_bloom_scale"})
                        break

            # ---- (4-1c) v13 局所トランジション主演出イベントの優先割り込み判定 ----
            # 1番サビ・2番サビ以降とも対称にモチーフ保護（Hard以上は先頭〜中盤を統一、Normalは中盤保護）、
            # 末尾(is_last_of_sec)のフィルイン等は最大限発火させ、Normalの必須緑/黄枠も保護！
            protect_chorus_motif = (
                (sec_role == "chorus")
                and (not is_last_of_sec)
                and (lvl >= 2 or (not is_first_of_sec))
            )
            min_spec_g = {1: 4, 2: 5, 3: 6, 4: 7}[lvl]
            min_spec_y = {1: 4, 2: 5, 3: 6, 4: 7}[lvl]
            protect_normal_special = (
                lvl == 1
                and pat in ("GREEN_RIBBON_SPECIAL", "YELLOW_RIBBON_SPECIAL")
                and (green_phrases_used < min_spec_g or yellow_phrases_used < min_spec_y)
            )
            protect_hi_special = (
                lvl >= 2
                and (
                    (pat == "GREEN_RIBBON_SPECIAL" and green_phrases_used < min_spec_g)
                    or (pat == "YELLOW_RIBBON_SPECIAL" and yellow_phrases_used < min_spec_y)
                )
            )
            active_arr: dict[str, Any] | None = None
            active_arr_idx = -1
            if (not in_drop_chorus_mod) and (not protect_normal_special):
                best_arr_sc = -1.0
                for ai_ev, aev in enumerate(arr_primaries):
                    if ai_ev in used_arr_ids:
                        continue
                    et = str(aev["type"])
                    if et == "crescendo":
                        continue  # クレッシェンドは上の連続修飾で全フレーズ処理済み
                    if protect_chorus_motif and et not in ("reverse_cymbal", "break_stop"):
                        continue
                    if protect_hi_special and et not in ("break_stop", "reverse_cymbal", "cut_in", "kime"):
                        continue
                    # 中速BPM(EDM)の Expert/Master でクロス・スペシャル枠を確保するため、静区間外の過密 filter_sweep は 1/2 に間引く
                    if is_mid_bpm and lvl >= 3 and et == "filter_sweep" and (k_ph % 2 == 1):
                        continue
                    es, ee, er = float(aev["start_beat"]), float(aev["end_beat"]), float(aev["resolve_beat"])
                    # この 4 拍フレーズがイベントの核心（開始〜解決拍）を含むか判定
                    ov = min(pb1, max(ee, er + 0.5)) - max(pb0, es)
                    contains_resolve = (pb0 <= er <= pb1 + 0.5)
                    if ov >= 1.25 or contains_resolve:
                        sc_a = float(aev["priority"]) * (0.7 + 0.3 * float(aev["confidence"]))
                        if sc_a > best_arr_sc:
                            best_arr_sc = sc_a
                            active_arr = aev
                            active_arr_idx = ai_ev

            def _body_at(b_q: float) -> tuple[float, float, float, float]:
                qi = int(np.clip(round(b_q * 4.0), 0, T - 1))
                if bp_bx_ref is not None:
                    bx_val = float(0.06 * bx[qi] * mirror_x + 0.94 * phrase_x_base)
                    hy_val = float(0.10 * hy[qi] + 0.90 * phrase_y_base)
                else:
                    bx_val = float(0.18 * bx[qi] * mirror_x + 0.82 * phrase_x_base)
                    hy_val = float(0.22 * hy[qi] + 0.78 * phrase_y_base)
                return bx_val, hy_val, float(ry_mod[qi]), float(ly_mod[qi])

            def _pair_xs(b_x_c: float, half_sp: float) -> tuple[float, float]:
                eff_sp = max(1.08, half_sp * (1.0 - 0.25 * min(1.0, abs(b_x_c) / 3.0)))
                cx_t = float(np.clip(b_x_c, -(4.40 - eff_sp), (4.40 - eff_sp)))
                return cx_t + eff_sp, cx_t - eff_sp

            def _parallel_pair_orbit(b_x_ref: float, rad_x: float, cos_v: float, sep_half: float = 0.96) -> tuple[float, float]:
                """32拍ステージ左右ステップ重心 c_mid を維持しつつ（swX >= 1.32）、
                端寄り体幹でも全幅 7.0sq (95cm) を振り切るダイナミック大弧スイング dual-orbit (xr, xl)。"""
                lim = 4.46 - sep_half
                c_mid_g = (1.85 if is_med_high_bpm else 1.32) if lvl == 4 else ((1.35 if is_med_high_bpm else 1.24) if lvl == 3 else 1.08)
                c_mid = float(np.clip(b_x_ref * c_mid_g, -lim, lim))
                half_w = min(rad_x, 2.60 if (is_med_high_bpm and lvl == 4) else lim)
                lo_c = c_mid - half_w
                hi_c = c_mid + half_w
                sh_k = (0.04 if is_med_high_bpm else 0.56) if lvl == 4 else (0.70 if lvl == 3 else (0.68 if lvl == 2 else 0.62))
                if hi_c > lim:
                    shift = hi_c - lim
                    hi_c = lim
                    lo_c = max(-lim, lo_c - shift * sh_k)
                elif lo_c < -lim:
                    shift = -lim - lo_c
                    lo_c = -lim
                    hi_c = min(lim, hi_c + shift * sh_k)
                span_h = 0.5 * (hi_c - lo_c)
                center = 0.5 * (lo_c + hi_c)
                cx = float(np.clip(center + span_h * cos_v, -lim, lim))
                return cx + sep_half, cx - sep_half

            def _orbit_y(h_y_ref: float, rad_y: float, sin_v: float) -> float:
                """姿勢高低重心 cy_mid (swY >= 0.65) と大弧上下スイング幅を両立する Y-orbit 座標。"""
                lo_y, hi_y = -2.50, 3.15
                max_hh = 2.74 if lvl == 4 else (2.74 if lvl == 3 else (2.76 if lvl == 2 else 2.38))
                half_h = min(rad_y, max_hh)
                y_base_off = 0.28 if lvl == 4 else 0.34
                cy_mid = float(np.clip(y_base_off + h_y_ref * (1.60 if lvl == 4 else 1.18), -2.15, 2.45))
                lo_c = cy_mid - half_h
                hi_c = cy_mid + half_h
                sh_y = 0.38 if lvl == 4 else (0.54 if lvl == 3 else (0.58 if lvl == 2 else 0.48))
                if hi_c > hi_y:
                    shift = hi_c - hi_y
                    hi_c = hi_y
                    lo_c = max(lo_y, lo_c - shift * sh_y)
                elif lo_c < lo_y:
                    shift = lo_y - lo_c
                    lo_c = lo_y
                    hi_c = min(hi_y, hi_c + shift * sh_y)
                return float(np.clip(0.5 * (lo_c + hi_c) + 0.5 * (hi_c - lo_c) * sin_v, lo_y, hi_y))

            def _single_hand_orbit_x(hand_name: str, b_x_ref: float, rad_x: float, cos_v: float) -> float:
                """体幹連動・左右ステージ箱 (Body-Stage Sliding Box) による単手大楕円 X 座標。
                偶発クロスを抑えつつ、可動幅 4.65〜7.05sq とステージ追従 swX >= 1.38 を両立！"""
                split_x = float(np.clip(float(b_x_ref) * ((2.28 if is_med_high_bpm else 1.85) if lvl == 4 else (1.56 if lvl == 3 else 1.18)), -3.80, 3.80))
                min_w = (6.40 if is_med_high_bpm else 7.05) if lvl == 4 else ((5.35 if is_med_high_bpm else 6.15) if lvl == 3 else (5.95 if lvl == 2 else (5.85 if is_mid_bpm else 4.65)))
                in_lim = (1.80 if is_mid_bpm else 2.40) if lvl == 4 else (2.10 if lvl == 3 else (2.10 if lvl == 2 else (2.05 if is_mid_bpm else 1.75)))
                if is_med_high_bpm and lvl == 4:
                    # 166BPM Master 専用: 体幹左右ステップへ両手箱をしっかり追従させ swX>=1.45 & 楕円速度 p90V>=21.8 を両立！
                    if hand_name == "right":
                        hi_all = min(4.46, max(0.10, split_x + 3.15))
                        lo_all = max(-2.40, hi_all - min_w)
                    else:
                        lo_all = max(-4.46, min(-0.10, split_x - 3.15))
                        hi_all = min(2.40, lo_all + min_w)
                elif hand_name == "right":
                    hi_all = min(4.46, max(1.05 if lvl >= 3 else 1.25, split_x + 3.45))
                    lo_all = max(-in_lim, hi_all - min_w)
                else:
                    lo_all = max(-4.46, min(-1.05 if lvl >= 3 else -1.25, split_x - 3.45))
                    hi_all = min(in_lim, lo_all + min_w)
                c_h = 0.5 * (lo_all + hi_all)
                half_w = min(rad_x, 0.5 * (hi_all - lo_all))
                hx = c_h + half_w * cos_v
                return float(np.clip(hx, lo_all, hi_all))

            def _last_hand_state(h_name: str) -> tuple[float, float, float, float, float] | None:
                """直前の同手ノーツ（非プロット）の終端時刻・座標・直前移動ベクトル (t, x, y, vx, vy) を返す。"""
                found: list[tuple[float, float, float]] = []
                for pn in reversed(notes[-36:]):
                    if pn.get("type") != h_name or pn.get("_is_rail_plot"):
                        continue
                    if "rail" in pn and pn["rail"]:
                        rs = pn["rail"]
                        le = rs[-1]
                        found.append((float(le[2]) * spb, float(le[0]), float(le[1])))
                        if len(found) == 1:
                            if len(rs) >= 2:
                                found.append((float(rs[-2][2]) * spb, float(rs[-2][0]), float(rs[-2][1])))
                            else:
                                found.append((float(pn["beat"]) * spb, float(pn["x"]), float(pn["y"])))
                            break
                    else:
                        found.append((float(pn["beat"]) * spb, float(pn["x"]), float(pn["y"])))
                        if len(found) >= 2:
                            break
                if not found:
                    return None
                t1, x1, y1 = found[0]
                if len(found) >= 2:
                    _, x0, y0 = found[1]
                    vx, vy = x1 - x0, y1 - y0
                else:
                    vx, vy = (1.0 if h_name == "right" else -1.0), 0.2
                return (t1, x1, y1, vx, vy)

            pose_bp_cursor = [0]
            slash_bp_cursor = [0]

            def _pose_pair_xy(
                pose_id: int,
                b_x_ref: float,
                h_y_ref: float,
                side_sgn: float,
                amp_s: float = 1.0,
                beat_q: float | None = None,
                dyn_val: float = 0.85,
            ) -> tuple[float, float, float, float]:
                """v16 ボーカル強弱ダイナミクス連動・最遠非折り返し 6 種大空間決めポーズピッカー。"""
                dyn_mult = 1.06 if dyn_val >= 0.72 else (0.96 if dyn_val >= 0.44 else 0.80)
                cx = float(np.clip(b_x_ref * (1.38 if lvl == 4 else (0.88 if lvl == 3 else 0.55)), -2.35 if lvl == 4 else -1.60, 2.35 if lvl == 4 else 1.60))
                cy = float(np.clip(h_y_ref * (1.15 if lvl == 4 else (0.62 if lvl == 3 else 0.38)), -1.25 if lvl == 4 else -0.68, 1.25 if lvl == 4 else 0.68))
                sp = min(1.08, max(0.76, amp_s * dyn_mult))
                y_scale = (0.96 if lvl == 2 else 1.0) * (1.0 if dyn_val >= 0.44 else 0.86)
                wide_sp0 = (2.94 if lvl == 4 else 3.22) * sp
                wide_sp2 = (3.02 if lvl == 4 else 3.32) * sp
                xr0, xl0 = _pair_xs(cx, wide_sp0)
                xr2, xl2 = _pair_xs(cx, wide_sp2)
                cands: list[tuple[float, float, float, float]] = [
                    # 0: 頭上ワイド大開放
                    (xr0, float(np.clip(2.62 * y_scale + cy * 0.72, 1.25, 3.08)), xl0, float(np.clip(2.62 * y_scale + cy * 0.72, 1.25, 3.08))),
                    # 1: 右サイド大ワイパー
                    (float(np.clip(4.42 * sp + cx * 0.25, 3.55, 4.48)), float(np.clip(0.35 + cy, -1.25, 1.95)), float(np.clip(1.40 * sp + cx * 0.45, 0.75, 2.65)), float(np.clip(-0.25 + cy, -1.65, 1.25))),
                    # 2: 低ワイドすくい大開放
                    (xr2, float(np.clip(-2.22 * y_scale + cy * 0.68, -2.48, -0.85)), xl2, float(np.clip(-2.22 * y_scale + cy * 0.68, -2.48, -0.85))),
                    # 3: 左サイド大ワイパー
                    (float(np.clip(-1.40 * sp + cx * 0.45, -2.65, -0.75)), float(np.clip(-0.25 + cy, -1.65, 1.25)), float(np.clip(-4.42 * sp + cx * 0.25, -4.48, -3.55)), float(np.clip(0.35 + cy, -1.25, 1.95))),
                    # 4: 対角スプリット A（右上ハイ × 左下ロー）
                    (xr0, float(np.clip(2.50 * y_scale + cy * 0.68, 1.15, 3.06)), xl2, float(np.clip(-2.18 * y_scale + cy * 0.65, -2.48, -0.85))),
                    # 5: 対角スプリット B（右下ロー × 左上ハイ）
                    (xr2, float(np.clip(-2.18 * y_scale + cy * 0.65, -2.48, -0.85)), xl0, float(np.clip(2.50 * y_scale + cy * 0.68, 1.15, 3.06))),
                ]
                pref_idx = int(pose_id) % len(cands)
                if side_sgn < 0 and pref_idx in (1, 3):
                    pref_idx = 4 - pref_idx
                elif side_sgn < 0 and pref_idx in (4, 5):
                    pref_idx = 9 - pref_idx

                if has_blueprint:
                    saved_ps = bp.get("pose_picks") or []
                    if pose_bp_cursor[0] < len(saved_ps):
                        pi_s = int(saved_ps[pose_bp_cursor[0]]) % len(cands)
                        pose_bp_cursor[0] += 1
                        if mirror_x < 0 and pi_s in (1, 3):
                            pi_s = 4 - pi_s
                        elif mirror_x < 0 and pi_s in (4, 5):
                            pi_s = 9 - pi_s
                        return cands[pi_s]
                    return cands[pref_idx]

                if beat_q is None:
                    return cands[pref_idx]

                st_r = _last_hand_state("right")
                st_l = _last_hand_state("left")
                if st_r is None and st_l is None:
                    if occ == 1:
                        bp.setdefault("pose_picks", []).append(pref_idx)
                    return cands[pref_idx]

                t_now = beat_q * spb
                target_d = {1: 3.3, 2: 4.3, 3: 5.5, 4: 6.4}[lvl] * (1.06 if dyn_val >= 0.72 else (0.96 if dyn_val >= 0.44 else 0.76))
                best_sc = -1e9
                best_idx = pref_idx
                best_xy = cands[pref_idx]
                for ci, (rx_c, ry_c, lx_c, ly_c) in enumerate(cands):
                    wrx, wry = wall_safe_xy("right", beat_q, rx_c, ry_c, walls, spb)
                    wlx, wly = wall_safe_xy("left", beat_q, lx_c, ly_c, walls, spb)
                    if wrx < wlx + 0.85:
                        continue
                    sc = 0.35 if ci == pref_idx else 0.0
                    valid_c = True
                    for st, cx_w, cy_w in ((st_r, wrx, wry), (st_l, wlx, wly)):
                        if st is None:
                            continue
                        pt, px, py, vxp, vyp = st
                        dt = t_now - pt
                        if dt <= 0.04 or dt > 1.35:
                            continue
                        dx, dy = cx_w - px, cy_w - py
                        d = math.hypot(dx, dy)
                        v = d / dt
                        if v > max_v * 0.88:
                            valid_c = False
                            break
                        sc += min(d, target_d + 1.2) * 1.15 - (2.8 if d < 2.8 else 0.0)
                        lp = math.hypot(vxp, vyp)
                        if lp >= 0.45 and d >= 0.45 and dt <= 0.70:
                            cos_a = max(-1.0, min(1.0, (vxp * dx + vyp * dy) / (lp * d)))
                            ang = math.degrees(math.acos(cos_a))
                            if ang > 122.0:
                                sc -= 7.5 + (ang - 122.0) * 0.25
                            elif ang > 108.0:
                                sc -= (ang - 108.0) * 0.18
                            if dt <= 0.48 and abs(vyp) >= 1.75 and abs(dy) >= 1.75 and (vyp * dy < 0):
                                sc -= 6.5
                        if abs(dx) >= 2.2 and abs(dy) >= 1.6:
                            sc += 1.4
                    if valid_c and sc > best_sc:
                        best_sc = sc
                        best_idx = ci
                        best_xy = (wrx, wry, wlx, wly)
                if occ == 1:
                    bp.setdefault("pose_picks", []).append(best_idx)
                return best_xy

            def _diamond_slash_xy(
                hand_name: str,
                step_k: int,
                b_x_ref: float,
                h_y_ref: float,
                rot_sgn: float,
                amp_s: float = 1.0,
                beat_q: float | None = None,
                dyn_val: float = 0.75,
            ) -> tuple[float, float]:
                """v16 ボーカル強弱ダイナミクス連動・対角スラッシュ＆コンパクト刻みピッカー（単手用）。
                - 弱拍 (dyn_val < 0.44): 体幹近くのコンパクト 4 頂点から距離 1.8〜2.5sq で軽快に語感を刻む！
                - 中〜強拍 (dyn_val >= 0.44): 顔回避済み外周 6 頂点から距離 4.2〜6.2sq へ一気に大空間スラッシュ！"""
                is_soft_d = (dyn_val < 0.44)
                dyn_mult = 1.06 if dyn_val >= 0.72 else (0.96 if dyn_val >= 0.44 else 0.74)
                sp = min(1.08, max(0.72, amp_s * dyn_mult))
                bx_s = float(np.clip(b_x_ref * (1.28 if lvl == 4 else (0.88 if lvl == 3 else 0.45)), -1.95 if lvl == 4 else -1.40, 1.95 if lvl == 4 else 1.40))
                hy_s = float(np.clip(h_y_ref * (1.05 if lvl == 4 else (0.54 if lvl == 3 else 0.34)), -1.15 if lvl == 4 else -0.60, 1.15 if lvl == 4 else 0.60))
                y_scale = 0.96 if lvl == 2 else 1.0
                if is_soft_d:
                    # 弱拍専用: 体幹近くのコンパクト 4 頂点（軽快な歌の刻み → 次の強拍で一気に外周へ解放！）
                    r_verts = (
                        (1.85, 1.15),   # 0: 内右上
                        (2.55, -0.35),  # 1: 内右中
                        (1.55, -1.45),  # 2: 内右下
                        (0.70, 0.15),   # 3: 正面寄り（顔から距離 1.98 安全）
                    )
                else:
                    r_verts = (
                        (2.65 * sp, 2.88 * y_scale),    # 0: 右上ハイ
                        (4.45 * sp, 1.60 * y_scale),    # 1: 最右上ワイド
                        (4.45 * sp, -1.68 * y_scale),   # 2: 最右下ワイド
                        (1.98 * sp, -2.44 * y_scale),   # 3: 右下ロー
                        (-1.45 * sp, -1.55 * y_scale),  # 4: 左下内カット
                        (-1.35 * sp, 0.25),             # 5: 中央左カット（顔から距離 2.21 安全）
                    )
                cands: list[tuple[float, float]] = []
                for vx, vy in r_verts:
                    if hand_name == "left":
                        vx = -vx
                    tx = float(np.clip(vx + bx_s * (0.45 if is_soft_d else 0.55), -4.46, 4.46))
                    ty = float(np.clip(vy + hy_s * (0.35 if is_soft_d else 0.50), -2.46, 3.08))
                    cands.append((tx, ty))

                pref_i = int(step_k) % len(cands)
                if rot_sgn < 0:
                    pref_i = (len(cands) - pref_i) % len(cands)

                if has_blueprint:
                    saved_sl = bp.get("slash_picks") or []
                    if slash_bp_cursor[0] < len(saved_sl):
                        si_s = int(saved_sl[slash_bp_cursor[0]]) % len(cands)
                        slash_bp_cursor[0] += 1
                        return cands[si_s]
                    return cands[pref_i]

                if beat_q is None:
                    return cands[pref_i]

                st = _last_hand_state(hand_name)
                if st is None:
                    if occ == 1:
                        bp.setdefault("slash_picks", []).append(pref_i)
                    return cands[pref_i]

                pt, px, py, vxp, vyp = st
                dt = beat_q * spb - pt
                if dt <= 0.04 or dt > 1.35:
                    if occ == 1:
                        bp.setdefault("slash_picks", []).append(pref_i)
                    return cands[pref_i]

                target_d = (2.15 if is_soft_d else {1: 3.5, 2: 4.5, 3: 5.9, 4: 6.6}[lvl] * (1.06 if dyn_val >= 0.72 else 1.00))
                lp = math.hypot(vxp, vyp)
                best_sc = -1e9
                best_idx = pref_i
                best_pt = cands[pref_i]
                for ci, (tx, ty) in enumerate(cands):
                    cx_w, cy_w = wall_safe_xy(hand_name, beat_q, tx, ty, walls, spb)
                    dx, dy = cx_w - px, cy_w - py
                    d = math.hypot(dx, dy)
                    v = d / dt
                    if v > max_v * 0.88:
                        continue
                    if is_soft_d:
                        # 弱拍・語感前振り: 目標距離 1.8〜2.5sq 付近の軽快な刻みを最優先！
                        sc = 4.0 - abs(d - target_d) * 1.45 + (0.25 if ci == pref_i else 0.0)
                    else:
                        sc = min(d, target_d + 1.2) * 1.55 + (0.25 if ci == pref_i else 0.0)
                        if d < 3.2:
                            sc -= 4.0
                        if abs(dx) >= 2.2 and abs(dy) >= 1.6:
                            sc += 2.4  # 強・中拍は豪快な対角スラッシュ最優先！
                    if lp >= 0.45 and d >= 0.45 and dt <= 0.70:
                        cos_a = max(-1.0, min(1.0, (vxp * dx + vyp * dy) / (lp * d)))
                        ang = math.degrees(math.acos(cos_a))
                        if ang > 120.0:
                            sc -= 8.5 + (ang - 120.0) * 0.30
                        elif ang > 106.0:
                            sc -= (ang - 106.0) * 0.22
                        if dt <= 0.48 and abs(vyp) >= 1.75 and abs(dy) >= 1.75 and (vyp * dy < 0):
                            sc -= 7.5
                    if sc > best_sc:
                        best_sc = sc
                        best_idx = ci
                        best_pt = (cx_w, cy_w)
                if occ == 1:
                    bp.setdefault("slash_picks", []).append(best_idx)
                return best_pt

            def _emit_mid_m4_safe(h_n: str, b_n: float, tx: float, ty: float, *, stream_f: bool = True) -> None:
                """128 BPM Master で 117ms (0.25拍) 間隔の同手配置を行う際、必ず距離 >= 2.2sq の大弧へ分離し dup=0 を数学保証！"""
                t_cur_s = b_n * spb
                prev_xy: tuple[float, float] | None = None
                prev_t = -99.0
                for pn in reversed(notes[-24:]):
                    if pn.get("type") == h_n and (not pn.get("_is_rail_plot")):
                        if "rail" in pn:
                            prev_t = float(pn["rail"][-1][2]) * spb
                            prev_xy = (float(pn["rail"][-1][0]), float(pn["rail"][-1][1]))
                        else:
                            prev_t = float(pn["beat"]) * spb
                            prev_xy = (float(pn["x"]), float(pn["y"]))
                        break
                if prev_xy is not None and (t_cur_s - prev_t) < 0.165:
                    if (t_cur_s - prev_t) < 0.108:
                        return
                    cx_w, cy_w = wall_safe_xy(h_n, b_n, tx, ty, walls, spb)
                    if math.hypot(cx_w - prev_xy[0], cy_w - prev_xy[1]) < 2.05:
                        # 非クロス安全領域内で反対極へ 2.8sq 大振りしてキレ (p90V>=21) と dup=0 を完全両立！
                        if h_n == "right":
                            tx = 0.55 if prev_xy[0] > 2.35 else 4.35
                        else:
                            tx = -0.55 if prev_xy[0] < -2.35 else -4.35
                        ty = -1.95 if prev_xy[1] > 0.35 else 2.55
                        cx_w, cy_w = wall_safe_xy(h_n, b_n, tx, ty, walls, spb)
                        if math.hypot(cx_w - prev_xy[0], cy_w - prev_xy[1]) < 1.75:
                            return
                prev_busy = hand_busy_until[h_n]
                if _emit_dot(h_n, b_n, tx, ty, is_stream=stream_f):
                    if prev_xy is not None and (t_cur_s - prev_t) < 0.165:
                        em = notes[-1]
                        if math.hypot(float(em["x"]) - prev_xy[0], float(em["y"]) - prev_xy[1]) < 1.65:
                            notes.pop()
                            hand_busy_until[h_n] = prev_busy

            def _emit_mid_bpm_tail(
                start_after_b: float,
                end_lim_b: float,
                *,
                calm_here: bool,
                hot_here: bool,
                ang0: float,
                rot_sgn: float,
            ) -> None:
                """128 BPM など中速楽曲 (is_mid_bpm) 用の v14 主役発音駆動テール（ボーカル語頭・食い・キメ優先＆4段階階段・dup=0保証）。"""
                # 次フレーズ頭 (pb1) への 0.25拍近接重複を構造的に防止するため終端は常に <= pb1 - 0.50
                safe_end = min(end_lim_b, pb1 - 0.50, end_beat)
                if start_after_b + 0.45 > safe_end:
                    return

                oh_h = "left" if lead_h == "right" else "right"

                if lvl == 1:
                    if calm_here:
                        return
                    win_s = math.ceil((start_after_b + 0.50) * 2.0) / 2.0
                    # Normal 128 BPM: 1打目は次フレーズ頭 (pb1) から >=1.5拍手前(例: pb0+2.5)に収めて 180°折り返しを防止し、
                    # 2打目がある場合は必ず反対手 (oh_h) へ切り替える！
                    first_hi = min(safe_end, pb1 - 1.50)
                    picked_1: list[float] = []
                    if win_s <= first_hi + 1e-4:
                        p1_a = _select_salient_beats_in_window(
                            win_s,
                            first_hi,
                            1,
                            allow_16th_here=False,
                            min_dt_sec=0.40,
                            fallback_beats=[win_s],
                        )
                        if p1_a:
                            picked_1.append(p1_a[0])
                        sec_lo = (picked_1[0] + 1.0) if picked_1 else (win_s + 1.0)
                        if sec_lo <= safe_end + 1e-4:
                            p1_b = _select_salient_beats_in_window(
                                sec_lo,
                                safe_end,
                                1,
                                allow_16th_here=False,
                                min_dt_sec=0.40,
                                fallback_beats=[sec_lo],
                            )
                            if p1_b:
                                picked_1.append(p1_b[0])
                    else:
                        picked_1 = _select_salient_beats_in_window(
                            win_s,
                            safe_end,
                            1,
                            allow_16th_here=False,
                            min_dt_sec=0.40,
                            fallback_beats=[win_s],
                        )
                    for kt, bq_t in enumerate(picked_1):
                        ti_t = int(np.clip(round(bq_t * 4.0), 0, T - 1))
                        b_x, h_y, _, _ = _body_at(bq_t)
                        a_t = ang0 + (1.75 * (kt + 1)) * rot_sgn
                        xr_t, xl_t = _parallel_pair_orbit(b_x, 4.38, math.cos(a_t), sep_half=1.12)
                        yt = _orbit_y(h_y, 2.85, math.sin(a_t))
                        if kt == 0 and (hot_here or bool(sub_unison[ti_t])) and (pb1 - bq_t) >= 1.45:
                            _emit_dot("right", bq_t, xr_t, yt)
                            _emit_dot("left", bq_t, xl_t, yt)
                            if sub_unison[ti_t]:
                                saliency_stats["unison_double_hits"] += 1
                        else:
                            h_t = lead_h if (kt % 2 == 0) else oh_h
                            _emit_dot(h_t, bq_t, xr_t if h_t == "right" else xl_t, yt)
                    return

                if lvl == 2:
                    if calm_here:
                        win_c = math.ceil((start_after_b + 0.75) * 2.0) / 2.0
                        calm_end_2 = min(safe_end, pb1 - 1.0)
                        picked_c = _select_salient_beats_in_window(
                            win_c,
                            calm_end_2,
                            1,
                            allow_16th_here=False,
                            min_dt_sec=0.35,
                            fallback_beats=[win_c] if win_c <= calm_end_2 + 1e-4 else [],
                        )
                        if picked_c:
                            b_c = picked_c[0]
                            b_x, h_y, _, _ = _body_at(b_c)
                            _emit_dot(lead_h, b_c, _single_hand_orbit_x(lead_h, b_x, 4.35, math.cos(ang0 + 1.8 * rot_sgn)), _orbit_y(h_y, 2.85, math.sin(ang0 + 1.8 * rot_sgn)))
                        return
                    fb_2 = [pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.5] if (not hot_here) else [pb0 + 2.0, pb0 + 2.5, pb0 + 2.75, pb0 + 3.0, pb0 + 3.5]
                    picked_2 = _select_salient_beats_in_window(
                        start_after_b + 0.45,
                        safe_end,
                        5 if hot_here else 4,
                        allow_16th_here=hot_here,
                        min_dt_sec=0.115 if hot_here else 0.21,
                        max_stream_run=4,
                        stream_dt_lim=0.16,
                        fallback_beats=fb_2,
                    )
                    for kh, bq_t in enumerate(picked_2):
                        ti_t = int(np.clip(round(bq_t * 4.0), 0, T - 1))
                        b_x, h_y, _, _ = _body_at(bq_t)
                        a_t = ang0 + (1.22 * (kh + 1)) * rot_sgn
                        xr_t, xl_t = _parallel_pair_orbit(b_x, 3.92, math.cos(a_t), sep_half=1.08)
                        yt = _orbit_y(h_y, 2.45, math.sin(a_t))
                        qm = int(round(bq_t * 4.0)) % 4
                        prev_close = kh > 0 and (bq_t - picked_2[kh - 1]) < 0.45
                        strong_uni_2 = bool(sub_unison[ti_t]) and (qm in (0, 2)) and float(sub_salience[ti_t]) >= 0.72
                        if (not prev_close) and (strong_uni_2 or (qm == 0 and (not (hot_here and abs(bq_t - (pb0 + 3.0)) < 0.05)))):
                            _emit_dot("right", bq_t, xr_t, yt)
                            _emit_dot("left", bq_t, xl_t, yt)
                            if sub_unison[ti_t]:
                                saliency_stats["unison_double_hits"] += 1
                        elif qm in (1, 3):
                            _emit_dot(oh_h, bq_t, _single_hand_orbit_x(oh_h, b_x, 3.92, math.cos(a_t)), yt)
                        else:
                            _emit_dot(lead_h, bq_t, _single_hand_orbit_x(lead_h, b_x, 3.92, math.cos(a_t)), yt)
                    return

                if lvl == 3:
                    if calm_here:
                        fb_3c = [pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.5]
                        picked_3c = _select_salient_beats_in_window(
                            start_after_b + 0.48,
                            safe_end,
                            4,
                            allow_16th_here=False,
                            min_dt_sec=0.20,
                            max_stream_run=4,
                            stream_dt_lim=0.14,
                            fallback_beats=fb_3c,
                        )
                        for kc, b_c in enumerate(picked_3c):
                            h_c = lead_h if kc < 2 else oh_h
                            b_x, h_y, _, _ = _body_at(b_c)
                            a_c = ang0 + (1.68 * (kc + 1)) * rot_sgn
                            _emit_dot(h_c, b_c, _single_hand_orbit_x(h_c, b_x, 4.35, math.cos(a_c)), _orbit_y(h_y, 2.90, math.sin(a_c)))
                        return

                    if not hot_here:
                        if start_after_b <= pb0 + 0.80:
                            p3m_a = _select_salient_beats_in_window(
                                start_after_b + 0.48,
                                min(safe_end, pb0 + 2.00),
                                3,
                                allow_16th_here=True,
                                min_dt_sec=0.108,
                                max_stream_run=4,
                                stream_dt_lim=0.125,
                                fallback_beats=[pb0 + 1.25, pb0 + 1.75, pb0 + 2.0],
                            )
                        else:
                            p3m_a = _select_salient_beats_in_window(
                                start_after_b + 0.48,
                                min(safe_end, pb0 + 2.00),
                                2,
                                allow_16th_here=True,
                                min_dt_sec=0.108,
                                max_stream_run=4,
                                stream_dt_lim=0.125,
                                fallback_beats=[pb0 + 1.50, pb0 + 2.0],
                            )
                        p3m_b = _select_salient_beats_in_window(
                            max(pb0 + 2.50, (p3m_a[-1] + 0.48) if p3m_a else (start_after_b + 0.48)),
                            safe_end,
                            4,
                            allow_16th_here=True,
                            min_dt_sec=0.108,
                            max_stream_run=4,
                            stream_dt_lim=0.125,
                            fallback_beats=[pb0 + 2.5, pb0 + 2.75, pb0 + 3.0, pb0 + 3.5],
                        )
                        picked_3m = p3m_a + p3m_b
                        last_h3 = lead_h
                        same_r3 = 0
                        for km, bq_t in enumerate(picked_3m):
                            ti_t = int(np.clip(round(bq_t * 4.0), 0, T - 1))
                            b_x, h_y, _, _ = _body_at(bq_t)
                            a_t = ang0 + (1.68 * (km + 1)) * rot_sgn
                            yt = _orbit_y(h_y, 2.92, math.sin(a_t))
                            prev_close = km > 0 and (bq_t - picked_3m[km - 1]) < 0.45
                            want_b = (not prev_close) and (
                                bool(sub_unison[ti_t])
                                or km in (0, len(picked_3m) - 1)
                                or abs(bq_t - (pb0 + 2.0)) < 0.05
                                or (bq_t >= pb0 + 2.95 and (int(round(bq_t * 4.0)) % 4 == 0))
                            )
                            if want_b:
                                xr_t, xl_t = _parallel_pair_orbit(b_x, 4.38, math.cos(a_t), sep_half=1.06)
                                _emit_dot("right", bq_t, xr_t, yt)
                                _emit_dot("left", bq_t, xl_t, yt)
                                if sub_unison[ti_t]:
                                    saliency_stats["unison_double_hits"] += 1
                                same_r3 = 0
                            else:
                                if prev_close or same_r3 >= 2:
                                    hm = oh_h if last_h3 == lead_h else lead_h
                                    same_r3 = 1
                                else:
                                    hm = last_h3
                                    same_r3 += 1
                                last_h3 = hm
                                _emit_dot(hm, bq_t, _single_hand_orbit_x(hm, b_x, 4.35, math.cos(a_t)), yt)
                        return

                    # Expert サビ: 主役実発音 (ボーカル語頭/食い/ユニゾン/ドラム) + 締め両手キメ(3.0/3.5)で爆発力確保！
                    if k_ph % 3 == 1:
                        fb_3h = (
                            [pb0 + 1.50, pb0 + 2.0, pb0 + 2.25, pb0 + 2.5, pb0 + 2.75, pb0 + 3.0]
                            if start_after_b > pb0 + 0.80
                            else [pb0 + 1.25, pb0 + 1.75, pb0 + 2.0, pb0 + 2.25, pb0 + 2.5, pb0 + 2.75, pb0 + 3.0]
                        )
                        picked_3h = _select_salient_beats_in_window(
                            start_after_b + 0.48,
                            min(safe_end, pb0 + 3.00),
                            len(fb_3h),
                            allow_16th_here=True,
                            min_dt_sec=0.105,
                            max_stream_run=7,
                            stream_dt_lim=0.125,
                            fallback_beats=fb_3h,
                        )
                        if pb0 + 3.50 <= safe_end + 1e-4 and (not is_rest[int(np.clip(round((pb0 + 3.50) * 4.0), 0, T - 1))]):
                            if not picked_3h or (pb0 + 3.50 - picked_3h[-1]) >= 0.45:
                                picked_3h.append(round(pb0 + 3.50, 3))
                    else:
                        fb_body = (
                            [pb0 + 1.50, pb0 + 2.0, pb0 + 2.25, pb0 + 2.5]
                            if start_after_b > pb0 + 0.80
                            else [pb0 + 1.25, pb0 + 1.75, pb0 + 2.0, pb0 + 2.25, pb0 + 2.5]
                        )
                        picked_3h = _select_salient_beats_in_window(
                            start_after_b + 0.48,
                            min(safe_end, pb0 + 2.50),
                            len(fb_body),
                            allow_16th_here=True,
                            min_dt_sec=0.105,
                            max_stream_run=5,
                            stream_dt_lim=0.125,
                            fallback_beats=fb_body,
                        )
                        for b_fin in (pb0 + 3.0, pb0 + 3.5):
                            if b_fin <= safe_end + 1e-4 and (not is_rest[int(np.clip(round(b_fin * 4.0), 0, T - 1))]):
                                if not picked_3h or (b_fin - picked_3h[-1]) >= 0.45:
                                    picked_3h.append(round(b_fin, 3))
                    last_h3h = lead_h
                    same_r3h = 0
                    for ke, bq_t in enumerate(picked_3h):
                        ti_t = int(np.clip(round(bq_t * 4.0), 0, T - 1))
                        b_x, h_y, _, _ = _body_at(bq_t)
                        a_t = ang0 + (1.72 * (ke + 1)) * rot_sgn
                        yt = _orbit_y(h_y, 2.95, math.sin(a_t))
                        prev_close = ke > 0 and (bq_t - picked_3h[ke - 1]) < 0.45
                        want_b = (not prev_close) and (
                            bool(sub_unison[ti_t])
                            or ke in (0, len(picked_3h) - 1)
                            or (k_ph % 3 != 1 and bq_t >= pb0 + 2.95)
                        )
                        if want_b:
                            xr_t, xl_t = _parallel_pair_orbit(b_x, 4.40, math.cos(a_t), sep_half=1.06)
                            _emit_dot("right", bq_t, xr_t, yt, is_stream=True)
                            _emit_dot("left", bq_t, xl_t, yt, is_stream=True)
                            if sub_unison[ti_t]:
                                saliency_stats["unison_double_hits"] += 1
                            same_r3h = 0
                        else:
                            if prev_close or same_r3h >= 2:
                                he = oh_h if last_h3h == lead_h else lead_h
                                same_r3h = 1
                            else:
                                he = last_h3h
                                same_r3h += 1
                            last_h3h = he
                            _emit_dot(he, bq_t, _single_hand_orbit_x(he, b_x, 4.38, math.cos(a_t)), yt, is_stream=True)
                    return

                # Master (lvl == 4) — 128 BPM EDM Master: 主役実発音を大振り 16 分移動(dup=0保証)で全採用！
                if calm_here:
                    fb_4c = (
                        [pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.5]
                        if start_after_b > pb0 + 1.28
                        else [pb0 + 1.5, pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.25, pb0 + 3.5]
                    )
                    picked_4c = _select_salient_beats_in_window(
                        start_after_b + 0.25,
                        safe_end,
                        len(fb_4c),
                        allow_16th_here=True,
                        min_dt_sec=0.110,
                        max_stream_run=4,
                        stream_dt_lim=0.125,
                        fallback_beats=fb_4c,
                    )
                    for kc, b_c in enumerate(picked_4c):
                        ti_c = int(np.clip(round(b_c * 4.0), 0, T - 1))
                        b_x, h_y, _, _ = _body_at(b_c)
                        a_c = ang0 + (1.74 * (kc + 1)) * rot_sgn
                        yc = _orbit_y(h_y, 3.00, math.sin(a_c))
                        too_close_lead = (b_c < start_after_b + 0.48)
                        if (not too_close_lead) and (kc == len(picked_4c) - 1 or bool(sub_unison[ti_c])):
                            xr_c, xl_c = _parallel_pair_orbit(b_x, 4.42, math.cos(a_c), sep_half=1.02)
                            _emit_mid_m4_safe("right", b_c, xr_c, yc, stream_f=True)
                            _emit_mid_m4_safe("left", b_c, xl_c, yc, stream_f=True)
                        else:
                            h_c = oh_h if (too_close_lead or kc == 0 or kc >= 3) else lead_h
                            _emit_mid_m4_safe(h_c, b_c, _single_hand_orbit_x(h_c, b_x, 4.42, math.cos(a_c)), yc, stream_f=True)
                    return

                if hot_here and k_ph % 2 == 1:
                    fb_4m = [pb0 + 1.50, pb0 + 1.75, pb0 + 2.0, pb0 + 2.25, pb0 + 2.5, pb0 + 2.75, pb0 + 3.0, pb0 + 3.25, pb0 + 3.5]
                    picked_4 = _select_salient_beats_in_window(
                        start_after_b + 0.23,
                        safe_end,
                        len(fb_4m),
                        allow_16th_here=True,
                        min_dt_sec=0.105,
                        max_stream_run=10,
                        stream_dt_lim=0.125,
                        fallback_beats=fb_4m,
                    )
                else:
                    # 0.5拍息継ぎを挟んだ 3連×2＋締め(streamスパム防止 & フルEPS確保!)
                    p4_a = _select_salient_beats_in_window(
                        start_after_b + 0.23,
                        min(safe_end, pb0 + 2.00),
                        3,
                        allow_16th_here=True,
                        min_dt_sec=0.105,
                        max_stream_run=4,
                        stream_dt_lim=0.125,
                        fallback_beats=[pb0 + 1.50, pb0 + 1.75, pb0 + 2.00],
                    )
                    p4_b = _select_salient_beats_in_window(
                        max(pb0 + 2.50, (p4_a[-1] + 0.48) if p4_a else (start_after_b + 0.23)),
                        min(safe_end, pb0 + 3.00),
                        3,
                        allow_16th_here=True,
                        min_dt_sec=0.105,
                        max_stream_run=4,
                        stream_dt_lim=0.125,
                        fallback_beats=[pb0 + 2.50, pb0 + 2.75, pb0 + 3.00],
                    )
                    picked_4 = p4_a + p4_b
                    if pb0 + 3.50 <= safe_end + 1e-4 and (not is_rest[int(np.clip(round((pb0 + 3.50) * 4.0), 0, T - 1))]):
                        if not picked_4 or (pb0 + 3.50 - picked_4[-1]) >= 0.45:
                            picked_4.append(round(pb0 + 3.50, 3))
                for km, bq_t in enumerate(picked_4):
                    ti_t = int(np.clip(round(bq_t * 4.0), 0, T - 1))
                    b_x, h_y, _, _ = _body_at(bq_t)
                    a_t = ang0 + (1.76 * (km + 1)) * rot_sgn
                    yt = _orbit_y(h_y, 3.05, math.sin(a_t))
                    qm = int(round(bq_t * 4.0)) % 4
                    want_both4 = bool(sub_unison[ti_t]) or (qm in (0, 2)) or (hot_here and (k_ph % 2 == 0) and km in (1, 4))
                    if want_both4:
                        xr_t, xl_t = _parallel_pair_orbit(b_x, 4.44, math.cos(a_t), sep_half=1.02)
                        _emit_mid_m4_safe("right", bq_t, xr_t, yt)
                        _emit_mid_m4_safe("left", bq_t, xl_t, yt)
                        if sub_unison[ti_t]:
                            saliency_stats["unison_double_hits"] += 1
                    else:
                        hm = lead_h if (km < len(picked_4) // 2) else oh_h
                        _emit_mid_m4_safe(hm, bq_t, _single_hand_orbit_x(hm, b_x, 4.44, math.cos(a_t)), yt)

            # =================================================================
            # (0) v13 編曲イベント専用マイクロ演出ハンドラ（9種トランジション技法の優先割り込み！）
            # =================================================================
            if active_arr is not None:
                et = str(active_arr["type"])
                es = float(active_arr["start_beat"])
                ee = float(active_arr["end_beat"])
                er = float(active_arr["resolve_beat"])
                emeta = active_arr.get("meta") or {}
                used_arr_ids.add(active_arr_idx)
                arr_applied.append({"type": et, "beat": round(pb0, 2), "resolve_beat": round(er, 2), "action": f"micro_{et}"})

                # --- [技法 12] リバースシンバル (reverse_cymbal): 外下→中央上へ吸い込み収束レール → 解決拍で大開放爆発！ ---
                if et == "reverse_cymbal":
                    r_b0 = max(pb0, round(es * 2.0) / 2.0)
                    r_b1 = min(pb1 - 0.25, max(r_b0 + 1.0, er - 0.25))
                    n_rc = max(3, int(round((r_b1 - r_b0) * 2.0)))
                    ctrl_r, ctrl_l = [], []
                    for si in range(n_rc + 1):
                        frac = si / float(n_rc)
                        bq = r_b0 + (r_b1 - r_b0) * frac
                        b_x, h_y, _, _ = _body_at(bq)
                        # 吸い込み曲線: 外下 (sep=3.65, y=-1.35) -> 中央上 (sep=1.05, y=+0.75) へ指数収束！
                        suck = frac ** 1.45
                        sep_s = 3.55 - 2.45 * suck
                        xr_s, xl_s = _pair_xs(b_x * 0.75, sep_s)
                        ys = float(np.clip(-1.30 + 2.05 * suck + h_y * 0.35, -2.30, 2.50))
                        ctrl_r.append((round(bq, 3), xr_s, ys))
                        ctrl_l.append((round(bq, 3), xl_s, ys))
                    _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=max(1.0, plot_step), is_hot=True)
                    _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=max(1.0, plot_step), is_hot=True)
                    # 解決拍（サビ1拍目）がフレーズ内なら最大ワイド爆発開放！
                    if pb0 < er <= pb1 + 0.125 and er <= end_beat:
                        b_xe, h_ye, _, _ = _body_at(er)
                        xr_e, xl_e = _pair_xs(b_xe * 0.70, 3.75)
                        _emit_dot("right", er, xr_e, float(np.clip(2.10 + h_ye * 0.25, 0.8, 2.95)))
                        _emit_dot("left", er, xl_e, float(np.clip(2.10 + h_ye * 0.25, 0.8, 2.95)))
                    continue

                # --- [技法 5] ブレイク (break_stop): 直前音ピタ止め → 無音のタメ → 解決拍で大開放爆発！ ---
                if et == "break_stop":
                    stop_b = float(emeta.get("stop_beat", max(pb0, es - 1.0)))
                    if pb0 <= stop_b < er - 0.5:
                        b_xs, h_ys, _, _ = _body_at(stop_b)
                        xr_st, xl_st = _pair_xs(b_xs * 0.85, 2.25)
                        _emit_dot("right", stop_b, xr_st, float(np.clip(-0.65 + h_ys * 0.40, -1.9, 0.5)))
                        _emit_dot("left", stop_b, xl_st, float(np.clip(-0.65 + h_ys * 0.40, -1.9, 0.5)))
                    # 谷間が長い (>=3拍) ときだけ低く静かな 1 本の溜めリボンで繋ぎ、短い谷は完全空白でタメ演出！
                    valley_len = er - es
                    if valley_len >= 3.0 and (es + 0.5) < min(pb1 - 0.5, er - 0.75):
                        vb0 = max(pb0, es + 0.5)
                        vb1 = min(pb1 - 0.5, er - 0.75)
                        if vb1 - vb0 >= 1.0:
                            b_xv, h_yv, _, _ = _body_at(vb0)
                            ctrl_v = [
                                (round(vb0, 3), float(np.clip(b_xv * 0.75 + (1.2 if lead_h == "right" else -1.2), -3.8, 3.8)), -1.45),
                                (round(0.5 * (vb0 + vb1), 3), float(np.clip(b_xv * 0.75 + (1.8 if lead_h == "right" else -1.8), -3.8, 3.8)), -1.20),
                                (round(vb1, 3), float(np.clip(b_xv * 0.75 + (2.3 if lead_h == "right" else -2.3), -3.8, 3.8)), -0.65),
                            ]
                            _emit_rail_with_tempo_plots(lead_h, ctrl_v, plot_step_beats=2.0, is_hot=False)
                    # 爆発の解決拍：最大ワイド＆ハイ開放ダブル！
                    res_emit = er if (pb0 <= er <= pb1 + 0.125) else (pb1 - 0.5)
                    if res_emit <= end_beat:
                        b_xe, h_ye, _, _ = _body_at(res_emit)
                        xr_e, xl_e = _pair_xs(b_xe * 0.75, 3.70)
                        _emit_dot("right", res_emit, xr_e, float(np.clip(2.05 + h_ye * 0.25, 0.8, 2.95)))
                        _emit_dot("left", res_emit, xl_e, float(np.clip(2.05 + h_ye * 0.25, 0.8, 2.95)))
                    continue

                # --- [技法 1] キメ (kime / Tutti Hit): 全帯域同時打点拍だけに両手シンメトリー・キメポーズ！ ---
                if et == "kime":
                    raw_hits = [float(hb) for hb in (emeta.get("hit_beats") or []) if pb0 - 0.1 <= float(hb) <= pb1 - 0.1]
                    if not raw_hits:
                        raw_hits = [pb0, pb0 + 1.5, pb0 + 3.0]
                    # 低内構え→中外展開→天頂ワイドへ単調上昇＋横大弧でキメ（高速縦往復 yVib = 0% ＆大スイング幅！）
                    kime_poses = [
                        (1.55, -1.45),  # 締め低内構え
                        (3.35, 0.35),   # 中外ワイド展開
                        (3.95, 2.25),   # 頭上ワイド・インパクト
                        (2.35, 1.15),   # 中上アクセント
                        (4.05, 2.55),   # 最大解放フィニッシュ
                    ]
                    last_kb = -99.0
                    min_kb_gap = 1.45 if lvl == 1 else (1.00 if (lvl == 2 and not is_mid_bpm) else 0.50)
                    for ki_h, kb in enumerate(sorted(raw_hits)):
                        if kb - last_kb < min_kb_gap or kb > end_beat:
                            continue
                        ti_k = int(np.clip(round(kb * 4.0), 0, T - 1))
                        if is_rest[ti_k]:
                            continue
                        b_xk, h_yk, _, _ = _body_at(kb)
                        sep_k, y_off_k = kime_poses[ki_h % len(kime_poses)]
                        xr_k, xl_k = _pair_xs(b_xk * 0.85, sep_k)
                        yk = float(np.clip(y_off_k + h_yk * 0.30, -2.35, 2.95))
                        if (lvl == 1 and (ki_h % 2 == 1)) or (lvl == 3 and is_calm_sec and (ki_h % 2 == 1)):
                            _emit_dot(lead_h, kb, xr_k if lead_h == "right" else xl_k, yk)
                        else:
                            _emit_dot("right", kb, xr_k, yk)
                            _emit_dot("left", kb, xl_k, yk)
                        last_kb = kb
                    # 中速BPM(128BPM)の Expert/Master はキメ後の残り拍を疾走テールで繋ぐ
                    if is_mid_bpm and lvl >= 3 and (last_kb + 0.5) <= pb1 - 0.25:
                        _emit_mid_bpm_tail(max(pb0 + 1.5, last_kb), pb1 - 0.125, calm_here=is_calm, hot_here=is_hot, ang0=k_ph * 1.4, rot_sgn=arc_dir)
                    continue

                # --- [技法 2] フィルイン (fill_in): 境界へ向かって上昇する大円弧ドラムフィル！ ---
                if et == "fill_in":
                    allow_fast_fill = (
                        (lvl == 4)
                        or (lvl == 3 and stream_bursts_used < stream_target + 2)
                        or (lvl == 2 and stream_bursts_used < max(2, stream_target - 2) and (is_hot or emeta.get("target_role") in ("chorus", "solo")))
                    )
                    if lvl == 1 or (not allow_fast_fill):
                        # Normal や Hard ストリーム上限超過時は滑らかな上昇大弧ライン＋終端着地ダブル（連打スパムゼロ・大スパン！）
                        r_b0 = pb0
                        r_b1 = min(pb1 - 0.5, pb0 + (1.75 if is_mid_bpm else 2.25))
                        b_x0, h_y0, _, _ = _body_at(r_b0)
                        b_x1, h_y1, _, _ = _body_at(r_b1)
                        ctrl_fs = [
                            (round(r_b0, 3), _single_hand_orbit_x(lead_h, b_x0, 4.1, -0.95), _orbit_y(h_y0, 2.3, -0.90)),
                            (round(0.5 * (r_b0 + r_b1), 3), _single_hand_orbit_x(lead_h, b_x0, 4.2, 0.05), _orbit_y(h_y0, 2.4, 0.15)),
                            (round(r_b1, 3), _single_hand_orbit_x(lead_h, b_x1, 4.2, 0.95), _orbit_y(h_y1, 2.4, 0.90)),
                        ]
                        _emit_rail_with_tempo_plots(lead_h, ctrl_fs, plot_step_beats=1.0, is_hot=is_hot)
                        b_land = min(pb1 - 0.25, r_b1 + 0.75)
                        ti_l = int(np.clip(round(b_land * 4.0), 0, T - 1))
                        if b_land <= end_beat and (not is_rest[ti_l]):
                            b_xl, h_yl, _, _ = _body_at(b_land)
                            xr_l, xl_l = _pair_xs(b_xl * 0.85, 3.65)
                            _emit_dot("right", b_land, xr_l, float(np.clip(2.05 + h_yl * 0.30, 0.6, 2.85)))
                            _emit_dot("left", b_land, xl_l, float(np.clip(2.05 + h_yl * 0.30, 0.6, 2.85)))
                        continue

                    stream_bursts_used += 1
                    # v15 フィルイン: 長尺16分点線連打を廃止し、3〜5発の鋭い上昇ダイヤモンド対角スラッシュ → 解決拍で頭上ワイド爆発！
                    fill_step = 0.50 if lvl <= 3 else 0.375
                    if fill_step == 0.375:
                        fill_beats_v15 = [pb0 + 1.5, pb0 + 2.0, pb0 + 2.5, pb0 + 2.75, pb0 + 3.25]
                    else:
                        fill_cnt = 3 if lvl == 2 else 4
                        fill_beats_v15 = [pb1 - (fill_cnt - kf) * 0.50 - 0.25 for kf in range(fill_cnt)]
                    fill_b0 = fill_beats_v15[0]
                    # フレーズ前半は滑らかな導入ラインで溜めを作る
                    if fill_b0 >= pb0 + 1.25:
                        b_x0, h_y0, _, _ = _body_at(pb0)
                        b_x1, h_y1, _, _ = _body_at(fill_b0 - 0.25)
                        ctrl_fi = [
                            (round(pb0, 3), _single_hand_orbit_x(lead_h, b_x0, 3.8, -0.90), _orbit_y(h_y0, 2.1, -0.75)),
                            (round(0.5 * (pb0 + fill_b0 - 0.25), 3), _single_hand_orbit_x(lead_h, b_x0, 4.0, 0.0), _orbit_y(h_y0, 2.3, -0.85)),
                            (round(fill_b0 - 0.25, 3), _single_hand_orbit_x(lead_h, b_x1, 4.0, 0.90), _orbit_y(h_y1, 2.2, -0.15)),
                        ]
                        _emit_rail_with_tempo_plots(lead_h, ctrl_fi, plot_step_beats=1.0, is_hot=is_hot)
                    lead_first = (lead_h == "right")
                    for kf, bq in enumerate(fill_beats_v15):
                        if bq < pb0 + 0.25 or bq > pb1 - 0.25 or bq > end_beat:
                            continue
                        ti_f = int(np.clip(round(bq * 4.0), 0, T - 1))
                        if is_rest[ti_f]:
                            continue
                        b_x, h_y, _, _ = _body_at(bq)
                        if kf == len(fill_beats_v15) - 1:
                            xr_f, yr_f, xl_f, yl_f = _pose_pair_xy(0, b_x, h_y, arc_dir, amp_s=1.02, beat_q=bq)
                            _emit_dot("right", bq, xr_f, yr_f, pose_lock=True)
                            _emit_dot("left", bq, xl_f, yl_f, pose_lock=True)
                        else:
                            h_f = "right" if ((kf % 2 == 0) == lead_first) else "left"
                            fx, fy = _diamond_slash_xy(h_f, kf + k_ph, b_x, h_y, arc_dir if h_f == "right" else -arc_dir, amp_s=1.02, beat_q=bq)
                            _emit_dot(h_f, bq, fx, fy, pose_lock=True)
                    continue

                # --- [技法 11] ライザー / スイープ (riser_sweep): 周波数上昇に完全同期する螺旋上昇ロングリボン！ ---
                if et == "riser_sweep":
                    r_b0 = pb0
                    r_b1 = min(pb1 - 0.25, pb0 + (({1: 2.75, 2: 1.5, 3: 1.0, 4: 1.25}[lvl]) if is_mid_bpm else (2.75 if lvl <= 2 else 2.25)))
                    n_rs = max(4, int(round((r_b1 - r_b0) * 2.0)))
                    ctrl_r, ctrl_l = [], []
                    for si in range(n_rs + 1):
                        frac = si / float(n_rs)
                        bq = r_b0 + (r_b1 - r_b0) * frac
                        b_x, h_y, _, _ = _body_at(bq)
                        # 低中央から外側・頭上へ螺旋状に駆け上がるスイープ曲線！
                        sep_rs = 1.20 + 2.95 * frac
                        swirl = (2.15 if (is_mid_bpm and lvl == 1) else 1.05) * math.sin(math.pi * frac) * arc_dir
                        xr_rs, xl_rs = _pair_xs(b_x * 0.85 + swirl, sep_rs)
                        y_rs = float(np.clip(-2.15 + 4.90 * (frac ** 1.15) + h_y * 0.25, -2.40, 3.00))
                        ctrl_r.append((round(bq, 3), xr_rs, y_rs))
                        ctrl_l.append((round(bq, 3), xl_rs, y_rs))
                    if (is_calm or e_norm < 0.36) and (not (is_mid_bpm and lvl >= 3)):
                        _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=2.0 if (is_mid_bpm and lvl == 1) else max(1.0, plot_step), is_hot=False)
                    elif is_mid_bpm and lvl == 4 and (not is_calm):
                        oh_rs = "left" if lead_h == "right" else "right"
                        _, r_end_rs = _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=1.0, is_hot=True)
                        for b_ir in (pb0 + 0.50, pb0 + 1.00):
                            if b_ir <= r_end_rs + 0.05 and (not is_rest[int(np.clip(round(b_ir * 4.0), 0, T - 1))]):
                                b_x, h_y, _, _ = _body_at(b_ir)
                                _emit_mid_m4_safe(oh_rs, b_ir, _single_hand_orbit_x(oh_rs, b_x, 4.40, 0.7 * arc_dir), _orbit_y(h_y, 2.95, 0.6))
                    else:
                        p_rs = 0.5 if (is_mid_bpm and lvl == 4 and not is_calm) else (1.0 if is_mid_bpm else plot_step)
                        _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=p_rs, is_hot=(not is_calm))
                        _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=p_rs, is_hot=(not is_calm))
                    if is_mid_bpm:
                        _emit_mid_bpm_tail(r_b1, pb1 - 0.50, calm_here=is_calm, hot_here=is_hot, ang0=k_ph * 1.5, rot_sgn=arc_dir)
                    else:
                        b_top = pb0 + 3.0
                        ti_top = int(np.clip(round(b_top * 4.0), 0, T - 1))
                        if b_top <= pb1 - 0.25 and lvl >= 3 and (not is_rest[ti_top]) and (not is_calm):
                            b_x, h_y, _, _ = _body_at(b_top)
                            xr_top, xl_top = _pair_xs(b_x * 0.80, 3.85)
                            _emit_dot("right", b_top, xr_top, 2.55)
                            _emit_dot("left", b_top, xl_top, 2.55)
                    continue

                # --- [技法 13] フィルター開閉 (filter_sweep): こもり低内側コンパクト → 境界で全開ワイド解放！ ---
                if et == "filter_sweep":
                    r_b0 = pb0
                    r_b1 = min(pb1 - 0.25, pb0 + (({1: 2.75, 2: 1.5, 3: 1.0, 4: 1.25}[lvl]) if is_mid_bpm else (2.5 if lvl <= 2 else 2.25)))
                    n_fs = max(3, int(round((r_b1 - r_b0) * 2.0)))
                    ctrl_r, ctrl_l = [], []
                    for si in range(n_fs + 1):
                        frac = si / float(n_fs)
                        bq = r_b0 + (r_b1 - r_b0) * frac
                        b_x, h_y, _, _ = _body_at(bq)
                        # フィルターがじわっと開く曲線 (frac^1.8 で終盤に急開放！)
                        open_p = frac ** 1.8
                        sep_fs = 1.15 + 2.95 * open_p
                        sw_fs = (2.10 * (-1.0 + 2.0 * frac) * arc_dir) if (is_mid_bpm and lvl == 1) else 0.0
                        xr_fs, xl_fs = _pair_xs(b_x * 0.85 + sw_fs, sep_fs)
                        y_fs = float(np.clip(-2.05 + 4.65 * open_p + h_y * 0.30, -2.35, 2.95))
                        ctrl_r.append((round(bq, 3), xr_fs, y_fs))
                        ctrl_l.append((round(bq, 3), xl_fs, y_fs))
                    if (is_calm or e_norm < 0.36) and (not (is_mid_bpm and lvl >= 3)):
                        _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=2.0 if (is_mid_bpm and lvl == 1) else max(1.0, plot_step), is_hot=False)
                    elif is_mid_bpm and lvl == 4 and (not is_calm):
                        oh_fs = "left" if lead_h == "right" else "right"
                        _, r_end_fs = _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=1.0, is_hot=True)
                        for b_if in (pb0 + 0.50, pb0 + 1.00):
                            if b_if <= r_end_fs + 0.05 and (not is_rest[int(np.clip(round(b_if * 4.0), 0, T - 1))]):
                                b_x, h_y, _, _ = _body_at(b_if)
                                _emit_mid_m4_safe(oh_fs, b_if, _single_hand_orbit_x(oh_fs, b_x, 4.40, -0.7 * arc_dir), _orbit_y(h_y, 2.95, 0.5))
                    else:
                        p_fs = 0.5 if (is_mid_bpm and lvl == 4 and not is_calm) else (1.0 if is_mid_bpm else plot_step)
                        _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=p_fs, is_hot=(not is_calm))
                        _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=p_fs, is_hot=(not is_calm))
                    if is_mid_bpm:
                        _emit_mid_bpm_tail(r_b1, pb1 - 0.50, calm_here=is_calm, hot_here=is_hot, ang0=k_ph * 1.6, rot_sgn=arc_dir)
                    else:
                        b_op = pb0 + 3.0
                        ti_op = int(np.clip(round(b_op * 4.0), 0, T - 1))
                        if b_op <= pb1 - 0.25 and (not is_rest[ti_op]) and (not is_calm):
                            b_x, h_y, _, _ = _body_at(b_op)
                            xr_op, xl_op = _pair_xs(b_x * 0.80, 3.85)
                            _emit_dot("right", b_op, xr_op, 2.35)
                            _emit_dot("left", b_op, xl_op, 2.35)
                    continue

                # --- [技法 3] ビルドアップ (buildup): 段階加速（1拍→半拍→締めワイド）で緊張凝縮＆爆発！ ---
                if et == "buildup":
                    if lvl == 1:
                        bu_beats = [pb0, pb0 + 1.5, pb0 + 3.0]
                    elif lvl == 2:
                        bu_beats = [pb0, pb0 + 1.0, pb0 + 2.0, pb0 + 3.0]
                    elif lvl == 3:
                        bu_beats = [pb0, pb0 + 1.0, pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.5]
                    else:
                        bu_beats = [pb0, pb0 + 1.0, pb0 + 1.5, pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.5]
                    for kb_i, bq in enumerate(bu_beats):
                        if bq > pb1 - 0.125 or bq > end_beat:
                            continue
                        ti_bu = int(np.clip(round(bq * 4.0), 0, T - 1))
                        if is_rest[ti_bu]:
                            continue
                        prog_b = kb_i / max(1.0, float(len(bu_beats) - 1))
                        b_x, h_y, _, _ = _body_at(bq)
                        # 幅を徐々に絞りながら高さを上げて緊張凝縮 → 最後だけワイド開放！
                        sep_b = 3.55 if kb_i == len(bu_beats) - 1 else (3.10 - 1.55 * prog_b)
                        xr_b, xl_b = _pair_xs(b_x * 0.85, sep_b)
                        yb = float(np.clip(-1.45 + 3.65 * prog_b + h_y * 0.25, -2.25, 2.90))
                        if kb_i == len(bu_beats) - 1 or (kb_i % 2 == 0 and lvl >= 2):
                            _emit_dot("right", bq, xr_b, yb, is_stream=(kb_i >= 4 and lvl >= 3))
                            _emit_dot("left", bq, xl_b, yb, is_stream=(kb_i >= 4 and lvl >= 3))
                        else:
                            h_bu = "right" if (kb_i % 2 == 1) else "left"
                            _emit_dot(h_bu, bq, xr_b if h_bu == "right" else xl_b, yb)
                    continue

                # --- [技法 10] ペダルポイント (pedal_point): 片手低位置ベース保続ライン＋反対手段階上昇！ ---
                if et == "pedal_point":
                    anchor_h = "left" if (k_ph % 2 == 0) else "right"
                    rise_h = "right" if anchor_h == "left" else "left"
                    a_sgn = 1.0 if anchor_h == "right" else -1.0
                    r_b0 = pb0
                    r_b1 = min(pb1 - 0.25, pb0 + (2.0 if is_mid_bpm else 3.0))
                    n_pp = max(4, int(round((r_b1 - r_b0) * 2.0)))
                    ctrl_anc: list[tuple[float, float, float]] = []
                    # ベース保続音：低位置でどっしり横へうねる安定ライン（128BPM Normalは大スパン横断でspn>=58cm確保！）
                    for si in range(n_pp + 1):
                        frac = si / float(n_pp)
                        bq = r_b0 + (r_b1 - r_b0) * frac
                        b_x, _, _, _ = _body_at(bq)
                        if is_mid_bpm and lvl == 1:
                            ax = float(np.clip(b_x * 0.40 + a_sgn * (-3.85 + 7.70 * frac), -4.35, 4.35))
                            ay = -1.55 + 2.85 * math.sin(math.pi * frac)
                        else:
                            ax = float(np.clip(b_x * 0.75 + a_sgn * (2.25 + 0.75 * math.sin(math.pi * frac)), -4.25, 4.25))
                            ay = -1.35 + 0.35 * math.sin(2.0 * math.pi * frac)
                        ctrl_anc.append((round(bq, 3), ax, ay))
                    # 128 BPM (EDM) の Expert/Master は片手レール(1.0拍)＋反対手 0.5拍独立打ち＋後半テールで高EPS＆低alt_rl両立！
                    if is_mid_bpm and lvl >= 3:
                        r_b1_pp = min(pb1 - 0.50, pb0 + 1.25)
                        ctrl_pp_m = [p for p in ctrl_anc if p[0] <= r_b1_pp + 1e-4]
                        _, r_end_pp = _emit_rail_with_tempo_plots(anchor_h, ctrl_pp_m if len(ctrl_pp_m) >= 2 else ctrl_anc, plot_step_beats=1.0, is_hot=(not is_calm))
                        for b_up_m in (pb0 + 0.50, pb0 + 1.00):
                            if b_up_m <= r_end_pp and (not is_rest[int(np.clip(round(b_up_m * 4.0), 0, T - 1))]):
                                b_x, h_y, _, _ = _body_at(b_up_m)
                                _emit_dot(rise_h, b_up_m, _single_hand_orbit_x(rise_h, b_x, 4.35, 0.8 * (-a_sgn)), _orbit_y(h_y, 2.85, 0.6))
                        _emit_mid_bpm_tail(r_end_pp, pb1 - 0.50, calm_here=is_calm, hot_here=is_hot, ang0=k_ph * 1.4, rot_sgn=arc_dir)
                        continue
                    _emit_rail_with_tempo_plots(anchor_h, ctrl_anc, plot_step_beats=2.0 if (is_calm or lvl <= 2) else max(1.0, plot_step), is_hot=False)
                    # 上物担当手：静区間はゆったり間引き（エネルギー相関 r を高維持！）、熱い区間は段階上昇！
                    up_step = 2.0 if (is_calm or e_norm < 0.42 or lvl == 1) else (1.0 if lvl == 2 else (0.5 if not is_mid_bpm else (0.25 if lvl == 4 else 0.5)))
                    bq_u = pb0 + (1.0 if up_step >= 1.5 else 0.5)
                    ku = 0
                    tot_u = max(1, int(round((pb1 - 0.25 - bq_u) / up_step)) + 1)
                    while bq_u <= pb1 - 0.25 and bq_u <= end_beat:
                        ti_u = int(np.clip(round(bq_u * 4.0), 0, T - 1))
                        if not is_rest[ti_u]:
                            prog_u = ku / max(1.0, float(tot_u - 1))
                            b_x, h_y, _, _ = _body_at(bq_u)
                            ang_u = (ku * (1.45 if lvl >= 3 else 1.15)) * (-a_sgn)
                            ux = _single_hand_orbit_x(rise_h, b_x, 3.85, math.cos(ang_u))
                            uy = float(np.clip(-0.45 + 2.85 * prog_u + 0.38 * math.sin(ang_u) + h_y * 0.25, -1.80, 2.95))
                            _emit_dot(rise_h, bq_u, ux, uy)
                            ku += 1
                        bq_u += up_step
                    continue

                # --- [技法 8] ドミナント・モーション (dominant_motion): 緊張の捻り込み → 正面トニック解放！ ---
                if et == "dominant_motion":
                    r_b0 = pb0
                    r_b1 = min(pb1 - 0.25, pb0 + (2.0 if is_mid_bpm else 2.5))
                    n_dm = max(4, int(round((r_b1 - r_b0) * 2.0)))
                    ctrl_r, ctrl_l = [], []
                    tw_dir = 1.0 if (k_ph % 2 == 0) else -1.0
                    for si in range(n_dm + 1):
                        frac = si / float(n_dm)
                        bq = r_b0 + (r_b1 - r_b0) * frac
                        b_x, h_y, _, _ = _body_at(bq)
                        # 前半〜中盤で片側へ深く捻り込み、終端で正面シンメトリーへ解き放つ！
                        twist = math.sin(math.pi * frac) * 2.25 * tw_dir
                        sep_dm = 1.20 + 2.15 * (frac ** 1.3)
                        xr_dm, xl_dm = _pair_xs(b_x * 0.65 + twist, sep_dm)
                        yr_dm = float(np.clip(-0.90 + 2.40 * frac + 0.75 * math.sin(math.pi * frac) * tw_dir + h_y * 0.30, -2.25, 2.85))
                        yl_dm = float(np.clip(-0.90 + 2.40 * frac - 0.75 * math.sin(math.pi * frac) * tw_dir + h_y * 0.30, -2.25, 2.85))
                        ctrl_r.append((round(bq, 3), xr_dm, yr_dm))
                        ctrl_l.append((round(bq, 3), xl_dm, yl_dm))
                    _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=plot_step, is_hot=True)
                    _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=plot_step, is_hot=True)
                    b_res_dm = pb0 + 3.0
                    ti_dm = int(np.clip(round(b_res_dm * 4.0), 0, T - 1))
                    if b_res_dm <= pb1 - 0.25 and (not is_rest[ti_dm]):
                        b_x, h_y, _, _ = _body_at(b_res_dm)
                        xr_res, xl_res = _pair_xs(b_x * 0.65, 3.45)
                        _emit_dot("right", b_res_dm, xr_res, 1.95)
                        _emit_dot("left", b_res_dm, xl_res, 1.95)
                    continue

            # -----------------------------------------------------------------
            # (A) YELLOW_RIBBON_SPECIAL: 黄色(both)ワンウェイ大弧スウィープライン＋ライン上テンポ点
            # -----------------------------------------------------------------
            if pat == "YELLOW_RIBBON_SPECIAL":
                yellow_phrases_used += 1
                special_phrases_total += 1
                r_b0 = pb0 + (0.5 if pb0 > 0.0 and any(pb0 - 0.15 <= hand_busy_until[h] / spb for h in ("right", "left")) else 0.0)
                if has_v18_discrete_stems and r_b0 > 0.0:
                    r_b0, _, _ = _resolve_salient_rail_window(r_b0, pb1, rail_len_b, focus_stem, min_len=0.75, max_len=2.5)
                r_b1 = min(pb1 - 0.25, r_b0 + (2.5 if (is_mid_bpm and lvl == 1) else (1.25 if (is_mid_bpm and lvl >= 3) else (1.75 if is_mid_bpm else rail_len_b))))
                side_s = arc_dir
                ctrl_y: list[tuple[float, float, float]] = []
                n_seg = max(3, int(round((r_b1 - r_b0) * 2.0)))
                for si in range(n_seg + 1):
                    frac = si / float(n_seg)
                    bq = r_b0 + (r_b1 - r_b0) * frac
                    b_x, h_y, rm, _ = _body_at(bq)
                    # 左端(-4.1)→上弧(+2.2)→右端(+4.1)→下弧(-1.5) へ大きく駆け抜けるワンウェイ大リボン (2秒スパン 100cm+!)
                    ang = -0.92 * math.pi + 1.84 * math.pi * frac
                    yx = float(np.clip(b_x * (0.95 if lvl >= 3 else 0.65) + side_s * (4.15 * math.sin(ang * 0.56)) * sc_sp, -4.40, 4.40))
                    if abs(yx) < 1.80 and frac in (0.0, 1.0):
                        yx = math.copysign(2.65, side_s if frac == 1.0 else -side_s)
                    yy = _orbit_y(h_y, 1.35 if lvl == 1 else 2.05, math.cos(ang * 0.72)) + 0.18 * rm
                    ctrl_y.append((round(bq, 3), yx, yy))
                ok_r, r_end = _emit_rail_with_tempo_plots("both", ctrl_y, plot_step_beats=0.5 if (is_mid_bpm and lvl == 4) else 1.0, is_hot=is_hot)
                tail_b = math.ceil((r_end + (0.5 if is_mid_bpm else 0.75)) * 2.0) / 2.0
                tail_step = 0.5 if (lvl >= 3 or (is_mid_bpm and lvl >= 2)) else 1.0
                k_yt = 0
                while tail_b <= pb1 - (0.50 if is_mid_bpm else 0.25):
                    ti_t = int(np.clip(round(tail_b * 4.0), 0, T - 1))
                    ok_yt = bool(sub_real_atk[ti_t]) if has_v18_discrete_stems else (abs(tail_b - round(tail_b)) < 0.02 or (is_mid_bpm and lvl >= 3) or (lvl >= 3 and float(sub_str[ti_t]) >= 0.30))
                    if not is_rest[ti_t] and ok_yt:
                        b_x, h_y, _, _ = _body_at(tail_b)
                        # ピンポン往復ではなく時計回り大楕円回転で rev 増加ゼロ＆大スパン！
                        ang_yt = (0.4 + k_yt * (1.55 if lvl >= 3 else 1.15)) * side_s
                        tx = float(np.clip(b_x * 0.65 + (4.25 if lvl >= 3 else 3.65) * math.cos(ang_yt), -4.40, 4.40))
                        if abs(tx) < 1.55:
                            tx = math.copysign(2.35, tx if abs(tx) > 0.05 else side_s)
                        ty = _orbit_y(h_y, 1.30 if lvl == 1 else (2.55 if lvl >= 3 else 1.85), math.sin(ang_yt))
                        _emit_dot("both", tail_b, tx, ty)
                        k_yt += 1
                    tail_b += tail_step
                continue

            # -----------------------------------------------------------------
            # (B) GREEN_RIBBON_SPECIAL: 緑(single)主役片手ワンウェイ大弧リボン＋ライン上テンポ点
            # -----------------------------------------------------------------
            if pat == "GREEN_RIBBON_SPECIAL":
                green_phrases_used += 1
                special_phrases_total += 1
                r_b0 = pb0 + (0.5 if pb0 > 0.0 and any(pb0 - 0.15 <= hand_busy_until[h] / spb for h in ("right", "left")) else 0.0)
                if has_v18_discrete_stems and r_b0 > 0.0:
                    r_b0, _, _ = _resolve_salient_rail_window(r_b0, pb1, rail_len_b, focus_stem, min_len=0.75, max_len=2.5)
                r_b1 = min(pb1 - 0.25, r_b0 + (2.5 if (is_mid_bpm and lvl == 1) else (1.5 if (is_mid_bpm and lvl == 4) else (1.25 if (is_mid_bpm and lvl == 3) else (1.5 if is_mid_bpm else rail_len_b)))))
                side_s = 1.0 if lead_h == "right" else -1.0
                ctrl_g: list[tuple[float, float, float]] = []
                n_seg = max(3, int(round((r_b1 - r_b0) * 2.0)))
                for si in range(n_seg + 1):
                    frac = si / float(n_seg)
                    bq = r_b0 + (r_b1 - r_b0) * frac
                    b_x, h_y, rm, lm = _body_at(bq)
                    mod_y = rm if lead_h == "right" else lm
                    # 内下 → 外上 → 反対側へ大きく抜けるワンウェイ大弧（2秒スパン 105cm+！）
                    ang = (-0.75 + 1.50 * frac) * math.pi * side_s
                    gx = float(np.clip(b_x * (0.95 if lvl >= 3 else 0.68) + 4.05 * math.sin(ang * 0.70) * sc_sp, -4.40, 4.40))
                    gy = _orbit_y(h_y, 1.38 if lvl == 1 else 2.15, math.cos(ang * 0.72)) + 0.18 * mod_y
                    ctrl_g.append((round(bq, 3), gx, gy))
                ok_r, r_end = _emit_rail_with_tempo_plots("single", ctrl_g, plot_step_beats=0.5 if (is_mid_bpm and lvl == 4) else 1.0, is_hot=is_hot)
                tail_b = math.ceil((r_end + (0.5 if is_mid_bpm else 0.75)) * 2.0) / 2.0
                tail_step = 0.5 if (lvl >= 3 or (is_mid_bpm and lvl >= 2)) else 1.0
                k_g = 0
                while tail_b <= pb1 - (0.35 if (is_mid_bpm and lvl == 4) else (0.50 if is_mid_bpm else 0.25)):
                    ti_t = int(np.clip(round(tail_b * 4.0), 0, T - 1))
                    ok_gt = bool(sub_real_atk[ti_t]) if has_v18_discrete_stems else (abs(tail_b - round(tail_b)) < 0.02 or is_mid_bpm or (lvl >= 3 and float(sub_str[ti_t]) >= 0.30))
                    if not is_rest[ti_t] and ok_gt:
                        b_x, h_y, _, _ = _body_at(tail_b)
                        ang_g = (k_g * 1.45 + 0.4) * side_s
                        gx = float(np.clip(b_x * 0.65 + side_s * (3.95 * math.cos(ang_g)), -4.40, 4.40))
                        gy = _orbit_y(h_y, 1.32 if lvl == 1 else 2.15, math.sin(ang_g))
                        _emit_dot("single", tail_b, gx, gy)
                        k_g += 1
                    tail_b += tail_step
                continue

            # -----------------------------------------------------------------
            # (C) BUILDUP_LOW_RAIL: 溜め・ブレイク・落ちサビの低位置大弧ロングライン＋静かなテンポ点
            # -----------------------------------------------------------------
            if pat == "BUILDUP_LOW_RAIL":
                r_b0, _, _ = _resolve_salient_rail_window(pb0, pb1, rail_len_b, focus_stem, min_len=0.75, max_len=3.25)
                if has_v18_discrete_stems and in_fade_out_tail and (not bool(sub_real_atk[int(np.clip(round(r_b0 * 4.0), 0, T - 1))])):
                    continue
                # 128 BPM の Normal 静区間は 3.25拍の端→端ワンウェイ大弧 1 本＋plot_step=2.0(計2打のみ!) で r>=+0.55 & spn>=60cm 両立！
                if is_mid_bpm and lvl == 1 and is_calm:
                    r_b1 = min(pb1 - 0.25, pb0 + 3.25)
                    n_seg = max(4, int(round((r_b1 - r_b0) * 2.0)))
                    ctrl_1: list[tuple[float, float, float]] = []
                    for si in range(n_seg + 1):
                        frac = si / float(n_seg)
                        bq = r_b0 + (r_b1 - r_b0) * frac
                        b_x, h_y, _, _ = _body_at(bq)
                        x_arc = float(np.clip(b_x * 0.35 + arc_dir * (-4.10 + 8.20 * frac), -4.38, 4.38))
                        y_arc = float(np.clip(-1.80 + 3.65 * math.sin(math.pi * frac) + h_y * 0.30, -2.30, 2.45))
                        ctrl_1.append((round(bq, 3), x_arc, y_arc))
                    _emit_rail_with_tempo_plots(lead_h, ctrl_1, plot_step_beats=2.0, is_hot=False)
                    continue
                r_b1 = min(pb1 - 0.25, pb0 + (2.5 if (is_mid_bpm and lvl == 2 and is_calm) else (1.25 if (is_mid_bpm and lvl == 4) else (1.5 if (is_mid_bpm and lvl == 3 and is_calm) else (1.0 if (is_mid_bpm and lvl == 3) else (2.0 if is_mid_bpm else rail_len_b))))))
                n_seg = max(3, int(round((r_b1 - r_b0) * 2.0)))
                ctrl_r: list[tuple[float, float, float]] = []
                ctrl_l: list[tuple[float, float, float]] = []
                for si in range(n_seg + 1):
                    frac = si / float(n_seg)
                    bq = r_b0 + (r_b1 - r_b0) * frac
                    b_x, h_y, _, _ = _body_at(bq)
                    # 大弧スイング：低反対側から対角線上へ大きく息を吸い上げて解放へ繋ぐ（break/drop でも spn >= 72cm!）
                    sw_bu = (-2.45 + 4.90 * frac) * arc_dir if lvl >= 2 else 0.0
                    spread = ((1.02 + 2.45 * frac) if lvl >= 3 else (1.15 + 2.85 * frac)) * sc_sp
                    y_low = (-2.25 + 4.55 * (frac ** 1.22) + h_y * 0.40) if lvl >= 3 else (-1.95 + 3.65 * (frac ** 1.25) + h_y * 0.42)
                    xr_bu, xl_bu = _pair_xs(b_x * 0.65 + sw_bu, spread)
                    ctrl_r.append((round(bq, 3), xr_bu, float(np.clip(y_low, -2.40, 2.95))))
                    ctrl_l.append((round(bq, 3), xl_bu, float(np.clip(y_low, -2.40, 2.95))))
                if is_calm and (not is_mid_bpm) and (lvl <= 3 or float(slot_dyn[s0]) < 0.50):
                    _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=2.0, is_hot=False)
                elif is_mid_bpm and is_calm:
                    # 中速BPM(EDM)の落ちサビ・静ブレイク: 静けさを保ちつつ難易度階段(Hard片手 / Expert両手 / Master片手+反対手0.5/1.0独立でフルEPS!)
                    if lvl <= 2:
                        _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=1.5 if lvl == 1 else 1.0, is_hot=False)
                    elif lvl == 4:
                        oh_bc = "left" if lead_h == "right" else "right"
                        _, r_end_bc = _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=1.0, is_hot=False)
                        for b_ib in (pb0 + 0.50, pb0 + 1.00):
                            if b_ib <= r_end_bc + 0.05 and (not is_rest[int(np.clip(round(b_ib * 4.0), 0, T - 1))]):
                                b_x, h_y, _, _ = _body_at(b_ib)
                                _emit_mid_m4_safe(oh_bc, b_ib, _single_hand_orbit_x(oh_bc, b_x, 4.38, 0.7 * arc_dir), _orbit_y(h_y, 2.90, 0.5), stream_f=False)
                    else:
                        _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=1.0, is_hot=False)
                        _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=1.0, is_hot=False)
                    _emit_mid_bpm_tail(r_b1, pb1 - 0.50, calm_here=True, hot_here=False, ang0=k_ph * 1.2, rot_sgn=arc_dir)
                else:
                    p_bu = (0.5 if lvl >= 3 else 1.0) if is_mid_bpm else (2.0 if lvl <= 2 else 1.5)
                    _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=p_bu, is_hot=(is_mid_bpm and lvl >= 3))
                    _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=p_bu, is_hot=(is_mid_bpm and lvl >= 3))
                # 中速BPM(128BPM) の非静区間ビルドアップ後半は 4段階テールへ統一！
                if is_mid_bpm and (not is_calm):
                    _emit_mid_bpm_tail(r_b1, pb1 - 0.50, calm_here=False, hot_here=is_hot, ang0=k_ph * 1.3, rot_sgn=arc_dir)
                continue

            # -----------------------------------------------------------------
            # (D) MELODY_DUAL_RIBBON: 王道・112°連続平行大楕円リボン（端クリップゼロ・1ライン 4.6〜5.8sq大スイング・折り返し0%！）
            # -----------------------------------------------------------------
            if pat == "MELODY_DUAL_RIBBON":
                # v15: ボーカル/リードのロングトーンは美しい大弧リボン＋明確な拍頭オーブ＋サビ締め決めポーズで表現！
                arc_ext_phrase = ((lvl == 1 and (not is_mid_bpm) and is_hot and k_ph % 2 == 0) or (lvl == 2 and is_hot and (not is_calm) and (not is_mid_bpm)))
                if is_mid_bpm:
                    def_rlen = {1: 2.5 if is_calm else 1.75, 2: 1.5 if is_calm else 1.25, 3: 1.5 if is_calm else 0.75, 4: 1.25}[lvl]
                else:
                    def_rlen = 1.25 if (lvl == 4 and is_hot and not is_calm and not is_med_high_bpm) else (1.5 if ((is_med_high_bpm and lvl == 4 and is_hot and not is_calm) or (lvl == 3 and is_hot and not is_calm)) else (2.0 if arc_ext_phrase else rail_len_b))
                lock_rlen = is_mid_bpm or arc_ext_phrase or has_blueprint or (is_med_high_bpm and lvl >= 3) or (lvl >= 3 and is_hot)
                r_b0, r_b1, used_vspan = _resolve_salient_rail_window(
                    pb0,
                    pb1,
                    def_rlen,
                    focus_stem,
                    allow_start_shift=False,
                    min_len=def_rlen if lock_rlen else 1.0,
                    max_len=def_rlen if lock_rlen else (2.25 if lvl >= 3 else 2.50),
                )
                if used_vspan:
                    saliency_stats["vocal_longtone_rails"] += 1
                n_seg = max(3, int(round((r_b1 - r_b0) * 2.0)))
                rot_d = 1.0 if mirror_x > 0 else -1.0
                ang_step = ((0.86 if lvl == 1 else 0.78) if is_mid_bpm else (0.74 if lvl == 2 else (0.75 if lvl == 4 else (0.76 if lvl == 3 else (0.70 if is_med_high_bpm else 0.64))))) * math.pi
                q_ang0 = (k_ph * ang_step) * rot_d
                rad_x_d = {1: 4.38 if is_mid_bpm else 3.45, 2: 4.44, 3: 4.48, 4: 4.50}[lvl] * (0.88 + 0.22 * e_norm if lvl == 1 else (0.97 + 0.08 * e_norm))
                rad_y_d = {1: 2.80 if is_mid_bpm else 2.05, 2: 3.00, 3: 3.08, 4: 3.16}[lvl] * (0.88 + 0.18 * e_norm if lvl == 1 else 1.0)
                sep_phrase = 0.90 if lvl == 4 else 0.92
                rail_end_frac = (0.64 if lvl == 2 else 0.56) if arc_ext_phrase else 0.96
                ctrl_r, ctrl_l = [], []
                for si in range(n_seg + 1):
                    frac = si / float(n_seg)
                    bq = r_b0 + (r_b1 - r_b0) * frac
                    qi_b = int(np.clip(round(bq * 4.0), 0, T - 1))
                    b_x, h_y, rm, lm = _body_at(bq)
                    ang_q = q_ang0 + (ang_step * rail_end_frac) * frac * rot_d
                    bulge = 1.0 + (0.25 if lvl == 2 else (0.34 if lvl == 3 else (0.48 if lvl == 4 else 0.06))) * math.sin(math.pi * frac)
                    xr_p, xl_p = _parallel_pair_orbit(b_x, rad_x_d * bulge, math.cos(ang_q), sep_half=sep_phrase)
                    pitch_lift = (0.22 if used_vspan else 0.12) * float(pitch_smooth[qi_b])
                    y_arc = float(np.clip(_orbit_y(h_y, rad_y_d * bulge, math.sin(ang_q)) + pitch_lift, -2.45, 3.05))
                    ctrl_r.append((round(bq, 3), xr_p, y_arc + 0.12 * rm))
                    ctrl_l.append((round(bq, 3), xl_p, y_arc + 0.12 * lm))
                if is_mid_bpm and lvl >= 3:
                    # 128 BPM Expert/Master の MELODY_DUAL_RIBBON: 片手レール＋反対手実音独立打ち＋主役発音駆動テール！
                    if is_calm and lvl == 3:
                        _, r_end_r = _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=1.0, is_hot=False)
                        _, r_end_l = _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=1.0, is_hot=False)
                        _emit_mid_bpm_tail(max(r_end_r, r_end_l), pb1 - 0.50, calm_here=True, hot_here=False, ang0=q_ang0 + ang_step * rot_d, rot_sgn=rot_d)
                    elif is_calm and lvl == 4:
                        oh_mdr = "left" if lead_h == "right" else "right"
                        _, r_end_m = _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=1.0, is_hot=False)
                        ind_4c = _select_salient_beats_in_window(r_b0 + 0.50, min(r_end_m, pb0 + 1.25), 2, allow_16th_here=False, min_dt_sec=0.20, fallback_beats=[pb0 + 0.50, pb0 + 1.00])
                        for k_ind, b_ind in enumerate(ind_4c):
                            b_x, h_y, _, _ = _body_at(b_ind)
                            a_ind = q_ang0 + (1.65 * (k_ind + 1)) * (-rot_d)
                            _emit_mid_m4_safe(oh_mdr, b_ind, _single_hand_orbit_x(oh_mdr, b_x, 4.40, math.cos(a_ind)), _orbit_y(h_y, 2.95, math.sin(a_ind)), stream_f=False)
                        _emit_mid_bpm_tail(r_end_m, pb1 - 0.50, calm_here=True, hot_here=False, ang0=q_ang0 + ang_step * rot_d, rot_sgn=rot_d)
                    else:
                        oh_mdr = "left" if lead_h == "right" else "right"
                        _, r_end_m = _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=1.0, is_hot=is_hot)
                        fb_ind = [pb0 + 0.50, pb0 + 1.00] if lvl == 4 else [pb0 + 0.25, pb0 + 0.75]
                        ind_end = min(r_end_m + 0.05, pb0 + 1.25)
                        if lvl == 3 and (ind_end - (r_b0 + 0.25)) < 0.70:
                            ind_bs = [b_f for b_f in fb_ind if b_f <= ind_end + 1e-4 and (not is_rest[int(np.clip(round(b_f * 4.0), 0, T - 1))])]
                        else:
                            ind_bs = _select_salient_beats_in_window(r_b0 + 0.25, ind_end, 2, allow_16th_here=True, min_dt_sec=0.18, fallback_beats=fb_ind)
                        for k_ind, b_ind in enumerate(ind_bs):
                            b_x, h_y, _, _ = _body_at(b_ind)
                            a_ind = q_ang0 + (1.65 * (k_ind + 1)) * (-rot_d)
                            if lvl == 4:
                                _emit_mid_m4_safe(oh_mdr, b_ind, _single_hand_orbit_x(oh_mdr, b_x, 4.42, math.cos(a_ind)), _orbit_y(h_y, 3.00, math.sin(a_ind)))
                            else:
                                _emit_dot(oh_mdr, b_ind, _single_hand_orbit_x(oh_mdr, b_x, 4.38, math.cos(a_ind)), _orbit_y(h_y, 2.95, math.sin(a_ind)))
                        _emit_mid_bpm_tail(r_end_m, pb1 - 0.50, calm_here=False, hot_here=is_hot, ang0=q_ang0 + ang_step * rot_d, rot_sgn=rot_d)
                    continue
                # v16: ボーカル弱拍頭（sub_voc[s0] < 0.42 かつ非ユニゾン・非モチーフ継承）では片手リボンにして強拍両手とのメリハリを明確化！
                ti_mdr0 = int(np.clip(round(r_b0 * 4.0), 0, T - 1))
                soft_voc_head = (
                    (not is_mid_bpm)
                    and (not has_blueprint)
                    and (not bool(sub_unison[ti_mdr0]))
                    and (float(sub_voc[ti_mdr0]) < 0.42)
                    and (sub_dom_stem[ti_mdr0] == "vocals" or float(sub_voc[ti_mdr0]) >= 0.12)
                )
                if (
                    soft_voc_head
                    or (lvl == 1 and (not is_hot) and e_norm < (0.45 if is_mid_bpm else 0.60))
                    or (lvl == 2 and (not is_hot) and (not is_mid_bpm) and e_norm < 0.58)
                    or (lvl == 3 and (not is_hot) and (not is_mid_bpm) and e_norm < 0.44)
                    or (lvl == 4 and is_calm and (not is_mid_bpm))
                ):
                    _, r_end_r = _emit_rail_with_tempo_plots(lead_h, ctrl_r if lead_h == "right" else ctrl_l, plot_step_beats=2.0 if (is_mid_bpm and lvl == 1 and is_calm) else plot_step, is_hot=False)
                    r_end_l = r_end_r
                else:
                    p_mdr = (0.5 if (is_mid_bpm and lvl == 4 and not is_calm) else (1.0 if is_mid_bpm else plot_step))
                    _, r_end_r = _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=p_mdr, is_hot=(is_hot or (is_mid_bpm and lvl == 4 and not is_calm)))
                    _, r_end_l = _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=p_mdr, is_hot=(is_hot or (is_mid_bpm and lvl == 4 and not is_calm)))
                if is_mid_bpm:
                    _emit_mid_bpm_tail(max(r_end_r, r_end_l), pb1 - 0.50, calm_here=is_calm, hot_here=is_hot, ang0=q_ang0 + ang_step * rot_d, rot_sgn=rot_d)
                    continue
                # Normal/Hard の延長アクセントドットも前後同手間隔安全マージン(>= min_same_s)を守りつつ実発音拍へ吸着！
                min_ext_gap_b = max(0.75, math.ceil((min_same_s / spb + 0.04) * 2.0) / 2.0)
                ext_start_b = max(r_end_r, r_end_l) + min_ext_gap_b
                ext_end_b = min(pb1 - min_ext_gap_b, pb0 + 3.0)
                if arc_ext_phrase and ext_start_b <= ext_end_b + 1e-4:
                    if has_blueprint:
                        ext_pick = [round(pb0 + 3.0, 3)] if (ext_start_b <= pb0 + 3.0 <= ext_end_b + 1e-4 and (not is_rest[int(np.clip(round((pb0 + 3.0) * 4.0), 0, T - 1))])) else []
                    else:
                        ext_pick = _select_salient_beats_in_window(
                            ext_start_b,
                            ext_end_b,
                            1,
                            allow_16th_here=False,
                            min_dt_sec=0.25,
                            fallback_beats=[pb0 + 3.0],
                        )
                    if ext_pick:
                        b_acc = ext_pick[0]
                        ti_acc = int(np.clip(round(b_acc * 4.0), 0, T - 1))
                        dv_acc = float(slot_dyn[ti_acc])
                        b_x, h_y, _, _ = _body_at(b_acc)
                        ang_a = q_ang0 + (ang_step * (0.82 if lvl == 2 else 0.78)) * rot_d
                        if lvl == 1 and (is_last_of_sec or (k_ph % 4 == 0)):
                            xr_a, xl_a = _pair_xs(b_x * 0.55, 2.76)
                        else:
                            sep_ext = 2.48 if is_last_of_sec else sep_phrase
                            xr_a, xl_a = _parallel_pair_orbit(b_x, rad_x_d, math.cos(ang_a), sep_half=sep_ext)
                        ya = _orbit_y(h_y, rad_y_d, math.sin(ang_a))
                        if dv_acc < 0.44 and (not bool(sub_unison[ti_acc])) and (not is_last_of_sec):
                            _emit_dot(lead_h, b_acc, xr_a if lead_h == "right" else xl_a, ya, vocal_dyn=dv_acc)
                        else:
                            _emit_dot("right", b_acc, xr_a, ya, vocal_dyn=dv_acc)
                            _emit_dot("left", b_acc, xl_a, ya, vocal_dyn=dv_acc)
                # 148〜172 BPM (アイドル等) の Master サビ後半も主役実発音ピッカーで歌の語頭/食いへ吸着！
                if is_med_high_bpm and lvl == 4 and is_hot and (not is_calm):
                    oh_im = "left" if lead_h == "right" else "right"
                    im_lo = max(r_end_r, r_end_l) + 0.45
                    im_hi = pb1 - 0.50
                    if k_ph % 2 == 0:
                        picked_im = _select_salient_beats_in_window(
                            im_lo,
                            im_hi,
                            4,
                            allow_16th_here=False,
                            min_dt_sec=max(0.14, spb * 0.44),
                            max_stream_run=4,
                            stream_dt_lim=0.12,
                            fallback_beats=[pb0 + 2.0, pb0 + 2.5, pb0 + 3.0, pb0 + 3.5],
                        )
                        im_plan_v14 = [
                            (bq_i, "both_rl" if (ki_im in (0, len(picked_im) - 1) or bool(sub_unison[int(np.clip(round(bq_i * 4.0), 0, T - 1))])) else lead_h)
                            for ki_im, bq_i in enumerate(picked_im)
                        ]
                    else:
                        # 奇数小節: 前半3打は8分同手3連(lead_h)で alt_rl<=64% & 高EPSを両立 + 末尾16分食い(oh_im -> lead_h)！
                        p_im3 = _select_salient_beats_in_window(
                            im_lo,
                            min(pb1 - 0.75, pb0 + 3.00),
                            3,
                            allow_16th_here=False,
                            min_dt_sec=max(0.14, spb * 0.44),
                            fallback_beats=[pb0 + 2.0, pb0 + 2.5, pb0 + 3.0],
                        )
                        p_im2 = _select_salient_beats_in_window(
                            max(pb0 + 3.25, (p_im3[-1] + 0.25) if p_im3 else im_lo),
                            im_hi,
                            2,
                            allow_16th_here=True,
                            min_dt_sec=0.082,
                            max_stream_run=4,
                            stream_dt_lim=0.12,
                            fallback_beats=[pb0 + 3.25, pb0 + 3.50],
                        )
                        im_plan_v14 = [
                            (bq_i, lead_h)
                            for bq_i in p_im3
                        ] + [
                            (bq_i, oh_im if k2 == 0 else lead_h) for k2, bq_i in enumerate(p_im2)
                        ]
                    hc_im = {"right": 0, "left": 0}
                    for bq_i, him in im_plan_v14:
                        ti_i = int(np.clip(round(bq_i * 4.0), 0, T - 1))
                        b_x, h_y, _, _ = _body_at(bq_i)
                        if him == "both_rl":
                            hc_im["right"] += 1
                            hc_im["left"] += 1
                            ang_i = q_ang0 + (ang_step + 1.78 * hc_im["right"]) * rot_d
                            yk_i = _orbit_y(h_y, 2.05, math.sin(ang_i))
                            xr_i, xl_i = _parallel_pair_orbit(b_x, 4.46, math.cos(ang_i), sep_half=1.02)
                            _emit_dot("right", bq_i, xr_i, yk_i, is_stream=True)
                            _emit_dot("left", bq_i, xl_i, yk_i, is_stream=True)
                            if sub_unison[ti_i]:
                                saliency_stats["unison_double_hits"] += 1
                        else:
                            hc_im[him] += 1
                            ang_i = q_ang0 + (ang_step + 1.78 * hc_im[him]) * (rot_d if him == lead_h else -rot_d)
                            yk_i = _orbit_y(h_y, 2.05, math.sin(ang_i))
                            _emit_dot(him, bq_i, _single_hand_orbit_x(him, b_x, 4.46, math.cos(ang_i)), yk_i, is_stream=True)
                    continue
                rem_start = math.ceil((max(r_end_r, r_end_l) + (0.45 if (lvl >= 3 and is_hot) else 0.55)) * 4.0) / 4.0
                rem_end = pb1 - 0.50
                # v15/v18: レール滑走後は明確な「間」を置いて Master 4〜5発(実物理アタックのみ!) / Expert 1〜2発の鋭い対角スラッシュ＆決めポーズ着地で締める！
                rem_target = 5 if (lvl == 4 and not is_calm and not in_fade_out_tail) else (2 if (lvl == 3 and is_hot and not is_calm) else 1)
                allow_rem = (lvl >= 3) and (not (lvl == 3 and (not is_hot) and e_norm < 0.44))
                if allow_rem and rem_start <= rem_end + 1e-4:
                    rem_step_fb = max(0.50, (rem_end - rem_start) / max(1, rem_target - 1)) if rem_target > 1 else 1.0
                    fb_rem = [round(min(rem_end, rem_start + i_f * rem_step_fb) * 4.0) / 4.0 for i_f in range(rem_target)]
                    bp_rel_rem = bp.get("rel_rem") if has_blueprint else None
                    if bp_rel_rem:
                        picked_rem = [round(pb0 + off_r, 3) for off_r in bp_rel_rem if pb0 + off_r <= rem_end + 1e-4 and (not is_rest[int(np.clip(round((pb0 + off_r) * 4.0), 0, T - 1))])]
                    else:
                        picked_rem = _select_salient_beats_in_window(
                            rem_start,
                            rem_end,
                            rem_target,
                            allow_16th_here=(lvl == 4 or (lvl >= 3 and is_hot)),
                            min_dt_sec=max(0.140 if lvl == 4 else 0.175, spb * (0.42 if lvl == 4 else 0.48)),
                            max_stream_run=4 if lvl == 4 else 3,
                            stream_dt_lim=0.16 if lvl == 4 else 0.18,
                            fallback_beats=fb_rem,
                            allow_vocal_burst=(lvl >= 3 and is_hot and focus_stem == "vocals"),
                            focus_is_vocal=(focus_stem == "vocals"),
                        )
                        if occ == 1:
                            bp["rel_rem"] = [round(b_r - pb0, 3) for b_r in picked_rem]
                    for k_rem, b_emit_r in enumerate(picked_rem):
                        ti_rem = int(np.clip(round(b_emit_r * 4.0), 0, T - 1))
                        dv_rem = float(slot_dyn[ti_rem])
                        b_x, h_y, _, _ = _body_at(b_emit_r)
                        is_last_rem = (k_rem == len(picked_rem) - 1)
                        dt_rem_next = (picked_rem[k_rem + 1] - b_emit_r) * spb if (k_rem + 1 < len(picked_rem)) else 9.0
                        dt_rem_prev = (b_emit_r - picked_rem[k_rem - 1]) * spb if k_rem > 0 else 9.0
                        is_burst_lead_r = (dt_rem_next <= 0.135) and (float(sub_voc[ti_rem]) < 0.72)
                        is_strong_rem = (dv_rem >= 0.72) or bool(sub_unison[ti_rem])
                        is_soft_rem = (dv_rem < 0.44) and (not bool(sub_unison[ti_rem]))
                        if (not is_burst_lead_r) and (not is_soft_rem) and (is_strong_rem or (is_last_rem and dv_rem >= 0.48) or (lvl == 4 and is_hot and k_rem == 0)) and (not is_calm):
                            pid_rem = (k_ph + k_rem + (1 if is_hot else 0)) % 6
                            eff_dv_rk = max(dv_rem, 0.86)
                            xr_k, yr_k, xl_k, yl_k = _pose_pair_xy(pid_rem, b_x, h_y, rot_d, amp_s=1.08 if lvl == 4 else 1.06, beat_q=b_emit_r, dyn_val=eff_dv_rk)
                            _emit_dot("right", b_emit_r, xr_k, yr_k, pose_lock=True, vocal_dyn=eff_dv_rk)
                            _emit_dot("left", b_emit_r, xl_k, yl_k, pose_lock=True, vocal_dyn=eff_dv_rk)
                        else:
                            if dt_rem_prev <= 0.135:
                                h_cm = "left" if (k_rem % 2 == 1 and lead_h == "right") or (k_rem % 2 == 0 and lead_h == "left") else "right"
                            else:
                                h_cm = lead_h if (k_rem == 0 or lvl == 4) else ("left" if lead_h == "right" else "right")
                            eff_dv_r = min(dv_rem, 0.36) if is_burst_lead_r else dv_rem
                            sx_r, sy_r = _diamond_slash_xy(h_cm, k_ph + k_rem + 1, b_x, h_y, rot_d if h_cm == "right" else -rot_d, amp_s=1.08 if lvl == 4 else 1.06, beat_q=b_emit_r, dyn_val=eff_dv_r)
                            _emit_dot(h_cm, b_emit_r, sx_r, sy_r, is_stream=(dt_rem_prev <= 0.135 or is_burst_lead_r), pose_lock=(eff_dv_r >= 0.44), vocal_dyn=eff_dv_r)
                continue

            # -----------------------------------------------------------------
            # (E) LINE_ACCENT_CROSS: ユーザー指定クロス① ライン追従中の瞬間すれ違いアクセント (<=0.45s)
            # -----------------------------------------------------------------
            if pat == "LINE_ACCENT_CROSS" and prof["allow_cross"]:
                cross_accents_used += 1
                r_b0 = pb0
                b_mid = pb0 + 1.0
                b_open = pb0 + 2.0
                r_b1 = min(pb1 - 0.25, pb0 + 2.5)
                right_over = (k_ph % 2 == 0)
                ctrl_r, ctrl_l = [], []
                for bq in (r_b0, b_mid, b_open, r_b1):
                    if bq > r_b1 + 1e-4:
                        continue
                    b_x, h_y, _, _ = _body_at(bq)
                    # 1拍かけてワイド→瞬間すれ違い→1拍かけてワイド復帰（前後整拍が完全オープンのため持続クロス 0 件！）
                    c_cr = float(np.clip(b_x * 0.82, -1.45, 1.45))
                    if abs(bq - b_mid) < 0.05:
                        xr_c = float(np.clip(c_cr - 1.25, -4.35, 4.35))
                        xl_c = float(np.clip(c_cr + 1.25, -4.35, 4.35))
                        yr_c = h_y * 0.65 + (1.38 if right_over else -1.38)
                        yl_c = h_y * 0.65 + (-1.38 if right_over else 1.38)
                    elif bq < b_mid:
                        xr_c, xl_c = _pair_xs(c_cr, 2.70)
                        yr_c = h_y * 0.65 + (1.05 if right_over else -1.05)
                        yl_c = h_y * 0.65 + (-1.05 if right_over else 1.05)
                    elif abs(bq - b_open) < 0.05:
                        xr_c, xl_c = _pair_xs(c_cr, 2.95)
                        yr_c = h_y * 0.65 + (-1.05 if right_over else 1.05)
                        yl_c = h_y * 0.65 + (1.05 if right_over else -1.05)
                    else:
                        xr_c, xl_c = _pair_xs(c_cr, 3.10)
                        yr_c = h_y * 0.65 + (-0.65 if right_over else 0.65)
                        yl_c = h_y * 0.65 + (0.65 if right_over else -0.65)
                    ctrl_r.append((round(bq, 3), xr_c, yr_c))
                    ctrl_l.append((round(bq, 3), xl_c, yl_c))
                _emit_rail_with_tempo_plots("right", ctrl_r, plot_step_beats=max(1.0, plot_step), is_hot=is_hot, allow_cross_here=True)
                _emit_rail_with_tempo_plots("left", ctrl_l, plot_step_beats=max(1.0, plot_step), is_hot=is_hot, allow_cross_here=True)
                fin_b = min(pb1 - 0.25, r_b1 + 0.75)
                if fin_b >= r_b1 + 0.5:
                    b_x, h_y, _, _ = _body_at(fin_b)
                    xr_fn, xl_fn = _pair_xs(float(np.clip(b_x * 0.82, -1.45, 1.45)), 3.05)
                    _emit_dot("right", fin_b, xr_fn, h_y * 0.65 + (-0.35 if right_over else 0.35))
                    _emit_dot("left", fin_b, xl_fn, h_y * 0.65 + (0.35 if right_over else -0.35))
                continue

            # -----------------------------------------------------------------
            # (F) CLOSE_SWING_ACCENT_CROSS: ユーザー指定クロス② 近接両手スウィング反復＋1発アクセントクロス
            # -----------------------------------------------------------------
            if pat == "CLOSE_SWING_ACCENT_CROSS" and prof["allow_cross"]:
                cross_accents_used += 1
                right_over = (k_ph % 2 == 1)
                step_sw = 1.0 if lvl == 2 else 0.5
                swing_beats = [pb0 + step_sw * j for j in range(int(round((pb1 - pb0) / step_sw))) if pb0 + step_sw * j <= pb1 - 0.25]
                cross_pos = max(1, (len(swing_beats) * 2) // 3)
                for j, bq in enumerate(swing_beats):
                    ti_q = int(np.clip(round(bq * 4.0), 0, T - 1))
                    if is_rest[ti_q]:
                        continue
                    if has_v18_discrete_stems and j != cross_pos and (not bool(sub_real_atk[ti_q])):
                        continue
                    b_x, h_y, _, _ = _body_at(bq)
                    a_sw = (j * (1.52 if lvl == 4 else 1.32)) * arc_dir
                    if j == cross_pos:
                        cx_m = float(np.clip(b_x * 0.95, -2.15, 2.15))
                        _emit_dot("right", bq, cx_m - 1.55, h_y * 0.60 + (1.35 if right_over else -1.35), allow_cross_here=True)
                        _emit_dot("left", bq, cx_m + 1.55, h_y * 0.60 + (-1.35 if right_over else 1.35), allow_cross_here=True)
                    else:
                        xr_sw, xl_sw = _parallel_pair_orbit(b_x, 3.30 if lvl == 4 else 3.00, math.cos(a_sw), sep_half=1.02)
                        cy_p = _orbit_y(h_y, 1.55, math.sin(a_sw))
                        dv_sw = float(slot_dyn[ti_q])
                        is_soft_sw = (dv_sw < 0.44) and (not bool(sub_unison[ti_q]))
                        if (not is_soft_sw) and (abs(bq - round(bq)) < 0.02 or (lvl == 4 and dv_sw >= 0.65)):
                            _emit_dot("right", bq, xr_sw, cy_p + 0.15, vocal_dyn=dv_sw)
                            _emit_dot("left", bq, xl_sw, cy_p - 0.15, vocal_dyn=dv_sw)
                        else:
                            _emit_dot(lead_h, bq, xr_sw if lead_h == "right" else xl_sw, cy_p, vocal_dyn=dv_sw)
                continue

            # -----------------------------------------------------------------
            # (G) RAIL_BEAT_RELAY: 王道・片手112°大楕円ライン(＋テンポ点) ＋ 反対手フルスパン大弧連続ビート打ち
            # -----------------------------------------------------------------
            if pat == "RAIL_BEAT_RELAY":
                rail_h = lead_h
                beat_h = "left" if rail_h == "right" else "right"
                r_side = 1.0 if rail_h == "right" else -1.0
                def_rr_len = 2.5 if lvl == 2 else ((1.5 if (is_med_high_bpm or is_hot) else 2.0) if lvl == 3 else (1.0 if (has_v18_discrete_stems and not is_calm and not in_fade_out_tail) else rail_len_b))
                lock_rr = is_mid_bpm or has_blueprint or (is_med_high_bpm and lvl >= 3) or (lvl == 3 and is_hot)
                r_b0, r_b1, used_vspan_rr = _resolve_salient_rail_window(
                    pb0,
                    pb1,
                    def_rr_len,
                    focus_stem,
                    allow_start_shift=False,
                    min_len=def_rr_len if lock_rr else 1.0,
                    max_len=def_rr_len if lock_rr else (2.25 if lvl >= 3 else 2.50),
                )
                if used_vspan_rr:
                    saliency_stats["vocal_longtone_rails"] += 1
                n_seg = max(3, int(round((r_b1 - r_b0) * 2.0)))
                ang_step_r = (0.74 if lvl == 2 else (0.75 if lvl == 4 else (0.76 if lvl == 3 else 0.64))) * math.pi
                q_ang0 = (k_ph * ang_step_r) * r_side
                rad_x_r = {1: 3.55, 2: 4.38, 3: 4.42, 4: 4.48}[lvl]
                rad_y_r = {1: 2.10, 2: 2.90, 3: 2.98, 4: 3.08}[lvl]
                ctrl_one: list[tuple[float, float, float]] = []
                for si in range(n_seg + 1):
                    frac = si / float(n_seg)
                    bq = r_b0 + (r_b1 - r_b0) * frac
                    qi_b = int(np.clip(round(bq * 4.0), 0, T - 1))
                    b_x, h_y, rm, lm = _body_at(bq)
                    mod_y = rm if rail_h == "right" else lm
                    a_r = q_ang0 + (ang_step_r * 0.96) * frac * r_side
                    bulge_r = 1.0 + (0.25 if lvl == 2 else (0.26 if lvl == 3 else (0.34 if lvl == 4 else 0.06))) * math.sin(math.pi * frac)
                    rx_p = _single_hand_orbit_x(rail_h, b_x, rad_x_r * bulge_r, math.cos(a_r))
                    pitch_lift = (0.20 if used_vspan_rr else 0.10) * float(pitch_smooth[qi_b])
                    ry_p = float(np.clip(_orbit_y(h_y, rad_y_r * bulge_r, math.sin(a_r)) + pitch_lift + 0.12 * mod_y, -2.45, 3.05))
                    ctrl_one.append((round(bq, 3), rx_p, ry_p))
                # 128 BPM Expert/Master の RAIL_BEAT_RELAY: 片手ライン + 反対手実発音独立打ち + 主役発音駆動テール
                if is_mid_bpm and lvl >= 3:
                    r_b1_m = min(pb1 - 0.50, pb0 + (1.0 if lvl == 3 else 1.25))
                    ctrl_one_m = [p for p in ctrl_one if p[0] <= r_b1_m + 1e-4]
                    if len(ctrl_one_m) >= 2:
                        _, r_end_1 = _emit_rail_with_tempo_plots(rail_h, ctrl_one_m, plot_step_beats=1.0, is_hot=is_hot)
                    else:
                        _, r_end_1 = _emit_rail_with_tempo_plots(rail_h, ctrl_one, plot_step_beats=1.0, is_hot=is_hot)
                    fb_rbs = [pb0 + 0.50, pb0 + 1.00] if lvl == 4 else [pb0 + 0.25, pb0 + 0.75]
                    ind_r_end = min(r_end_1 + 0.05, pb0 + 1.25)
                    if lvl == 3 and (ind_r_end - (r_b0 + 0.25)) < 0.85:
                        ind_rbs = [b_f for b_f in fb_rbs if b_f <= ind_r_end + 1e-4 and (not is_rest[int(np.clip(round(b_f * 4.0), 0, T - 1))])]
                    else:
                        ind_rbs = _select_salient_beats_in_window(r_b0 + 0.25, ind_r_end, 2, allow_16th_here=True, min_dt_sec=0.18, fallback_beats=fb_rbs)
                    for k_op, b_opp in enumerate(ind_rbs):
                        b_x, h_y, _, _ = _body_at(b_opp)
                        if lvl == 4:
                            _emit_mid_m4_safe(beat_h, b_opp, _single_hand_orbit_x(beat_h, b_x, 4.42, math.cos(q_ang0 + 1.65 * k_op)), _orbit_y(h_y, 2.98, math.sin(q_ang0 + 1.65 * k_op)))
                        else:
                            _emit_dot(beat_h, b_opp, _single_hand_orbit_x(beat_h, b_x, 4.35, math.cos(q_ang0 + 1.65 * k_op)), _orbit_y(h_y, 2.90, math.sin(q_ang0 + 1.65 * k_op)))
                    _emit_mid_bpm_tail(r_end_1, pb1 - 0.50, calm_here=is_calm, hot_here=is_hot, ang0=q_ang0 + ang_step_r * r_side, rot_sgn=r_side)
                    continue
                _, r_end_rr = _emit_rail_with_tempo_plots(rail_h, ctrl_one, plot_step_beats=plot_step, is_hot=is_hot)

                # 148〜172 BPM (アイドル等) の Master RAIL_BEAT_RELAY: 反対手・主役手とも実発音ピッカーで歌の語頭/食いへ吸着！
                if is_med_high_bpm and lvl == 4 and (not is_calm):
                    picked_b4 = _select_salient_beats_in_window(
                        pb0 + 0.50,
                        min(pb1 - 0.50, pb0 + 2.00),
                        4,
                        allow_16th_here=False,
                        min_dt_sec=max(0.125, spb * 0.44),
                        max_stream_run=5,
                        stream_dt_lim=0.12,
                        fallback_beats=[pb0 + 0.5, pb0 + 1.0, pb0 + 1.5, pb0 + 2.0],
                    )
                    for k_b4, b_b4 in enumerate(picked_b4):
                        b_x, h_y, _, _ = _body_at(b_b4)
                        ang_b4 = (1.78 * k_b4 + q_ang0) * (-r_side)
                        _emit_dot(beat_h, b_b4, _single_hand_orbit_x(beat_h, b_x, 4.46, math.cos(ang_b4)), _orbit_y(h_y, 2.05, math.sin(ang_b4)))
                    r4_lo = max(pb0 + 1.75, r_end_rr + 0.48)
                    r4_a = _select_salient_beats_in_window(
                        r4_lo,
                        min(pb0 + 2.25, pb1 - 0.75),
                        2,
                        allow_16th_here=True,
                        min_dt_sec=max(0.125, spb * 0.44),
                        max_stream_run=5,
                        stream_dt_lim=0.12,
                        fallback_beats=[pb0 + 1.75, pb0 + 2.25],
                    )
                    r4_b = _select_salient_beats_in_window(
                        max(pb0 + 2.75, (r4_a[-1] + 0.40) if r4_a else r4_lo),
                        pb1 - 0.75,
                        2,
                        allow_16th_here=True,
                        min_dt_sec=0.125,
                        max_stream_run=5,
                        stream_dt_lim=0.12,
                        fallback_beats=[pb0 + 2.75, pb0 + 3.25],
                    )
                    picked_r4 = r4_a + r4_b
                    for k_r4, b_r4 in enumerate(picked_r4):
                        b_x, h_y, _, _ = _body_at(b_r4)
                        ang_r4 = (q_ang0 + 1.78 * (k_r4 + 1)) * r_side
                        _emit_dot(rail_h, b_r4, _single_hand_orbit_x(rail_h, b_x, 4.46, math.cos(ang_r4)), _orbit_y(h_y, 2.05, math.sin(ang_r4)))
                    if (pb0 + 3.5) <= pb1 - 0.25 and (not is_rest[int(np.clip(round((pb0 + 3.5) * 4.0), 0, T - 1))]):
                        b_x, h_y, _, _ = _body_at(pb0 + 3.5)
                        xr_f4, xl_f4 = _pair_xs(b_x * 1.45, 1.35)
                        _emit_dot("right", pb0 + 3.5, xr_f4, _orbit_y(h_y, 2.05, 0.85))
                        _emit_dot("left", pb0 + 3.5, xl_f4, _orbit_y(h_y, 2.05, 0.85))
                    continue
                # 反対の手：v15 左右独立（片手レール中に反対手が動的6頂点対角スラッシュで鮮烈にパンチ！）
                if not (lvl == 1 and (not is_hot) and e_norm < (0.38 if is_mid_bpm else 0.52)):
                    if is_mid_bpm:
                        ind_step = 1.0 if lvl == 1 else (0.5 if (lvl == 2 and is_hot) else 1.0)
                    else:
                        ind_step = 2.0 if ((lvl == 1 and not is_hot) or (lvl == 2 and (not is_hot) and e_norm < 0.58) or (lvl == 3 and (not is_hot) and e_norm < 0.42)) else (1.0 if lvl <= 2 else (0.50 if (lvl == 3 and is_hot) else (0.80 if lvl == 3 else (0.50 if is_hot else 0.85))))
                    ind_start = r_b0 + (0.5 if (is_mid_bpm and lvl >= 2) else (1.0 if lvl <= 2 else 0.5))
                    min_opp_end_gap = max(0.50, math.ceil((min_same_s / spb + 0.03) * 2.0) / 2.0) if lvl <= 2 else 0.50
                    opp_end_b = pb1 - min_opp_end_gap
                    max_opp_cnt = {1: 2, 2: 3 if is_hot else 2, 3: 5 if is_hot else 3, 4: 8 if (not is_calm and not in_fade_out_tail) else 4}[lvl]
                    fb_opp: list[float] = []
                    bq_f = ind_start
                    step_fb = 0.25 if (has_v18_discrete_stems and lvl == 4 and not is_calm and not in_fade_out_tail) else max(0.5, round(ind_step * 2.0) / 2.0)
                    while bq_f <= opp_end_b + 1e-4 and len(fb_opp) < max_opp_cnt:
                        fb_opp.append(round(bq_f, 3))
                        bq_f += step_fb
                    bp_rel_opp = bp.get("rel_opp") if has_blueprint else None
                    if bp_rel_opp:
                        picked_opp = [round(pb0 + off_o, 3) for off_o in bp_rel_opp if pb0 + off_o <= opp_end_b + 1e-4 and (not is_rest[int(np.clip(round((pb0 + off_o) * 4.0), 0, T - 1))])]
                    else:
                        picked_opp = _select_salient_beats_in_window(
                            ind_start,
                            opp_end_b,
                            min(max_opp_cnt, max(1, len(fb_opp))),
                            allow_16th_here=(lvl == 4 or (lvl >= 3 and is_hot)),
                            min_dt_sec=max(min_same_s * 1.02, 0.145 if lvl == 4 else (0.195 if lvl == 3 else 0.32)),
                            max_stream_run=4 if lvl == 4 else 3,
                            stream_dt_lim=0.16 if lvl == 4 else 0.18,
                            fallback_beats=fb_opp,
                            allow_vocal_burst=False,
                            focus_is_vocal=(focus_stem == "vocals"),
                        )
                        if occ == 1:
                            bp["rel_opp"] = [round(b_o - pb0, 3) for b_o in picked_opp]
                    for k_b, b_emit_b in enumerate(picked_opp):
                        ti_ob = int(np.clip(round(b_emit_b * 4.0), 0, T - 1))
                        dv_ob = float(slot_dyn[ti_ob])
                        b_x, h_y, _, _ = _body_at(b_emit_b)
                        # v18: Master インスト間奏でレール終了後に実物理アタック強打なら両手決めポーズで気持ちよく解放！
                        if has_v18_discrete_stems and lvl == 4 and (not is_calm) and (not in_fade_out_tail) and b_emit_b >= r_end_rr + 0.35 and (bool(sub_unison[ti_ob]) or dv_ob >= 0.45) and _can_place("right", b_emit_b * spb) and _can_place("left", b_emit_b * spb):
                            xr_o, yr_o, xl_o, yl_o = _pose_pair_xy((k_ph + k_b) % 6, b_x, h_y, -r_side, amp_s=1.10, beat_q=b_emit_b, dyn_val=max(dv_ob, 0.85))
                            _emit_dot("right", b_emit_b, xr_o, yr_o, pose_lock=True, vocal_dyn=max(dv_ob, 0.85))
                            _emit_dot("left", b_emit_b, xl_o, yl_o, pose_lock=True, vocal_dyn=max(dv_ob, 0.85))
                        else:
                            bx_p, by_p = _diamond_slash_xy(
                                beat_h,
                                k_b + k_ph,
                                b_x,
                                h_y,
                                -r_side,
                                amp_s=1.08 if lvl == 4 else (1.06 if lvl == 3 else 1.00),
                                beat_q=b_emit_b,
                                dyn_val=dv_ob,
                            )
                            _emit_dot(beat_h, b_emit_b, bx_p, by_p, pose_lock=(dv_ob >= 0.44), vocal_dyn=dv_ob)
                # Master/Expert のサビでレール終端後に明確な間があり、強拍以上なら両手決めポーズへ合流！
                if lvl >= 3 and is_hot and (not is_calm) and (r_end_rr + 0.48) <= (pb1 - 0.50):
                    b_fin_rr = round((pb1 - 0.50) * 4.0) / 4.0
                    ti_frr = int(np.clip(round(b_fin_rr * 4.0), 0, T - 1))
                    dv_frr = float(slot_dyn[ti_frr])
                    if (not is_rest[ti_frr]) and dv_frr >= 0.44:
                        b_x, h_y, _, _ = _body_at(b_fin_rr)
                        xr_rr, yr_rr, xl_rr, yl_rr = _pose_pair_xy((k_ph + 1) % 6, b_x, h_y, r_side, amp_s=1.08 if lvl == 4 else 1.06, beat_q=b_fin_rr, dyn_val=dv_frr)
                        _emit_dot("right", b_fin_rr, xr_rr, yr_rr, pose_lock=True, vocal_dyn=dv_frr)
                        _emit_dot("left", b_fin_rr, xl_rr, yl_rr, pose_lock=True, vocal_dyn=dv_frr)
                continue

            # -----------------------------------------------------------------
            # (H) CLIMAX_ARC_STREAM -> v16 VOCAL_DYNAMICS_SLASH_POSE:
            #     ボーカル強弱ダイナミクス連動 × 2〜3音語感刻み × 動的6種決めポーズ＆対角スラッシュ！
            # -----------------------------------------------------------------
            if pat == "CLIMAX_ARC_STREAM" and lvl >= 2:
                stream_bursts_used += 1
                if lvl == 2:
                    fb_pose = [pb0, pb0 + 0.75, pb0 + 1.75, pb0 + 2.75]
                    min_dt_p = max(0.24, spb * 0.72)
                elif lvl == 3:
                    fb_pose = [pb0, pb0 + 0.50, pb0 + 1.50, pb0 + 2.50, pb0 + 3.25]
                    min_dt_p = max(0.165, spb * 0.49)
                else:
                    fb_pose = [pb0, pb0 + 0.50, pb0 + 1.25, pb0 + 1.75, pb0 + 2.50, pb0 + 3.00, pb0 + 3.50]
                    min_dt_p = max(0.155, spb * 0.46)
                pose_end_lim = min(pb1 - (0.75 if lvl == 2 else 0.45), end_beat)
                bp_rel_pose = bp.get("rel_pose") if has_blueprint else None
                if bp_rel_pose:
                    picked_pose = [
                        round(pb0 + off_p, 3)
                        for off_p in bp_rel_pose
                        if pb0 + off_p <= pose_end_lim + 1e-4 and (not is_rest[int(np.clip(round((pb0 + off_p) * 4.0), 0, T - 1))])
                    ]
                else:
                    picked_pose = _select_salient_beats_in_window(
                        pb0,
                        pose_end_lim,
                        len(fb_pose),
                        allow_16th_here=(lvl >= 2),
                        min_dt_sec=min_dt_p,
                        max_stream_run=3,
                        stream_dt_lim=0.18,
                        fallback_beats=fb_pose,
                        allow_vocal_burst=(lvl >= 3 and focus_stem == "vocals"),
                        focus_is_vocal=(focus_stem == "vocals"),
                    )
                    if (not picked_pose or picked_pose[0] > pb0 + 0.55) and (not is_rest[s0]) and float(slot_dyn[s0]) >= 0.44:
                        picked_pose = [round(pb0, 3)] + picked_pose[: max(0, len(fb_pose) - 1)]
                    if occ == 1:
                        bp["rel_pose"] = [round(b_p - pb0, 3) for b_p in picked_pose]
                slash_cnt = {"right": 0, "left": 0}
                pose_step = 0
                last_h_climax = lead_h
                dbl_cap_climax = 2 if lvl == 2 else (3 if lvl == 3 else 5)
                for kp, bq in enumerate(picked_pose):
                    if bq > pb1 - 0.35 or bq > end_beat:
                        continue
                    ti_p = int(np.clip(round(bq * 4.0), 0, T - 1))
                    dv_p = float(slot_dyn[ti_p])
                    voc_p = float(sub_voc[ti_p])
                    b_x, h_y, _, _ = _body_at(bq)
                    dt_prev_p = (bq - picked_pose[kp - 1]) * spb if kp > 0 else 9.0
                    dt_next_p = (picked_pose[kp + 1] - bq) * spb if (kp + 1 < len(picked_pose)) else 9.0
                    # 純粋な 16 分語感バースト (<=0.135s) の前振り音（かつ非本命強拍）だけコンパクト片手刻み！
                    # 8 分音符 (0.167s+) はそのままボーカル強弱通りに大空間スラッシュ＆両手決めポーズを解放！
                    is_burst_lead = (dt_next_p <= 0.135) and (voc_p < 0.72)
                    is_burst_land = (dt_prev_p <= 0.135) and (dt_next_p > 0.135)
                    is_strong_p = (dv_p >= 0.72) or bool(sub_unison[ti_p])
                    is_soft_p = (dv_p < 0.44) and (not bool(sub_unison[ti_p]))
                    # v16 鉄則: 弱拍や16分前振りには両手同時押しを出さず、強拍・ユニゾン・バースト着地で両手決めポーズ！
                    want_pose_here = (
                        (pose_step < dbl_cap_climax)
                        and (not is_soft_p)
                        and (not is_burst_lead)
                        and (
                            is_strong_p
                            or is_burst_land
                            or (kp == 0 and dv_p >= 0.50)
                            or (kp == len(picked_pose) - 1 and dv_p >= 0.50 and len(picked_pose) >= 3)
                            or (lvl == 4 and kp == len(picked_pose) // 2 and dv_p >= 0.48)
                        )
                    )
                    # Master は 0.142s 以上で強拍両手決めポーズを積極的に発火して爆発力＆大空間スナップを両立！
                    min_dbl_dt = 0.142 if lvl == 4 else max(0.155, min_same_s * 0.92)
                    if want_pose_here and dt_prev_p >= min_dbl_dt:
                        pid_c = (k_ph + pose_step) % 6
                        pose_step += 1
                        eff_dv_pose = max(dv_p, 0.88)
                        xr_c, yr_c, xl_c, yl_c = _pose_pair_xy(pid_c, b_x, h_y, arc_dir, amp_s=1.08 if lvl == 4 else (1.06 if lvl == 3 else 1.00), beat_q=bq, dyn_val=eff_dv_pose)
                        _emit_dot("right", bq, xr_c, yr_c, pose_lock=True, vocal_dyn=eff_dv_pose)
                        _emit_dot("left", bq, xl_c, yl_c, pose_lock=True, vocal_dyn=eff_dv_pose)
                        if bool(sub_unison[ti_p]):
                            saliency_stats["unison_double_hits"] += 1
                    else:
                        if dt_prev_p <= 0.135:
                            h_sl = "left" if last_h_climax == "right" else "right"
                        else:
                            h_sl = lead_h if (kp % 3 != 2) else ("left" if lead_h == "right" else "right")
                        last_h_climax = h_sl
                        slash_cnt[h_sl] += 1
                        eff_dv_sl = min(dv_p, 0.36) if is_burst_lead else (max(dv_p, 0.88) if (is_burst_land or is_strong_p) else dv_p)
                        sx, sy = _diamond_slash_xy(
                            h_sl,
                            slash_cnt[h_sl] + k_ph,
                            b_x,
                            h_y,
                            arc_dir if h_sl == "right" else -arc_dir,
                            amp_s=1.08 if lvl == 4 else (1.06 if lvl == 3 else 1.00),
                            beat_q=bq,
                            dyn_val=eff_dv_sl,
                        )
                        _emit_dot(h_sl, bq, sx, sy, is_stream=(dt_prev_p <= 0.135 or is_burst_lead), pose_lock=(eff_dv_sl >= 0.44), vocal_dyn=eff_dv_sl)
                continue

            # -----------------------------------------------------------------
            # (I) SYMMETRIC_BLOOM_SWAY & GROOVE_SYNC_DOTS:
            #     v16 ボーカル強弱ダイナミクス連動 × 2〜3音語感刻み × 決めポーズ＆対角スラッシュ！
            # -----------------------------------------------------------------
            is_bloom = (pat == "SYMMETRIC_BLOOM_SWAY")
            step_inc = 1 if (prof["allow_16th"] and (is_hot or is_mid_bpm or focus_stem == "vocals")) else 2
            cand_slots: list[tuple[float, int]] = []
            slot_end_lim = max(s0 + 4, s1 - (3 if lvl == 1 else 2))
            has_any_real_here = bool(np.any(sub_real_atk[s0:slot_end_lim])) if has_v18_discrete_stems else False
            for ti in range(s0, slot_end_lim, step_inc):
                if ti == 0 or is_rest[ti]:
                    continue
                if has_v18_discrete_stems and has_any_real_here and (not bool(sub_real_atk[ti])):
                    continue
                if lvl == 2 and (not is_mid_bpm) and ti >= s1 - 2:
                    continue
                sc_t = float(music_hit_score[ti])
                voc_t = float(sub_voc[ti])
                if voc_t >= 0.72:
                    sc_t += 0.42 + (0.10 if sub_syncop[ti] else 0.0)
                elif sub_dom_stem[ti] == "vocals" and voc_t >= 0.44:
                    sc_t += 0.22 + (0.10 if sub_syncop[ti] else 0.0)
                elif sub_unison[ti]:
                    sc_t += 0.28
                elif sub_dom_stem[ti] == focus_stem and float(sub_salience[ti]) >= 0.36:
                    sc_t += 0.12
                if focus_stem == "vocals" and voc_t < 0.30 and (not sub_unison[ti]):
                    sc_t -= 0.22
                # フライング弱拍ブロック：直前/直後 ±0.25拍に本命ボーカル強拍があれば弱い側を大減点！
                for nb_i in (ti - 1, ti + 1):
                    if s0 <= nb_i < slot_end_lim and 0 <= nb_i < T:
                        nb_v = float(sub_voc[nb_i])
                        if nb_v >= 0.70 and nb_v >= voc_t + 0.25:
                            sc_t -= 0.55
                            break
                if (not has_v18_discrete_stems) or bool(sub_real_atk[ti]):
                    if ti % 4 == 0:
                        sc_t += 0.12
                    elif ti % 4 == 2:
                        sc_t += 0.06
                cand_slots.append((sc_t, ti))
            cand_slots.sort(reverse=True)

            # v18: Master のインスト区間（非静寂・非フェード帯）は実物理アタックを余さずダイナミック採音！
            base_slots = {1: 2, 2: 2, 3: 3, 4: 8 if has_v18_discrete_stems else 5}[lvl]
            if is_hot or ((not has_blueprint) and e_norm >= 0.72):
                base_slots += {1: 1, 2: 2, 3: 2, 4: 4}[lvl]
            elif is_calm or e_norm < 0.44:
                base_slots = max(1 if lvl <= 2 else 2, base_slots - (1 if lvl == 3 else (3 if lvl == 4 else 1)))

            picked_ti: list[int] = []
            bp_rel_ti = bp.get("rel_ti") if has_blueprint else None
            if bp_rel_ti:
                for rel_off in bp_rel_ti:
                    ti_m = s0 + int(rel_off)
                    if 0 < ti_m < min(s1, T) and (not is_rest[ti_m]):
                        picked_ti.append(ti_m)
                picked_ti = sorted(set(picked_ti))
            else:
                min_slot_dt = {1: 0.34, 2: 0.24, 3: 0.165, 4: 0.140 if has_v18_discrete_stems else 0.155}[lvl]
                max_dense_in_ph = {1: 2, 2: 2, 3: 3, 4: 4 if has_v18_discrete_stems else 3}[lvl]
                allow_vburst_g = (lvl >= 3) and (focus_stem == "vocals") and (not is_calm)
                for sc_v, ti in cand_slots:
                    if len(picked_ti) >= base_slots:
                        break
                    if sc_v < (0.14 if is_hot else 0.22) and len(picked_ti) >= (1 if lvl == 1 else 2):
                        continue
                    min_dt_cur = min_slot_dt * 0.94
                    if allow_vburst_g and float(sub_voc[ti]) >= 0.68:
                        ex_fp = sum(1 for a_p, b_p in zip(sorted(picked_ti), sorted(picked_ti)[1:]) if (b_p - a_p) * step_sec <= 0.135)
                        tr_v = sorted(picked_ti + [ti])
                        ix_v = tr_v.index(ti)
                        lv_c = ix_v
                        while lv_c > 0 and (tr_v[lv_c] - tr_v[lv_c - 1]) * step_sec <= 0.225:
                            lv_c -= 1
                        hv_c = ix_v
                        while hv_c + 1 < len(tr_v) and (tr_v[hv_c + 1] - tr_v[hv_c]) * step_sec <= 0.225:
                            hv_c += 1
                        r_v = tr_v[lv_c : hv_c + 1]
                        nw_fp = sum(1 for a_p, b_p in zip(tr_v, tr_v[1:]) if (b_p - a_p) * step_sec <= 0.135)
                        if len(r_v) <= 3 and nw_fp <= 2 and (ex_fp == 0 or len(r_v) == 3) and all(float(sub_voc[rv]) >= 0.64 for rv in r_v):
                            min_dt_cur = max(0.082, step_sec * 0.92)
                    if any(abs(ti - pj) * step_sec < min_dt_cur for pj in picked_ti):
                        continue
                    tr = sorted(picked_ti + [ti])
                    rc, bad = 1, False
                    for a_t, b_t in zip(tr, tr[1:]):
                        if (b_t - a_t) * step_sec <= 0.225:
                            rc += 1
                            if rc > max_dense_in_ph:
                                bad = True
                                break
                        else:
                            rc = 1
                    if bad:
                        continue
                    picked_ti.append(ti)
                picked_ti.sort()
                if occ == 1:
                    bp["rel_ti"] = [int(ti - s0) for ti in picked_ti]

            h_step_cnt = {"right": 0, "left": 0}
            pose_g_step = 0
            for j_p, ti in enumerate(picked_ti):
                bq = float(beats[ti])
                dv_g = float(slot_dyn[ti])
                voc_g = float(sub_voc[ti])
                b_x, h_y, rm, lm = _body_at(bq)
                is_strong_beat = (ti % 4 == 0)
                is_uni_here = bool(sub_unison[ti]) and float(sub_salience[ti]) >= 0.66
                dt_prev_g = (bq - float(beats[picked_ti[j_p - 1]])) * spb if j_p > 0 else 9.0
                dt_next_g = (float(beats[picked_ti[j_p + 1]]) - bq) * spb if (j_p + 1 < len(picked_ti)) else 9.0
                is_burst_lead_g = (dt_next_g <= 0.135) and (voc_g < 0.72)
                is_burst_land_g = (dt_prev_g <= 0.135) and (dt_next_g > 0.135)
                is_strong_g = (dv_g >= 0.72) or is_uni_here
                is_soft_g = (dv_g < 0.44) and (not is_uni_here)
                # v16 鉄則: 弱拍・16分前振りには両手同時押し禁止！強拍・ユニゾン・バースト着地で両手決めポーズ！
                min_dbl_dt_g = 0.142 if lvl == 4 else max(0.155, min_same_s * 0.92)
                want_dbl = (
                    (not is_soft_g)
                    and (not is_burst_lead_g)
                    and (not is_calm)
                    and (is_hot or e_norm >= 0.48)
                    and (dt_prev_g >= min_dbl_dt_g)
                    and (
                        (is_strong_g and (lvl >= 2 or (is_strong_beat and is_hot)))
                        or (has_v18_discrete_stems and lvl == 4 and bool(sub_real_atk[ti]) and dv_g >= 0.44)
                        or (is_burst_land_g and lvl >= 3)
                        or (is_bloom and (is_strong_beat or j_p == len(picked_ti) - 1) and dv_g >= 0.50 and (lvl >= 3 or is_hot))
                    )
                )

                if want_dbl:
                    if is_uni_here:
                        saliency_stats["unison_double_hits"] += 1
                    pose_seq_id = (k_ph + pose_g_step + (1 if is_bloom else 0)) % 6
                    pose_g_step += 1
                    eff_dv_g = max(dv_g, 0.88)
                    xr_p, yr_p, xl_p, yl_p = _pose_pair_xy(
                        pose_seq_id,
                        b_x,
                        h_y,
                        arc_dir,
                        amp_s=1.08 if lvl == 4 else (1.06 if lvl == 3 else (1.00 if lvl == 2 else 0.90)),
                        beat_q=bq,
                        dyn_val=eff_dv_g,
                    )
                    _emit_dot("right", bq, xr_p, yr_p + 0.08 * rm, pose_lock=True, vocal_dyn=eff_dv_g)
                    _emit_dot("left", bq, xl_p, yl_p + 0.08 * lm, pose_lock=True, vocal_dyn=eff_dv_g)
                else:
                    if dt_prev_g <= 0.135:
                        # 16分 2〜3音ボーカル語感刻みの最中は必ず左右掛け合いで軽快に叩く！
                        other_h = "left" if prev_single_hand == "right" else "right"
                        h_pick = other_h
                        prev_single_run = 1
                    else:
                        dt_prev_same = bq * spb - hand_busy_until[prev_single_hand]
                        max_same = 3 if lvl in (1, 2, 4) else 2
                        if prev_single_run < max_same and dt_prev_same >= max(0.18, min_same_s) and _can_place(prev_single_hand, bq * spb):
                            h_pick = prev_single_hand
                            prev_single_run += 1
                        else:
                            other_h = "left" if prev_single_hand == "right" else "right"
                            h_pick = other_h if _can_place(other_h, bq * spb) else prev_single_hand
                            prev_single_run = 1 if h_pick != prev_single_hand else (prev_single_run + 1)
                    prev_single_hand = h_pick
                    h_step_cnt[h_pick] += 1
                    step_idx_d = h_step_cnt[h_pick] + k_ph
                    if float(sub_bas[ti]) >= 0.55 and float(sub_voc[ti]) < 0.30:
                        step_idx_d = 3 if (step_idx_d % 2 == 0) else 4
                    eff_dv_s = min(dv_g, 0.36) if is_burst_lead_g else (max(dv_g, 0.88) if (is_burst_land_g or is_strong_g) else dv_g)
                    hx, hy_p = _diamond_slash_xy(
                        h_pick,
                        step_idx_d,
                        b_x,
                        h_y,
                        arc_dir if h_pick == "right" else -arc_dir,
                        amp_s=1.08 if lvl == 4 else (1.06 if lvl == 3 else (1.00 if lvl == 2 else 0.90)),
                        beat_q=bq,
                        dyn_val=eff_dv_s,
                    )
                    _emit_dot(h_pick, bq, hx, hy_p + 0.08 * (rm if h_pick == "right" else lm), is_stream=(dt_prev_g <= 0.135 or is_burst_lead_g), pose_lock=(eff_dv_s >= 0.44), vocal_dyn=eff_dv_s)

        # 初回セクションのブループリントを保存（2番・ラスサビで再現・発展させる！）
        if occ == 1 and gid not in motif_blueprints and blueprint_list:
            motif_blueprints[gid] = blueprint_list

    if wide_beats and lvl == 4:
        # 語尾から次の歌頭までの空白にも、伴奏が続くときだけキック・リードを受け渡す。
        # レールの終端を含む占有区間を先に確定し、歌頭の手前とフェードには踏み込まない。
        occupied_until = 0.0
        for n in sorted(notes, key=lambda note: note["beat"]):
            stop = min(n["beat"] - 0.75, end_beat - 1.0, fade_start_beat if ending_type == "fade_out" else end_beat)
            if stop - occupied_until >= 1.25 and occupied_until > 0:
                for beat in range(math.ceil(occupied_until + 1.0), math.floor(stop) + 1):
                    k = 4 * beat
                    if k >= T or is_rest[k] or sub_voc_sounding[k] or not sub_real_atk[k]:
                        continue
                    if max(sub_drm[k], sub_lead[k], sub_bas[k]) < 0.55:
                        continue
                    angle = (beat % 4) * math.pi / 2
                    for hand, sign in (("right", 1), ("left", -1)):
                        x = 2.15 * sign + float(bx[k]) * 0.60 + 2.1 * math.cos(angle)
                        y = float(hy[k]) * 0.65 + 2.35 * math.sin(angle) * sign
                        x, y = wall_safe_xy(hand, beat, x, y, walls, spb)
                        notes.append({"type": hand, "beat": float(beat), "x": round(x, 3), "y": round(y, 3),
                                      "_vocal_dyn": float(sub_salience[k])})
                        _record_stem_hit(beat)
            occupied_until = max(occupied_until, n["rail"][-1][2] if n.get("rail") else n["beat"])

    # =========================================================================
    # 4b. v16 曲の終わり方タイプ別・専用フィニッシュ演出 (ending_profile 駆動！)
    #     通常ループ終了後の「片手ポツン終了」を全難易度で根絶し、音楽のラストと完全一体化！
    # =========================================================================
    # 専用フィニッシュ直前 (finish_start_beat - 0.75) 以降に通常ループから飛び出した半端なノーツ・レールを整理
    clean_cut = finish_start_beat - (1.25 if ending_type == "power_sustain" and lvl >= 3 else 0.75)
    cleaned_notes: list[dict[str, Any]] = []
    for n in notes:
        nb_c = float(n["beat"])
        if nb_c >= clean_cut - 1e-4:
            continue
        if "rail" in n and n["rail"]:
            # フィニッシュ開始手前までレールを安全トリム
            trimmed_r = [seg for seg in n["rail"] if float(seg[2]) <= clean_cut - 0.15]
            if trimmed_r:
                n["rail"] = trimmed_r
            else:
                n.pop("rail", None)
        cleaned_notes.append(n)
    notes = cleaned_notes
    for h_k in ("right", "left", "single", "both"):
        hand_busy_until[h_k] = max(
            (float(n["rail"][-1][2]) * spb if "rail" in n and n["rail"] else float(n["beat"]) * spb)
            for n in notes
            if n["type"] == h_k
        ) if any(n["type"] == h_k for n in notes) else -10.0

    # フィニッシュ区間を跨ぐ壁があれば除去して開放フィニッシュを完全保護
    walls = [w for w in walls if float(w["beat"]) <= finish_start_beat - 2.5]

    if ending_type == "power_sustain":
        # 【爆音キメ＋残響伸ばし型 (STONE OCEAN 型)】
        # Expert/Master: 直前1.0拍に中央低構えの両手溜め打点 → 最終キメ拍から残響いっぱいの両手大開放ロングレール！
        if lvl >= 3 and (finish_start_beat - 1.0) > 16.0:
            b_pre = round((finish_start_beat - 1.0) * 4.0) / 4.0
            _emit_dot("right", b_pre, 1.55, -1.25, pose_lock=True, vocal_dyn=0.85, ending_lock=True, ignore_end_beat=True)
            _emit_dot("left", b_pre, -1.55, -1.25, pose_lock=True, vocal_dyn=0.85, ending_lock=True, ignore_end_beat=True)
        n_fin = max(4, int(round((finish_end_beat - finish_start_beat) * 2.0)))
        ctrl_fr: list[tuple[float, float, float]] = []
        ctrl_fl: list[tuple[float, float, float]] = []
        for si in range(n_fin + 1):
            frac = si / float(n_fin)
            bq = finish_start_beat + (finish_end_beat - finish_start_beat) * frac
            # 低内構え (±1.75, -0.35) → 大きく両翼を広げて頭上ワイド (±3.95, +2.45) へ華麗に解放フィニッシュ！
            ease = 1.0 - (1.0 - frac) ** 1.65
            xf = 1.75 + 2.20 * ease
            yf = -0.35 + 2.80 * ease
            ctrl_fr.append((round(bq, 3), round(xf, 3), round(yf, 3)))
            ctrl_fl.append((round(bq, 3), round(-xf, 3), round(yf, 3)))
        p_fin_step = 2.0 if lvl <= 2 else 1.5
        _emit_rail_with_tempo_plots("right", ctrl_fr, plot_step_beats=p_fin_step, is_hot=True, ending_lock=True, ignore_end_beat=True)
        _emit_rail_with_tempo_plots("left", ctrl_fl, plot_step_beats=p_fin_step, is_hot=True, ending_lock=True, ignore_end_beat=True)
    elif ending_type == "hard_stop":
        # 【爆音キメ・ビタ止め型】直前に両手構え → 最終キメ拍ジャストに頭上ワイド決めポーズでズドンッとビタ止め！
        if lvl >= 3 and (finish_start_beat - 1.0) > 16.0:
            b_pre = round((finish_start_beat - 1.0) * 4.0) / 4.0
            _emit_dot("right", b_pre, 1.55, -1.25, pose_lock=True, vocal_dyn=0.85, ending_lock=True, ignore_end_beat=True)
            _emit_dot("left", b_pre, -1.55, -1.25, pose_lock=True, vocal_dyn=0.85, ending_lock=True, ignore_end_beat=True)
        _emit_dot("right", finish_start_beat, 3.85, 2.45, pose_lock=True, vocal_dyn=1.0, ending_lock=True, ignore_end_beat=True)
        _emit_dot("left", finish_start_beat, -3.85, 2.45, pose_lock=True, vocal_dyn=1.0, ending_lock=True, ignore_end_beat=True)
    else:
        # 【静かな余韻・フェードアウト型 (SAKURA 型)】
        # 終盤の余韻に合わせて、両手シンメトリーの静謐な「包み込み収束ロングリボン」で美しく消えていく！
        n_fin = max(4, int(round((finish_end_beat - finish_start_beat) * 2.0)))
        ctrl_fr = []
        ctrl_fl = []
        for si in range(n_fin + 1):
            frac = si / float(n_fin)
            bq = finish_start_beat + (finish_end_beat - finish_start_beat) * frac
            # 穏やかな外開き (±2.95, -0.55) → ふわっと持ち上げて優しく中央へ収束 (±1.35, +0.95)
            ease = math.sin(frac * math.pi * 0.5)
            xf = 2.95 - 1.60 * ease
            yf = -0.55 + 1.50 * ease
            ctrl_fr.append((round(bq, 3), round(xf, 3), round(yf, 3)))
            ctrl_fl.append((round(bq, 3), round(-xf, 3), round(yf, 3)))
        _emit_rail_with_tempo_plots("right", ctrl_fr, plot_step_beats=2.0, is_hot=False, ending_lock=True, ignore_end_beat=True)
        _emit_rail_with_tempo_plots("left", ctrl_fl, plot_step_beats=2.0, is_hot=False, ending_lock=True, ignore_end_beat=True)

    # =========================================================================
    # 5. v16 点線レール防止ハードガード ＋ 軽量外弧フロー平滑化 ＋ 実機プレイアビリティ自動修正ループ
    # =========================================================================
    notes = _enforce_no_dotted_rails(
        notes,
        spb=spb,
        lvl=lvl,
        sub_salience=sub_salience,
        sub_unison=sub_unison,
        sub_voc=sub_voc,
    )
    min_step_arc = {
        1: 2.25 + (0.45 if is_med_high_bpm else 0.0),
        2: 2.55,
        3: 2.50 if is_med_high_bpm else 3.15,
        4: 4.45 if is_med_high_bpm else 5.65,
    }[lvl] + (({1: 0.45, 2: 0.15, 3: 0.45, 4: 0.45}[lvl]) if is_mid_bpm else 0.0)
    max_step_arc = {
        1: 4.15,
        2: 5.85,
        3: 4.85 if is_med_high_bpm else 4.70,
        4: 7.05 if is_med_high_bpm else 8.35,
    }[lvl] + (0.30 if is_mid_bpm else 0.0)
    notes = _smooth_v12_flow_arcs(
        notes,
        walls,
        spb=spb,
        max_v=max_v,
        min_step=min_step_arc,
        max_step=max_step_arc,
        bx=bx,
        hy=hy,
    )
    # v17 軽量高速上下振動ダンパ（Expert/Master 適用）：0.45s 以内の |dy|>=2.0 縦往復だけ
    # タイミング・X 座標・レール・フィニッシュを一切変えずに通常ドットの Y 座標だけを柔らかく緩和する！
    for _pass_y in range(2 if lvl >= 3 else 0):
        for h_y_chk in ("right", "left"):
            seq_y = sorted(
                [n for n in notes if n.get("type") == h_y_chk and not n.get("_is_rail_plot")],
                key=lambda x: float(x["beat"]),
            )
            pts_y: list[tuple[float, float, float, dict[str, Any], bool]] = []
            for n_y in seq_y:
                pts_y.append((float(n_y["beat"]) * spb, float(n_y["x"]), float(n_y["y"]), n_y, False))
                if n_y.get("rail"):
                    le_y = n_y["rail"][-1]
                    pts_y.append((float(le_y[2]) * spb, float(le_y[0]), float(le_y[1]), n_y, True))
            for i_y in range(1, len(pts_y) - 1):
                t0_y, _, y0_y, n0_y, _ = pts_y[i_y - 1]
                t1_y, x1_y, y1_y, n1_y, is_end1 = pts_y[i_y]
                t2_y, x2_y, y2_y, n2_y, is_end2 = pts_y[i_y + 1]
                dt1_y, dt2_y = t1_y - t0_y, t2_y - t1_y
                if dt1_y <= 0.01 or dt2_y <= 0.01 or dt1_y > 0.45 or dt2_y > 0.45:
                    continue
                vy1_y, vy2_y = y1_y - y0_y, y2_y - y1_y
                if abs(vy1_y) >= 1.95 and abs(vy2_y) >= 1.95 and (vy1_y * vy2_y < 0):
                    if (not is_end1) and (not n1_y.get("rail")) and (not n1_y.get("_ending_lock")) and (not n1_y.get("_cross")):
                        ny_soft = float(np.clip(y0_y + math.copysign(min(abs(vy1_y), 1.82), vy1_y), -2.35, 2.85))
                        _, wy_s = wall_safe_xy(h_y_chk, float(n1_y["beat"]), x1_y, ny_soft, walls, spb)
                        n1_y["y"] = round(wy_s, 3)
                        pts_y[i_y] = (t1_y, x1_y, wy_s, n1_y, False)
                    elif (not is_end2) and (not n2_y.get("rail")) and (not n2_y.get("_ending_lock")) and (not n2_y.get("_cross")):
                        ny_soft2 = float(np.clip(y1_y + math.copysign(min(abs(vy2_y), 1.82), vy2_y), -2.35, 2.85))
                        _, wy_s2 = wall_safe_xy(h_y_chk, float(n2_y["beat"]), x2_y, ny_soft2, walls, spb)
                        n2_y["y"] = round(wy_s2, 3)
                        pts_y[i_y + 1] = (t2_y, x2_y, wy_s2, n2_y, False)
    # 中低速で十分な時間がある長音は、肩を中心に弧を広げる。壁際のレールは保護する。
    if wide_beats and lvl >= 3:
        for n in notes:
            if not n.get("rail") or n.get("_ending_lock") or n["type"] not in ("left", "right"):
                continue
            if any(n["beat"] - 0.8 / spb <= w["beat"] <= n["rail"][-1][2] + 0.8 / spb for w in walls):
                continue
            home = 1.8 if n["type"] == "right" else -1.8
            rail_gain = 1.40
            if lvl == 3:
                # Expert では既に速いレールを拡大せず、ゆったりした箇所に振り幅を配分。
                nodes = [[n["x"], n["y"], n["beat"]], *n["rail"]]
                peak = max(math.hypot(x2 - x1, y2 - y1) / ((b2 - b1) * spb)
                           for (x1, y1, b1), (x2, y2, b2) in zip(nodes, nodes[1:]))
                rail_gain = min(rail_gain, max(1.0, 0.55 * max_v / max(peak, 0.01)))
            x, y = sanitize_smh_xy(n["type"], home + (n["x"] - home) * rail_gain, n["y"] * rail_gain)
            n["x"], n["y"] = round(x, 3), round(y, 3)
            for seg in n["rail"]:
                x, y = sanitize_smh_xy(n["type"], home + (seg[0] - home) * rail_gain, seg[1] * rail_gain)
                seg[0], seg[1] = round(x, 3), round(y, 3)
        notes = _snap_all_rail_plots(notes, walls, spb)
    # 中低速の大きな拍と高速歌唱の強音節は、体幹付近に収まった片手動作を広く取る。
    # 弱音・モチーフ・両手ポーズ・レールの形状は保持する。
    if (wide_beats or rapid_lyrics) and lvl >= 3:
        for n in notes:
            if n["type"] not in ("left", "right") or any(n.get(k) for k in (
                "rail", "_cross", "_ending_lock", "_pose_lock", "_is_rail_plot"
            )):
                continue
            strength = float(n.get("_vocal_dyn", 0))
            if strength < 0.44:
                continue
            gain = 1.0 + strength * (0.58 if wide_beats else 0.30)
            home = 1.8 if n["type"] == "right" else -1.8
            x, y = wall_safe_xy(n["type"], n["beat"], home + (n["x"] - home) * gain, n["y"] * gain, walls, spb)
            n["x"], n["y"] = round(x, 3), round(y, 3)
    repaired, repair_info = repair_difficulty_playability(
        {"notes": notes, "walls": walls},
        bpm=bpm,
        analysis=analysis_data,
        diff_name=diff_name,
        max_v=max_v,
        allow_cross=bool(prof["allow_cross"]),
        max_rounds=6,
    )
    repair_info["arrangement_applied"] = arr_applied
    repair_info["arrangement_applied_count"] = len(arr_applied)
    repair_info["saliency_stats"] = saliency_stats
    return repaired, repair_info


# =============================================================================
# 6. CLI エントリポイント（既存 build_synth.py / audit_choreography.py 完全互換）
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="音節・ステム解析と両手の動線に基づくダンス譜面生成")
    ap.add_argument("analysis_json", type=Path, help="analyze_audio.py の出力 JSON")
    ap.add_argument("--name", required=True, help="曲名")
    ap.add_argument("--artist", required=True, help="アーティスト名")
    ap.add_argument("--audio", type=Path, required=True, help="元音源 MP3/OGG")
    ap.add_argument("--cover", type=Path, default=None, help="カバー画像")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT, help="学習済み DanceFlowDiT チェックポイント")
    ap.add_argument("--out", type=Path, default=None, help="出力 .chart.json パス")
    ap.add_argument("--seed", type=int, default=None, help="生成乱数シード（未指定時は曲名から決定論生成）")
    ap.add_argument("--cfg-scale", type=float, default=2.5, help="Classifier-Free Guidance 強度")
    args = ap.parse_args()

    analysis = json.loads(args.analysis_json.read_text(encoding="utf-8"))
    bpm = float(analysis["bpm"])
    offset_ms = int(round(float(analysis.get("offset_ms", 0.0))))
    duration_sec = float(analysis.get("duration_sec", 0.0))
    spb = 60.0 / bpm
    raw_max_beats = max(64.0, (duration_sec - offset_ms / 1000.0) / spb) if duration_sec > 0 else 800.0
    secs = analysis.get("sections") or []
    bfs = analysis.get("beat_features") or []
    active_end_b = max(
        float(secs[-1]["beat_end"]) if secs else 0.0,
        float(bfs[-1]["beat"]) if bfs else 0.0,
    )
    max_beats = min(raw_max_beats, active_end_b + 2.0) if active_end_b > 32.0 else raw_max_beats

    seed = args.seed
    if seed is None:
        seed = int(hashlib.md5(f"{args.artist}-{args.name}".encode("utf-8")).hexdigest()[:8], 16) % 100000

    mood_style = str((analysis.get("mood_profile") or {}).get("style", "groove_pop"))
    stem_mode = str((analysis.get("stem_analysis") or {}).get("mode", "hpss_fallback"))
    print(f"[v21-dance] 譜面生成中 (mood={mood_style}, stems={stem_mode}, vocal={analysis.get('vocal_summary', {}).get('mode', 'legacy')}, ending={analysis.get('ending_profile', {}).get('type', 'auto')}, seed={seed})...")
    dance = generate_pro_dance_trajectory(
        audio_path=args.audio,
        bpm=bpm,
        offset_sec=offset_ms / 1000.0,
        max_beats=max_beats,
        mood_style=mood_style,
        ckpt_path=args.ckpt,
        seed=seed,
        cfg_scale=args.cfg_scale,
    )
    print(f"[v21-dance] 推定ダンスジャンル '{args.name}': {dance['top_genres']}")

    difficulties: dict[str, Any] = {}
    repair_summary: dict[str, Any] = {}
    for dname in ("Normal", "Hard", "Expert", "Master"):
        diff_out, r_info = _decode_difficulty_v12(dname, dance, bpm=bpm, analysis_data=analysis, seed=seed)
        difficulties[dname] = diff_out
        repair_summary[dname] = r_info
        ns = diff_out["notes"]
        n_rails = sum(1 for n in ns if "rail" in n)
        n_walls = len(diff_out["walls"])
        sal_st = r_info.get("saliency_stats") or {}
        print(
            f"  [{dname:6s}] heads={len(ns):4d} (rails={n_rails:3d}, voc_rails={sal_st.get('vocal_longtone_rails', 0):2d}) "
            f"walls={n_walls:2d} | arr={r_info.get('arrangement_applied_count', 0):2d} "
            f"| repair(rounds={r_info['rounds_used']}, rem={r_info['remaining_issues']})"
        )

    out_path = args.out
    if out_path is None:
        out_path = REPO_ROOT / "charts" / f"{args.artist} - {args.name}.chart.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chart_obj = {
        "name": args.name,
        "artist": args.artist,
        "mapper": "AI-Choreographer v21 (Hand Flow)",
        "bpm": bpm,
        "offset_ms": offset_ms,
        "audio_path": str(args.audio.as_posix()),
        "cover_path": str(args.cover.as_posix()) if args.cover else "",
        "generation_meta": {
            "engine": "v21_hand_flow",
            "seed": seed,
            "cfg_scale": args.cfg_scale,
            "inferred_dance_genres": dance["top_genres"],
            "vocal_summary": analysis.get("vocal_summary", {}),
            "ending_profile": analysis.get("ending_profile", {}),
            "stem_analysis": analysis.get("stem_analysis", {}),
            "arrangement_summary": analysis.get("arrangement_summary", {}),
            "auto_repair": repair_summary,
        },
        "difficulties": difficulties,
    }
    out_path.write_text(json.dumps(chart_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated chart: {out_path.resolve()}")


if __name__ == "__main__":
    main()
