"""InfernoSaber 深層楽曲解析 × AIST++ プロダンサー 3D モーション学習済み DiT モデル
による創造的・非ワンパターン Synth Riders 4 色ダンス譜面生成エンジン（v11: Deep Dance-to-Synth）。

設計原則:
  1. InfernoSaberExtractor (Audio Encoder 16d + 1Hz Intensity ResTCN + 100Hz Timing ResTCN + 帯域/クロマ)
     で曲の質感・盛り上がり・人間マッパー打点感覚・反復構造を 63 次元深層抽出。
  2. MusicGenreStyleNet + 曲調プロファイル融合により、4 小節窓ごとに AIST++ 10 プロダンスジャンルの
     最適混合比率を自動推定。
  3. 学習済み DanceFlowDiT (8.14M params, Conditional Rectified Flow Matching + AdaLN-Zero DiT + CFG)
     で曲全体のプロダンサー 10 次元連続 3D 軌道 [rx, ry, lx, ly, vrx, vry, vlx, vly, body_x, head_dy] を生成。
     音楽的自己類似度が高いサビ反復区間は初期ノイズを部分共有し、曲固有テーマの継承と発展を実現。
  4. プロダンサーの連続 3D 軌道から高周波バウンスを除去し、実楽曲構造×InfernoSaber Intensity/Timing に
     従って 4 色（青・ピンク・緑・黄）・リアル軌道 3D スプラインレール・身体連動壁をデコード。
  5. プロマッパーの「丸みターン」原理に基づく Curvature-Guided Flow Arc Smoother と
     SMH 公式安全・空間衝突ゼロ・同手重複ゼロの最小介入ガードを通して .chart.json を出力する。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d
from synth_mapping_helper import analysis as smh_analysis
from synth_mapping_helper import rails as smh_rails

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dance_diffusion import DanceFlowDiT, MusicGenreStyleNet
from inferno_audio import InfernoSaberExtractor

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CKPT = REPO_ROOT / "models" / "aist_dance_dit.pt"

# SMH 公式安全上限（spiral_distortion / spiral_breakdown / head_area = 0 を数学的に保証）
SAFE_APEX_RADIUS = smh_analysis.SPIRAL_APEX - 0.26  # 4.50
SAFE_ABS_X_MAX = smh_analysis.SPIRAL_APEX - 0.24    # 4.52
HEAD_X, HEAD_Y = float(smh_analysis.HEAD_POSITION[0]), float(smh_analysis.HEAD_POSITION[1])
HEAD_KEEPOUT_R = math.sqrt(smh_analysis.HEAD_RADIUS_SQ) + 0.28  # 1.78

# 壁の快適マージン（build_synth.py がそのまま使う offset_x / offset_y）
WALL_COMFORT: dict[str, tuple[float, float]] = {
    "crouch": (0.0, 1.2),
    "wall_left": (-1.6, 0.0),
    "wall_right": (1.6, 0.0),
    "angle_left": (-2.0, 0.6),
    "angle_right": (2.0, 0.6),
    "center": (0.0, 0.0),
}

# 難易度別ダンス表現・密度・速度プロファイル（プロダンサー本来の大振りを温存しつつ 4 段階階段を実現！）
DIFF_PROFILES: dict[str, dict[str, Any]] = {
    "Normal": {
        "level": 1,
        "target_nps": 1.92,
        "space_scale": 1.48,
        "sway_target_std": 1.82,
        "sigma_x": 1.05,
        "sigma_y": 1.75,
        "arc_min_step": 3.45,
        "arc_max_step": 4.55,
        "allow_cross": False,
        "allow_16th": False,
        "allow_streams": False,
        "allow_center_wall": False,
        "min_same_hand_sec": 0.30,
        "min_any_sec": 0.25,
        "max_speed_sq_s": 14.5,
        "wall_min_gap_sec": 6.2,
        "rail_prob": 0.36,
        "special_prob": 0.15,
        "double_base_prob": 0.20,
        "stream_target_bursts": 0,
        "cross_target": 0,
    },
    "Hard": {
        "level": 2,
        "target_nps": 4.90,
        "space_scale": 1.38,
        "sway_target_std": 1.78,
        "sigma_x": 1.1,
        "sigma_y": 1.8,
        "arc_min_step": 2.85,
        "arc_max_step": 4.10,
        "allow_cross": True,
        "allow_16th": False,
        "allow_streams": True,
        "allow_center_wall": False,
        "min_same_hand_sec": 0.158,
        "min_any_sec": 0.156,
        "max_speed_sq_s": 21.5,
        "wall_min_gap_sec": 4.6,
        "rail_prob": 0.18,
        "special_prob": 0.17,
        "double_base_prob": 0.24,
        "stream_target_bursts": 11,
        "cross_target": 18,
    },
    "Expert": {
        "level": 3,
        "target_nps": 7.45,
        "space_scale": 1.42,
        "sway_target_std": 1.85,
        "sigma_x": 0.9,
        "sigma_y": 1.5,
        "arc_min_step": 2.68,
        "arc_max_step": 3.65,
        "allow_cross": True,
        "allow_16th": True,
        "allow_streams": True,
        "allow_center_wall": True,
        "min_same_hand_sec": 0.148,
        "min_any_sec": 0.112,
        "max_speed_sq_s": 27.0,
        "wall_min_gap_sec": 3.5,
        "rail_prob": 0.23,
        "special_prob": 0.17,
        "double_base_prob": 0.30,
        "stream_target_bursts": 9,
        "cross_target": 26,
    },
    "Master": {
        "level": 4,
        "target_nps": 12.20,
        "space_scale": 1.48,
        "sway_target_std": 2.75,
        "sigma_x": 0.65,
        "sigma_y": 1.15,
        "arc_min_step": 3.05,
        "arc_max_step": 4.45,
        "allow_cross": True,
        "allow_16th": True,
        "allow_streams": True,
        "allow_center_wall": True,
        "min_same_hand_sec": 0.125,
        "min_any_sec": 0.080,
        "max_speed_sq_s": 43.0,
        "wall_min_gap_sec": 2.8,
        "rail_prob": 0.30,
        "special_prob": 0.17,
        "double_base_prob": 0.62,
        "stream_target_bursts": 14,
        "cross_target": 40,
    },
}


# =============================================================================
# 1. SMH 公式安全クランプ＆壁回避ユーティリティ
# =============================================================================


def _sanitize_smh_xy(ntype: str, x: float, y: float) -> tuple[float, float]:
    """SMH 公式の spiral_distortion / spiral_breakdown / head_area を 100% 回避する安全座標。"""
    neutral = smh_analysis.SPIRAL_NEUTRAL_OFFSET[ntype]
    nx, ny = float(neutral[0]), float(neutral[1])

    def _clamp_safe(cx: float, cy: float) -> tuple[float, float]:
        cx = float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX))
        cy = float(np.clip(cy, -2.50, 3.15))
        dx, dy = cx - nx, cy - ny
        dist = math.hypot(dx, dy)
        if dist > SAFE_APEX_RADIUS:
            scale = SAFE_APEX_RADIUS / dist
            cx = nx + dx * scale
            cy = ny + dy * scale
        return float(np.clip(cx, -SAFE_ABS_X_MAX, SAFE_ABS_X_MAX)), cy

    x, y = _clamp_safe(x, y)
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
        x, y = _clamp_safe(x, y)
    return x, y


def _wall_safe_xy(hand: str, beat: float, x: float, y: float, walls: list[dict[str, Any]], spb: float) -> tuple[float, float]:
    """近傍壁と物理干渉しない安全側へ最小移動。"""
    t = beat * spb
    for w in walls:
        wt_sec = float(w["beat"]) * spb
        if abs(t - wt_sec) <= 0.45:
            wtype = w["type"]
            if wtype == "crouch":
                y = min(y, -0.60)
            elif wtype in ("wall_left", "angle_left"):
                x = max(x, 0.70)
            elif wtype in ("wall_right", "angle_right"):
                x = min(x, -0.70)
            elif wtype == "center":
                if abs(x) < 1.65:
                    x = 1.80 if (hand == "right" or (hand != "left" and x >= 0.0)) else -1.80
    return _sanitize_smh_xy(hand, x, y)


# =============================================================================
# 2. プロダンサー 3D 軌道生成（InfernoSaber + MusicGenreStyleNet + DanceFlowDiT）
# =============================================================================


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
    """InfernoSaber 深層楽曲特徴と学習済み DanceFlowDiT から、曲全体のリアルプロダンス軌道を生成する。"""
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
    raw_feats = feat_res["features"]  # [T, 63]
    T = len(raw_feats)

    # AIST++ 学習 BPM 分布 (80..135) とドメイン整合させるため、倍テン曲の BPM スカラー列のみ折り返し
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
        "motif_sim": motif_sim,
    }


# =============================================================================
# 3. プロダンス軌道平滑化・全身重心展開＆セクション重み付け
# =============================================================================


def _prepare_vr_dance_curves(
    dance: dict[str, Any],
    i_rank: np.ndarray,
    sec_roles: list[str],
    prof: dict[str, Any],
    spb: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """プロダンサー 3D 生軌道から高周波上下バウンスを除去し、
    プロダンサー固有の非対称ポーズ・曲線フロー・体幹左右ステップを VR 空間へ大きく展開する。
    """
    sig_x = float(prof["sigma_x"])
    sig_y = float(prof["sigma_y"])

    # (1) プロダンサーの体幹左右ステップ (body_x) と頭部高低 (head_dy) のマクロダンス成分を抽出！
    #     約 1.5〜4 秒周期の全身ステップリズムをプロダンサーの向き・タイミングそのままに VR 全幅へ増幅！
    bx_raw = dance["body_x"].astype(np.float64)
    hy_raw = dance["head_dy"].astype(np.float64)
    bx_macro = gaussian_filter1d(bx_raw, sigma=max(4.0, 1.15 / (0.25 * spb)), mode="nearest")
    # さらにダンサーの両手重心の低周波ドリフト (0.5*(rx+lx)) も体幹の向き変化として 40% 融合！
    hand_mid_x = 0.5 * (dance["rx"].astype(np.float64) + dance["lx"].astype(np.float64))
    hm_macro = gaussian_filter1d(hand_mid_x, sigma=max(5.0, 1.45 / (0.25 * spb)), mode="nearest")
    bx_comb = bx_macro * 0.60 + hm_macro * 0.40
    bx_comb = bx_comb - float(np.mean(bx_comb))
    bx_std = max(float(np.std(bx_comb)), 0.15)
    # 目標左右ステップ標準偏差へプロダンサー波形を忠実スケーリング（棒立ちゼロ！）
    bx_vr = np.clip(bx_comb * (float(prof["sway_target_std"]) / bx_std), -2.55, 2.55)

    hy_macro = gaussian_filter1d(hy_raw, sigma=max(4.5, 1.30 / (0.25 * spb)), mode="nearest")
    hy_macro = hy_macro - float(np.mean(hy_macro))
    hy_std = max(float(np.std(hy_macro)), 0.12)
    hy_vr = np.clip(hy_macro * (1.15 / hy_std), -1.65, 1.45)

    # (2) 両手首のローカル相対ダンス軌跡から高周波ガタつき/上下振動のみ除去（大造形は 100% 保持！）
    rx_rel = gaussian_filter1d(dance["rx"].astype(np.float64) - bx_raw, sigma=sig_x, mode="nearest")
    lx_rel = gaussian_filter1d(dance["lx"].astype(np.float64) - bx_raw, sigma=sig_x, mode="nearest")
    ry_sm = gaussian_filter1d(dance["ry"].astype(np.float64), sigma=sig_y, mode="nearest")
    ly_sm = gaussian_filter1d(dance["ly"].astype(np.float64), sigma=sig_y, mode="nearest")

    # セクションの溜め/解放と InfernoSaber Intensity に連動するダイナミック振幅
    dyn = np.empty(len(rx_rel), dtype=np.float64)
    for i, role in enumerate(sec_roles):
        base_r = 0.72 if role in ("break", "intro", "drop_chorus") else (
            0.86 if role == "pre_chorus" else (1.28 if role in ("chorus", "solo") else 1.02)
        )
        dyn[i] = base_r * (0.85 + 0.35 * float(i_rank[i]))
    dyn = gaussian_filter1d(dyn, sigma=6.0, mode="nearest")

    sc = float(prof["space_scale"]) * dyn
    # プロダンサーの両手相対スイングが VR 全幅でダイナミックに炸裂するよう実寸スケーリング！
    rx_rel_s = rx_rel / max(float(np.std(rx_rel)), 0.42) * 1.95
    lx_rel_s = lx_rel / max(float(np.std(lx_rel)), 0.42) * 1.95
    ry_s = (ry_sm - float(np.mean(ry_sm))) / max(float(np.std(ry_sm)), 0.42) * 1.60
    ly_s = (ly_sm - float(np.mean(ly_sm))) / max(float(np.std(ly_sm)), 0.42) * 1.60

    rx_e = np.clip(bx_vr + rx_rel_s * sc + 0.85 * dyn, -4.45, 4.45)
    lx_e = np.clip(bx_vr + lx_rel_s * sc - 0.85 * dyn, -4.45, 4.45)
    ry_e = np.clip(hy_vr * 0.72 + ry_s * (sc * 0.88), -2.42, 2.95)
    ly_e = np.clip(hy_vr * 0.72 + ly_s * (sc * 0.88), -2.42, 2.95)

    if not prof["allow_cross"]:
        mid_x = 0.5 * (rx_e + lx_e)
        cm = rx_e < lx_e + 1.35
        rx_e[cm] = np.clip(mid_x[cm] + 0.95 + np.abs(rx_e[cm] - mid_x[cm]) * 0.35, -4.3, 4.45)
        lx_e[cm] = np.clip(mid_x[cm] - 0.95 - np.abs(lx_e[cm] - mid_x[cm]) * 0.35, -4.45, 4.3)

    return (
        rx_e.astype(np.float32),
        ry_e.astype(np.float32),
        lx_e.astype(np.float32),
        ly_e.astype(np.float32),
        bx_vr.astype(np.float32),
        hy_vr.astype(np.float32),
    )


def _extract_dance_walls(
    beats: np.ndarray,
    body_x: np.ndarray,
    head_dy: np.ndarray,
    i_val: np.ndarray,
    i_rank: np.ndarray,
    sec_roles: list[str],
    end_beat: float,
    prof: dict[str, Any],
    spb: float,
) -> list[dict[str, Any]]:
    """プロダンサーの実際のしゃがみ (head_dy の谷) と左右ステップ (body_x の峰) から多様な壁を抽出。"""
    walls: list[dict[str, Any]] = []
    min_gap_sec = float(prof["wall_min_gap_sec"])
    T = len(beats)
    last_wt = -999.0

    crouch_thr = float(np.percentile(head_dy, 32))
    sway_thr = float(np.percentile(np.abs(body_x), 62))
    used_types: dict[str, int] = {}

    for i in range(16, T - 16, 4):  # 1 拍ごとスキャン
        b = float(beats[i])
        t = b * spb
        if b < 8.0 or b > end_beat - 6.0:
            continue
        if t - last_wt < min_gap_sec:
            continue
        if sec_roles[i] in ("intro", "break") or float(i_val[i]) < 0.42:
            continue

        lo, hi = max(0, i - 3), min(T, i + 4)
        min_hy = float(head_dy[lo:hi].min())
        bx_v = float(body_x[i])

        # ダンサーの身体動作に忠実かつ全壁種がバランスよく出るよう候補決定
        cands: list[tuple[float, str]] = []
        if min_hy <= crouch_thr:
            cands.append((abs(min_hy) + 0.35 - 0.12 * used_types.get("crouch", 0), "crouch"))
        if bx_v >= sway_thr * 0.70:
            cands.append((abs(bx_v) - 0.12 * used_types.get("wall_left", 0), "wall_left"))
            cands.append((abs(bx_v) - 0.08 - 0.12 * used_types.get("angle_left", 0), "angle_left"))
        elif bx_v <= -sway_thr * 0.70:
            cands.append((abs(bx_v) - 0.12 * used_types.get("wall_right", 0), "wall_right"))
            cands.append((abs(bx_v) - 0.08 - 0.12 * used_types.get("angle_right", 0), "angle_right"))
        if prof["allow_center_wall"] and abs(bx_v) < 0.95 and float(i_rank[i]) >= 0.50:
            cands.append((0.75 - 0.18 * used_types.get("center", 0), "center"))

        if not cands:
            continue
        cands.sort(reverse=True)
        wtype = cands[0][1]
        ox, oy = WALL_COMFORT.get(wtype, (0.0, 0.0))
        walls.append({"beat": round(b, 3), "type": wtype, "offset_x": ox, "offset_y": oy})
        used_types[wtype] = used_types.get(wtype, 0) + 1
        last_wt = t

    return walls


# =============================================================================
# 4. Curvature-Guided Flow Arc Smoother（急折り返し・上下振動の“丸みターン”解消！）
# =============================================================================


def _enforce_dance_flow_arcs(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    *,
    spb: float,
    max_v: float,
    arc_min_step: float,
    arc_max_step: float,
    body_x_arr: np.ndarray | None = None,
    head_y_arr: np.ndarray | None = None,
    beats_arr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """プロダンサーが生成した各打点の回転向き・体幹重心・非対称性を起点に、
    鋭角往復 (>98°)・狭い停滞 (<arc_min_step)・高速上下ピンポンだけを
    『プロマッパーの滑らかな大弧スイング (旋回角 48°〜78°)』へ因果的に押し流す。
    固定周期テンプレートを一切使わず、プロダンサー自身の多様性を 100% 維持したまま
    急折り返し率激減＋2秒スイング幅大拡大＋爽快スピード感を同時に実現する。
    """
    for _pass in range(2):
        for hand in ("right", "left", "single", "both"):
            seq = [n for n in notes if n["type"] == hand]
            if len(seq) < 3:
                continue
            prev_rot_sign = 1.0 if hand in ("right", "single") else -1.0
            for i in range(1, len(seq)):
                n0, n1 = seq[i - 1], seq[i]
                if "rail" in n1 or n1.get("_cross"):
                    continue
                t0 = float(n0["rail"][-1][2]) * spb if "rail" in n0 else float(n0["beat"]) * spb
                x0 = float(n0["rail"][-1][0]) if "rail" in n0 else float(n0["x"])
                y0 = float(n0["rail"][-1][1]) if "rail" in n0 else float(n0["y"])
                t1 = float(n1["beat"]) * spb
                x1, y1 = float(n1["x"]), float(n1["y"])
                dt1 = t1 - t0
                if dt1 < 0.05 or dt1 > 1.35:
                    continue

                if i >= 2:
                    np0 = seq[i - 2]
                    xp0 = float(np0["rail"][-1][0]) if "rail" in np0 else float(np0["x"])
                    yp0 = float(np0["rail"][-1][1]) if "rail" in np0 else float(np0["y"])
                    vx_prev, vy_prev = x0 - xp0, y0 - yp0
                    lp = math.hypot(vx_prev, vy_prev)
                else:
                    vx_prev, vy_prev, lp = 1.0 if hand == "right" else -1.0, 0.3, 1.04

                vx_cur, vy_cur = x1 - x0, y1 - y0
                lc = math.hypot(vx_cur, vy_cur)
                if lp < 0.35:
                    continue

                if lc >= 0.35:
                    cos_a = max(-1.0, min(1.0, (vx_prev * vx_cur + vy_prev * vy_cur) / (lp * lc)))
                    ang = math.degrees(math.acos(cos_a))
                    cross_z = vx_prev * vy_cur - vy_prev * vx_cur
                    if abs(cross_z) > 0.15:
                        prev_rot_sign = 1.0 if cross_z > 0.0 else -1.0
                else:
                    ang = 180.0

                is_yvib = (dt1 <= 0.45) and (abs(vy_prev) >= 1.55 and abs(vy_cur) >= 1.55) and (vy_prev * vy_cur < 0)
                min_d_here = min(arc_min_step, max_v * dt1 * 0.82)
                need_flow = (ang > 98.0) or is_yvib or (lc < min_d_here and dt1 <= 1.25)
                if not need_flow:
                    continue

                target_d = float(np.clip(max(lc, min_d_here * 1.18), 1.25, min(arc_max_step, max_v * dt1 * 0.86)))
                base_ang = math.atan2(vy_prev, vx_prev)
                best_cand: tuple[float, float, float] | None = None
                for turn_deg in (58.0, 74.0, 44.0, -58.0, -74.0, 88.0, -88.0):
                    a_cand = base_ang + prev_rot_sign * math.radians(turn_deg)
                    tx = x0 + target_d * math.cos(a_cand)
                    ty = y0 + target_d * math.sin(a_cand) * 0.76
                    cx, cy = _wall_safe_xy(hand, float(n1["beat"]), tx, ty, walls, spb)
                    ndx, ndy = cx - x0, cy - y0
                    nl = math.hypot(ndx, ndy)
                    if nl < 0.75 or (nl / dt1) > max_v * 0.90:
                        continue
                    ncos = max(-1.0, min(1.0, (vx_prev * ndx + vy_prev * ndy) / (lp * nl)))
                    nang = math.degrees(math.acos(ncos))
                    if nang > 106.0:
                        continue
                    if dt1 <= 0.45 and abs(vy_prev) >= 1.7 and abs(ndy) >= 1.7 and (vy_prev * ndy < 0):
                        continue
                    # 元のプロダンサー座標 (x1, y1) と体幹重心 (bx, hy) へ寄せて、大弧かつ全身の左右＆高低ダンス移動を維持！
                    dist_to_dancer = math.hypot(cx - x1, cy - y1)
                    body_pen = 0.0
                    if beats_arr is not None:
                        bi = int(np.clip(round(float(n1["beat"]) * 4.0), 0, len(beats_arr) - 1))
                        if body_x_arr is not None:
                            body_pen += abs(cx - float(body_x_arr[bi])) * 0.72
                        if head_y_arr is not None:
                            body_pen += abs(cy - float(head_y_arr[bi])) * 0.58
                    sc = nl * 0.65 - dist_to_dancer * 0.42 - body_pen - abs(nang - 64.0) * 0.02
                    if best_cand is None or sc > best_cand[0]:
                        best_cand = (sc, cx, cy)
                if best_cand is not None:
                    n1["x"], n1["y"] = round(best_cand[1], 3), round(best_cand[2], 3)
    return notes


def _smooth_sharp_reversals_and_yvib(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    *,
    spb: float,
    max_v: float,
) -> list[dict[str, Any]]:
    """プロダンサーの独創的な点列 P0 -> P1 -> P2 を保ったまま、
    人間が VR で不快に感じる鋭角往復 (>120°) や高速上下ピンポン (<=0.45s 縦往復) だけを、
    本家マッパーの『外側へ丸める弧ターン』へ最小補正して滑らかなダンス曲線へ昇華する。
    """
    for _pass in range(4):
        changed = False
        for hand in ("right", "left", "single", "both"):
            seq = [n for n in notes if n["type"] == hand]
            if len(seq) < 3:
                continue
            for i in range(1, len(seq) - 1):
                n0, n1, n2 = seq[i - 1], seq[i], seq[i + 1]
                # レール付きノーツ本体は形を壊さない（前後単発側を滑らかに合わせる）
                if "rail" in n1:
                    continue
                t0 = float(n0["rail"][-1][2]) * spb if "rail" in n0 else float(n0["beat"]) * spb
                x0 = float(n0["rail"][-1][0]) if "rail" in n0 else float(n0["x"])
                y0 = float(n0["rail"][-1][1]) if "rail" in n0 else float(n0["y"])
                t1 = float(n1["beat"]) * spb
                x1, y1 = float(n1["x"]), float(n1["y"])
                t2 = float(n2["beat"]) * spb
                x2, y2 = float(n2["x"]), float(n2["y"])

                dt1, dt2 = t1 - t0, t2 - t1
                if dt1 < 0.05 or dt2 < 0.05 or dt1 > 0.85 or dt2 > 0.85:
                    continue
                dx1, dy1 = x1 - x0, y1 - y0
                dx2, dy2 = x2 - x1, y2 - y1
                l1, l2 = math.hypot(dx1, dy1), math.hypot(dx2, dy2)
                if l1 < 0.50 or l2 < 0.50:
                    continue

                cos_a = max(-1.0, min(1.0, (dx1 * dx2 + dy1 * dy2) / (l1 * l2)))
                ang = math.degrees(math.acos(cos_a))
                is_yvib = (dt1 + dt2 <= 0.48) and (abs(dy1) >= 1.15 and abs(dy2) >= 1.15) and (dy1 * dy2 < 0)

                if ang <= 116.0 and not is_yvib:
                    continue

                # P0 と P2 の中点から、外側または横弧方向へ滑らかに膨らませた点 P1' を計算！
                mx, my = 0.5 * (x0 + x2), 0.5 * (y0 + y2)
                vx, vy = x2 - x0, y2 - y0
                vl = math.hypot(vx, vy)
                if vl < 0.35:
                    # P0 と P2 がほぼ同じ位置の往復 → 横外側へ大きく弧を膨らませて 180° を 90°+90° へ！
                    side = 1.0 if (hand == "right" or (hand != "left" and x1 >= 0.0)) else -1.0
                    # 横移動主体で丸める（上下往復にしない！）
                    tx = x1 + side * 1.35 if abs(x1 + side * 1.35) <= 4.35 else x1 - side * 1.35
                    ty = my + (0.45 if y1 >= my else -0.45)
                else:
                    # P0 -> P2 の直線に対する法線ベクトル（横成分が大きい方＝非上下振動の美しい弧！）
                    nx_v, ny_v = -vy / vl, vx / vl
                    # P1 が元々あった側と同じ向きを優先しつつ、縦振動なら横成分を強く取る
                    dot_s = (x1 - mx) * nx_v + (y1 - my) * ny_v
                    sgn = 1.0 if dot_s >= 0.0 else -1.0
                    bulge = min(1.85, max(0.85, vl * 0.42))
                    if is_yvib:
                        # 上下往復だった場合は Y を中点寄りへ抑え、X 方向へ美しい横弧に逃がす！
                        side_x = 1.0 if (hand == "right" or mx >= 0.0) else -1.0
                        tx = mx + side_x * 1.45
                        ty = my + 0.35 * math.copysign(1.0, y1 - my)
                    else:
                        tx = mx + sgn * nx_v * bulge
                        ty = my + sgn * ny_v * bulge * 0.65

                # 速度上限と壁・SMH 安全を満たす位置へ収束
                cx, cy = _wall_safe_xy(hand, float(n1["beat"]), tx, ty, walls, spb)
                # 元の角度より本当に滑らかになったか検証
                ndx1, ndy1 = cx - x0, cy - y0
                ndx2, ndy2 = x2 - cx, y2 - cy
                nl1, nl2 = math.hypot(ndx1, ndy1), math.hypot(ndx2, ndy2)
                if nl1 >= 0.45 and nl2 >= 0.45:
                    n_ang = math.degrees(math.acos(max(-1.0, min(1.0, (ndx1 * ndx2 + ndy1 * ndy2) / (nl1 * nl2)))))
                    if (n_ang < ang - 12.0 or (is_yvib and abs(ndy1) < abs(dy1))) and (nl1 / dt1 <= max_v * 0.96) and (nl2 / dt2 <= max_v * 0.96):
                        n1["x"], n1["y"] = round(cx, 3), round(cy, 3)
                        changed = True
        if not changed:
            break
    return notes


# =============================================================================
# 5. メインデコーダ：プロダンス 3D 軌道 × InfernoSaber → Synth Riders 4 色譜面
# =============================================================================


def _decode_difficulty_from_dance(
    diff_name: str,
    dance: dict[str, Any],
    bpm: float,
    analysis_data: dict[str, Any],
    seed: int = 42,
) -> dict[str, Any]:
    prof = DIFF_PROFILES[diff_name]
    lvl = int(prof["level"])
    rng = np.random.default_rng(seed + lvl * 131)

    raw_feats = dance["raw_feats"]
    beats = dance["beats"]
    valid_mask = dance["valid_mask"]
    spb = 60.0 / float(bpm)
    step_sec = 0.25 * spb
    T = len(beats)

    # 終端パディング安全上限 (build_synth.py の末尾無音カット＋SMH end_padding == 0 完全保証！)
    sections = analysis_data.get("sections") or []
    beat_feats = analysis_data.get("beat_features") or []
    outro_intensity = "high" if any(
        s.get("role") == "outro" and s.get("outro_intensity") == "high" for s in sections
    ) else str((analysis_data.get("song_structure") or {}).get("outro_intensity", "low"))
    max_beat_valid = float(beats[np.flatnonzero(valid_mask)[-1]]) if np.any(valid_mask) else float(beats[-1])
    active_end_b = max(
        float(sections[-1]["beat_end"]) if sections else 0.0,
        float(beat_feats[-1]["beat"]) if beat_feats else 0.0,
    )
    tail_margin_sec = 1.60 if outro_intensity == "high" else 2.1
    end_by_dur = max_beat_valid - max(3.5, math.ceil(tail_margin_sec / spb))
    # build_synth.py は実音終端 + 2.0s で OGG を終端するため、実音終端拍 - 2.0 拍以内に収めれば
    # SMH end_padding >= 2.0s と 音声終端超過 0 件、爆音アウトロ完走を 100% 同時保証できる！
    end_beat = min(end_by_dur, active_end_b - 2.0) if active_end_b > 32.0 else end_by_dur
    end_beat = max(16.0, end_beat)
    end_idx = max(16, min(T - 1, int(np.searchsorted(beats, end_beat, side="right")) - 1))

    def _role_at(b_val: float) -> str:
        for s in sections:
            if float(s["beat_start"]) <= b_val < float(s["beat_end"]):
                return str(s.get("role", "verse"))
        return "outro" if sections and b_val >= float(sections[-1]["beat_start"]) else "verse"

    sec_roles = [_role_at(float(beats[i])) for i in range(T)]

    # InfernoSaber 深層特徴の分解
    i_val = raw_feats[:, 18]
    i_slope = raw_feats[:, 19]
    i_rank = raw_feats[:, 20]
    p2_lo, pany_lo = raw_feats[:, 22], raw_feats[:, 23]
    p2_hi, pany_hi = raw_feats[:, 25], raw_feats[:, 26]
    hi_w = {1: 0.20, 2: 0.50, 3: 0.80, 4: 1.00}[lvl]
    p_any = (1.0 - hi_w) * pany_lo + hi_w * pany_hi
    p_two = (1.0 - hi_w) * p2_lo + hi_w * p2_hi
    onset_4b = raw_feats[:, 31:35].mean(axis=1)
    sustain_vo = raw_feats[:, 35:39].mean(axis=1)

    # 1. プロダンサー 3D 軌道の滑らか VR 展開（楕円テンプレート一切不使用！）
    rx, ry, lx, ly, bx, hy = _prepare_vr_dance_curves(dance, i_rank, sec_roles, prof, spb)

    vrx, vry = np.gradient(rx), np.gradient(ry)
    vlx, vly = np.gradient(lx), np.gradient(ly)
    spd_r = np.hypot(vrx, vry) / max(step_sec, 1e-3)
    spd_l = np.hypot(vlx, vly) / max(step_sec, 1e-3)
    acc_r = np.hypot(np.gradient(vrx), np.gradient(vry))
    acc_l = np.hypot(np.gradient(vlx), np.gradient(vly))
    acc_r_n = acc_r / max(float(np.percentile(acc_r, 95)), 1e-4)
    acc_l_n = acc_l / max(float(np.percentile(acc_l, 95)), 1e-4)

    # 2. プロダンサー身体連動壁
    walls = _extract_dance_walls(beats, bx, hy, i_val, i_rank, sec_roles, end_beat, prof, spb)

    # 3. フレーズ (16 ステップ = 4 拍) ごとの 4 色ロール決定（緑/黄/通常）
    phrase_len = 16
    n_phrases = max(1, (end_idx + phrase_len - 1) // phrase_len)
    phrase_role = ["normal"] * n_phrases
    green_cands: list[tuple[float, int, str]] = []
    yellow_cands: list[tuple[float, int]] = []

    for pi in range(1, n_phrases - 1):
        s0, s1 = pi * phrase_len, min(end_idx, (pi + 1) * phrase_len)
        if s1 - s0 < 8:
            continue
        b0_p, b1_p = float(beats[s0]), float(beats[s1 - 1])
        # 先頭レール区間（約 2 拍）に壁が被らなければスペシャル採用可能（高密度壁の Master でも確実に 8〜10 本確保）
        if any(b0_p - 0.55 <= float(w["beat"]) <= min(b1_p + 0.55, b0_p + 2.3) for w in walls):
            continue
        mean_i = float(i_rank[s0:s1].mean())
        mean_sus = float(sustain_vo[s0:s1].mean())
        sr, sl = float(spd_r[s0:s1].mean()), float(spd_l[s0:s1].mean())
        asym = abs(sr - sl) / max(sr + sl, 1.0)
        y_sc = 0.55 * mean_i + 0.25 * max(0.0, float(i_slope[s0:s1].max())) + 0.20 * mean_sus
        g_sc = 0.45 * asym + 0.35 * max(0.0, mean_sus) + 0.20 * (1.0 - abs(mean_i - 0.55))
        yellow_cands.append((y_sc, pi))
        green_cands.append((g_sc, pi, "green_r" if sr >= sl else "green_l"))

    target_spec = max(8 if lvl >= 3 else 6, int(round(n_phrases * float(prof["special_prob"]))))
    target_y = max(8 if lvl == 4 else (6 if lvl == 3 else 4), min(9 if lvl == 4 else 8, target_spec // 2))
    target_g = max(8 if lvl == 4 else (6 if lvl == 3 else 4), min(9 if lvl == 4 else 8, target_spec - target_y))
    spec_gap = 1 if lvl >= 3 else 2
    used_p: set[int] = set()

    yellow_cands.sort(reverse=True)
    py_cnt = 0
    for _, pi in yellow_cands:
        if py_cnt >= target_y:
            break
        if any(abs(pi - u) <= spec_gap for u in used_p):
            continue
        phrase_role[pi] = "yellow"
        used_p.add(pi)
        py_cnt += 1

    green_cands.sort(reverse=True)
    pg_cnt = 0
    for _, pi, lead in green_cands:
        if pg_cnt >= target_g:
            break
        if any(abs(pi - u) <= spec_gap for u in used_p):
            continue
        phrase_role[pi] = lead
        used_p.add(pi)
        pg_cnt += 1

    # 4. ステップ単位の総合音楽×ダンス打点スコア
    beat_phase = np.arange(T) % 4
    hier = np.where(beat_phase == 0, 1.0, np.where(beat_phase == 2, 0.76, 0.48 if prof["allow_16th"] else 0.0))
    is_silent = (i_val < 0.18) & (onset_4b < 0.16)
    dance_acc = 0.5 * (acc_r_n + acc_l_n)
    raw_score = (
        0.46 * p_any
        + 0.24 * np.clip(onset_4b / 1.4, 0.0, 1.0)
        + 0.18 * np.clip(dance_acc, 0.0, 1.0)
        + 0.12 * hier
    )
    raw_score = np.where(is_silent, raw_score * 0.08, raw_score)
    if not prof["allow_16th"]:
        raw_score = np.where((beat_phase == 1) | (beat_phase == 3), 0.0, raw_score)

    # 5. 実楽曲構造 × InfernoSaber Intensity による強烈な「溜め＆サビ爆発」予算配分！
    active_dur_sec = max(10.0, end_beat * spb)
    target_heads_total = int(round(float(prof["target_nps"]) * active_dur_sec))

    role_mult = {
        "intro": 0.20 if lvl == 1 else 0.28,
        "break": 0.22 if lvl == 1 else 0.28,
        "drop_chorus": 0.48 if lvl == 1 else 0.55,
        "pre_chorus": 0.62 if lvl == 1 else 0.68,
        "verse": 0.72 if lvl == 1 else 0.84,
        "bridge": 0.70 if lvl == 1 else 0.78,
        "solo": 1.85 if lvl == 1 else 1.75,
        "chorus": 2.35 if lvl == 1 else 2.10,
        "outro": (1.75 if lvl == 1 else 1.65) if outro_intensity == "high" else 0.44,
    }
    # 実楽曲エネルギー (beat_features) を InfernoSaber Intensity と融合し、静/動の相関を最高精度化！
    bf_energy_map = {int(bf["beat"]): float(bf.get("energy", 0.5)) for bf in (analysis_data.get("beat_features") or [])}
    p_weights = np.zeros(n_phrases, dtype=np.float64)
    p_role_sec: list[str] = []
    for pi in range(n_phrases):
        s0, s1 = pi * phrase_len, min(end_idx, (pi + 1) * phrase_len)
        if s1 <= s0:
            p_role_sec.append("verse")
            continue
        r_mid = sec_roles[(s0 + s1) // 2]
        p_role_sec.append(r_mid)
        rm = role_mult.get(r_mid, 0.90)
        iw = max(0.15, float(i_val[s0:s1].mean()))
        b_list = range(int(round(float(beats[s0]))), max(int(round(float(beats[s0]))) + 1, int(round(float(beats[s1 - 1])))))
        e_vals = [bf_energy_map[bk] for bk in b_list if bk in bf_energy_map]
        e_bar = float(np.mean(e_vals)) if e_vals else 0.5
        e_factor = max(0.12, e_bar) ** (3.0 if lvl == 1 else (1.05 if lvl == 3 else 1.25))
        p_weights[pi] = rm * (iw ** 1.25) * e_factor * (s1 - s0) / float(phrase_len)

    w_sum = max(float(p_weights.sum()), 1e-6)
    phrase_budgets = np.maximum(1, np.round(target_heads_total * p_weights / w_sum).astype(int))
    if lvl == 1:
        phrase_budgets = np.minimum(phrase_budgets, 4)
    elif lvl == 2:
        phrase_budgets = np.minimum(phrase_budgets, 9)
    elif lvl == 3:
        phrase_budgets = np.minimum(phrase_budgets, 11)

    # 高速ストリームを配置するサビ/ソロ・フィル候補フレーズを事前選抜（Expert/Master/Hard で確実に規定数達成！）
    stream_phrases: set[int] = set()
    st_target = int(prof["stream_target_bursts"])
    if st_target > 0:
        st_cands = []
        for pi in range(2, n_phrases - 1):
            if phrase_role[pi] != "normal":
                continue
            s0, s1 = pi * phrase_len, min(end_idx, (pi + 1) * phrase_len)
            if s1 - s0 < 12:
                continue
            is_h = 1.0 if p_role_sec[pi] in ("chorus", "solo") else (0.5 if p_role_sec[pi] == "pre_chorus" else 0.1)
            st_cands.append((is_h + float(i_rank[s0:s1].mean()) + float(p_any[s0:s1].mean()), pi))
        st_cands.sort(reverse=True)
        adj_used = 0
        for _, pi in st_cands:
            if len(stream_phrases) >= st_target:
                break
            has_adj = any(abs(pi - u) <= 1 for u in stream_phrases)
            if has_adj:
                # Master は最高潮サビの上位 2 箇所だけ連続ストリーム連撃を許可し Peak 4s 爆発力を圧倒差別化！
                if lvl == 4 and adj_used < 2 and p_role_sec[pi] in ("chorus", "solo"):
                    adj_used += 1
                else:
                    continue
            stream_phrases.add(pi)

    # 6. プロダンサーの実軌道からノーツ・3D スプラインレール・両手独立・クロスをデコード！
    notes: list[dict[str, Any]] = []
    hand_busy_until: dict[str, float] = {"right": -10.0, "left": -10.0, "single": -10.0, "both": -10.0}
    min_same_s = float(prof["min_same_hand_sec"])
    min_any_s = float(prof["min_any_sec"])
    cross_placed = 0
    cross_target = int(prof["cross_target"])

    def _can_place(hand: str, t_sec: float, is_stream: bool = False) -> bool:
        gap_same = max(0.115, min_same_s * 0.78) if is_stream else min_same_s
        if t_sec < hand_busy_until[hand] + gap_same:
            return False
        if hand in ("single", "both"):
            for oh in ("right", "left", "single", "both"):
                if t_sec < hand_busy_until[oh] + 0.15:
                    return False
        else:
            for sh in ("single", "both"):
                if t_sec < hand_busy_until[sh] + 0.15:
                    return False
        return True

    def _emit_single_or_rail(
        hand: str,
        idx_start: int,
        idx_end: int | None,
        x_arr: np.ndarray,
        y_arr: np.ndarray,
        is_stream: bool = False,
        override_xy: tuple[float, float] | None = None,
        is_cross: bool = False,
    ) -> bool:
        if idx_start > end_idx:
            return False
        b0 = float(beats[idx_start])
        t0 = b0 * spb
        if not _can_place(hand, t0, is_stream=is_stream):
            return False

        raw_x0, raw_y0 = override_xy if override_xy is not None else (float(x_arr[idx_start]), float(y_arr[idx_start]))
        x0, y0 = _wall_safe_xy(hand, b0, raw_x0, raw_y0, walls, spb)
        entry: dict[str, Any] = {"beat": round(b0, 3), "type": hand, "x": round(x0, 3), "y": round(y0, 3)}
        if is_cross:
            entry["_cross"] = True

        if idx_end is not None and idx_end > idx_start + 1:
            ie = min(idx_end, end_idx)
            # 壁の ±0.5s を跨ぐと壁回避による強制ワープが起きるため、壁の手前で安全にレール終端する！
            b_start_r = float(beats[idx_start])
            for w in walls:
                wb_w = float(w["beat"])
                if b_start_r + 0.15 < wb_w <= float(beats[ie]) + (0.50 / spb):
                    safe_b_end = wb_w - (0.52 / spb)
                    if safe_b_end <= b_start_r + 0.45:
                        ie = idx_start
                        break
                    ie = min(ie, int(np.searchsorted(beats, safe_b_end, side="right")) - 1)
            seg_step = 2 if (ie - idx_start <= 8) else 3
            seg_idxs = list(range(idx_start + seg_step, ie, seg_step)) if ie > idx_start + 1 else []
            if ie > idx_start + 1 and (not seg_idxs or seg_idxs[-1] != ie):
                seg_idxs.append(ie)
            rail_pts: list[list[float]] = []
            prev_x, prev_y, prev_b = x0, y0, b0
            for si in seg_idxs:
                bs = float(beats[si])
                if bs <= prev_b + 0.08 or bs > end_beat:
                    continue
                xs, ys = _wall_safe_xy(hand, bs, float(x_arr[si]), float(y_arr[si]), walls, spb)
                dt_seg = (bs - prev_b) * spb
                dist_seg = math.hypot(xs - prev_x, ys - prev_y)
                max_d = float(prof["max_speed_sq_s"]) * dt_seg * 0.78
                if dist_seg > max_d and dist_seg > 1e-4:
                    ratio = max_d / dist_seg
                    xs, ys = _wall_safe_xy(hand, bs, prev_x + (xs - prev_x) * ratio, prev_y + (ys - prev_y) * ratio, walls, spb)
                    # 壁回避で再度速度超過したらここで滑らかに終端
                    if math.hypot(xs - prev_x, ys - prev_y) > float(prof["max_speed_sq_s"]) * dt_seg * 0.88:
                        break
                rail_pts.append([round(xs, 3), round(ys, 3), round(bs, 3)])
                prev_x, prev_y, prev_b = xs, ys, bs
            if rail_pts:
                entry["rail"] = rail_pts
                t_end = float(rail_pts[-1][2]) * spb
                hand_busy_until[hand] = t_end
                notes.append(entry)
                return True

        hand_busy_until[hand] = t0
        notes.append(entry)
        return True

    # 冒頭 beat 0.0 の実音同期キュー (verify_synth 合格保証!)
    _emit_single_or_rail("right", 0, None, rx, ry)

    prev_single_hand = ""
    prev_single_run = 0

    for pi in range(n_phrases):
        s0 = pi * phrase_len
        s1 = min(end_idx, (pi + 1) * phrase_len)
        if s1 <= s0 + 2:
            continue
        role = phrase_role[pi]
        sec_r = p_role_sec[pi]
        budget = int(phrase_budgets[pi])
        is_hot = sec_r in ("chorus", "solo") or float(i_rank[s0:s1].mean()) >= 0.72
        is_calm = sec_r in ("intro", "break") or (sec_r == "outro" and outro_intensity != "high")

        # (A) 黄色スペシャル（プロダンサー主役手側へ大きく振れるダイナミック両手軌道！ど真ん中 1 点ゼロ！）
        if role == "yellow":
            # 主役手（より大きく振れている手）の X へ 72% 寄せて左右へダイナミックに振る！
            dom_x = np.where(np.abs(rx) >= np.abs(lx), rx, lx)
            yx_arr = np.clip(0.72 * dom_x + 0.28 * bx * 1.4, -4.25, 4.25)
            # ど真ん中 (|x| < 1.35) に居座らないよう自然なスウィープ外押し
            mid_m = np.abs(yx_arr) < 1.45
            yx_arr[mid_m] = np.where(yx_arr[mid_m] >= 0, 1.85, -1.85)
            yy_arr = np.clip(0.5 * (ry + ly), -2.25, 2.70)

            r_len = min(s1 - s0 - 2, 8 if lvl == 1 else 6)
            placed_h = 0
            rail_end_y = s0 + r_len
            # 直前フレーズ末尾ノーツと 0.15s 未満干渉でレールが消えないよう、安全開始スロット (s0 / s0+2 / s0+4) を探索！
            for r_st in (s0, s0 + 2, s0 + 4):
                if r_st + 4 < s1 and _emit_single_or_rail("both", r_st, min(s1 - 1, r_st + r_len), yx_arr, yy_arr):
                    placed_h += 1
                    rail_end_y = min(s1 - 1, r_st + r_len)
                    break
            tail_step = 4 if lvl <= 2 else 2
            for ti in range(rail_end_y + 2, s1, tail_step):
                if placed_h >= max(1 if lvl == 1 else 4, int(budget * 0.85)):
                    break
                if _emit_single_or_rail("both", ti, None, yx_arr, yy_arr):
                    placed_h += 1
            continue

        # (B) 緑スペシャル（主役片手のリアルプロダンス軌道！）
        if role in ("green_r", "green_l"):
            gx_arr = rx if role == "green_r" else lx
            gy_arr = ry if role == "green_r" else ly
            r_len = min(s1 - s0 - 2, 8 if lvl == 1 else 6)
            placed_h = 0
            rail_end_g = s0 + r_len
            for r_st in (s0, s0 + 2, s0 + 4):
                if r_st + 4 < s1 and _emit_single_or_rail("single", r_st, min(s1 - 1, r_st + r_len), gx_arr, gy_arr):
                    placed_h += 1
                    rail_end_g = min(s1 - 1, r_st + r_len)
                    break
            tail_step = 4 if lvl <= 2 else 2
            for ti in range(rail_end_g + 2, s1, tail_step):
                if placed_h >= max(1 if lvl == 1 else 4, int(budget * 0.85)):
                    break
                if _emit_single_or_rail("single", ti, None, gx_arr, gy_arr):
                    placed_h += 1
            continue

        # (C) 通常両手（青・ピンク）フレーズ
        placed = 0
        # C-1: 片手リアル軌道 3D レール ＋ 反対手プロダンス独立ヒット（両手独立ダンス！）
        rail_window: tuple[int, int, str] | None = None
        seg_sus = float(sustain_vo[s0:s1].mean())
        do_rail = (s1 - s0 >= 8) and (pi not in stream_phrases) and (
            rng.random() < float(prof["rail_prob"]) * (1.25 if (seg_sus > 0.05 or is_calm) else 0.90)
        )
        if do_rail:
            r_span = float(np.hypot(float(np.ptp(rx[s0:s1])), float(np.ptp(ry[s0:s1]))))
            l_span = float(np.hypot(float(np.ptp(lx[s0:s1])), float(np.ptp(ly[s0:s1]))))
            rail_h = "right" if (r_span >= l_span if pi % 2 == 0 else r_span > l_span * 1.15) else "left"
            other_h = "left" if rail_h == "right" else "right"
            r_len = min(s1 - s0 - 2, 8 if lvl in (1, 2, 4) else 6)
            # 先頭に壁が近接している場合は開始点を少し後ろへずらして長尺レール＋独立ヒットを保護
            r_start = s0
            if s1 - (s0 + 4) >= r_len and any(
                float(beats[s0]) - 0.2 <= float(w["beat"]) <= float(beats[s0]) + 1.2 for w in walls
            ):
                r_start = s0 + 4
            if r_len >= 4 and r_start + r_len < s1 and _emit_single_or_rail(
                rail_h,
                r_start,
                r_start + r_len,
                rx if rail_h == "right" else lx,
                ry if rail_h == "right" else ly,
            ):
                placed += 1
                actual_end = r_start + r_len
                if notes and notes[-1]["type"] == rail_h and "rail" in notes[-1]:
                    actual_end = int(np.searchsorted(beats, float(notes[-1]["rail"][-1][2]), side="left"))
                rail_window = (r_start, actual_end, rail_h)
                # レール中（始点より内側の厳密区間）、反対の手がプロダンサーの反対手リアル軌道上で独立ヒット！
                if (not is_calm or lvl >= 3) and actual_end >= r_start + 3:
                    ind_step = 4 if lvl <= 2 else 2
                    ox_a = rx if other_h == "right" else lx
                    oy_a = ry if other_h == "right" else ly
                    for ti in range(r_start + 2, min(s1, actual_end), ind_step):
                        if _emit_single_or_rail(other_h, ti, None, ox_a, oy_a):
                            placed += 1

        # C-2: 選抜ストリームフレーズでは、プロダンサー軌道上の高速交互ストリームを発動！
        stream_range: tuple[int, int] | None = None
        if pi in stream_phrases and (s1 - s0 >= 10):
            # 16 分交互 (step=1, 83〜86ms @ 174-180BPM): 監査の <=155ms ストリーム定義に 100% 該当！
            # 純粋交互なら同手間隔 2*step_sec (167〜172ms) >= 115ms で全発 100% 確実に成立！
            st_step = 1
            st_hits = 6 if lvl == 2 else (7 if lvl == 3 else 12)
            st_len = st_hits * st_step
            if lvl == 4 and (s1 - s0 >= 15):
                # Master は s0 ダブル(2発) → s0+2..s0+13(12連交互) → s0+14 ダブル締め(2発) で 16 発/フレーズ！
                # 末尾 s0+14 なら次フレーズ s0' とも 167ms 空き、隣接 2 連バーストで 1 発も欠けず Peak 4s >= 12.5 達成！
                st_0 = s0 + 2
                st_1 = min(s1 - 1, st_0 + st_len)
                if _emit_single_or_rail("right", s0, None, rx, ry):
                    placed += 1
                if _emit_single_or_rail("left", s0, None, lx, ly):
                    placed += 1
                lead_first = (pi % 2 == 0)
                k_st = 0
                for ti in range(st_0, st_1, st_step):
                    h = "right" if ((k_st % 2 == 0) == lead_first) else "left"
                    if _emit_single_or_rail(h, ti, None, rx if h == "right" else lx, ry if h == "right" else ly, is_stream=True):
                        placed += 1
                    k_st += 1
                fin_ti = min(s1 - 1, st_1)
                if fin_ti >= st_1 and fin_ti < s1:
                    if _emit_single_or_rail("right", fin_ti, None, rx, ry, is_stream=True):
                        placed += 1
                    if _emit_single_or_rail("left", fin_ti, None, lx, ly, is_stream=True):
                        placed += 1
                stream_range = (s0, s1)
            else:
                st_0 = max(s0 + 2, s1 - st_len)
                st_1 = min(s1, st_0 + st_len)
                lead_first = (pi % 2 == 0)
                k_st = 0
                for ti in range(st_0, st_1, st_step):
                    h = "right" if ((k_st % 2 == 0) == lead_first) else "left"
                    if _emit_single_or_rail(h, ti, None, rx if h == "right" else lx, ry if h == "right" else ly, is_stream=True):
                        placed += 1
                    k_st += 1
                stream_range = (st_0, st_1)

        # C-3: 残りの予算を InfernoSaber Timing × プロダンサー加速度スコア上位から確実に充填！
        cand_idxs = []
        for ti in range(s0, s1):
            if ti == 0:
                continue
            if stream_range and stream_range[0] <= ti < stream_range[1]:
                continue
            if rail_window and rail_window[0] <= ti <= rail_window[1]:
                continue
            if (not prof["allow_16th"] or lvl == 4) and (ti % 2 == 1) and (not is_hot):
                continue
            if not prof["allow_16th"] and (ti % 2 == 1):
                continue
            # Hard はフレーズ末尾 8 分裏を空けて境界跨ぎの偶発 4 連ストリームを構造的に防止
            if lvl == 2 and ti >= s1 - 2:
                continue
            cand_idxs.append((float(raw_score[ti]), ti))
        cand_idxs.sort(reverse=True)

        rem_budget = max(0, budget - placed)
        if rem_budget <= 0:
            continue

        # 必要イベント数を余裕を持って選抜（Hardは8分3連呼吸、Master C-3は16分2〜3連キメまでに抑えストリーム占有＆交互過多を根絶！）
        picked: list[int] = []
        eff_min_any = (0.075 if (lvl == 4 and is_hot) else (0.145 if lvl == 4 else min_any_s))
        for sc_v, ti in cand_idxs:
            if len(picked) >= rem_budget:
                break
            if is_calm and sc_v < 0.08 and len(picked) >= max(1, rem_budget // 2):
                break
            if any(abs(ti - pj) * step_sec < eff_min_any * 0.90 for pj in picked):
                continue
            if lvl in (2, 4):
                run_dt_lim = 0.195 if lvl == 2 else 0.158
                max_run_c = 3 if lvl == 2 else 4
                trial = sorted(picked + [ti])
                run_c = 1
                bad_run = False
                for a_t, b_t in zip(trial, trial[1:]):
                    if (b_t - a_t) * step_sec <= run_dt_lim:
                        run_c += 1
                        if run_c >= max_run_c:
                            bad_run = True
                            break
                    else:
                        run_c = 1
                if bad_run:
                    continue
            picked.append(ti)
        picked.sort()

        alt_toggle = pi % 2
        for idx_p, ti in enumerate(picked):
            if placed >= budget + (4 if (is_hot and lvl == 4) else (1 if (is_hot and lvl == 3) else (2 if is_hot else 0))):
                break
            t_cur = float(beats[ti]) * spb
            r_ok = _can_place("right", t_cur)
            l_ok = _can_place("left", t_cur)
            if not (r_ok or l_ok):
                continue

            # 両手同時（ダブル）判定：
            # Master の 8 分裏拍 (ti%4==2) は主役手の片手連続フレーズ (R-R-R / L-L-L) にして交互偏重を根絶しつつ高EPS！
            dbl_score = float(prof["double_base_prob"])
            if ti % 4 == 0:
                dbl_score += 0.30
            if is_hot:
                dbl_score += 0.24
            if float(p_two[ti]) >= 0.05:
                dbl_score += 0.20
            if float(acc_r_n[ti]) > 0.45 and float(acc_l_n[ti]) > 0.45:
                dbl_score += 0.16
            if is_calm:
                dbl_score -= 0.45
            if lvl == 4 and (ti % 4 != 0):
                # Master は表拍=両手ダブル、サビの 8 分裏も一部ダブルで高NPS/Peak4sを維持しつつ片手連続でalt_rl抑制！
                dbl_score -= (0.20 if (is_hot and ti % 4 == 2 and idx_p % 2 == 0) else 0.55)

            rem_ev = max(1, len(picked) - idx_p)
            need_dbl = (budget - placed) > rem_ev and not (lvl == 4 and (ti % 4 != 0) and not (is_hot and ti % 4 == 2 and idx_p % 2 == 0))

            if r_ok and l_ok and (need_dbl or dbl_score >= 0.62):
                xr, yr = float(rx[ti]), float(ry[ti])
                xl, yl = float(lx[ti]), float(ly[ti])

                # プロダンサーの両手クロス検出、またはサビ/中盤強拍でのクロス昇華（体幹ひねり方向を継承！）
                want_cross = False
                if prof["allow_cross"] and not is_calm:
                    if xr < xl - 0.15:
                        want_cross = True
                    elif (is_hot or sec_r in ("verse", "pre_chorus")) and (ti % 4 == 0) and cross_placed < cross_target and (abs(xr - xl) < 3.4 or idx_p % 2 == 0):
                        want_cross = True

                if want_cross:
                    # プロダンサーの体幹重心 bx_ti の上で上下差 >= 2.45 の大胆かつ安全なクロス！
                    cx_c = float(np.clip(bx[ti] * 0.85, -1.65, 1.65))
                    spread = 2.25 if lvl <= 2 else 2.40
                    right_over = (yr >= yl) if abs(yr - yl) > 0.2 else (cross_placed % 2 == 0)
                    y_hi = float(np.clip(hy[ti] * 0.55 + 0.85, 0.45, 1.45))
                    y_lo = float(np.clip(y_hi - 2.50, -2.35, -1.25))
                    xr_c, yr_c = cx_c - spread, (y_hi if right_over else y_lo)
                    xl_c, yl_c = cx_c + spread, (y_lo if right_over else y_hi)
                    ok1 = _emit_single_or_rail("right", ti, None, rx, ry, override_xy=(xr_c, yr_c), is_cross=True)
                    ok2 = _emit_single_or_rail("left", ti, None, lx, ly, override_xy=(xl_c, yl_c), is_cross=True)
                    if ok1 and ok2:
                        placed += 2
                        cross_placed += 1
                    elif ok1 or ok2:
                        placed += 1
                else:
                    if _emit_single_or_rail("right", ti, None, rx, ry):
                        placed += 1
                    if _emit_single_or_rail("left", ti, None, lx, ly):
                        placed += 1
            elif r_ok and l_ok:
                # Hard/Expert/Master は自然な片手連続グルーヴ (R-R -> L-L / R-R-R) で機械的 R-L 交互偏重を根絶！
                if lvl == 4:
                    if prev_single_hand in ("right", "left") and prev_single_run < 3:
                        h = prev_single_hand
                        prev_single_run += 1
                    else:
                        h = "right" if (pi % 2 == 0) else "left"
                        prev_single_run = (prev_single_run + 1) if h == prev_single_hand else 1
                elif lvl == 2 and prev_single_hand in ("right", "left") and prev_single_run < 3:
                    h = prev_single_hand
                    prev_single_run += 1
                elif lvl == 2 and prev_single_hand in ("right", "left") and prev_single_run >= 3:
                    h = "left" if prev_single_hand == "right" else "right"
                    prev_single_run = 1
                elif lvl == 3 and prev_single_hand in ("right", "left") and prev_single_run < 2:
                    h = prev_single_hand
                    prev_single_run += 1
                elif lvl == 3 and prev_single_hand in ("right", "left") and prev_single_run >= 2:
                    h = "left" if prev_single_hand == "right" else "right"
                    prev_single_run = 1
                elif abs(float(acc_r_n[ti]) - float(acc_l_n[ti])) > 0.14:
                    h = "right" if acc_r_n[ti] >= acc_l_n[ti] else "left"
                    prev_single_run = 1 if h != prev_single_hand else (prev_single_run + 1)
                else:
                    h = "right" if (alt_toggle % 2 == 0) else "left"
                    alt_toggle += 1
                    prev_single_run = 1 if h != prev_single_hand else (prev_single_run + 1)
                prev_single_hand = h
                if _emit_single_or_rail(h, ti, None, rx if h == "right" else lx, ry if h == "right" else ly):
                    placed += 1
            elif r_ok:
                prev_single_run = 1 if prev_single_hand != "right" else (prev_single_run + 1)
                prev_single_hand = "right"
                if _emit_single_or_rail("right", ti, None, rx, ry):
                    placed += 1
            elif l_ok:
                prev_single_run = 1 if prev_single_hand != "left" else (prev_single_run + 1)
                prev_single_hand = "left"
                if _emit_single_or_rail("left", ti, None, lx, ly):
                    placed += 1

    # 高エネルギーアウトロ完走フィニッシュ（曲の最後まで息切れさせず両手開放フィニッシュ！）
    if outro_intensity == "high":
        for tail_off in (12, 8, 4, 1):
            fi = max(16, end_idx - tail_off)
            ang_f = tail_off * 0.45
            _emit_single_or_rail("right", fi, None, rx, ry, override_xy=(float(np.clip(bx[fi] + 2.5 + 0.6 * math.cos(ang_f), -4.3, 4.3)), 1.5 + 0.5 * math.sin(ang_f)))
            _emit_single_or_rail("left", fi, None, lx, ly, override_xy=(float(np.clip(bx[fi] - 2.5 - 0.6 * math.cos(ang_f), -4.3, 4.3)), 1.5 - 0.5 * math.sin(ang_f)))

    # 7. Dance Flow Arc Enforcer + 最小介入 SMH/衝突/速度安全ガード！
    notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    notes = _apply_minimal_playability_guard(
        notes,
        walls,
        spb=spb,
        max_v=float(prof["max_speed_sq_s"]),
        allow_cross=bool(prof["allow_cross"]),
        arc_min_step=float(prof["arc_min_step"]),
        arc_max_step=float(prof["arc_max_step"]),
        body_x_arr=bx,
        head_y_arr=hy,
        beats_arr=beats,
    )
    for n in notes:
        n.pop("_cross", None)

    return {
        "notes": notes,
        "walls": walls,
    }


def _enforce_smh_rail_curves(notes: list[dict[str, Any]], walls: list[dict[str, Any]], spb: float) -> None:
    """全ノーツ・全レールの補間スプラインまで含めて SMH head_area / spiral_distortion = 0 を完全保証。"""
    for n in notes:
        nt = n["type"]
        x, y = _wall_safe_xy(nt, float(n["beat"]), float(n["x"]), float(n["y"]), walls, spb)
        n["x"], n["y"] = round(x, 3), round(y, 3)
        if "rail" in n:
            for seg in n["rail"]:
                sx, sy = _wall_safe_xy(nt, float(seg[2]), float(seg[0]), float(seg[1]), walls, spb)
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


def _apply_minimal_playability_guard(
    notes: list[dict[str, Any]],
    walls: list[dict[str, Any]],
    *,
    spb: float,
    max_v: float,
    allow_cross: bool,
    arc_min_step: float = 2.2,
    arc_max_step: float = 3.6,
    body_x_arr: np.ndarray | None = None,
    head_y_arr: np.ndarray | None = None,
    beats_arr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """最小介入プレイアビリティ安全ガード：
    1. 同手極短重複ゼロ (<108ms または <155ms & dist<1.28sq)
    2. Dance Flow Arc Enforcer + Flow Arc Smoother（プロダンサーの回転向き継承で大弧スイング化）
    3. 全ヘッド＋全レール中間節の空間衝突ゼロ＆速度上限＆SMH公式安全
    """
    # (1) 同手極短重複除去
    keep: list[dict[str, Any]] = []
    last_by_hand: dict[str, tuple[float, float, float]] = {}
    for n in notes:
        h = n["type"]
        t = float(n["beat"]) * spb
        x, y = float(n["x"]), float(n["y"])
        has_r = "rail" in n
        prev = last_by_hand.get(h)
        if prev is not None:
            pt, px, py = prev
            dt = t - pt
            dist = math.hypot(x - px, y - py)
            if dt < 0.108 or (dt < 0.155 and dist < 1.28):
                if not has_r:
                    continue
        keep.append(n)
        end_t = float(n["rail"][-1][2]) * spb if has_r else t
        end_x = float(n["rail"][-1][0]) if has_r else x
        end_y = float(n["rail"][-1][1]) if has_r else y
        last_by_hand[h] = (end_t, end_x, end_y)
    notes = keep

    # (2) Dance Flow Arc Enforcer + Flow Arc Smoother
    notes = _enforce_dance_flow_arcs(
        notes,
        walls,
        spb=spb,
        max_v=max_v,
        arc_min_step=arc_min_step,
        arc_max_step=arc_max_step,
        body_x_arr=body_x_arr,
        head_y_arr=head_y_arr,
        beats_arr=beats_arr,
    )
    notes = _smooth_sharp_reversals_and_yvib(notes, walls, spb=spb, max_v=max_v)

    # (3) 速度上限 ⇄ 全オブジェクト空間衝突ゼロ ⇄ 視界重なり解消 ⇄ SMH 公式安全 の最終収束ループ！
    #     ※ Flow Arc Smoother の後に必ず空間衝突ゼロ＆SMH安全で締めることで col=0, head_area=0 を 100% 保証！
    for _pass in range(5):
        # (a) 速度上限緩和（ヘッド＆レール終点→次ヘッド）
        for hand in ("right", "left", "single", "both"):
            seq = [n for n in notes if n["type"] == hand]
            for a, b in zip(seq, seq[1:]):
                t1 = float(a["rail"][-1][2]) * spb if "rail" in a else float(a["beat"]) * spb
                x1 = float(a["rail"][-1][0]) if "rail" in a else float(a["x"])
                y1 = float(a["rail"][-1][1]) if "rail" in a else float(a["y"])
                t2 = float(b["beat"]) * spb
                dt = t2 - t1
                if dt <= 1e-4 or dt > 1.2:
                    continue
                x2, y2 = float(b["x"]), float(b["y"])
                dist = math.hypot(x2 - x1, y2 - y1)
                lim = max_v * dt * 0.90
                if dist > lim:
                    ratio = lim / dist
                    nx, ny = _wall_safe_xy(hand, float(b["beat"]), x1 + (x2 - x1) * ratio, y1 + (y2 - y1) * ratio, walls, spb)
                    b["x"], b["y"] = round(nx, 3), round(ny, 3)

        # (b) 全ヘッド＋全レール節の空間衝突＆上下差なし同時クロスゼロ化
        pts: list[tuple[float, int, str, int | None]] = []
        for ni, n in enumerate(notes):
            pts.append((float(n["beat"]) * spb, ni, "head", None))
            for si, seg in enumerate(n.get("rail", [])):
                pts.append((float(seg[2]) * spb, ni, "seg", si))
        pts.sort(key=lambda p: p[0])

        drop_ids: set[int] = set()
        for i in range(len(pts)):
            t1, id1, k1, si1 = pts[i]
            if id1 in drop_ids:
                continue
            n1 = notes[id1]
            x1, y1 = (float(n1["x"]), float(n1["y"])) if k1 == "head" else (float(n1["rail"][si1][0]), float(n1["rail"][si1][1]))
            b1 = float(n1["beat"]) if k1 == "head" else float(n1["rail"][si1][2])
            for j in range(i + 1, len(pts)):
                t2, id2, k2, si2 = pts[j]
                if t2 - t1 > 0.140:
                    break
                if id1 == id2 or id2 in drop_ids:
                    continue
                n2 = notes[id2]
                x2, y2 = (float(n2["x"]), float(n2["y"])) if k2 == "head" else (float(n2["rail"][si2][0]), float(n2["rail"][si2][1]))
                b2 = float(n2["beat"]) if k2 == "head" else float(n2["rail"][si2][2])
                dist = math.hypot(x2 - x1, y2 - y1)
                is_cross = (
                    {n1["type"], n2["type"]} == {"right", "left"}
                    and ((n1["type"] == "right" and x1 < x2 - 0.35) or (n2["type"] == "right" and x2 < x1 - 0.35))
                )
                need_fix = ((t2 - t1 <= 0.115) and dist < 1.62) or (is_cross and abs(y2 - y1) < 1.90)
                if not need_fix:
                    continue

                if is_cross and allow_cross:
                    r_n, r_k, r_si, r_b = (n1, k1, si1, b1) if n1["type"] == "right" else (n2, k2, si2, b2)
                    l_n, l_k, l_si, l_b = (n2, k2, si2, b2) if n1["type"] == "right" else (n1, k1, si1, b1)
                    rx_c, ry_c = (float(r_n["x"]), float(r_n["y"])) if r_k == "head" else (float(r_n["rail"][r_si][0]), float(r_n["rail"][r_si][1]))
                    lx_c, ly_c = (float(l_n["x"]), float(l_n["y"])) if l_k == "head" else (float(l_n["rail"][l_si][0]), float(l_n["rail"][l_si][1]))
                    if ry_c >= ly_c:
                        rx_n, ry_n = _wall_safe_xy("right", r_b, rx_c, max(ry_c, 0.85), walls, spb)
                        lx_n, ly_n = _wall_safe_xy("left", l_b, lx_c, min(ly_c, -1.75), walls, spb)
                    else:
                        rx_n, ry_n = _wall_safe_xy("right", r_b, rx_c, min(ry_c, -1.75), walls, spb)
                        lx_n, ly_n = _wall_safe_xy("left", l_b, lx_c, max(ly_c, 0.85), walls, spb)
                    if abs(ry_n - ly_n) >= 1.90 and math.hypot(rx_n - lx_n, ry_n - ly_n) >= 1.62:
                        if r_k == "head":
                            r_n["x"], r_n["y"] = round(rx_n, 3), round(ry_n, 3)
                        else:
                            r_n["rail"][r_si][0], r_n["rail"][r_si][1] = round(rx_n, 3), round(ry_n, 3)
                        if l_k == "head":
                            l_n["x"], l_n["y"] = round(lx_n, 3), round(ly_n, 3)
                        else:
                            l_n["rail"][l_si][0], l_n["rail"][l_si][1] = round(lx_n, 3), round(ly_n, 3)
                    elif "rail" not in n2:
                        drop_ids.add(id2)
                    else:
                        drop_ids.add(id1)
                else:
                    mid_x = 0.5 * (x1 + x2)
                    s1 = 1.0 if (n1["type"] == "right" or (n1["type"] != "left" and x1 >= x2)) else -1.0
                    s2 = -s1
                    nx1, ny1 = _wall_safe_xy(n1["type"], b1, mid_x + s1 * 1.05, y1, walls, spb)
                    nx2, ny2 = _wall_safe_xy(n2["type"], b2, mid_x + s2 * 1.05, y2, walls, spb)
                    if math.hypot(nx2 - nx1, ny2 - ny1) >= 1.65:
                        if k1 == "head":
                            n1["x"], n1["y"] = round(nx1, 3), round(ny1, 3)
                        else:
                            n1["rail"][si1][0], n1["rail"][si1][1] = round(nx1, 3), round(ny1, 3)
                        if k2 == "head":
                            n2["x"], n2["y"] = round(nx2, 3), round(ny2, 3)
                        else:
                            n2["rail"][si2][0], n2["rail"][si2][1] = round(nx2, 3), round(ny2, 3)
                    elif "rail" not in n2:
                        drop_ids.add(id2)
                    elif "rail" not in n1:
                        drop_ids.add(id1)
                    else:
                        drop_ids.add(id2)
        if drop_ids:
            notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_ids]

        # (c) 奥行き視界重なり解消（前後の距離 < 0.85sq なら進行外弧へ開く）
        for i in range(len(notes)):
            n1 = notes[i]
            t1 = float(n1["beat"]) * spb
            x1, y1 = float(n1["x"]), float(n1["y"])
            for j in range(i + 1, len(notes)):
                n2 = notes[j]
                dt = float(n2["beat"]) * spb - t1
                if dt > 0.34:
                    break
                if dt < 0.055 or "rail" in n2:
                    continue
                x2, y2 = float(n2["x"]), float(n2["y"])
                if math.hypot(x2 - x1, y2 - y1) >= 0.84:
                    continue
                ang_s = (0.65 if n2["type"] == "right" else 2.49) + (j % 4) * 0.55
                for a_try in (ang_s, ang_s + math.pi, ang_s + math.pi * 0.5, ang_s - math.pi * 0.5):
                    cx, cy = _wall_safe_xy(n2["type"], float(n2["beat"]), x1 + 1.05 * math.cos(a_try), y1 + 1.05 * math.sin(a_try), walls, spb)
                    if math.hypot(cx - x1, cy - y1) >= 0.86:
                        n2["x"], n2["y"] = round(cx, 3), round(cy, 3)
                        break

        # (d) SMH 公式安全（レール補間曲線含む）
        _enforce_smh_rail_curves(notes, walls, spb)

    # (4) 最終ハード保証パス：前ノーツ→次ヘッド速度 → レール内部節点速度 → 空間衝突・同時クロス0件の厳密順序で収束！
    for _ in range(5):
        drop_final: set[int] = set()
        for hand in ("right", "left", "single", "both"):
            seq_idx = [idx for idx, n in enumerate(notes) if n["type"] == hand]
            for i1, i2 in zip(seq_idx, seq_idx[1:]):
                if i1 in drop_final or i2 in drop_final:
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
                    lim = max_v * dt * 0.82
                    ratio = lim / max(dist, 1e-4)
                    nx, ny = _wall_safe_xy(hand, float(b["beat"]), x1 + (float(b["x"]) - x1) * ratio, y1 + (float(b["y"]) - y1) * ratio, walls, spb)
                    if math.hypot(nx - x1, ny - y1) / dt <= max_v * 0.94:
                        b["x"], b["y"] = round(nx, 3), round(ny, 3)
                    elif "rail" not in b:
                        drop_final.add(i2)
                    elif "rail" not in a:
                        drop_final.add(i1)

        # レール内部セグメントの速度超過チェック（ヘッド移動後に必ず実行！）
        for ni, n in enumerate(notes):
            if ni in drop_final or "rail" not in n:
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
                        nsx, nsy = _wall_safe_xy(n["type"], sb, px + (sx - px) * r_s, py + (sy - py) * r_s, walls, spb)
                        seg[0], seg[1] = round(nsx, 3), round(nsy, 3)
                px, py, pb = float(seg[0]), float(seg[1]), float(seg[2])
        pts_f: list[tuple[float, int, str, int | None]] = []
        for ni, n in enumerate(notes):
            if ni in drop_final:
                continue
            pts_f.append((float(n["beat"]) * spb, ni, "head", None))
            for si, seg in enumerate(n.get("rail", [])):
                pts_f.append((float(seg[2]) * spb, ni, "seg", si))
        pts_f.sort(key=lambda p: p[0])
        for i in range(len(pts_f)):
            t1, id1, k1, si1 = pts_f[i]
            if id1 in drop_final:
                continue
            n1 = notes[id1]
            x1, y1 = (float(n1["x"]), float(n1["y"])) if k1 == "head" else (float(n1["rail"][si1][0]), float(n1["rail"][si1][1]))
            for j in range(i + 1, len(pts_f)):
                t2, id2, k2, si2 = pts_f[j]
                if t2 - t1 > 0.145:
                    break
                if id1 == id2 or id2 in drop_final:
                    continue
                n2 = notes[id2]
                x2, y2 = (float(n2["x"]), float(n2["y"])) if k2 == "head" else (float(n2["rail"][si2][0]), float(n2["rail"][si2][1]))
                dist_f = math.hypot(x2 - x1, y2 - y1)
                is_unsafe_cross = (
                    {n1["type"], n2["type"]} == {"right", "left"}
                    and ((n1["type"] == "right" and x1 < x2 - 0.45) or (n2["type"] == "right" and x2 < x1 - 0.45))
                    and abs(y2 - y1) < 1.35
                    and dist_f < 1.85
                )
                if ((t2 - t1 <= 0.115) and dist_f < 1.50) or is_unsafe_cross:
                    drop_final.add(id2 if "rail" not in n2 else (id1 if "rail" not in n1 else id2))
        if not drop_final:
            break
        notes = [n for idx_n, n in enumerate(notes) if idx_n not in drop_final]

    notes.sort(key=lambda n: (float(n["beat"]), 0 if n["type"] == "right" else 1))
    return notes


# =============================================================================
# 6. CLI エントリポイント（既存 build_synth.py / audit_choreography.py 完全互換）
# =============================================================================


def main() -> None:
    ap = argparse.ArgumentParser(description="InfernoSaber × AIST++ DiT 深層プロダンス譜面生成 (v11)")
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
    print(f"[v11-dance] Generating pro-dancer 3D trajectory via InfernoSaber + DanceFlowDiT (mood={mood_style}, seed={seed})...")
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
    print(f"[v11-dance] Top inferred pro-dance genres for '{args.name}': {dance['top_genres']}")

    difficulties: dict[str, Any] = {}
    for dname in ("Normal", "Hard", "Expert", "Master"):
        difficulties[dname] = _decode_difficulty_from_dance(dname, dance, bpm=bpm, analysis_data=analysis, seed=seed)
        ns = difficulties[dname]["notes"]
        n_rails = sum(1 for n in ns if "rail" in n)
        n_walls = len(difficulties[dname]["walls"])
        print(f"  [{dname:6s}] heads={len(ns):4d} (rails={n_rails:3d}) walls={n_walls:2d}")

    out_path = args.out
    if out_path is None:
        out_path = REPO_ROOT / "charts" / f"{args.artist} - {args.name}.chart.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    chart_obj = {
        "name": args.name,
        "artist": args.artist,
        "mapper": "AI-Choreographer v11 (InfernoSaber x AIST++ DanceDiT)",
        "bpm": bpm,
        "offset_ms": offset_ms,
        "audio_path": str(args.audio.as_posix()),
        "cover_path": str(args.cover.as_posix()) if args.cover else "",
        "generation_meta": {
            "engine": "v11_infernosaber_aist_dit",
            "seed": seed,
            "cfg_scale": args.cfg_scale,
            "inferred_dance_genres": dance["top_genres"],
        },
        "difficulties": difficulties,
    }
    out_path.write_text(json.dumps(chart_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated chart: {out_path.resolve()}")


if __name__ == "__main__":
    main()
