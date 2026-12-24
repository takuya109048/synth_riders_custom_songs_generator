"""AIST++ 1,408 本のプロダンサー 3D 骨格モーション (60fps) と
公式 60 曲 MP3 の InfernoSaber 深層楽曲特徴量 (63次元) を 16 分拍グリッドで厳密同期し、
Music-to-Dance Diffusion Transformer 用の統合学習データセット (ml_data/aist_processed/aist_dance_dataset.pt) を構築する。

座標系（実測検証済み）:
  - AIST++ keypoints3d_optim: [T_60fps, 17, 3], Y-up, 単位 cm
  - COCO 17 関節: 0=nose, 5=L_sh, 6=R_sh, 7=L_elb, 8=R_elb, 9=L_wr, 10=R_wr, 11=L_hip, 12=R_hip
  - ダンサーの肩/腰の移動平均正面軸で Body-Centric 回転投影し、骨盤のローカル左右ステップと
    頭部のしゃがみ沈み込みを保持した 10 次元 VR ダンス運動学:
      [rx_n, ry_n, lx_n, ly_n, vrx_n, vry_n, vlx_n, vly_n, body_x_n, head_dy_n]
    を抽出する。
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import time
from collections import Counter
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import torch
from scipy.ndimage import uniform_filter1d

from inferno_audio import AUDIO_FEAT_DIM, InfernoSaberExtractor, decode_mono_waveforms

AIST_GENRES = ("gBR", "gPO", "gLO", "gMH", "gLH", "gHO", "gWA", "gKR", "gJS", "gJB")
GENRE_TO_ID = {g: i for i, g in enumerate(AIST_GENRES)}

# AIST++ 公式 60 曲の確定 BPM（AIST Dance DB 公式仕様: 80〜135 BPM）
# 各曲番号 0..5 はテンポ順に並んでいるが、実音源からオンセット周期で検証・精密化する。
AIST_EXPECTED_BPM_RANGE = (75.0, 145.0)

# VR プレイ空間正規化スケール
VR_X_SCALE = 4.40  # Synth Riders X in [-4.4, +4.4]
VR_Y_SCALE = 2.85  # Synth Riders Y in [-2.5, +3.0]
VR_VEL_SCALE = 3.50  # grid / 16th-step 速度スケール
VR_BODY_X_SCALE = 1.60
VR_HEAD_Y_SCALE = 1.20
MOTION_DIM = 10


def _estimate_aist_bpm_and_offset(wav_16k: np.ndarray, sr: int = 16000) -> tuple[float, float]:
    """AIST 公式 MP3 から安定した BPM (80〜140) と拍 0 オフセット秒を高精度推定。"""
    onset_env = librosa.onset.onset_strength(y=wav_16k, sr=sr, hop_length=256)
    tempo, beat_frames = librosa.beat.beat_track(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=256,
        start_bpm=108.0,
        tightness=120.0,
    )
    bpm = float(np.asarray(tempo).reshape(-1)[0])
    while bpm < 78.0:
        bpm *= 2.0
    while bpm > 148.0:
        bpm /= 2.0
    # AIST 曲は整数 BPM (80, 90, 95, 100, 105, 110, 115, 120, 125, 130, 135) で制作されているため最近傍 0.5 BPM へ安定化
    bpm = round(bpm * 2.0) / 2.0

    # 位相オフセットをオンセット包絡の周期相関で最適化（0..spb 未満）
    spb = 60.0 / bpm
    hop_sec = 256.0 / sr
    n_grid = 64
    best_off = 0.0
    best_score = -1.0
    dur = len(wav_16k) / sr
    for k in range(n_grid):
        off = (k / n_grid) * spb
        bt = np.arange(off, dur - 0.1, spb)
        fi = np.clip(np.around(bt / hop_sec).astype(np.int64), 0, len(onset_env) - 1)
        sc = float(onset_env[fi].mean()) if len(fi) else 0.0
        if sc > best_score:
            best_score = sc
            best_off = off
    return float(bpm), float(best_off)


def extract_vr_dance_kinematics(kp3d: np.ndarray, fps: float = 60.0) -> np.ndarray | None:
    """AIST++ 60fps 3D キーポイント [T, 17, 3] (Y-up, cm) を
    Synth Riders VR 正面空間の 10 次元ダンス運動学 [T, 10]（実物理値、未正規化）へ変換する。

    戻り値列:
      [rx, ry, lx, ly, vrx, vry, vlx, vly, body_x, head_dy]
      - rx, lx in [-4.4, +4.4], ry, ly in [-2.5, +3.0]
      - body_x in [-1.6, +1.6] (左右ステップ重心移動)
      - head_dy in [-1.4, +0.9] (通常立位に対する頭部の沈み込み/伸び上がり)
    """
    kp = np.asarray(kp3d, dtype=np.float64)
    if kp.ndim != 3 or kp.shape[1:] != (17, 3) or len(kp) < 90:
        return None
    if not np.isfinite(kp).all():
        return None

    # トラッキング異常飛び（1 フレームで 75cm 以上ワープ）チェック
    pelvis = 0.5 * (kp[:, 11] + kp[:, 12])  # [T, 3]
    dp = np.linalg.norm(np.diff(pelvis, axis=0), axis=1)
    if float(np.percentile(dp, 99.5)) > 45.0:
        return None

    # 軽微な高周波トラッキングジッタ除去（3フレーム ≈ 50ms のみ平滑化してヒットのキレは維持）
    kp_s = uniform_filter1d(kp, size=3, axis=0, mode="nearest")

    nose = kp_s[:, 0]
    l_sh, r_sh = kp_s[:, 5], kp_s[:, 6]
    l_el, r_el = kp_s[:, 7], kp_s[:, 8]
    l_wr, r_wr = kp_s[:, 9], kp_s[:, 10]
    l_hip, r_hip = kp_s[:, 11], kp_s[:, 12]

    sh_center = 0.5 * (l_sh + r_sh)
    hip_center = 0.5 * (l_hip + r_hip)
    chest_y = sh_center[:, 1] * 0.72 + hip_center[:, 1] * 0.28

    # ダンサー個人の体格正規化（腕長: 上腕 + 前腕の中央値 cm）
    arm_l = np.linalg.norm(l_el - l_sh, axis=1) + np.linalg.norm(l_wr - l_el, axis=1)
    arm_r = np.linalg.norm(r_el - r_sh, axis=1) + np.linalg.norm(r_wr - r_el, axis=1)
    arm_len = float(np.median(np.concatenate([arm_l, arm_r])))
    torso_len = float(np.median(np.abs(sh_center[:, 1] - hip_center[:, 1])))
    if not (25.0 <= arm_len <= 110.0) or not (20.0 <= torso_len <= 90.0):
        return None

    # ダンサー自身の水平右軸 e_right(t): 1.5 秒移動平均でマクロ向き変化を吸収し、瞬間的な体幹ひねりは温存！
    # 注: AIST 実測でダンサー自身の右肩 - 左肩方向 = プレイヤー本人の右手(+X)方向
    raw_right_xz = (r_sh[:, [0, 2]] - l_sh[:, [0, 2]]) * 0.65 + (r_hip[:, [0, 2]] - l_hip[:, [0, 2]]) * 0.35
    # 角度不連続を避けるためベクトル平滑化
    win_rot = max(5, int(round(fps * 1.5)))
    smooth_right_xz = uniform_filter1d(raw_right_xz, size=win_rot, axis=0, mode="nearest")
    rn = np.linalg.norm(smooth_right_xz, axis=1, keepdims=True)
    e_right_xz = smooth_right_xz / np.maximum(rn, 1e-4)  # [T, 2]

    # 骨盤のローカル左右ステップ偏移（3.5 秒マクロドリフトを引いて「その場ステップ＆重心移動」を抽出）
    win_drift = max(15, int(round(fps * 3.5)))
    hip_macro_xz = uniform_filter1d(hip_center[:, [0, 2]], size=win_drift, axis=0, mode="nearest")
    hip_sway_xz = hip_center[:, [0, 2]] - hip_macro_xz
    body_x_cm = np.sum(hip_sway_xz * e_right_xz, axis=1)
    # cm -> Synth Riders grid (肩幅〜1歩ステップ ≈ 35cm -> ±1.35 grid)
    body_x = np.clip(body_x_cm / max(torso_len * 0.68, 22.0), -1.55, 1.55)

    # 頭部の通常立位高さからの沈み込み（75 パーセンタイルを通常立位基準にする）
    stand_nose_y = float(np.percentile(nose[:, 1], 75))
    head_dy = np.clip((nose[:, 1] - stand_nose_y) / max(torso_len * 0.85, 25.0), -1.45, 0.85)

    # 両手首のローカル水平位置 (腕長正規化 → Synth Riders リーチ ±3.25 grid) ＋ 体幹ステップ加算！
    rel_r_xz = r_wr[:, [0, 2]] - sh_center[:, [0, 2]]
    rel_l_xz = l_wr[:, [0, 2]] - sh_center[:, [0, 2]]
    rx_local = np.sum(rel_r_xz * e_right_xz, axis=1) / arm_len * 3.55
    lx_local = np.sum(rel_l_xz * e_right_xz, axis=1) / arm_len * 3.55

    # VR 空間では手が体幹から十分開いて見えるよう自然な肩幅オフセット＋重心ステップを加算
    rx = np.clip(rx_local + body_x * 0.92, -VR_X_SCALE, VR_X_SCALE)
    lx = np.clip(lx_local + body_x * 0.92, -VR_X_SCALE, VR_X_SCALE)

    # 垂直座標 Y: 胸中心基準（腕全上げ ≈ +1.0*arm_len -> +2.9, 下げ ≈ -0.9*arm_len -> -2.4）＋ 頭沈み込み連動
    ry = np.clip(((r_wr[:, 1] - chest_y) / arm_len) * 2.95 + head_dy * 0.45, -2.45, 2.95)
    ly = np.clip(((l_wr[:, 1] - chest_y) / arm_len) * 2.95 + head_dy * 0.45, -2.45, 2.95)

    # 速度は 16 分グリッド同期後に計算するため、ここでは 6 チャンネルを返す
    return np.column_stack([rx, ry, lx, ly, body_x, head_dy]).astype(np.float32)


def main() -> None:
    ap = argparse.ArgumentParser(description="AIST++ 3D プロダンサーモーション × InfernoSaber 特徴量データセット生成")
    ap.add_argument("--aist-dir", type=Path, default=Path("ml_data/aist_plusplus"))
    ap.add_argument("--out-dir", type=Path, default=Path("ml_data/aist_processed"))
    args = ap.parse_args()

    kp_dir = args.aist_dir / "keypoints3d"
    music_dir = args.aist_dir / "music"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    mp3s = sorted(music_dir.glob("*.mp3"))
    pkls = sorted(kp_dir.glob("*.pkl"))
    if not mp3s or not pkls:
        raise SystemExit(f"Missing AIST++ files in {args.aist_dir}")

    # 1. 全 60 曲 MP3 の InfernoSaber 63 次元深層特徴量抽出（曲ごとに 1 回だけ！）
    extractor = InfernoSaberExtractor()
    print(f"[aist-prep] Extracting InfernoSaber deep features for {len(mp3s)} official AIST tracks on {extractor.device}...")

    music_cache: dict[str, dict[str, Any]] = {}
    t0 = time.perf_counter()
    for idx, mp3 in enumerate(mp3s, 1):
        music_id = mp3.stem  # e.g. mBR0
        wav_16k, _ = decode_mono_waveforms(mp3)
        bpm, off_sec = _estimate_aist_bpm_and_offset(wav_16k)
        feat_res = extractor.extract_beat_grid_features(mp3, bpm=bpm, offset_sec=off_sec, step_beats=0.25)
        music_cache[music_id] = {
            "bpm": bpm,
            "offset_sec": off_sec,
            "duration_sec": float(feat_res["duration_sec"]),
            "features": feat_res["features"].astype(np.float32),  # [T, 63]
            "times": feat_res["times"].astype(np.float32),  # [T]
            "valid_mask": feat_res["valid_mask"],
        }
        if idx % 10 == 0 or idx == len(mp3s):
            el = time.perf_counter() - t0
            print(f"[aist-prep] Audio {idx}/{len(mp3s)} ({music_id}: bpm={bpm:.1f}, T={len(feat_res['times'])}) | {el:.1f}s")

    # 2. 全 1,408 本のプロダンサー 3D 骨格を 16 分グリッドへ厳密同期
    print(f"[aist-prep] Processing {len(pkls)} 3D pro-dancer motions...")
    samples: list[dict[str, Any]] = []
    skipped = Counter()

    for pkl in pkls:
        parts = pkl.stem.split("_")
        if len(parts) < 5:
            skipped["bad_name"] += 1
            continue
        genre_code = parts[0]  # gBR
        situation = parts[1]  # sBM / sFM
        music_id = parts[4]  # mBR0
        if genre_code not in GENRE_TO_ID or music_id not in music_cache:
            skipped["missing_music"] += 1
            continue

        try:
            with open(pkl, "rb") as f:
                data = pickle.load(f)
            kp3d = data.get("keypoints3d_optim")
            if kp3d is None:
                kp3d = data.get("keypoints3d")
            kin_60 = extract_vr_dance_kinematics(kp3d, fps=60.0)
        except Exception:
            skipped["load_err"] += 1
            continue

        if kin_60 is None:
            skipped["bad_kin"] += 1
            continue

        mc = music_cache[music_id]
        t_motion = np.arange(len(kin_60), dtype=np.float64) / 60.0
        motion_dur = float(t_motion[-1])

        # モーションが存在する 16 分拍ステップ範囲を抽出
        grid_times = mc["times"].astype(np.float64)
        in_range = (grid_times >= 0.0) & (grid_times <= motion_dur - 0.02) & mc["valid_mask"]
        idx_valid = np.flatnonzero(in_range)
        if len(idx_valid) < 32:
            skipped["too_short"] += 1
            continue

        i0, i1 = int(idx_valid[0]), int(idx_valid[-1]) + 1
        t_q = grid_times[i0:i1]
        a_seq = mc["features"][i0:i1]  # [L, 63]

        # 6 チャンネルを 16 分グリッド時刻へ滑らかに補間
        m6 = np.empty((len(t_q), 6), dtype=np.float32)
        for c in range(6):
            m6[:, c] = np.interp(t_q, t_motion, kin_60[:, c]).astype(np.float32)

        # 16 分ステップごとの速度ベクトル (vrx, vry, vlx, vly) を計算
        rx, ry, lx, ly, bx, hy = [m6[:, c] for c in range(6)]
        vrx = np.gradient(rx)
        vry = np.gradient(ry)
        vlx = np.gradient(lx)
        vly = np.gradient(ly)

        # 10 次元を [-1, 1] 付近へ厳密正規化
        motion_norm = np.column_stack(
            [
                rx / VR_X_SCALE,
                ry / VR_Y_SCALE,
                lx / VR_X_SCALE,
                ly / VR_Y_SCALE,
                np.clip(vrx / VR_VEL_SCALE, -1.5, 1.5),
                np.clip(vry / VR_VEL_SCALE, -1.5, 1.5),
                np.clip(vlx / VR_VEL_SCALE, -1.5, 1.5),
                np.clip(vly / VR_VEL_SCALE, -1.5, 1.5),
                bx / VR_BODY_X_SCALE,
                hy / VR_HEAD_Y_SCALE,
            ]
        ).astype(np.float32)

        # 曲番号 5（各ジャンル 6 曲中の最後 = 10 曲 = 全体の 1/6）を厳密な validation split に割り当て（音楽リーク 0%）
        music_num = int(music_id[-1]) if music_id[-1].isdigit() else 0
        split = "val" if music_num == 5 else "train"

        samples.append(
            {
                "name": pkl.stem,
                "music_id": music_id,
                "genre_id": GENRE_TO_ID[genre_code],
                "genre": genre_code,
                "situation": situation,
                "bpm": mc["bpm"],
                "split": split,
                "audio": torch.from_numpy(a_seq.astype(np.float16)),  # [L, 63]
                "motion": torch.from_numpy(motion_norm.astype(np.float16)),  # [L, 10]
            }
        )

    # 学習セットのオーディオ 63 次元の平均・標準偏差を計算（推論時正規化用）
    train_audio_cat = torch.cat([s["audio"].float() for s in samples if s["split"] == "train"], dim=0)
    audio_mean = train_audio_cat.mean(dim=0)
    audio_std = torch.clamp(train_audio_cat.std(dim=0), min=1e-4)

    # 統計サマリ
    train_n = sum(1 for s in samples if s["split"] == "train")
    val_n = sum(1 for s in samples if s["split"] == "val")
    total_steps = sum(s["motion"].shape[0] for s in samples)
    train_m = torch.cat([s["motion"].float() for s in samples if s["split"] == "train"], dim=0)
    m_std = train_m.std(dim=0).tolist()

    payload = {
        "audio_feat_dim": AUDIO_FEAT_DIM,
        "motion_dim": MOTION_DIM,
        "genres": AIST_GENRES,
        "audio_mean": audio_mean,
        "audio_std": audio_std,
        "scales": {
            "x": VR_X_SCALE,
            "y": VR_Y_SCALE,
            "vel": VR_VEL_SCALE,
            "body_x": VR_BODY_X_SCALE,
            "head_y": VR_HEAD_Y_SCALE,
        },
        "samples": samples,
    }
    out_pt = args.out_dir / "aist_dance_dataset.pt"
    torch.save(payload, out_pt)

    summary = {
        "total_dances": len(samples),
        "train_dances": train_n,
        "val_dances": val_n,
        "total_16th_steps": total_steps,
        "skipped": dict(skipped),
        "motion_norm_std": [round(v, 3) for v in m_std],
        "dataset_mb": round(out_pt.stat().st_size / (1024 * 1024), 2),
    }
    (args.out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[aist-prep] DONE -> {out_pt}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
