"""編曲（アレンジ）技法 13 種ハイブリッド検出エンジン (v13: Arrangement Event Detector)。

音響物理・音楽理論解析（HPSS 分離・低域ベース CQT クロマ・巡回半音シフト転調検出・
Krumhansl-Schmuckler キー推定＆属七 V7 解決判定・高域指数エンベロープ・
スペクトル重心/ロールオフ傾き・全帯域同時オンセット集中度）と、
既存の学習済み InfernoSaber 深層特徴（Intensity / Timing / Audio Encoder 変化量）を
ハイブリッド融合し、13 種の編曲技法を区間＋解決拍＋確信度付きで構造化抽出する。

対応 13 技法:
  1. リズム・音数: kime (キメ), fill_in (フィルイン), buildup (ビルドアップ), crescendo (クレッシェンド)
  2. 引き算・間:   break_stop (ブレイク), drop_chorus (落ちサビ), cut_in (カットイン)
  3. 音程・和声:   dominant_motion (ドミナント・モーション), key_change (転調), pedal_point (ペダルポイント)
  4. 効果音・音響: riser_sweep (ライザー/スイープ), reverse_cymbal (リバースシンバル), filter_sweep (フィルター開閉)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d

# Krumhansl-Schmuckler 調性プロファイル（C 基準）
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88], dtype=float)
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17], dtype=float)
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]

# 局所トランジション系イベントの演出優先度（高いほど主演出として優先）
EVENT_PRIORITY: dict[str, int] = {
    "key_change": 100,       # セクション修飾（重複許可）
    "drop_chorus": 95,       # セクション修飾（重複許可）
    "cut_in": 92,            # 冒頭修飾（重複許可）
    "break_stop": 90,
    "reverse_cymbal": 86,
    "kime": 84,
    "fill_in": 78,
    "riser_sweep": 74,
    "filter_sweep": 72,
    "buildup": 68,
    "pedal_point": 64,
    "dominant_motion": 60,
    "crescendo": 54,
}

SECTION_MODIFIER_TYPES = {"key_change", "drop_chorus", "cut_in"}

EVENT_CATEGORY: dict[str, str] = {
    "kime": "rhythm_density",
    "fill_in": "rhythm_density",
    "buildup": "rhythm_density",
    "crescendo": "rhythm_density",
    "break_stop": "subtraction_space",
    "drop_chorus": "subtraction_space",
    "cut_in": "subtraction_space",
    "dominant_motion": "pitch_harmony",
    "key_change": "pitch_harmony",
    "pedal_point": "pitch_harmony",
    "riser_sweep": "sfx_timbre",
    "reverse_cymbal": "sfx_timbre",
    "filter_sweep": "sfx_timbre",
}


def _norm_01(arr: np.ndarray, p_lo: float = 5.0, p_hi: float = 96.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=float)
    if arr.size == 0:
        return arr
    lo = float(np.percentile(arr, p_lo))
    hi = float(np.percentile(arr, p_hi))
    if hi <= lo + 1e-9:
        return np.zeros_like(arr)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _rank_corr(y: np.ndarray) -> float:
    """単調増加（正）または単調減少（負）の傾き一貫性を Spearman 順位相関で評価。"""
    n = len(y)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    rx -= rx.mean()
    ry -= ry.mean()
    den = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    return float(np.dot(rx, ry) / den) if den > 1e-9 else 0.0


def _lin_corr(y: np.ndarray) -> float:
    n = len(y)
    if n < 3:
        return 0.0
    x = np.arange(n, dtype=float)
    x = x - x.mean()
    yc = y - y.mean()
    den = float(np.linalg.norm(x) * np.linalg.norm(yc))
    return float(np.dot(x, yc) / den) if den > 1e-9 else 0.0


def _estimate_key(chroma_mean: np.ndarray) -> tuple[int, str, float]:
    """12 音クロマ平均から (root_pc, 'major'|'minor', corr) を推定する。"""
    v = np.asarray(chroma_mean, dtype=float)
    if float(np.linalg.norm(v)) < 1e-9:
        return 0, "major", 0.0
    v = v - v.mean()
    vn = float(np.linalg.norm(v)) + 1e-9
    best = (0, "major", -1.0)
    for pc in range(12):
        for mode, prof in (("major", _KS_MAJOR), ("minor", _KS_MINOR)):
            p = np.roll(prof, pc)
            p = p - p.mean()
            c = float(np.dot(v, p) / (vn * (float(np.linalg.norm(p)) + 1e-9)))
            if c > best[2]:
                best = (pc, mode, c)
    return best


def _chord_template(root_pc: int, intervals: tuple[int, ...]) -> np.ndarray:
    tpl = np.zeros(12, dtype=float)
    for iv in intervals:
        tpl[(root_pc + iv) % 12] = 1.0
    return tpl / (float(np.linalg.norm(tpl)) + 1e-9)


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))


def _load_inferno_features_optional(
    audio_path: Path,
    bpm: float,
    offset_sec: float,
    max_beats: float,
) -> dict[str, np.ndarray] | None:
    """InfernoSaber 学習済み重みが配置されている場合のみ 16 分拍深層特徴を抽出する。"""
    try:
        script_dir = Path(__file__).resolve().parent
        if str(script_dir) not in sys.path:
            sys.path.insert(0, str(script_dir))
        from inferno_audio import DEFAULT_BUNDLE_DIR, InfernoSaberExtractor

        if not (DEFAULT_BUNDLE_DIR / "encoder" / "encoder.h5").is_file():
            return None
        ext = InfernoSaberExtractor()
        res = ext.extract_beat_grid_features(
            audio_path,
            bpm=bpm,
            offset_sec=offset_sec,
            step_beats=0.25,
            max_beats=max_beats,
        )
        f = res["features"]
        return {
            "beats": res["beats"],
            "dz_cos": f[:, 17],
            "i_val": f[:, 18],
            "i_slope": f[:, 19],
            "i_rank": f[:, 20],
            "p_two": f[:, 25],
            "p_any": f[:, 26],
            "band_onset": f[:, 31:35],  # lo, ml, vo, hi onset
        }
    except Exception:
        return None


def detect_arrangement_events(
    audio_path: Path | None,
    bpm: float,
    offset_sec: float,
    beat_features: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    *,
    y: np.ndarray | None = None,
    sr: int = 22050,
    y_harm: np.ndarray | None = None,
    y_perc: np.ndarray | None = None,
    chroma_harm: np.ndarray | None = None,
    frame_times: np.ndarray | None = None,
    use_inferno: bool = True,
) -> dict[str, Any]:
    """13 種の編曲技法を音響物理・音楽理論 × InfernoSaber 深層特徴のハイブリッドで検出する。"""
    n_beats = len(beat_features)
    if n_beats < 16 or bpm <= 0.0:
        return {"events": [], "summary": {"key": "C major", "total_events": 0, "counts": {}, "hybrid_inferno": False}}

    spb = 60.0 / float(bpm)
    hop = 512

    # 1. 波形とスペクトル特徴の準備（analyze_audio からの受け渡しがあれば再利用して高速化）
    if y is None:
        if audio_path is None or not Path(audio_path).is_file():
            raise ValueError("audio_path または y が必要です")
        y, sr = librosa.load(str(audio_path), sr=sr, mono=True)
    if y_harm is None or y_perc is None:
        y_harm, y_perc = librosa.effects.hpss(y)

    S_all = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop))
    S_harm = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=hop))
    S_perc = np.abs(librosa.stft(y_perc, n_fft=2048, hop_length=hop))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    if frame_times is None:
        frame_times = librosa.frames_to_time(np.arange(S_all.shape[1]), sr=sr, hop_length=hop)
    if chroma_harm is None:
        chroma_harm = librosa.feature.chroma_cqt(y=y_harm, sr=sr, hop_length=hop)

    # 低域ベース専用クロマ（C1=32.7Hz 〜 B3=247Hz の 3 オクターブ CQT を 12 音へ折り畳み → ペダルポイント検出用）
    cqt_bass = np.abs(
        librosa.cqt(
            y_harm,
            sr=sr,
            hop_length=hop,
            fmin=float(librosa.note_to_hz("C1")),
            n_bins=36,
            bins_per_octave=12,
        )
    )
    chroma_bass = (cqt_bass[0:12] + cqt_bass[12:24] + cqt_bass[24:36]) / 3.0

    # フレーム単位の物理特徴量
    rms_frame = librosa.feature.rms(S=S_all)[0]
    cent_harm = librosa.feature.spectral_centroid(S=S_harm + 1e-9, sr=sr)[0]
    cent_all = librosa.feature.spectral_centroid(S=S_all + 1e-9, sr=sr)[0]
    roll85 = librosa.feature.spectral_rolloff(S=S_all + 1e-9, sr=sr, roll_percent=0.85)[0]

    sub_mask = (freqs >= 30.0) & (freqs < 180.0)
    mid_mask = (freqs >= 180.0) & (freqs < 2500.0)
    hi_mask = (freqs >= 4000.0) & (freqs < min(10500.0, sr * 0.48))

    e_sub_f = np.sqrt(np.mean(S_all[sub_mask] ** 2, axis=0)) if np.any(sub_mask) else np.zeros_like(rms_frame)
    e_mid_f = np.sqrt(np.mean(S_all[mid_mask] ** 2, axis=0)) if np.any(mid_mask) else np.zeros_like(rms_frame)
    e_hi_f = np.sqrt(np.mean(S_all[hi_mask] ** 2, axis=0)) if np.any(hi_mask) else np.zeros_like(rms_frame)
    e_perc_f = np.sqrt(np.mean(S_perc ** 2, axis=0))

    # 2. 拍単位 & 16 分ステップ単位テーブルへ高精度集計
    def _agg_beat(arr_f: np.ndarray, agg: str = "mean") -> np.ndarray:
        out = np.zeros(n_beats, dtype=float)
        n_f = len(arr_f)
        for b in range(n_beats):
            t0 = offset_sec + b * spb
            t1 = offset_sec + (b + 1) * spb
            i0 = int(np.searchsorted(frame_times, t0))
            i1 = max(i0 + 1, int(np.searchsorted(frame_times, t1)))
            i0 = min(i0, n_f - 1)
            i1 = min(i1, n_f)
            seg = arr_f[i0:i1]
            if seg.size == 0:
                continue
            out[b] = float(np.max(seg)) if agg == "max" else float(np.mean(seg))
        return out

    b_rms = _norm_01(_agg_beat(rms_frame))
    b_sub = _norm_01(_agg_beat(e_sub_f))
    b_mid = _norm_01(_agg_beat(e_mid_f))
    b_hi = _norm_01(_agg_beat(e_hi_f))
    b_perc = _norm_01(_agg_beat(e_perc_f))
    b_cent = _agg_beat(0.55 * cent_harm + 0.45 * cent_all)
    b_roll = _agg_beat(roll85)

    b_energy = np.array([float(bf.get("energy", 0.5)) for bf in beat_features], dtype=float)
    b_drum = np.array([float(bf.get("drum_active", 0.5)) for bf in beat_features], dtype=float)
    b_vocal = np.array([float(bf.get("vocal", 0.4)) for bf in beat_features], dtype=float)
    b_fill = np.array([float(bf.get("fill_score", 0.0)) for bf in beat_features], dtype=float)

    # 拍単位 12 音クロマ（全体調波 & ベース専用）
    b_chroma = np.zeros((n_beats, 12), dtype=float)
    b_bass_ch = np.zeros((n_beats, 12), dtype=float)
    n_fc = min(chroma_harm.shape[1], chroma_bass.shape[1], len(frame_times))
    for b in range(n_beats):
        t0 = offset_sec + b * spb
        t1 = offset_sec + (b + 1) * spb
        i0 = min(n_fc - 1, int(np.searchsorted(frame_times[:n_fc], t0)))
        i1 = min(n_fc, max(i0 + 1, int(np.searchsorted(frame_times[:n_fc], t1))))
        cv = np.mean(chroma_harm[:, i0:i1], axis=1)
        b_chroma[b] = cv / (float(np.linalg.norm(cv)) + 1e-9)
        bv = np.mean(chroma_bass[:, i0:i1], axis=1)
        b_bass_ch[b] = bv / (float(np.linalg.norm(bv)) + 1e-9)

    # 3. InfernoSaber 深層特徴のハイブリッドロード（任意・GPU利用可能なら ~1 秒）
    inf = (
        _load_inferno_features_optional(audio_path, bpm=bpm, offset_sec=offset_sec, max_beats=float(n_beats))
        if (use_inferno and audio_path is not None and Path(audio_path).is_file())
        else None
    )
    hybrid_used = inf is not None

    # 拍単位へ集約した InfernoSaber シグナル
    b_inf_i = np.zeros(n_beats, dtype=float)
    b_inf_slope = np.zeros(n_beats, dtype=float)
    b_inf_dz = np.zeros(n_beats, dtype=float)
    b_inf_ptwo = np.zeros(n_beats, dtype=float)
    b_inf_pany = np.zeros(n_beats, dtype=float)
    if inf is not None:
        T_inf = len(inf["i_val"])
        for b in range(n_beats):
            s0 = min(T_inf - 1, b * 4)
            s1 = min(T_inf, s0 + 4)
            if s1 <= s0:
                continue
            b_inf_i[b] = float(np.mean(inf["i_val"][s0:s1]))
            b_inf_slope[b] = float(np.mean(inf["i_slope"][s0:s1]))
            b_inf_dz[b] = float(np.max(inf["dz_cos"][s0:s1]))
            b_inf_ptwo[b] = float(np.max(inf["p_two"][s0:s1]))
            b_inf_pany[b] = float(np.mean(inf["p_any"][s0:s1]))
        b_inf_i_n = _norm_01(b_inf_i)
        b_inf_dz_n = _norm_01(b_inf_dz)
    else:
        b_inf_i_n = b_energy.copy()
        b_inf_dz_n = np.zeros(n_beats, dtype=float)

    # ハイブリッド実エネルギー（音響 RMS 55% + beat energy 25% + InfernoSaber intensity 20%）
    b_e_hyb = np.clip(0.55 * b_rms + 0.25 * b_energy + 0.20 * b_inf_i_n, 0.0, 1.0)
    e_med = float(np.median(b_e_hyb))
    roll_med = float(np.median(b_roll[b_rms > 0.20])) if np.any(b_rms > 0.20) else float(np.median(b_roll))

    # 楽曲全体の主調推定（前半 70% の調波クロマから転調前の基準キーを安定推定）
    ref_end = max(16, int(n_beats * 0.72))
    active_ref = b_chroma[:ref_end][b_rms[:ref_end] > 0.22]
    key_pc, key_mode, key_corr = _estimate_key(np.mean(active_ref, axis=0) if len(active_ref) else np.mean(b_chroma, axis=0))
    key_label = f"{_PITCH_NAMES[key_pc]} {key_mode}"

    # セクション境界拍（重要トランジション候補点）
    sec_boundaries: list[tuple[int, dict[str, Any], dict[str, Any] | None]] = []
    for si, sec in enumerate(sections):
        sb = int(sec["beat_start"])
        if 4 <= sb < n_beats - 2:
            sec_boundaries.append((sb, sec, sections[si - 1] if si > 0 else None))

    raw_events: list[dict[str, Any]] = []

    def _add_event(
        ev_type: str,
        start_beat: float,
        end_beat: float,
        resolve_beat: float,
        confidence: float,
        intensity: float,
        meta: dict[str, Any] | None = None,
    ) -> None:
        sb = float(np.clip(round(start_beat * 4.0) / 4.0, 0.0, float(n_beats - 1)))
        eb = float(np.clip(round(end_beat * 4.0) / 4.0, sb, float(n_beats - 1)))
        rb = float(np.clip(round(resolve_beat * 4.0) / 4.0, sb, float(n_beats - 1)))
        conf = float(np.clip(confidence, 0.0, 1.0))
        inten = float(np.clip(intensity, 0.0, 1.0))
        if conf < 0.54:
            return
        raw_events.append(
            {
                "type": ev_type,
                "category": EVENT_CATEGORY[ev_type],
                "priority": EVENT_PRIORITY[ev_type],
                "start_beat": round(sb, 3),
                "end_beat": round(eb, 3),
                "resolve_beat": round(rb, 3),
                "start_sec": round(offset_sec + sb * spb, 3),
                "resolve_sec": round(offset_sec + rb * spb, 3),
                "confidence": round(conf, 3),
                "intensity": round(inten, 3),
                "meta": meta or {},
            }
        )

    # =========================================================================
    # [技法 7] カットイン (cut_in): 曲頭から前置き無しでいきなり高エネルギー/歌始まり
    # =========================================================================
    head_n = min(8, n_beats)
    b_e_max = np.maximum(b_e_hyb, b_energy)
    head_e2 = float(np.mean(b_e_max[: min(2, head_n)]))
    head_e = float(np.mean(b_e_max[:head_n]))
    head_v = float(np.mean(b_vocal[:head_n]))
    head_dr = float(np.mean(b_drum[:head_n]))
    first_sec = sections[0] if sections else {}
    # 冒頭 1〜2 拍からいきなり高エネルギー突入＋フルビート、または高ボーカル密度の歌始まりをカットイン検出
    is_band_cut = (head_e2 >= 0.56) and (head_e >= max(0.50, e_med * 0.76)) and (head_dr >= 0.56)
    is_vocal_cut = (head_v >= 0.38) and (head_e2 >= 0.44) and (head_e >= 0.40)
    if is_band_cut or is_vocal_cut:
        cut_conf = float(
            np.clip(
                0.58
                + 0.28 * max(0.0, head_e2 - 0.44) / 0.36
                + 0.20 * max(head_dr - 0.48, head_v - 0.34) / 0.40,
                0.0,
                0.98,
            )
        )
        if is_band_cut and is_vocal_cut:
            cut_style = "band_and_vocal_cut_in"
        elif is_vocal_cut:
            cut_style = "vocal_cut_in"
        else:
            cut_style = "band_cut_in"
        _add_event(
            "cut_in",
            0.0,
            min(8.0, float(first_sec.get("beat_end", 8.0))),
            0.0,
            cut_conf,
            max(head_e2, head_v),
            {
                "style": cut_style,
                "head_energy_2b": round(head_e2, 3),
                "head_energy_8b": round(head_e, 3),
                "head_vocal": round(head_v, 3),
                "head_drum": round(head_dr, 3),
            },
        )

    # =========================================================================
    # [技法 9] 転調 / キーチェンジ (key_change): 巡回半音シフト相関による転調検出
    # =========================================================================
    # 基準サビ（最初に登場する高エネルギーサビ）のクロマ列と各後半セクションを 12 半音シフト比較
    chorus_secs = [s for s in sections if s.get("role") == "chorus" and int(s.get("bars", 0)) >= 4]
    ref_chorus = chorus_secs[0] if chorus_secs else None
    key_changed_secs: set[int] = set()
    if ref_chorus is not None:
        rb0, rb1 = int(ref_chorus["beat_start"]), min(n_beats, int(ref_chorus["beat_end"]))
        ref_ch_mean = np.mean(b_chroma[rb0:rb1], axis=0)
        ref_pc, ref_mode, _ = _estimate_key(ref_ch_mean)
        for si, sec in enumerate(sections):
            sb0, sb1 = int(sec["beat_start"]), min(n_beats, int(sec["beat_end"]))
            if sb0 <= rb0 + 16 or sb1 - sb0 < 12:
                continue
            cmp_len = min(32, rb1 - rb0, sb1 - sb0)
            if cmp_len < 12:
                continue
            ca = b_chroma[rb0 : rb0 + cmp_len]
            cb = b_chroma[sb0 : sb0 + cmp_len]
            sim0 = float(np.mean(np.sum(ca * cb, axis=1)))
            best_shift = 0
            best_sim = sim0
            for sh in (1, 2, -1, 3, -2):
                # cb が +sh 半音上がっているなら np.roll(ca, +sh, axis=1) と一致する
                ca_s = np.roll(ca, sh, axis=1)
                s_val = float(np.mean(np.sum(ca_s * cb, axis=1)))
                if s_val > best_sim:
                    best_sim = s_val
                    best_shift = sh
            sec_pc, sec_mode, sec_kcorr = _estimate_key(np.mean(cb, axis=0))
            pc_diff = (sec_pc - ref_pc) % 12
            if pc_diff > 6:
                pc_diff -= 12
            gain = best_sim - sim0
            if best_shift != 0 and best_sim >= 0.72 and gain >= 0.085:
                key_agree = 0.14 if (pc_diff == best_shift and sec_kcorr >= 0.55) else 0.0
                conf_kc = float(np.clip(0.54 + gain * 2.2 + max(0.0, best_sim - 0.72) * 1.1 + key_agree, 0.0, 0.99))
                key_changed_secs.add(si)
                _add_event(
                    "key_change",
                    float(sb0),
                    float(sb1),
                    float(sb0),
                    conf_kc,
                    float(sec.get("energy", 0.8)),
                    {
                        "semitones": int(best_shift),
                        "from_key": f"{_PITCH_NAMES[ref_pc]} {ref_mode}",
                        "to_key": f"{_PITCH_NAMES[(ref_pc + best_shift) % 12]} {ref_mode}",
                        "shifted_sim": round(best_sim, 3),
                        "unshifted_sim": round(sim0, 3),
                        "anchor_beat": int(rb0),
                    },
                )
                # 転調サビも motif_group へ紐づける補助ヒントをセクションへ付与
                sec["key_change_semitones"] = int(best_shift)

    # 隣り合う後半セクション境界での直接転調も補助チェック（サビが1回しかない曲やAメロ転調対応）
    for sb, sec, prev_sec in sec_boundaries:
        if prev_sec is None or sb < n_beats * 0.45:
            continue
        if any(e["type"] == "key_change" and abs(e["resolve_beat"] - sb) <= 4.0 for e in raw_events):
            continue
        p0, p1 = int(prev_sec["beat_start"]), int(prev_sec["beat_end"])
        s0, s1 = int(sec["beat_start"]), min(n_beats, int(sec["beat_end"]))
        if p1 - p0 < 16 or s1 - s0 < 16:
            continue
        pc_prev, m_prev, c_prev = _estimate_key(np.mean(b_chroma[p0:p1], axis=0))
        pc_cur, m_cur, c_cur = _estimate_key(np.mean(b_chroma[s0:s1], axis=0))
        diff = (pc_cur - pc_prev) % 12
        if diff > 6:
            diff -= 12
        if diff in (1, 2) and m_prev == m_cur and c_prev >= 0.72 and c_cur >= 0.74 and sec.get("role") in ("chorus", "outro"):
            conf_kc2 = float(np.clip(0.56 + 0.35 * min(c_prev, c_cur), 0.0, 0.88))
            _add_event(
                "key_change",
                float(s0),
                float(s1),
                float(s0),
                conf_kc2,
                float(sec.get("energy", 0.75)),
                {
                    "semitones": int(diff),
                    "from_key": f"{_PITCH_NAMES[pc_prev]} {m_prev}",
                    "to_key": f"{_PITCH_NAMES[pc_cur]} {m_cur}",
                    "method": "local_key_shift",
                },
            )
            sec["key_change_semitones"] = int(diff)

    # =========================================================================
    # [技法 6] 落ちサビ / ブレイクダウン (drop_chorus): セクション＆サビ前半静寂→バンドイン
    # =========================================================================
    chorus_proto = (
        np.mean([np.mean(b_chroma[int(s["beat_start"]) : min(n_beats, int(s["beat_end"]))], axis=0) for s in chorus_secs], axis=0)
        if chorus_secs
        else np.zeros(12)
    )
    for sec in sections:
        sb0, sb1 = int(sec["beat_start"]), min(n_beats, int(sec["beat_end"]))
        if sb1 - sb0 < 8:
            continue
        if sec.get("role") == "drop_chorus":
            _add_event(
                "drop_chorus",
                float(sb0),
                float(sb1),
                float(sb1),
                0.88,
                float(sec.get("energy", 0.45)),
                {"mode": "full_section"},
            )
            continue
        # サビや終盤セクション前半だけドラム・低域が抜けてボーカル中心→後半バンドインする「ハーフ落ちサビ」
        if sec.get("role") in ("chorus", "break", "verse") and sb0 >= n_beats * 0.40 and (sb1 - sb0) >= 16:
            mid = sb0 + ((sb1 - sb0) // 2 // 4) * 4
            if mid - sb0 < 8 or sb1 - mid < 8:
                continue
            dr1 = float(np.mean(b_drum[sb0:mid]))
            dr2 = float(np.mean(b_drum[mid:sb1]))
            sub1 = float(np.mean(b_sub[sb0:mid]))
            sub2 = float(np.mean(b_sub[mid:sb1]))
            voc1 = float(np.mean(b_vocal[sb0:mid]))
            sim_ch = _cos_sim(np.mean(b_chroma[sb0:mid], axis=0), chorus_proto) if float(np.linalg.norm(chorus_proto)) > 1e-6 else 0.0
            if (dr1 < 0.42 and dr2 - dr1 >= 0.16 and sub2 - sub1 >= 0.12) and (voc1 >= 0.35 or sim_ch >= 0.80):
                conf_dc = float(np.clip(0.55 + (dr2 - dr1) * 1.1 + max(0.0, sim_ch - 0.75) * 0.8, 0.0, 0.94))
                _add_event(
                    "drop_chorus",
                    float(sb0),
                    float(mid),
                    float(mid),
                    conf_dc,
                    float(np.mean(b_e_hyb[sb0:mid])),
                    {"mode": "half_breakdown", "band_in_beat": int(mid), "sim_to_chorus": round(sim_ch, 3)},
                )

    # =========================================================================
    # [技法 1] キメ (kime / Tutti Hit): 全帯域同時鋭スパイク＋直後の余白
    # =========================================================================
    # 16 分グリッドで全帯域同時ヒットスコアを算出
    n_sub = n_beats * 4
    tutti_scores = np.zeros(n_sub, dtype=float)
    sub_e_env = np.zeros(n_sub, dtype=float)
    for b, bf in enumerate(beat_features):
        ses = bf.get("sub_events") or []
        for si in range(min(4, len(ses))):
            idx_s = b * 4 + si
            se = ses[si]
            kf = float(se.get("kick", 0.0))
            sf = float(se.get("snare", 0.0))
            hf = float(se.get("hat", 0.0))
            mf = float(se.get("melody", 0.0))
            st = float(se.get("str", 0.0))
            active_bands = sum(1 for v in (kf, sf, hf, mf) if v >= 0.36)
            inf_two = float(inf["p_two"][idx_s]) if (inf is not None and idx_s < len(inf["p_two"])) else 0.0
            inf_bo = float(np.mean(inf["band_onset"][idx_s] >= 0.85)) if (inf is not None and idx_s < len(inf["band_onset"])) else 0.0
            # 低(kick)・中(snare/mel)・高(hat) が同時に揃うほど高スコア
            tutti = (
                0.34 * min(kf, max(sf, mf))
                + 0.24 * st
                + 0.16 * (active_bands / 4.0)
                + 0.14 * inf_two
                + 0.12 * inf_bo
            )
            if active_bands < 3 or float(bf.get("energy", 0.0)) < 0.34:
                tutti *= 0.45
            tutti_scores[idx_s] = tutti
            sub_e_env[idx_s] = st

    # キメ打点候補：周囲より突出した全帯域同時打点＋直後の明確な余白/キレ（通常ビートの誤検出を排除！）
    kime_hits: list[tuple[float, float]] = []
    pos_scores = tutti_scores[tutti_scores > 0.1]
    t_thresh = max(0.54, float(np.percentile(pos_scores, 92)) if pos_scores.size else 0.58)
    for idx_s in range(4, n_sub - 4):
        sc = tutti_scores[idx_s]
        if sc < t_thresh:
            continue
        if sc < max(tutti_scores[idx_s - 1], tutti_scores[idx_s + 1]):
            continue
        # 直後 1〜2 スロット（0.25〜0.5 拍）がしっかり抜けること（キメ特有の「ダッ・(休)・ダッ！」）
        post_gap = float(np.min(sub_e_env[idx_s + 1 : idx_s + 3]))
        local_avg = float(np.mean(tutti_scores[max(0, idx_s - 8) : min(n_sub, idx_s + 9)]))
        is_sharp_gap = post_gap <= sub_e_env[idx_s] * 0.36
        is_prominent = sc >= local_avg * 1.48
        if (is_sharp_gap and is_prominent) and (idx_s % 2 == 0):
            kime_hits.append((idx_s * 0.25, float(sc)))

    # 近接キメ打点（0.5〜2.5 拍間隔で 2〜5 発連続）をキメ・フレーズへグルーピング（1曲の本当に効く 4〜8 箇所へ厳選）
    kime_cands: list[tuple[float, float, float, float, float, dict[str, Any]]] = []
    gi = 0
    while gi < len(kime_hits):
        grp = [kime_hits[gi]]
        gj = gi + 1
        while gj < len(kime_hits) and (kime_hits[gj][0] - grp[-1][0]) <= 2.25 and len(grp) < 5:
            if kime_hits[gj][0] - grp[-1][0] >= 0.45:
                grp.append(kime_hits[gj])
            gj += 1
        if len(grp) >= 2:
            hb_list = [round(p[0], 3) for p in grp]
            mean_sc = float(np.mean([p[1] for p in grp]))
            near_bnd = any(abs(hb_list[-1] - sb) <= 6.0 for sb, _, _ in sec_boundaries)
            conf_k = float(np.clip(0.50 + (mean_sc - 0.50) * 1.3 + (0.14 if near_bnd else 0.0) + 0.04 * min(3, len(grp)), 0.0, 0.96))
            if near_bnd or len(grp) >= 3 or mean_sc >= t_thresh + 0.10:
                kime_cands.append((conf_k, hb_list[0], hb_list[-1] + 0.5, hb_list[-1], min(1.0, mean_sc * 1.2), {"hit_beats": hb_list, "hit_count": len(hb_list), "near_boundary": near_bnd}))
        gi = max(gi + 1, gj)

    # キメは上位厳選（最小間隔 16 拍、曲全体最大 8 箇所）→ ここぞというキメだけを圧倒的に際立たせる！
    kime_kept: list[float] = []
    for conf_k, kb0, kb1, krb, kint, kmeta in sorted(kime_cands, key=lambda x: (-int(x[5]["near_boundary"]), -x[0])):
        if len(kime_kept) >= 8:
            break
        if any(abs(kb0 - pk) < 16.0 for pk in kime_kept):
            continue
        kime_kept.append(kb0)
        _add_event("kime", kb0, kb1, krb, conf_k, kint, kmeta)

    # =========================================================================
    # [技法 5] ブレイク (break_stop): 境界直前または高エネルギー中の本物の瞬間無音タメ→爆発
    # =========================================================================
    break_cands: list[tuple[float, float, float, float, float, dict[str, Any]]] = []
    for b in range(6, n_beats - 4):
        pre_e = float(np.mean(b_e_hyb[max(0, b - 4) : b]))
        if pre_e < max(0.46, e_med * 0.85):
            continue
        # ドラムが大きく抜け、音圧も明確に落ちた谷のみを候補とする
        if not (b_e_hyb[b] <= pre_e * 0.56 and b_drum[b] < 0.30):
            continue
        res_b = -1
        valley_min = float(b_e_hyb[b])
        for k in range(1, min(7, n_beats - b)):
            valley_min = min(valley_min, float(b_e_hyb[b + k - 1]))
            if b_e_hyb[b + k] >= max(valley_min + 0.26, pre_e * 0.88) and b_drum[b + k] >= 0.46:
                res_b = b + k
                break
        if res_b > b:
            drop_depth = pre_e - valley_min
            jump_h = float(b_e_hyb[res_b]) - valley_min
            near_bnd = any(abs(res_b - sb) <= 2.0 for sb, _, _ in sec_boundaries)
            if drop_depth >= 0.24 and jump_h >= 0.26 and valley_min <= 0.44:
                conf_br = float(
                    np.clip(
                        0.48 + drop_depth * 0.95 + jump_h * 0.80 + (0.14 if near_bnd else 0.0),
                        0.0,
                        0.98,
                    )
                )
                break_cands.append(
                    (
                        conf_br,
                        float(b),
                        float(res_b),
                        float(res_b),
                        float(b_e_hyb[res_b]),
                        {
                            "stop_beat": float(max(0, b - 1)),
                            "valley_beats": int(res_b - b),
                            "drop_depth": round(drop_depth, 3),
                            "jump_height": round(jump_h, 3),
                            "near_boundary": near_bnd,
                        },
                    )
                )

    # ブレイクも最小間隔 16 拍・最大 8 箇所へ厳選（境界直前の大ブレイクを最優先！）
    brk_kept: list[float] = []
    for conf_br, bb0, bb1, brb, bint, bmeta in sorted(break_cands, key=lambda x: (-int(x[5]["near_boundary"]), -x[0])):
        if len(brk_kept) >= 8:
            break
        if any(abs(brb - pb) < 16.0 for pb in brk_kept):
            continue
        brk_kept.append(brb)
        _add_event("break_stop", bb0, bb1, brb, conf_br, bint, bmeta)

    # =========================================================================
    # セクション境界起点の 6 技法:
    # [2] fill_in, [3] buildup, [8] dominant_motion, [11] riser_sweep,
    # [12] reverse_cymbal, [13] filter_sweep
    # =========================================================================
    # トニック＆属七テンプレート（楽曲キー基準）
    tonic_tpl = _chord_template(key_pc, (0, 4, 7) if key_mode == "major" else (0, 3, 7))
    dom7_tpl = _chord_template((key_pc + 7) % 12, (0, 4, 7, 10))
    rel_minor_tpl = _chord_template((key_pc + 9) % 12, (0, 3, 7))

    for sb, sec, prev_sec in sec_boundaries:
        sec_role = str(sec.get("role", "verse"))
        prev_role = str(prev_sec.get("role", "")) if prev_sec else ""
        is_target_hot = sec_role in ("chorus", "solo") or bool(sec.get("starts_with_drop")) or (float(sec.get("energy", 0.5)) >= e_med * 1.02)

        # --- [技法 2] フィルイン (fill_in): 境界直前 4〜8 拍のドラムオカズ ---
        fw = 8 if bpm >= 148.0 else 4
        f0 = max(0, sb - fw)
        if sb - f0 >= 4:
            pre_base_fill = float(np.mean(b_fill[max(0, f0 - 8) : f0])) if f0 >= 4 else float(np.mean(b_fill[:f0])) if f0 > 0 else 0.3
            win_fill = float(np.mean(b_fill[f0:sb]))
            peak_fill = float(np.max(b_fill[f0:sb]))
            win_perc = float(np.mean(b_perc[f0:sb]))
            inf_p_boost = float(np.mean(b_inf_pany[f0:sb])) if hybrid_used else 0.5
            if peak_fill >= 0.44 and (win_fill >= pre_base_fill * 1.15 or win_fill >= 0.42) and win_perc >= 0.35:
                conf_fl = float(
                    np.clip(
                        0.42
                        + win_fill * 0.65
                        + max(0.0, peak_fill - 0.45) * 0.55
                        + (0.12 if is_target_hot else 0.0)
                        + 0.10 * inf_p_boost,
                        0.0,
                        0.96,
                    )
                )
                _add_event(
                    "fill_in",
                    float(f0),
                    float(sb),
                    float(sb),
                    conf_fl,
                    min(1.0, peak_fill * 1.1),
                    {"fill_mean": round(win_fill, 3), "fill_peak": round(peak_fill, 3), "target_role": sec_role},
                )

        # --- [技法 3] ビルドアップ (buildup): 境界直前 8〜16 拍の密度加速＋エネルギー/重心上昇 ---
        bw = 16 if bpm >= 148.0 else 8
        b0 = max(0, sb - bw)
        if sb - b0 >= 8 and is_target_hot:
            mid_b = (b0 + sb) // 2
            # オンセット密度（16 分強打点数）の前半→後半加速
            cnt1 = sum(len(bf.get("onsets") or []) for bf in beat_features[b0:mid_b]) / max(1, mid_b - b0)
            cnt2 = sum(len(bf.get("onsets") or []) for bf in beat_features[mid_b:sb]) / max(1, sb - mid_b)
            e_rise = float(np.mean(b_e_hyb[mid_b:sb]) - np.mean(b_e_hyb[b0:mid_b]))
            c_rise = float(np.mean(b_cent[mid_b:sb]) - np.mean(b_cent[b0:mid_b])) / max(200.0, float(np.mean(b_cent[b0:mid_b])))
            inf_sl = float(np.mean(b_inf_slope[b0:sb])) if hybrid_used else 0.0
            accel = (cnt2 - cnt1) / max(0.8, cnt1)
            if (e_rise >= 0.06 or c_rise >= 0.08 or inf_sl >= 0.12) and (accel >= 0.10 or prev_role == "pre_chorus"):
                conf_bu = float(
                    np.clip(
                        0.46
                        + max(0.0, e_rise) * 1.4
                        + max(0.0, accel) * 0.45
                        + max(0.0, c_rise) * 0.55
                        + max(0.0, inf_sl) * 0.35
                        + (0.10 if prev_role == "pre_chorus" else 0.0),
                        0.0,
                        0.96,
                    )
                )
                _add_event(
                    "buildup",
                    float(b0),
                    float(sb),
                    float(sb),
                    conf_bu,
                    float(b_e_hyb[min(n_beats - 1, sb)]),
                    {"energy_rise": round(e_rise, 3), "density_accel": round(accel, 3), "centroid_rise": round(c_rise, 3)},
                )

        # --- [技法 8] ドミナント・モーション (dominant_motion): V7 -> I (or vi) の和声解決 ---
        dw = 8 if bpm >= 148.0 else 4
        d0 = max(0, sb - dw)
        d_post = min(n_beats, sb + 4)
        if sb - d0 >= 4 and d_post - sb >= 2:
            # 局所キー（転調後セクションなら転調先キーに追従）
            loc_pc, loc_mode = key_pc, key_mode
            for ev_k in raw_events:
                if ev_k["type"] == "key_change" and ev_k["resolve_beat"] <= sb:
                    loc_pc = (key_pc + int(ev_k["meta"].get("semitones", 0))) % 12
            t_tpl = _chord_template(loc_pc, (0, 4, 7) if loc_mode == "major" else (0, 3, 7))
            v7_tpl = _chord_template((loc_pc + 7) % 12, (0, 4, 7, 10))
            vi_tpl = _chord_template((loc_pc + 9) % 12, (0, 3, 7))
            pre_ch = np.mean(b_chroma[d0:sb], axis=0)
            post_ch = np.mean(b_chroma[sb:d_post], axis=0)
            pre_v7 = _cos_sim(pre_ch, v7_tpl)
            pre_t = _cos_sim(pre_ch, t_tpl)
            post_res = max(_cos_sim(post_ch, t_tpl), _cos_sim(post_ch, vi_tpl) * 0.92)
            if pre_v7 >= 0.62 and (pre_v7 - pre_t) >= 0.06 and post_res >= 0.62:
                conf_dm = float(
                    np.clip(
                        0.48 + (pre_v7 - 0.58) * 1.4 + (pre_v7 - pre_t) * 1.0 + (post_res - 0.58) * 0.9,
                        0.0,
                        0.95,
                    )
                )
                _add_event(
                    "dominant_motion",
                    float(d0),
                    float(sb),
                    float(sb),
                    conf_dm,
                    float(b_e_hyb[min(n_beats - 1, sb)]),
                    {
                        "dominant_chord": f"{_PITCH_NAMES[(loc_pc + 7) % 12]}7",
                        "resolve_key": f"{_PITCH_NAMES[loc_pc]} {loc_mode}",
                        "v7_sim": round(pre_v7, 3),
                        "resolve_sim": round(post_res, 3),
                    },
                )

        # --- [技法 11] ライザー / スイープ (riser_sweep): 境界前の連続スペクトル重心上昇 ---
        for rw in (8, 12, 16):
            r0 = sb - rw
            if r0 < 0:
                continue
            seg_c = gaussian_filter1d(b_cent[r0:sb], sigma=1.0, mode="nearest")
            rc = _rank_corr(seg_c)
            ratio_c = float(seg_c[-1]) / max(150.0, float(seg_c[0]))
            inf_sl = float(np.mean(b_inf_slope[r0:sb])) if hybrid_used else 0.0
            if rc >= 0.68 and ratio_c >= 1.22:
                conf_rs = float(
                    np.clip(
                        0.46 + (rc - 0.65) * 1.1 + min(0.30, (ratio_c - 1.20) * 0.65) + max(0.0, inf_sl) * 0.25,
                        0.0,
                        0.95,
                    )
                )
                _add_event(
                    "riser_sweep",
                    float(r0),
                    float(sb),
                    float(sb),
                    conf_rs,
                    float(b_e_hyb[min(n_beats - 1, sb)]),
                    {"centroid_ratio": round(ratio_c, 3), "rank_corr": round(rc, 3), "beats": rw},
                )
                break

        # --- [技法 12] リバースシンバル (reverse_cymbal): 直前 1.5〜4.5 拍の高域指数急増→境界ピタ止め ---
        t_bnd = offset_sec + sb * spb
        for span_b in (2.0, 3.0, 4.0):
            t_st = t_bnd - span_b * spb
            if t_st < 0.0:
                continue
            fi0 = int(np.searchsorted(frame_times, t_st))
            fi1 = int(np.searchsorted(frame_times, t_bnd))
            if fi1 - fi0 < 8:
                continue
            hi_env = gaussian_filter1d(e_hi_f[fi0:fi1], sigma=1.2, mode="nearest")
            n_h = len(hi_env)
            k3 = max(2, n_h // 3)
            head_h = float(np.mean(hi_env[:k3]))
            tail_h = float(np.mean(hi_env[-k3:]))
            log_h = np.log(np.maximum(hi_env, 1e-6))
            lc_h = _lin_corr(log_h)
            ratio_h = tail_h / max(1e-5, head_h)
            # 境界直後にしっかり解放・着地していること（単なる雑音増ではない）
            peak_h_ratio = float(np.max(hi_env[-k3:])) / max(1e-5, float(np.percentile(e_hi_f, 75)))
            if lc_h >= 0.78 and ratio_h >= 2.0 and peak_h_ratio >= 0.72:
                conf_rc = float(
                    np.clip(
                        0.50 + (lc_h - 0.75) * 1.4 + min(0.28, (ratio_h - 2.0) * 0.14) + (0.08 if is_target_hot else 0.0),
                        0.0,
                        0.96,
                    )
                )
                _add_event(
                    "reverse_cymbal",
                    float(sb - span_b),
                    float(sb),
                    float(sb),
                    conf_rc,
                    min(1.0, peak_h_ratio),
                    {"high_band_ratio": round(ratio_h, 2), "exp_corr": round(lc_h, 3), "span_beats": span_b},
                )
                break

        # --- [技法 13] フィルター開閉 (filter_sweep): こもり(低ロールオフ)→境界で高域クリア解放 ---
        fw_l = 8 if bpm >= 148.0 else 4
        fl0 = max(0, sb - fw_l)
        fl1 = min(n_beats, sb + fw_l)
        if sb - fl0 >= 4 and fl1 - sb >= 4:
            pre_roll = float(np.mean(b_roll[fl0:sb]))
            post_roll = float(np.mean(b_roll[sb:fl1]))
            roll_jump = post_roll / max(200.0, pre_roll)
            dz_jump = float(np.max(b_inf_dz_n[max(0, sb - 1) : min(n_beats, sb + 2)])) if hybrid_used else 0.5
            if pre_roll <= roll_med * 0.84 and roll_jump >= 1.26:
                conf_fs = float(
                    np.clip(
                        0.48 + min(0.32, (roll_jump - 1.24) * 0.95) + max(0.0, 0.84 - pre_roll / max(200.0, roll_med)) * 0.8 + 0.10 * dz_jump,
                        0.0,
                        0.95,
                    )
                )
                _add_event(
                    "filter_sweep",
                    float(fl0),
                    float(sb),
                    float(sb),
                    conf_fs,
                    float(b_e_hyb[min(n_beats - 1, sb)]),
                    {
                        "pre_rolloff_hz": round(pre_roll, 1),
                        "post_rolloff_hz": round(post_roll, 1),
                        "open_ratio": round(roll_jump, 3),
                    },
                )

    # =========================================================================
    # [技法 4] クレッシェンド (crescendo): 2〜4 小節の連続単調音量上昇
    # =========================================================================
    c_win = 16 if bpm >= 148.0 else 8
    c_step = 4
    b_cur = 0
    while b_cur + c_win < n_beats:
        seg_e = gaussian_filter1d(b_e_hyb[b_cur : b_cur + c_win], sigma=1.2, mode="nearest")
        rc_e = _rank_corr(seg_e)
        delta_e = float(seg_e[-1] - seg_e[0])
        if rc_e >= 0.74 and delta_e >= 0.17 and float(seg_e[-1]) >= max(0.50, e_med * 0.92):
            conf_cr = float(np.clip(0.46 + (rc_e - 0.70) * 1.2 + delta_e * 0.95, 0.0, 0.93))
            _add_event(
                "crescendo",
                float(b_cur),
                float(b_cur + c_win),
                float(b_cur + c_win),
                conf_cr,
                float(seg_e[-1]),
                {"delta_energy": round(delta_e, 3), "rank_corr": round(rc_e, 3)},
            )
            b_cur += c_win
        else:
            b_cur += c_step

    # =========================================================================
    # [技法 10] ペダルポイント / 保続音 (pedal_point): 低域主音固定＋上物コード進行→解放
    # =========================================================================
    bass_pc = np.argmax(b_bass_ch, axis=1)
    bass_conf = np.max(b_bass_ch, axis=1)
    p_cur = 0
    while p_cur + 8 < n_beats - 4:
        # 8〜24 拍連続でベース主音がほぼ同一かつ低域が存在する区間を探索
        anchor_pc = int(bass_pc[p_cur])
        if b_sub[p_cur] < 0.24 or bass_conf[p_cur] < 0.42:
            p_cur += 2
            continue
        p_end = p_cur + 1
        same_cnt = 1
        while p_end < min(n_beats - 2, p_cur + 24):
            if b_sub[p_end] < 0.18:
                break
            if int(bass_pc[p_end]) == anchor_pc:
                same_cnt += 1
            elif p_end + 1 < n_beats and int(bass_pc[p_end + 1]) != anchor_pc:
                break
            p_end += 1
        span_p = p_end - p_cur
        if span_p >= 8 and (same_cnt / float(span_p)) >= 0.80:
            # 上物（全体調波クロマ）がちゃんと動いている（ただの単調ループではない）かつ終端でベース解放！
            ch_diffs = [1.0 - _cos_sim(b_chroma[k], b_chroma[k + 2]) for k in range(p_cur, p_end - 2, 2)]
            upper_motion = float(np.mean(ch_diffs)) if ch_diffs else 0.0
            post_pc = int(np.bincount(bass_pc[p_end : min(n_beats, p_end + 4)]).argmax())
            bass_released = (post_pc != anchor_pc)
            if upper_motion >= 0.055 and bass_released:
                near_bnd = any(abs(p_end - sb) <= 3.0 for sb, _, _ in sec_boundaries)
                conf_pp = float(
                    np.clip(
                        0.48
                        + min(0.24, (span_p - 8) * 0.025)
                        + min(0.18, upper_motion * 1.4)
                        + (0.12 if near_bnd else 0.0),
                        0.0,
                        0.94,
                    )
                )
                _add_event(
                    "pedal_point",
                    float(p_cur),
                    float(p_end),
                    float(p_end),
                    conf_pp,
                    float(np.mean(b_e_hyb[p_cur:p_end])),
                    {
                        "pedal_note": _PITCH_NAMES[anchor_pc],
                        "release_note": _PITCH_NAMES[post_pc],
                        "upper_motion": round(upper_motion, 3),
                        "span_beats": int(span_p),
                    },
                )
                p_cur = p_end
                continue
        p_cur += 2

    # =========================================================================
    # 重複整理・優先度調停（過密な演出渋滞を防ぎ、主演出 primary ＋ 補助 secondary を付与）
    # =========================================================================
    # 同種イベントの近接重複マージ
    deduped: list[dict[str, Any]] = []
    for ev in sorted(raw_events, key=lambda e: (e["type"], -e["confidence"], e["start_beat"])):
        dup = False
        for kept in deduped:
            if kept["type"] != ev["type"]:
                continue
            ov = min(kept["end_beat"], ev["end_beat"]) - max(kept["start_beat"], ev["start_beat"])
            if ov > 0.0 or abs(kept["resolve_beat"] - ev["resolve_beat"]) <= 3.0:
                dup = True
                break
        if not dup:
            deduped.append(ev)

    # 局所トランジション系イベントの重なり調停：高 priority * confidence を primary、重複下位を secondary に
    modifiers = [e for e in deduped if e["type"] in SECTION_MODIFIER_TYPES]
    locals_ev = [e for e in deduped if e["type"] not in SECTION_MODIFIER_TYPES]

    for e in modifiers:
        e["role"] = "modifier"

    locals_ev.sort(key=lambda e: -(e["priority"] * (0.65 + 0.35 * e["confidence"])))
    primaries: list[dict[str, Any]] = []
    final_locals: list[dict[str, Any]] = []
    for ev in locals_ev:
        # すでに選ばれた主演出と 2 拍以上重なる、または解決拍が 2 拍以内なら secondary（複合修飾）に回す
        conflict = False
        for pr in primaries:
            ov = min(pr["end_beat"], ev["end_beat"]) - max(pr["start_beat"], ev["start_beat"])
            if ov >= 2.0 or abs(pr["resolve_beat"] - ev["resolve_beat"]) <= 2.0:
                conflict = True
                break
        if not conflict:
            ev["role"] = "primary"
            primaries.append(ev)
            final_locals.append(ev)
        elif ev["confidence"] >= 0.66:
            ev["role"] = "secondary"
            final_locals.append(ev)

    all_events = sorted(modifiers + final_locals, key=lambda e: (e["start_beat"], -e["priority"]))
    counts: dict[str, int] = {}
    for e in all_events:
        counts[e["type"]] = counts.get(e["type"], 0) + 1

    summary = {
        "key": key_label,
        "key_confidence": round(key_corr, 3),
        "hybrid_inferno": hybrid_used,
        "total_events": len(all_events),
        "primary_and_modifier_events": sum(1 for e in all_events if e.get("role") in ("primary", "modifier")),
        "counts": counts,
    }
    return {"events": all_events, "summary": summary}


def main() -> int:
    ap = argparse.ArgumentParser(description="13種編曲技法ハイブリッド検出（単体タイムライン検証CLI）")
    ap.add_argument("analysis_json", type=Path, help="analyze_audio.py の出力 JSON")
    ap.add_argument("--audio", type=Path, required=True, help="元音源ファイル (MP3等)")
    ap.add_argument("--no-inferno", action="store_true", help="InfernoSaber 深層特徴を無効化して音響物理のみで検証")
    args = ap.parse_args()

    data = json.loads(args.analysis_json.read_text(encoding="utf-8"))
    res = detect_arrangement_events(
        audio_path=args.audio,
        bpm=float(data["bpm"]),
        offset_sec=float(data.get("offset_ms", 0.0)) / 1000.0,
        beat_features=data.get("beat_features") or [],
        sections=data.get("sections") or [],
        use_inferno=(not args.no_inferno),
    )
    print(json.dumps(res["summary"], ensure_ascii=False, indent=2))
    print("\n--- Timeline ---")
    for e in res["events"]:
        m_s = int(e["start_sec"] // 60)
        s_s = e["start_sec"] % 60.0
        print(
            f"  [{m_s:02d}:{s_s:05.2f}] b={e['start_beat']:5.1f}->{e['end_beat']:5.1f} (res={e['resolve_beat']:5.1f}) "
            f"| {e['role']:8s} | {e['type']:16s} | conf={e['confidence']:.2f} int={e['intensity']:.2f} | {e['meta']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
