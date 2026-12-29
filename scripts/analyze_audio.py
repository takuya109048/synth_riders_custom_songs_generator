"""音源(MP3/WAV/OGG)をHPSS(メロディ/ドラム分離)付きで解析し、AI譜面生成用の音楽表現JSONを出力する。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import median_filter

REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = REPO_ROOT / "analysis"


def _normalize(arr: np.ndarray, pct_hi: float = 98.0) -> np.ndarray:
    if arr.size == 0:
        return arr
    hi = float(np.percentile(arr, pct_hi))
    lo = float(np.min(arr))
    if hi <= lo + 1e-9:
        return np.zeros_like(arr, dtype=float)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _estimate_grid_bpm_and_offset(
    onset_times: np.ndarray,
    onset_strengths: np.ndarray,
    first_sound_sec: float,
    librosa_bpm: float,
    *,
    y_perc: np.ndarray | None = None,
    sr: int = 22050,
    hop_length: int = 512,
    duration_sec: float = 0.0,
    bpm_override: float | None = None,
    tempo_mode: str = "auto",
) -> dict[str, Any]:
    """強オンセットのグリッド一致率スキャンで定数BPMと先頭拍オフセットを推定する（倍テン自動判定対応）。"""
    strong = onset_times[onset_strengths >= 0.25]
    if len(strong) < 20:
        fallback_bpm = float(bpm_override) if bpm_override else librosa_bpm
        return {
            "bpm": round(fallback_bpm, 3),
            "offset_ms": int(round(first_sound_sec * 1000)),
            "grid_hit_pct": 0.0,
            "method": "manual_override" if bpm_override else "librosa_fallback",
            "tempo_scaled": False,
        }

    tol_sec = 0.045
    if bpm_override is not None and bpm_override > 0:
        best_bpm = round(float(bpm_override), 3)
        spb = 60.0 / best_bpm
        half = spb / 2.0
        p = strong % spb
        hist, edges = np.histogram(p, bins=40, range=(0.0, spb))
        best_phase = float(edges[int(np.argmax(hist))])
        err = np.abs(((strong - best_phase + half / 2.0) % half) - half / 2.0)
        best_hit = float(np.mean(err < tol_sec))
        method = "manual_override"
        tempo_scaled = False
    else:
        coarse_candidates: list[tuple[float, float]] = []
        for bpm in np.arange(65.0, 155.1, 0.5):
            spb = 60.0 / bpm
            half = spb / 2.0
            p = strong % half
            hist, _ = np.histogram(p, bins=24, range=(0.0, half))
            score = float(np.max(hist)) / len(strong) - (1.0 / 24.0)
            coarse_candidates.append((score, float(bpm)))
        coarse_candidates.sort(reverse=True)

        top_seeds = [bpm for _, bpm in coarse_candidates[:8]]
        best_score = -1.0
        best_hit = 0.0
        best_bpm = librosa_bpm
        best_phase = 0.0
        checked: set[float] = set()
        for seed in top_seeds:
            for bpm in np.arange(max(65.0, seed - 0.6), min(155.0, seed + 0.65), 0.05):
                rbpm = round(float(bpm), 2)
                if rbpm in checked:
                    continue
                checked.add(rbpm)
                spb = 60.0 / rbpm
                half = spb / 2.0
                p = strong % spb
                hist, edges = np.histogram(p, bins=40, range=(0.0, spb))
                ph = float(edges[int(np.argmax(hist))])
                err = np.abs(((strong - ph + half / 2.0) % half) - half / 2.0)
                hit = float(np.mean(err < tol_sec))
                expected = min(1.0, (2.0 * tol_sec) / half)
                excess = hit - expected
                if excess > best_score:
                    best_score = excess
                    best_hit = hit
                    best_bpm = rbpm
                    best_phase = ph

        method = "onset_grid_scan"
        tempo_scaled = False

        # 倍テン（130〜210 BPM）自動判定：高速ロック・アニソン・アップテンポ曲の半減誤検出を解消
        if tempo_mode == "double" and best_bpm <= 115.0:
            best_bpm = round(best_bpm * 2.0, 3)
            tempo_scaled = True
            method = "onset_grid_scan_double_forced"
        elif tempo_mode == "half" and best_bpm >= 120.0:
            best_bpm = round(best_bpm / 2.0, 3)
            tempo_scaled = True
            method = "onset_grid_scan_half_forced"
        elif tempo_mode == "auto" and best_bpm <= 105.0:
            dbl_bpm = best_bpm * 2.0
            spb_base = 60.0 / best_bpm
            # 1) base_bpm の表拍(0.0) vs 裏拍(0.5) の強オンセット比率
            rel_phase = ((strong - best_phase) / spb_base) % 1.0
            c_on = int(np.sum((rel_phase < 0.14) | (rel_phase > 0.86)))
            c_half = int(np.sum(np.abs(rel_phase - 0.5) < 0.14))
            off8_balance = min(c_on, c_half) / max(1, max(c_on, c_half))
            eff_dur = max(10.0, duration_sec if duration_sec > 0 else float(strong[-1] - strong[0]))
            strong_ops = len(strong) / eff_dur

            # 2) パーカッシブ成分のテンポグラム優勢度（base_bpm vs 2*base_bpm）とドラム発音密度
            tg_ratio = 0.0
            perc_ops = strong_ops
            if y_perc is not None and len(y_perc) > sr * 5:
                oenv_p = librosa.onset.onset_strength(y=y_perc, sr=sr, hop_length=hop_length)
                tg = librosa.feature.tempogram(onset_envelope=oenv_p, sr=sr, hop_length=hop_length)
                tg_bpms = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=hop_length)
                tg_mean = np.mean(tg, axis=1)
                m_base = (tg_bpms >= best_bpm * 0.94) & (tg_bpms <= best_bpm * 1.06)
                m_dbl = (tg_bpms >= dbl_bpm * 0.94) & (tg_bpms <= dbl_bpm * 1.06)
                v_base = float(np.max(tg_mean[m_base])) if np.any(m_base) else 1e-6
                v_dbl = float(np.max(tg_mean[m_dbl])) if np.any(m_dbl) else 0.0
                tg_ratio = v_dbl / max(v_base, 1e-6)
                p_frames = librosa.onset.onset_detect(
                    onset_envelope=oenv_p, sr=sr, hop_length=hop_length, backtrack=False
                )
                perc_ops = len(p_frames) / eff_dur

            if (tg_ratio >= 0.94 and off8_balance >= 0.58 and perc_ops >= 2.8) or (
                tg_ratio >= 1.06 and off8_balance >= 0.45 and perc_ops >= 2.4
            ):
                best_bpm = round(dbl_bpm, 3)
                tempo_scaled = True
                method = "onset_grid_scan_double_auto"

        if tempo_scaled:
            spb = 60.0 / best_bpm
            half = spb / 2.0
            p = strong % spb
            hist, edges = np.histogram(p, bins=40, range=(0.0, spb))
            best_phase = float(edges[int(np.argmax(hist))])
            err = np.abs(((strong - best_phase + half / 2.0) % half) - half / 2.0)
            best_hit = float(np.mean(err < tol_sec))

    spb = 60.0 / best_bpm
    strong_tight = onset_times[onset_strengths >= 0.35]
    if len(strong_tight) < 10:
        strong_tight = strong
    best_ph = best_phase
    best_cnt = -1
    for ph in np.arange(best_phase - 0.06, best_phase + 0.061, 0.001):
        err = np.abs(((strong_tight - ph + spb / 4.0) % (spb / 2.0)) - spb / 4.0)
        cnt = int(np.sum(err < 0.030))
        if cnt > best_cnt:
            best_cnt = cnt
            best_ph = float(ph)

    # 最初の有音(強オンセット)に最も近い半拍(spb/2)グリッド点へスナップし、無音区間への半拍早ズレを防ぐ
    half_spb = spb / 2.0
    first_strong = [float(t) for t in strong_tight if float(t) >= max(0.0, first_sound_sec - 0.08)]
    anchor_sec = first_strong[0] if (first_strong and abs(first_strong[0] - first_sound_sec) <= spb) else first_sound_sec
    k0 = round((anchor_sec - best_ph) / half_spb)
    offset_sec = best_ph + k0 * half_spb
    while offset_sec < 0.0:
        offset_sec += half_spb

    return {
        "bpm": round(best_bpm, 3),
        "offset_ms": int(round(offset_sec * 1000)),
        "grid_hit_pct": round(best_hit * 100.0, 1),
        "method": method,
        "tempo_scaled": tempo_scaled,
    }


def _refine_offset_to_physical_attack(
    y_src: np.ndarray,
    sr: int,
    bpm: float,
    offset_sec: float,
    *,
    source_name: str = "drums",
) -> dict[str, Any]:
    """高時間分解能（hop=128 検出 + hop=64 ≈ 2.9ms RMS 25% 立ち上がり）で物理アタック位相を計測し、
    onset_detect(backtrack=False) 由来の +25〜+40ms 系統遅延をミリ秒精度でゼロ校正する (v18)。
    """
    spb = 60.0 / max(40.0, float(bpm))
    half = spb / 2.0
    if y_src.size < 4096 or float(np.max(np.abs(y_src))) < 1e-4:
        return {
            "offset_sec": offset_sec,
            "refinement_ms": 0.0,
            "iqr_ms": 0.0,
            "sample_count": 0,
            "source": f"{source_name}_skipped_silent",
        }

    hop_det = 128  # ~5.8ms @ 22050Hz
    hop_rms = 64   # ~2.9ms @ 22050Hz
    y_f = y_src.astype(np.float32)
    oenv = librosa.onset.onset_strength(y=y_f, sr=sr, hop_length=hop_det)
    pks = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop_det, backtrack=False)
    if len(pks) < 12:
        return {
            "offset_sec": offset_sec,
            "refinement_ms": 0.0,
            "iqr_ms": 0.0,
            "sample_count": int(len(pks)),
            "source": f"{source_name}_skipped_few",
        }

    rms_hi = librosa.feature.rms(y=y_f, frame_length=256, hop_length=hop_rms)[0]
    rms_ref = max(float(np.percentile(rms_hi, 95)), 1e-5)
    vals = oenv[pks]
    thr_o = float(np.percentile(vals, 45))
    t_attacks: list[float] = []
    for pk in pks:
        if float(oenv[pk]) < thr_o:
            continue
        c64 = int(pk) * 2
        lo = max(0, c64 - 16)  # -46ms
        hi = min(len(rms_hi), c64 + 6)
        seg = rms_hi[lo:hi]
        if len(seg) < 4:
            continue
        pk_r = int(np.argmax(seg))
        v_pk = float(seg[pk_r])
        if v_pk < rms_ref * 0.10:
            continue
        v_min = float(np.min(seg[: pk_r + 1]))
        # v20: 人間の知覚アタック中心（RMS 50% 到達点＝立ち上がり始めとピークの中央）へ校正！
        lvl50 = v_min + 0.50 * (v_pk - v_min)
        ar = pk_r
        while ar > 0 and float(seg[ar - 1]) >= lvl50:
            ar -= 1
        t_attacks.append((lo + ar) * hop_rms / float(sr))

    if len(t_attacks) < 16:
        return {
            "offset_sec": offset_sec,
            "refinement_ms": 0.0,
            "iqr_ms": 0.0,
            "sample_count": len(t_attacks),
            "source": f"{source_name}_skipped_weak",
        }

    att_arr = np.asarray(t_attacks, dtype=np.float64)
    # 符号付き位相残差: 負 = 実音が現行グリッドより早い（＝offset_sec を前倒しすべき）
    phase = ((att_arr - offset_sec + half / 2.0) % half) - half / 2.0
    iqr_s = float(np.percentile(phase, 75) - np.percentile(phase, 25))
    if iqr_s > spb * 0.28:
        return {
            "offset_sec": offset_sec,
            "refinement_ms": 0.0,
            "iqr_ms": round(iqr_s * 1000.0, 1),
            "sample_count": len(t_attacks),
            "source": f"{source_name}_skipped_noisy",
        }

    med_phase_s = float(np.median(phase))
    # 表裏反転を防ぐ安全クランプ (-60ms 〜 +30ms)
    delta_s = float(np.clip(med_phase_s, -0.060, 0.030))
    new_offset_sec = offset_sec + delta_s
    while new_offset_sec < 0.0:
        new_offset_sec += half
    return {
        "offset_sec": new_offset_sec,
        "refinement_ms": round(delta_s * 1000.0, 1),
        "iqr_ms": round(iqr_s * 1000.0, 1),
        "sample_count": len(t_attacks),
        "source": source_name,
    }


def analyze_audio(
    audio_path: Path,
    output_path: Path | None = None,
    sr: int = 22050,
    *,
    bpm_override: float | None = None,
    tempo_mode: str = "auto",
    use_stems: bool = True,
    stem_model: str = "htdemucs_6s",
    stem_device: str = "auto",
    use_stem_cache: bool = True,
) -> dict[str, Any]:
    """BPM・オフセットに加え、6ステム音源分離(htdemucs_6s)・パート別主役度(Saliency)・HPSS・拍単位表現を抽出する。"""
    if not audio_path.is_file():
        raise FileNotFoundError(f"音源ファイルが見つかりません: {audio_path}")

    y, sample_rate = librosa.load(str(audio_path), sr=sr, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sample_rate))
    hop_length = 512

    # 1. HPSS (ハーモニック=ボーカル/メロディ/コード と パーカッシブ=ドラム/打撃 に分離)
    y_harm, y_perc = librosa.effects.hpss(y, margin=2.0)

    # テンポ・ビート・オンセット
    tempo_raw, beat_frames = librosa.beat.beat_track(y=y_perc, sr=sample_rate, hop_length=hop_length)
    librosa_bpm = float(np.atleast_1d(tempo_raw)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=hop_length)

    onset_env = librosa.onset.onset_strength(y=y, sr=sample_rate, hop_length=hop_length)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sample_rate, hop_length=hop_length, backtrack=False
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sample_rate, hop_length=hop_length)
    onset_strengths = _normalize(onset_env[onset_frames] if len(onset_frames) else np.array([]))

    # パーカッシブ専用オンセット（ドラム発音）
    perc_env = librosa.onset.onset_strength(y=y_perc, sr=sample_rate, hop_length=hop_length)
    perc_env_n = _normalize(perc_env)

    # STFT (全体 / ハーモニック / パーカッシブ)
    stft_all = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length))
    stft_harm = np.abs(librosa.stft(y_harm, n_fft=2048, hop_length=hop_length))
    stft_perc = np.abs(librosa.stft(y_perc, n_fft=2048, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)
    frame_times = librosa.frames_to_time(np.arange(stft_all.shape[1]), sr=sample_rate, hop_length=hop_length)

    low_mask = (freqs >= 20) & (freqs < 250)
    bass_mask = (freqs >= 45) & (freqs < 230)
    kick_mask = (freqs >= 35) & (freqs < 160)
    mid_mask = (freqs >= 250) & (freqs < 2500)
    vocal_mask = (freqs >= 300) & (freqs < 3200)
    snare_mask = (freqs >= 1200) & (freqs < 6500)
    high_mask = freqs >= 2500

    rms = librosa.feature.rms(S=stft_all, frame_length=2048, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(S=stft_harm, frame_length=2048, hop_length=hop_length)[0]
    rms_perc = librosa.feature.rms(S=stft_perc, frame_length=2048, hop_length=hop_length)[0]
    chroma_harm = librosa.feature.chroma_stft(S=stft_harm**2, sr=sample_rate)
    mel_all = librosa.feature.melspectrogram(S=stft_all**2, sr=sample_rate, n_mels=24)
    mel_log = np.log1p(10.0 * mel_all / (float(np.max(mel_all)) + 1e-12))

    # 最初の有音位置と終端有音位置
    sound_thresh = max(0.01, float(np.max(rms)) * 0.03)
    sound_idx = np.where(rms > sound_thresh)[0]
    first_sound_sec = float(frame_times[sound_idx[0]]) if len(sound_idx) else 0.0
    last_sound_sec = float(frame_times[sound_idx[-1]]) if len(sound_idx) else duration

    grid_est = _estimate_grid_bpm_and_offset(
        onset_times,
        onset_strengths,
        first_sound_sec,
        librosa_bpm,
        y_perc=y_perc,
        sr=sample_rate,
        hop_length=hop_length,
        duration_sec=max(1.0, last_sound_sec - first_sound_sec),
        bpm_override=bpm_override,
        tempo_mode=tempo_mode,
    )
    bpm = float(grid_est["bpm"])
    offset_ms = int(grid_est["offset_ms"])
    offset_sec = offset_ms / 1000.0
    spb = 60.0 / bpm

    # 1b. v18: 6ステム分離を先に実行し、分離ドラム（または y_perc）の高分解能物理アタック立ち上がりへ
    #          offset_ms をミリ秒精度で事前校正（全タイムライン・ボーカル・楽器スロットを 0.0ms 基準で統一！）
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import stem_saliency as stem_mod

    stem_sep_info: dict[str, Any] = {"available": False, "model": stem_model, "cached": False, "device": "none", "error": None}
    if use_stems and stem_model and stem_model.lower() != "none":
        stem_sep_info = stem_mod.separate_audio_stems(
            audio_path,
            model_name=stem_model,
            device=stem_device,
            target_sr=int(sample_rate),
            use_cache=use_stem_cache,
        )

    if stem_sep_info.get("available"):
        st_dict = stem_sep_info["stems"]
        y_drm_ref = st_dict.get("drums", np.zeros(0, dtype=np.float32))
        if y_drm_ref.size >= 4096 and float(np.percentile(np.abs(y_drm_ref), 99)) >= 0.02:
            y_att_src, att_src_name = y_drm_ref, "demucs_drums"
        else:
            y_att_src, att_src_name = y_perc, "hpss_perc"
    else:
        y_att_src, att_src_name = y_perc, "hpss_perc"

    offset_refine_info = _refine_offset_to_physical_attack(
        y_att_src, int(sample_rate), bpm, offset_sec, source_name=att_src_name
    )
    offset_sec = float(offset_refine_info["offset_sec"])
    offset_ms = int(round(offset_sec * 1000.0))

    # 高分解能 (hop=128) ミックス立ち上がりオンセット（校正後 offset_sec との整合用）
    hop_hi = 128
    oenv_hi = librosa.onset.onset_strength(y=y, sr=sample_rate, hop_length=hop_hi)
    of_hi = librosa.onset.onset_detect(onset_envelope=oenv_hi, sr=sample_rate, hop_length=hop_hi, backtrack=False)
    of_hi_bt = librosa.onset.onset_backtrack(of_hi, oenv_hi) if len(of_hi) else of_hi
    # backtrack 起点とピークの中間寄りが物理アタック立ち上がり 25-30% に一致
    of_hi_att = np.round(0.45 * of_hi_bt + 0.55 * of_hi).astype(int) if len(of_hi) else of_hi
    onset_times_hi = librosa.frames_to_time(of_hi_att, sr=sample_rate, hop_length=hop_hi)
    onset_strengths_hi = _normalize(oenv_hi[of_hi] if len(of_hi) else np.array([]))

    # 正規化エネルギー系列
    rms_n = _normalize(rms)
    harm_n = _normalize(rms_harm)
    perc_n = _normalize(rms_perc)
    low_n = _normalize(np.mean(stft_all[low_mask], axis=0))
    bass_n = _normalize(np.mean(stft_harm[bass_mask], axis=0))
    mid_n = _normalize(np.mean(stft_all[mid_mask], axis=0))
    vocal_n = _normalize(np.mean(stft_harm[vocal_mask], axis=0))
    high_n = _normalize(np.mean(stft_all[high_mask], axis=0))
    kick_n = _normalize(np.mean(stft_perc[kick_mask], axis=0))
    snare_n = _normalize(np.mean(stft_perc[snare_mask], axis=0))
    brightness_raw = np.sum(stft_all[high_mask], axis=0) / (np.sum(stft_all, axis=0) + 1e-9)
    brightness_n = _normalize(brightness_raw)

    # メロディの高さ輪郭（ハーモニック成分のスペクトル重心: ボーカル/ギターの上下を反映）
    centroid = librosa.feature.spectral_centroid(S=stft_harm, sr=sample_rate)[0]
    # 無音区間での極端値を避けて 5〜95 パーセンタイルで [-1.0, +1.0] へ正規化
    active_c = centroid[rms > sound_thresh] if np.any(rms > sound_thresh) else centroid
    c_lo = float(np.percentile(active_c, 10))
    c_hi = float(np.percentile(active_c, 90))
    melody_height = np.clip(2.0 * (centroid - c_lo) / max(1.0, c_hi - c_lo) - 1.0, -1.0, 1.0)

    # 1秒単位エネルギー推移（後方互換維持）
    energy_curve: list[dict[str, float]] = []
    t = 0.0
    while t < duration:
        mask = (frame_times >= t) & (frame_times < t + 1.0)
        if np.any(mask):
            energy_curve.append(
                {
                    "t": round(t, 2),
                    "energy": round(float(np.mean(rms_n[mask])), 3),
                    "low": round(float(np.mean(low_n[mask])), 3),
                    "mid": round(float(np.mean(mid_n[mask])), 3),
                    "high": round(float(np.mean(high_n[mask])), 3),
                    "harmonic": round(float(np.mean(harm_n[mask])), 3),
                    "percussive": round(float(np.mean(perc_n[mask])), 3),
                }
            )
        t += 1.0

    # 2. サブビート(16分)単位の帯域別スペクトルフラックス（サビの爆音下でもドラム/メロディ発音を鮮明分離）
    def _band_local_flux(y_sig: np.ndarray, fmin: float, fmax: float, bands: list[tuple[float, float]]) -> list[np.ndarray]:
        S = librosa.feature.melspectrogram(
            y=y_sig, sr=sample_rate, n_fft=2048, hop_length=hop_length, n_mels=64, fmin=fmin, fmax=fmax
        )
        S_max = float(np.max(S)) + 1e-12
        # 線形寄りの対数圧縮で「静かなイントロの微弱ノイズ過大評価」を防ぎつつ高音圧サビの立ち上がりも維持
        S_comp = np.log1p(25.0 * (S / S_max))
        mf = librosa.mel_frequencies(n_mels=64, fmin=fmin, fmax=fmax)
        out_envs: list[np.ndarray] = []
        for lo_f, hi_f in bands:
            bmask = (mf >= lo_f) & (mf <= hi_f)
            sub_S = S_comp[bmask] if np.any(bmask) else S_comp
            diff = np.maximum(0.0, np.diff(sub_S, axis=1, prepend=sub_S[:, :1]))
            raw = np.mean(diff, axis=0)
            # 約1.4秒の局所中央値でベースラインを引くことでサビの定常音圧に埋もれない立ち上がりを抽出
            local_base = median_filter(raw, size=45)
            peaked = np.maximum(0.0, raw - local_base * 0.55)
            hi = float(np.percentile(peaked, 98.5))
            out_envs.append(np.clip(peaked / max(hi, 1e-6), 0.0, 1.0))
        return out_envs

    kick_flux, snare_flux, hat_flux = _band_local_flux(
        y_perc, 30.0, 10000.0, [(35.0, 165.0), (380.0, 3400.0), (4000.0, 10000.0)]
    )
    (melody_flux,) = _band_local_flux(y_harm, 120.0, 4800.0, [(120.0, 4800.0)])

    # 3. 拍単位の音楽表現タイムライン (beat_features)
    # オンセットを 1/4拍 (16分) グリッドに高分解能物理アタック基準で厳密マッピング（滲み防止 ±0.11拍）
    subbeat_onset_map: dict[float, float] = {}
    for ot, os_ in zip(onset_times_hi, onset_strengths_hi):
        b_raw = (float(ot) - offset_sec) / spb
        if b_raw < -0.15:
            continue
        b_snap = round(b_raw * 4.0) / 4.0
        if abs(b_raw - b_snap) <= 0.11:
            subbeat_onset_map[b_snap] = max(subbeat_onset_map.get(b_snap, 0.0), float(os_))

    # 曲全体のリズム解像度プロファイル（実音源に32分裏拍が存在するか自動判定）
    sub8_counts = {round(i / 8.0, 3): 0 for i in range(8)}
    for ot, os_ in zip(onset_times_hi, onset_strengths_hi):
        if float(os_) < 0.22 or float(ot) < offset_sec - 0.1:
            continue
        b_raw = (float(ot) - offset_sec) / spb
        s8 = round((b_raw % 1.0) * 8.0) / 8.0
        if s8 >= 1.0:
            s8 = 0.0
        sub8_counts[round(s8, 3)] = sub8_counts.get(round(s8, 3), 0) + 1
    tot_s8 = max(1, sum(sub8_counts.values()))
    off32_cnt = sum(sub8_counts.get(k, 0) for k in (0.125, 0.375, 0.625, 0.875))
    off16_cnt = sum(sub8_counts.get(k, 0) for k in (0.25, 0.75))
    off32_ratio = off32_cnt / tot_s8
    off16_ratio = off16_cnt / tot_s8
    has_32nd_notes = bool(off32_ratio >= 0.08 and bpm <= 115.0)
    rhythm_profile: dict[str, Any] = {
        "recommended_grid": "32nd" if has_32nd_notes else "16th",
        "has_32nd_notes": has_32nd_notes,
        "ratio_32nd_offbeat": round(off32_ratio, 3),
        "ratio_16th_offbeat": round(off16_ratio, 3),
        "groove_style": (
            "16th_syncopated"
            if off16_ratio >= 0.22
            else ("8th_straight" if sub8_counts.get(0.5, 0) / tot_s8 >= 0.22 else "quarter_driven")
        ),
        "sub8_counts": sub8_counts,
    }

    flux_half_w = min(0.052, max(0.028, spb * 0.14))

    def _sample_window_max(arr: np.ndarray, t_center: float, half_w: float = flux_half_w) -> float:
        wm = (frame_times >= t_center - half_w) & (frame_times <= t_center + half_w)
        return float(np.max(arr[wm])) if np.any(wm) else 0.0

    def _sample_window_mean(arr: np.ndarray, t_center: float, half_w: float = 0.075) -> float:
        wm = (frame_times >= t_center - half_w) & (frame_times <= t_center + half_w)
        return float(np.mean(arr[wm])) if np.any(wm) else 0.0

    total_beats = max(0, int((last_sound_sec - offset_sec) / spb) + 1)

    # 2b. v14〜v18: 6ステム音源分離済み波形からパート別高分解能発音・持続・音程・主役度(Saliency)解析
    stem_sal_res: dict[str, Any] | None = None
    if use_stems and stem_model and stem_model.lower() != "none":
        if stem_sep_info.get("available"):
            stem_sal_res = stem_mod.analyze_stems_saliency(
                stem_sep_info["stems"],
                y_mix=y,
                sr=int(sample_rate),
                hop_length=hop_length,
                frame_times=frame_times,
                bpm=bpm,
                offset_sec=offset_sec,
                total_beats=total_beats,
                model_name=stem_model,
            )
            stem_sal_res["stem_analysis"]["device"] = stem_sep_info.get("device", "cpu")
            stem_sal_res["stem_analysis"]["cached"] = bool(stem_sep_info.get("cached", False))
            stem_sal_res["stem_analysis"]["raw_sources"] = list(stem_sep_info.get("sources") or [])
        else:
            err_msg = stem_sep_info.get("error") or "unknown"
            print(f"[warn] 6ステム音源分離をスキップし HPSS フォールバックで継続します: {err_msg}", file=sys.stderr)

    s_slots = stem_sal_res["slot_arrays"] if stem_sal_res is not None else None
    s_frames = stem_sal_res["frame_arrays"] if stem_sal_res is not None else None

    beat_features: list[dict[str, Any]] = []
    for b in range(total_beats):
        bt0 = offset_sec + b * spb
        bt1 = bt0 + spb
        m = (frame_times >= bt0) & (frame_times < bt1)
        if not np.any(m):
            continue
        e_val = float(np.mean(rms_n[m]))
        h_val = float(np.mean(harm_n[m]))
        p_val = float(np.mean(perc_n[m]))
        b_val = float(np.mean(bass_n[m]))
        v_val = float(np.mean(vocal_n[m]))
        br_val = float(np.mean(brightness_n[m]))
        k_val = float(np.max(kick_n[m]))
        s_val = float(np.max(snare_n[m]))
        mh_val = float(np.mean(melody_height[m]))
        g_val = 0.0
        l_val = 0.0
        voc_vad_val = 0.0

        # 6ステム分離が利用可能な場合は純粋ステムからボーカル/ベース/ギター/リード/ドラムを高精度精錬
        if s_frames is not None:
            v_stem = float(np.mean(s_frames["voc_lvl"][m]))
            b_stem = float(np.mean(s_frames["bas_lvl"][m]))
            k_stem = float(np.max(s_frames["kick_rms"][m]))
            s_stem = float(np.max(s_frames["snare_rms"][m]))
            d_stem = float(np.mean(s_frames["drm_lvl"][m]))
            g_val = float(np.mean(s_frames["gtr_lvl"][m]))
            l_val = float(np.mean(s_frames["lead_lvl"][m]))
            voc_vad_val = float(np.mean(s_frames["voc_vad"][m]))
            v_val = float(np.clip(0.84 * v_stem + 0.16 * v_val, 0.0, 1.0))
            b_val = float(np.clip(0.84 * b_stem + 0.16 * b_val, 0.0, 1.0))
            k_val = float(np.clip(0.85 * k_stem + 0.15 * k_val, 0.0, 1.0))
            s_val = float(np.clip(0.85 * s_stem + 0.15 * s_val, 0.0, 1.0))
            p_val = float(np.clip(0.75 * d_stem + 0.25 * p_val, 0.0, 1.0))
            if voc_vad_val >= 0.18:
                mh_val = float(np.mean(s_frames["voc_pitch"][m]))
            elif max(g_val, l_val) >= 0.20:
                mh_val = float(0.70 * np.mean(s_frames["lead_pitch"][m]) + 0.30 * mh_val)

        # サステイン指標：ハーモニック成分または純粋ボーカル・上モノが安定持続する拍（レール好適）
        h_std = float(np.std(harm_n[m]))
        sustain = float(np.clip(h_val * (1.0 - min(1.0, h_std * 2.5)) * (1.0 - 0.35 * p_val), 0.0, 1.0))
        if s_frames is not None:
            v_std = float(np.std(s_frames["voc_vad"][m]))
            voc_sus_frame = float(np.clip(voc_vad_val * (1.0 - min(1.0, v_std * 2.2)), 0.0, 1.0))
            sustain = float(np.clip(max(sustain, 0.64 * voc_sus_frame, 0.48 * max(g_val, l_val)), 0.0, 1.0))

        # この拍の 16分 4スロット (0.0, 0.25, 0.5, 0.75) の実ドラム(kick/snare/hat)＋パート別発音＆主役度
        sub_events: list[dict[str, Any]] = []
        subs: list[dict[str, float]] = []
        perc_hits_in_beat = 0
        perc_flux_sum = 0.0
        beat_dom_votes: dict[str, float] = {}
        beat_max_sal = 0.0
        for s_k, sub in enumerate((0.0, 0.25, 0.5, 0.75)):
            ts = bt0 + sub * spb
            kf = _sample_window_max(kick_flux, ts)
            sf = _sample_window_max(snare_flux, ts)
            hf = _sample_window_max(hat_flux, ts)
            mf_v = _sample_window_max(melody_flux, ts)
            mh_s = _sample_window_mean(melody_height, ts)

            voc_a = 0.0
            voc_loud_v = 0.0
            voc_int_v = 0.0
            voc_snd_v = False
            voc_str_v = False
            drm_a = max(kf, sf)
            bas_a = 0.0
            gtr_a = 0.0
            lead_a = 0.0
            dom_st = "drums"
            sal_v = 0.0
            sus_b = 0.0
            is_uni = False

            si = b * 4 + s_k
            has_real_atk = False
            if s_slots is not None and si < len(s_slots["salience"]):
                # v18: 滲みゼロ高分解能離散アタック（HPSS の広い滲み窓を混ぜない！）
                kf = float(s_slots["kick"][si])
                sf = float(s_slots["snare"][si])
                hf = float(s_slots["hat"][si])
                voc_a = float(s_slots["atk"]["vocals"][si])
                voc_loud_v = float(s_slots["voc_loud"][si]) if "voc_loud" in s_slots else float(s_slots["lvl"]["vocals"][si])
                voc_int_v = float(s_slots["voc_intensity"][si]) if "voc_intensity" in s_slots else voc_a
                voc_snd_v = bool(s_slots["voc_sounding"][si]) if "voc_sounding" in s_slots else (float(s_slots["voc_vad"][si]) >= 0.18)
                voc_str_v = bool(s_slots["voc_strong"][si]) if "voc_strong" in s_slots else (voc_a >= 0.72)
                drm_a = float(s_slots["atk"]["drums"][si])
                bas_a = float(s_slots["atk"]["bass"][si])
                gtr_a = float(s_slots["atk"]["guitar"][si])
                lead_a = float(s_slots["atk"]["lead"][si])
                dom_st = str(s_slots["dominant_stem"][si])
                sal_v = float(s_slots["salience"][si])
                sus_b = float(s_slots["sustain_beats"][si])
                is_uni = bool(s_slots["is_unison"][si])
                has_real_atk = bool(s_slots["has_real_attack"][si]) if "has_real_attack" in s_slots else (max(voc_a, drm_a, bas_a, gtr_a, lead_a) >= 0.22)
                # 純粋ステムのメロディ発音＝ボーカル優先＋ギター/リード統合（滲みゼロ）
                mf_v = float(np.clip(max(voc_a, 0.90 * gtr_a, 0.88 * lead_a), 0.0, 1.0))
                if voc_snd_v or dom_st in ("vocals", "guitar", "lead", "bass", "unison"):
                    mh_s = float(s_slots["pitch"][si])

            key = round((b + sub) * 4.0) / 4.0
            global_on = subbeat_onset_map.get(key, 0.0)
            # 総合発音強度：全体オンセット・純粋ドラム・純粋ボーカル/ギター/ベース・主役顕著性を統合
            combined_str = max(global_on, kf * 0.92, sf * 0.92, mf_v * 0.88, bas_a * 0.82, sal_v * 0.90)
            if s_slots is None:
                has_real_atk = bool(combined_str >= 0.28)
            # 静音時の微小ノイズはエネルギーで減衰
            if e_val < 0.14:
                combined_str *= e_val / 0.14
            perc_peak = max(kf, sf)
            if perc_peak >= 0.26:
                perc_hits_in_beat += 1
            perc_flux_sum += perc_peak

            se_obj: dict[str, Any] = {
                "sub": sub,
                "kick": round(kf, 3),
                "snare": round(sf, 3),
                "hat": round(hf, 3),
                "melody": round(mf_v, 3),
                "pitch": round(mh_s, 3),
                "str": round(combined_str, 3),
                "has_real_attack": has_real_atk,
            }
            if s_slots is not None:
                se_obj.update(
                    {
                        "vocal": round(voc_a, 3),
                        "vocal_loudness": round(voc_loud_v, 3),
                        "vocal_intensity": round(voc_int_v, 3),
                        "vocal_sounding": voc_snd_v,
                        "vocal_is_strong": voc_str_v,
                        "drums": round(drm_a, 3),
                        "bass": round(bas_a, 3),
                        "guitar": round(gtr_a, 3),
                        "lead": round(lead_a, 3),
                        "dominant_stem": dom_st,
                        "salience": round(sal_v, 3),
                        "sustain_beats": round(sus_b, 3),
                        "is_unison": is_uni,
                    }
                )
                beat_dom_votes[dom_st] = beat_dom_votes.get(dom_st, 0.0) + max(0.05, sal_v)
                beat_max_sal = max(beat_max_sal, sal_v)

            sub_events.append(se_obj)
            if combined_str >= 0.20:
                subs.append({"sub": sub, "str": round(combined_str, 3)})

        # ドラムフィル度：1拍内にパーカッシブ発音が3〜4スロット密集し、かつ平均立ち上がりが鋭い拍
        fill_score = float(np.clip((perc_flux_sum / 4.0) * (0.45 + 0.22 * perc_hits_in_beat), 0.0, 1.0))
        if e_val < 0.25:
            fill_score *= 0.3
        drum_active = float(np.clip(0.55 * p_val + 0.45 * max(max(se["kick"] for se in sub_events), max(se["snare"] for se in sub_events)), 0.0, 1.0))

        bf_entry: dict[str, Any] = {
            "beat": b,
            "t": round(bt0, 3),
            "energy": round(e_val, 3),
            "harmonic": round(h_val, 3),
            "percussive": round(p_val, 3),
            "bass": round(b_val, 3),
            "vocal": round(v_val, 3),
            "brightness": round(br_val, 3),
            "drum_active": round(drum_active, 3),
            "kick": round(k_val, 3),
            "snare": round(s_val, 3),
            "kick_peak": round(max(se["kick"] for se in sub_events), 3),
            "snare_peak": round(max(se["snare"] for se in sub_events), 3),
            "melody_h": round(mh_val, 3),
            "sustain": round(sustain, 3),
            "fill_score": round(fill_score, 3),
            "is_quiet": e_val < 0.22,
            "is_break": False,
            "tension": 0.0,
            "release": 0.0,
            "onsets": subs,
            "sub_events": sub_events,
        }
        if s_slots is not None:
            bf_entry["guitar"] = round(g_val, 3)
            bf_entry["lead"] = round(l_val, 3)
            bf_entry["vocal_vad"] = round(voc_vad_val, 3)
            bf_entry["dominant_stem"] = max(beat_dom_votes.items(), key=lambda kv: kv[1])[0] if beat_dom_votes else "drums"
            bf_entry["salience"] = round(beat_max_sal, 3)
        beat_features.append(bf_entry)

    # 3. 小節単位の自己類似行列(SSM)・チェッカーボードノベルティによる実楽曲構造セグメンテーション
    n_bars = max(1, total_beats // 4)
    bf_by_beat = {bf["beat"]: bf for bf in beat_features}
    bar_chroma = np.zeros((n_bars, 12), dtype=float)
    bar_mel = np.zeros((n_bars, 24), dtype=float)
    bar_stats = np.zeros((n_bars, 6), dtype=float)  # energy, drum, bass, vocal, bright, sustain

    for bar_i in range(n_bars):
        b0 = bar_i * 4
        b1 = min(total_beats, b0 + 4)
        t0_b = offset_sec + b0 * spb
        t1_b = offset_sec + b1 * spb
        fm = (frame_times >= t0_b) & (frame_times < t1_b)
        if np.any(fm):
            cv = np.mean(chroma_harm[:, fm], axis=1)
            cv_n = cv / (float(np.linalg.norm(cv)) + 1e-9)
            bar_chroma[bar_i] = cv_n
            mv = np.mean(mel_log[:, fm], axis=1)
            mv_n = mv / (float(np.linalg.norm(mv)) + 1e-9)
            bar_mel[bar_i] = mv_n
        chunk = [bf_by_beat[b] for b in range(b0, b1) if b in bf_by_beat]
        if chunk:
            bar_stats[bar_i] = [
                float(np.mean([c["energy"] for c in chunk])),
                float(np.mean([c["drum_active"] for c in chunk])),
                float(np.mean([c["bass"] for c in chunk])),
                float(np.mean([c["vocal"] for c in chunk])),
                float(np.mean([c["brightness"] for c in chunk])),
                float(np.mean([c["sustain"] for c in chunk])),
            ]

    # 自己類似行列（ハーモニック構成 = クロマ 55% ＋ 音色・楽器編成 = メル 45%）
    ssm_chroma = np.clip(bar_chroma @ bar_chroma.T, 0.0, 1.0)
    ssm_mel = np.clip(bar_mel @ bar_mel.T, 0.0, 1.0)
    ssm = 0.55 * ssm_chroma + 0.45 * ssm_mel

    # ガウシアン重み付きチェッカーボードカーネルで構造境界ノベルティを算出
    kern_half = 4 if bpm >= 148.0 else 3
    k_size = 2 * kern_half
    gx = np.linspace(-1.0, 1.0, k_size)
    g2d = np.exp(-2.0 * (gx[:, None] ** 2 + gx[None, :] ** 2))
    checker = np.ones((k_size, k_size), dtype=float)
    checker[:kern_half, kern_half:] = -1.0
    checker[kern_half:, :kern_half] = -1.0
    kernel = checker * g2d
    kernel /= float(np.sum(np.abs(kernel))) + 1e-9

    bar_novelty = np.zeros(n_bars, dtype=float)
    ssm_pad = np.pad(ssm, kern_half, mode="edge")
    for i in range(n_bars):
        patch = ssm_pad[i : i + k_size, i : i + k_size]
        val = float(np.sum(patch * kernel))
        # さらに直前2小節 vs 直後2小節のエネルギー・ドラム編成の急変を加味
        pre_s = bar_stats[max(0, i - 2) : max(1, i)]
        post_s = bar_stats[i : min(n_bars, i + 2)]
        stat_jump = float(np.linalg.norm(np.mean(post_s, axis=0) - np.mean(pre_s, axis=0))) if (len(pre_s) and len(post_s)) else 0.0
        bar_novelty[i] = max(0.0, val) * 1.4 + stat_jump * 0.55
    bar_novelty = _normalize(bar_novelty, pct_hi=99.0)

    # 楽曲の実際の小節境界を選出（4小節グリッドに穏やかな優先度を置きつつ、変則フレーズ/ブレイクも許容）
    min_sec_bars = 4
    pref_sec_bars = 8 if bpm >= 148.0 else 4
    max_sec_bars = 16 if bpm >= 148.0 else 8
    boundaries: list[int] = [0]
    cur = 0
    while cur + min_sec_bars < n_bars:
        lo = cur + min_sec_bars
        hi = min(n_bars, cur + max_sec_bars)
        if n_bars - cur <= max_sec_bars and (n_bars - cur) <= pref_sec_bars + 2:
            break
        best_bar = min(n_bars - min_sec_bars, cur + pref_sec_bars)
        best_sc = -1e9
        for cand in range(lo, min(hi + 1, n_bars - min_sec_bars + 1)):
            nov = float(bar_novelty[cand])
            # 音楽的な 4小節 / 8小節 フレーズ整合バイアス（ただし強いノベルティ境界なら 6/10/12 小節も選ぶ！）
            grid_bonus = 0.22 if (cand - cur) % 4 == 0 else (0.08 if (cand - cur) % 2 == 0 else -0.15)
            len_pen = -0.025 * abs((cand - cur) - pref_sec_bars)
            sc_cand = nov + grid_bonus + len_pen
            if sc_cand > best_sc:
                best_sc = sc_cand
                best_bar = cand
        if best_bar <= cur or n_bars - best_bar < min_sec_bars:
            break
        boundaries.append(best_bar)
        cur = best_bar
    if boundaries[-1] < n_bars:
        boundaries.append(n_bars)

    # 各セクションの音楽統計＋反復度（曲中で何度も繰り返されるサビらしさ）を算出
    raw_secs: list[dict[str, Any]] = []
    sec_chroma_vecs: list[np.ndarray] = []
    for s_idx in range(len(boundaries) - 1):
        bar_s = boundaries[s_idx]
        bar_e = boundaries[s_idx + 1]
        b0 = bar_s * 4
        b1 = min(total_beats, bar_e * 4) if s_idx < len(boundaries) - 2 else total_beats
        chunk = [bf_by_beat[b] for b in range(b0, b1) if b in bf_by_beat]
        if not chunk:
            continue
        avg_e = float(np.mean([c["energy"] for c in chunk]))
        avg_k = float(np.mean([c["kick"] for c in chunk]))
        avg_h = float(np.mean([c["harmonic"] for c in chunk]))
        avg_p = float(np.mean([c["percussive"] for c in chunk]))
        avg_b = float(np.mean([c["bass"] for c in chunk]))
        avg_v = float(np.mean([c["vocal"] for c in chunk]))
        avg_br = float(np.mean([c["brightness"] for c in chunk]))
        avg_dr = float(np.mean([c["drum_active"] for c in chunk]))
        avg_sus = float(np.mean([c["sustain"] for c in chunk]))
        avg_mh = float(np.mean([c["melody_h"] for c in chunk]))
        # セクション内の前半 vs 後半エネルギー勾配（ビルドアップ／クレッシェンド検出）
        mid_i = max(1, len(chunk) // 2)
        e_slope = float(np.mean([c["energy"] for c in chunk[mid_i:]]) - np.mean([c["energy"] for c in chunk[:mid_i]]))
        start_t = offset_sec + b0 * spb
        end_t = min(duration, offset_sec + b1 * spb)
        onset_count = int(np.sum((onset_times >= start_t) & (onset_times < end_t)))
        cv = np.mean(bar_chroma[bar_s:bar_e], axis=0)
        cv = cv / (float(np.linalg.norm(cv)) + 1e-9)
        sec_chroma_vecs.append(cv)
        raw_secs.append(
            {
                "bar_start": bar_s + 1,
                "bar_end": bar_e,
                "bars": bar_e - bar_s,
                "beat_start": b0,
                "beat_end": b1,
                "start_sec": round(start_t, 3),
                "end_sec": round(end_t, 3),
                "energy": round(avg_e, 3),
                "kick": round(avg_k, 3),
                "harmonic": round(avg_h, 3),
                "percussive": round(avg_p, 3),
                "bass": round(avg_b, 3),
                "vocal": round(avg_v, 3),
                "brightness": round(avg_br, 3),
                "drum_active": round(avg_dr, 3),
                "sustain": round(avg_sus, 3),
                "melody_h": round(avg_mh, 3),
                "energy_slope": round(e_slope, 3),
                "onset_count": onset_count,
            }
        )

    # セクション間クロマ反復性（サビは曲中で高類似度で複数回出現する）＋複合サビ度スコア
    n_s = len(raw_secs)
    sec_energies = [rs["energy"] for rs in raw_secs]
    sec_chorus_scores: list[float] = []
    for i, rs in enumerate(raw_secs):
        sims = [float(np.dot(sec_chroma_vecs[i], sec_chroma_vecs[j])) for j in range(n_s) if abs(i - j) >= 2]
        repeat_sim = float(np.max(sims)) if sims else 0.5
        rs["repeat_sim"] = round(repeat_sim, 3)
        c_sc = 0.55 * rs["energy"] + 0.18 * rs["brightness"] + 0.15 * rs["drum_active"] + 0.12 * repeat_sim
        rs["chorus_score"] = round(c_sc, 3)
        sec_chorus_scores.append(c_sc)

    p72_c = float(np.percentile(sec_chorus_scores, 72)) if sec_chorus_scores else 0.65
    p70_e = float(np.percentile(sec_energies, 70)) if sec_energies else 0.65
    p30_e = float(np.percentile(sec_energies, 30)) if sec_energies else 0.35
    e_min = min(sec_energies) if sec_energies else 0.0
    e_max = max(sec_energies) if sec_energies else 1.0

    # サビ候補の代表クロマを取得（落ちサビ判定に使用）
    chorus_idxs = [
        i for i, rs in enumerate(raw_secs)
        if (rs["chorus_score"] >= p72_c or rs["energy"] >= p70_e) and i > 0
    ]
    chorus_proto = (
        np.mean([sec_chroma_vecs[i] for i in chorus_idxs], axis=0)
        if chorus_idxs
        else np.zeros(12, dtype=float)
    )
    if float(np.linalg.norm(chorus_proto)) > 1e-6:
        chorus_proto = chorus_proto / float(np.linalg.norm(chorus_proto))

    sections: list[dict[str, Any]] = []
    for idx, rs in enumerate(raw_secs):
        e = rs["energy"]
        rel_e = float(np.clip((e - e_min) / max(0.08, e_max - e_min), 0.0, 1.0))
        rs["energy_level"] = round(rel_e, 3)
        sim_to_chorus = float(np.dot(sec_chroma_vecs[idx], chorus_proto)) if chorus_idxs else 0.0

        is_last = idx == n_s - 1
        is_near_end = idx >= n_s - 2
        if idx == 0 and (e < p70_e or rs["bars"] <= 8):
            role = "intro"
        elif is_last and (e < p70_e or rs["energy_slope"] < -0.05):
            role = "outro"
        elif is_near_end and e < min(0.50, p30_e * 1.15):
            role = "outro"
        elif (rs["chorus_score"] >= p72_c and e >= p70_e * 0.94) or e >= p70_e:
            role = "chorus"
        elif rs["drum_active"] < 0.36 and e < p70_e * 0.90 and not (s_slots is not None and e >= 0.48 and rs["vocal"] >= 0.48):
            role = "drop_chorus" if (sim_to_chorus >= 0.86 and idx >= n_s // 2) else "break"
        elif idx + 1 < n_s and ((raw_secs[idx + 1]["chorus_score"] >= p72_c or raw_secs[idx + 1]["energy"] >= p70_e)):
            role = "pre_chorus"
        elif rs["vocal"] < 0.42 and rs["brightness"] >= 0.55 and e >= p30_e * 1.15 and idx > 1:
            role = "solo"
        else:
            role = "verse"

        # エネルギー強度とロール確定（ドロップ/ビルドアップは全ロール確定後に2パス目で算出）
        intensity = "high" if rel_e >= 0.68 else ("low" if rel_e <= 0.32 else "mid")
        rs["role"] = role
        rs["intensity"] = intensity
        if role == "outro":
            chunk_es = [float(bf_by_beat[b]["energy"]) for b in range(rs["beat_start"], rs["beat_end"]) if b in bf_by_beat]
            p70_outro = float(np.percentile(chunk_es, 70)) if chunk_es else e
            rs["outro_intensity"] = (
                "high"
                if (e >= max(0.52, p30_e * 1.15) or (p70_outro >= 0.62 and rs["drum_active"] >= 0.45))
                else "low"
            )
        else:
            rs["outro_intensity"] = None
        rs["is_final_chorus"] = False
        sections.append(rs)

    for idx, rs in enumerate(sections):
        role = rs["role"]
        e = rs["energy"]
        rs["starts_with_drop"] = bool(
            idx > 0
            and role in ("chorus", "solo")
            and (e - sections[idx - 1]["energy"] >= 0.06 or sections[idx - 1]["role"] in ("pre_chorus", "break", "drop_chorus"))
        )
        rs["ends_with_buildup"] = bool(
            idx + 1 < len(sections)
            and sections[idx + 1]["role"] == "chorus"
            and role in ("pre_chorus", "verse", "break", "drop_chorus")
        )

    # 最後のサビを is_final_chorus としてマーク
    for rs in reversed(sections):
        if rs["role"] == "chorus":
            rs["is_final_chorus"] = True
            break

    # 3b. v12: セクション間の同一音楽モチーフ自動グルーピング (Aメロ/Bメロ/サビの再現・発展対応付け)
    def _sec_seq_sim(idx_a: int, idx_b: int) -> float:
        sa, sb = sections[idx_a], sections[idx_b]
        ba0, ba1 = int(sa["bar_start"]) - 1, int(sa["bar_end"])
        bb0, bb1 = int(sb["bar_start"]) - 1, int(sb["bar_end"])
        la, lb = max(1, ba1 - ba0), max(1, bb1 - bb0)
        cmp_len = min(8, la, lb)
        ca = bar_chroma[ba0 : ba0 + cmp_len]
        cb = bar_chroma[bb0 : bb0 + cmp_len]
        ma = bar_mel[ba0 : ba0 + cmp_len]
        mb = bar_mel[bb0 : bb0 + cmp_len]
        c_sim = float(np.mean(np.sum(ca * cb, axis=1))) if cmp_len > 0 else 0.0
        m_sim = float(np.mean(np.sum(ma * mb, axis=1))) if cmp_len > 0 else 0.0
        return 0.62 * c_sim + 0.38 * m_sim

    motif_anchors: dict[str, list[tuple[int, str]]] = {}  # role_family -> [(sec_idx, group_id)]
    group_counts: dict[str, int] = {}
    for idx, rs in enumerate(sections):
        role = str(rs["role"])
        fam = "chorus" if role in ("chorus", "drop_chorus") else role
        if fam not in ("verse", "pre_chorus", "chorus") or int(rs["bars"]) < 4:
            gid = f"{fam}_{idx + 1}"
            rs["motif_group"] = gid
            rs["motif_occurrence"] = 1
            rs["motif_anchor_beat"] = int(rs["beat_start"])
            rs["motif_sim_to_anchor"] = 1.0
            rs["motif_variation"] = "unique"
            continue

        cands = motif_anchors.get(fam, [])
        best_gid: str | None = None
        best_anchor_idx = -1
        best_sim = -1.0
        for a_idx, gid in cands:
            # 直前隣接セクション（例：1番サビ前半→直後の1番サビ後半）とは別フレーズとして扱い、
            # 離れた再出現（1番サビ→2番サビ→ラスサビ、1番Aメロ→2番Aメロ）を確実に紐づける！
            if idx - a_idx < 2:
                continue
            sim = _sec_seq_sim(a_idx, idx)
            if sim > best_sim:
                best_sim = sim
                best_gid = gid
                best_anchor_idx = a_idx

        # 同じ主要ロール（chorus/pre_chorus/verse）が離れて再出現し、音楽的類似度が閾値以上なら同一モチーフ群へ統合
        sim_thresh = 0.72 if fam == "chorus" else 0.76
        if best_gid is not None and best_sim >= sim_thresh:
            occ = group_counts[best_gid] + 1
            group_counts[best_gid] = occ
            rs["motif_group"] = best_gid
            rs["motif_occurrence"] = occ
            rs["motif_anchor_beat"] = int(sections[best_anchor_idx]["beat_start"])
            rs["motif_sim_to_anchor"] = round(best_sim, 3)
            if rs.get("is_final_chorus"):
                rs["motif_variation"] = "climax_evolve"
            elif role == "drop_chorus":
                rs["motif_variation"] = "drop_whisper"
            elif fam == "verse":
                rs["motif_variation"] = "repeat_mirror" if (occ % 2 == 0) else "repeat_echo"
            else:
                rs["motif_variation"] = "repeat_echo"
        else:
            gid = f"{fam}_{len(cands) + 1}"
            motif_anchors.setdefault(fam, []).append((idx, gid))
            group_counts[gid] = 1
            rs["motif_group"] = gid
            rs["motif_occurrence"] = 1
            rs["motif_anchor_beat"] = int(rs["beat_start"])
            rs["motif_sim_to_anchor"] = 1.0
            rs["motif_variation"] = "climax_evolve" if rs.get("is_final_chorus") else "theme"

    # 4. 拍単位の「溜め(tension)」「解放(release)」「ブレイク(is_break)」「休符(is_musical_rest)」「持続長(melody_sustain_run)」を計算
    n_bf = len(beat_features)
    bf_e = np.array([bf["energy"] for bf in beat_features], dtype=float)
    bf_dr = np.array([bf["drum_active"] for bf in beat_features], dtype=float)
    bf_br = np.array([bf["brightness"] for bf in beat_features], dtype=float)
    e_med = float(np.median(bf_e)) if n_bf else 0.5
    dr_p25 = float(np.percentile(bf_dr, 25)) if n_bf else 0.3

    # セクション境界による解放点と溜め区間をマップ
    drop_beats: set[int] = {s["beat_start"] for s in sections if s["starts_with_drop"]}
    buildup_ranges: list[tuple[int, int]] = [
        (max(s["beat_start"], s["beat_end"] - (16 if bpm >= 148.0 else 8)), s["beat_end"])
        for s in sections
        if s["ends_with_buildup"]
    ]

    for i, bf in enumerate(beat_features):
        b = bf["beat"]
        # 局所エネルギーの過去4拍平均 vs 未来4拍平均
        pre4 = float(np.mean(bf_e[max(0, i - 4) : max(1, i)])) if i > 0 else bf_e[i]
        post4 = float(np.mean(bf_e[i : min(n_bf, i + 4)]))
        pre2_dr = float(np.mean(bf_dr[max(0, i - 2) : max(1, i)])) if i > 0 else bf_dr[i]
        # ブレイク検出：ドラムが急に抜けて周囲よりエネルギーが落ちた 1〜4 拍のタメ
        is_brk = bool(
            bf["is_quiet"]
            or (bf["drum_active"] < min(0.32, dr_p25 * 0.9) and bf["energy"] < e_med * 0.82)
            or (pre4 - bf["energy"] >= 0.16 and bf["drum_active"] < 0.42)
        )
        # 溜め度(tension)：ビルドアップ終盤の進行率 ＋ 上昇勾配 ＋ ブレイクの緊張 ＋ フィル度
        buildup_prog = 0.0
        for r0, r1 in buildup_ranges:
            if r0 <= b < r1:
                buildup_prog = max(buildup_prog, (b - r0 + 1) / max(1.0, float(r1 - r0)))
        rise_slope = max(0.0, post4 - pre4) * 2.5
        tens = float(np.clip(0.55 * buildup_prog + 0.25 * rise_slope + 0.25 * bf["fill_score"] + (0.20 if is_brk else 0.0), 0.0, 1.0))

        # 解放度(release)：ドロップ頭 または 急激なエネルギー＋ドラム＋明るさジャンプ
        e_jump = max(0.0, bf["energy"] - pre4) * 3.0
        dr_jump = max(0.0, bf["drum_active"] - pre2_dr) * 1.4
        br_jump = max(0.0, bf["brightness"] - float(np.mean(bf_br[max(0, i - 4) : max(1, i)]))) * 1.5 if i > 0 else 0.0
        at_drop = any(0 <= b - db <= (3 if bpm >= 148.0 else 1) for db in drop_beats)
        rel = float(np.clip((0.75 if at_drop else 0.0) + 0.45 * e_jump + 0.25 * dr_jump + 0.20 * br_jump, 0.0, 1.0))

        max_sub_str = max((float(se["str"]) for se in bf["sub_events"]), default=0.0)
        is_rest = bool(
            (bf["energy"] < 0.16 and max_sub_str < 0.28)
            or (is_brk and max_sub_str < 0.24 and bf["vocal"] < 0.22 and bf["sustain"] < 0.28)
        )
        sync_accent = float(
            np.clip(
                0.45 * max_sub_str
                + 0.25 * max(bf["kick_peak"], bf["snare_peak"])
                + 0.18 * max((float(se["melody"]) for se in bf["sub_events"]), default=0.0)
                + 0.12 * rel,
                0.0,
                1.0,
            )
        )

        bf["is_break"] = is_brk
        bf["is_musical_rest"] = is_rest
        bf["sync_accent"] = round(sync_accent, 3)
        bf["tension"] = round(tens, 3)
        bf["release"] = round(rel, 3)
        bar_idx = min(n_bars - 1, b // 4)
        bf["novelty"] = round(float(bar_novelty[bar_idx]), 3)

    # 連続メロディ・ボーカル持続拍長 (melody_sustain_run): ライン(レール)配置の最適根拠
    sus_run = 0
    for bf in reversed(beat_features):
        is_melodic_sus = (not bf["is_musical_rest"]) and (
            bf["sustain"] >= 0.34
            or float(bf.get("vocal_vad", 0.0)) >= 0.24
            or (bf["vocal"] >= 0.36 and bf["harmonic"] >= 0.36)
        )
        sus_run = (sus_run + 1) if is_melodic_sus else 0
        bf["melody_sustain_run"] = sus_run

    # 5. 曲調プロファイル (mood_profile) の自動抽出
    active_bfs = [bf for bf in beat_features if not bf["is_quiet"]] or beat_features
    mean_perc = float(np.mean([bf["percussive"] for bf in active_bfs]))
    mean_harm = float(np.mean([bf["harmonic"] for bf in active_bfs]))
    mean_bright = float(np.mean([bf["brightness"] for bf in active_bfs]))
    mean_vocal = float(np.mean([bf["vocal"] for bf in active_bfs]))
    mean_bass = float(np.mean([bf["bass"] for bf in active_bfs]))
    mean_sustain = float(np.mean([bf["sustain"] for bf in active_bfs]))
    mean_drum = float(np.mean([bf["drum_active"] for bf in active_bfs]))
    e_arr_act = np.array([bf["energy"] for bf in active_bfs], dtype=float)
    dyn_contrast = float(np.percentile(e_arr_act, 92) - np.percentile(e_arr_act, 15)) if len(e_arr_act) else 0.3

    # 4つ打ち度：4拍周期で毎拍頭 (sub=0.0) にキックが均等に乗っている度合い
    kick_on_beat = [bf["sub_events"][0]["kick"] for bf in active_bfs]
    snare_24 = [bf["sub_events"][0]["snare"] for bf in active_bfs if (bf["beat"] % 2 == 1)]
    kick_by_pos = [
        float(np.mean([bf["sub_events"][0]["kick"] for bf in active_bfs if bf["beat"] % 4 == p])) if active_bfs else 0.0
        for p in range(4)
    ]
    four_on_floor_score = float(np.clip(min(kick_by_pos) / max(0.15, max(kick_by_pos)) * float(np.mean(kick_on_beat)) * 2.2, 0.0, 1.0))
    backbeat_rock_score = float(np.clip(float(np.mean(snare_24)) * 1.4 if snare_24 else 0.0, 0.0, 1.0))
    perc_ratio = mean_perc / max(1e-6, mean_perc + mean_harm)
    # 高BPM(倍テン)では元の16分裏拍が8分裏拍(sub=0.5)へ写像されるため、テンポ適応の実効シンコペーション度を使う
    eff_groove_sync = float(
        np.clip(
            off16_ratio if bpm < 148.0 else (0.55 * (sub8_counts.get(0.5, 0) / tot_s8) + 0.45 * off16_ratio),
            0.0,
            1.0,
        )
    )

    # 4大曲調スタイルのソフトスコアを算出（BPM単独ではなく音色・楽器構成・グルーヴの積で判定）
    fast_rock_drive = float(np.clip((bpm - 132.0) / 48.0, 0.0, 1.0)) * float(np.clip((mean_bright - 0.50) / 0.25, 0.0, 1.0))
    w_rock = (
        0.38 * fast_rock_drive
        + 0.26 * float(np.clip((mean_bright - 0.45) / 0.35, 0.0, 1.0))
        + 0.22 * float(np.clip((perc_ratio - 0.30) / 0.25, 0.0, 1.0))
        + 0.14 * backbeat_rock_score
        - 0.16 * float(np.clip((mean_vocal - 0.42) / 0.20, 0.0, 1.0))
    )
    w_groove = (
        0.28 * float(np.clip(mean_vocal / 0.52, 0.0, 1.0))
        + 0.26 * float(np.clip(mean_bass / 0.65, 0.0, 1.0))
        + 0.22 * float(np.clip(eff_groove_sync / 0.24, 0.0, 1.0))
        + 0.14 * float(np.clip(dyn_contrast / 0.50, 0.0, 1.0))
        + 0.10 * float(np.clip(mean_sustain / 0.42, 0.0, 1.0))
        - 0.22 * float(np.clip((mean_bright - 0.60) / 0.20, 0.0, 1.0))
    )
    w_4otf = (
        0.48 * four_on_floor_score
        + 0.24 * float(np.clip(1.0 - abs(bpm - 126.0) / 26.0, 0.0, 1.0))
        + 0.16 * float(np.clip((perc_ratio - 0.32) / 0.25, 0.0, 1.0))
        + 0.12 * mean_bass
    )
    w_ballad = (
        0.38 * float(np.clip(mean_sustain / 0.48, 0.0, 1.0))
        + 0.30 * float(np.clip((112.0 - bpm) / 40.0, 0.0, 1.0))
        + 0.20 * float(np.clip(1.0 - perc_ratio * 2.0, 0.0, 1.0))
        + 0.12 * mean_vocal
    )
    raw_weights = {
        "driving_rock": max(0.05, float(w_rock)),
        "groove_pop": max(0.05, float(w_groove)),
        "four_on_floor": max(0.05, float(w_4otf)),
        "emotional_ballad": max(0.05, float(w_ballad)),
    }
    w_sum = sum(raw_weights.values())
    style_weights = {k: round(v / w_sum, 3) for k, v in raw_weights.items()}
    primary_style = max(style_weights.items(), key=lambda kv: kv[1])[0]

    mood_profile: dict[str, Any] = {
        "style": primary_style,
        "style_weights": style_weights,
        "percussiveness": round(perc_ratio, 3),
        "brightness": round(mean_bright, 3),
        "dynamic_contrast": round(dyn_contrast, 3),
        "vocal_prominence": round(mean_vocal, 3),
        "bass_presence": round(mean_bass, 3),
        "sustain_ratio": round(mean_sustain, 3),
        "groove_syncopation": round(eff_groove_sync, 3),
        "four_on_floor_score": round(four_on_floor_score, 3),
    }

    # 6. v13: 13種編曲（アレンジ）イベントのハイブリッド検出（音響物理・音楽理論 × InfernoSaber）
    script_dir = Path(__file__).resolve().parent
    if str(script_dir) not in sys.path:
        sys.path.insert(0, str(script_dir))
    import detect_arrangement as arr_det

    arr_res = arr_det.detect_arrangement_events(
        audio_path=audio_path,
        bpm=bpm,
        offset_sec=offset_sec,
        beat_features=beat_features,
        sections=sections,
        y=y,
        sr=int(sample_rate),
        y_harm=y_harm,
        y_perc=y_perc,
        chroma_harm=chroma_harm,
        frame_times=frame_times,
        use_inferno=True,
    )
    arrangement_events = arr_res["events"]
    arrangement_summary = arr_res["summary"]

    # 転調（key_change）された後半サビも基準サビの motif_group へ正しく紐づけ（転調発展バリエーション！）
    for ev_kc in arrangement_events:
        if ev_kc["type"] != "key_change":
            continue
        anc_b = ev_kc.get("meta", {}).get("anchor_beat")
        if anc_b is None:
            continue
        anc_sec = next((s for s in sections if abs(int(s["beat_start"]) - int(anc_b)) <= 4), None)
        tgt_sec = next((s for s in sections if abs(int(s["beat_start"]) - int(round(ev_kc["start_beat"]))) <= 4), None)
        if anc_sec is not None and tgt_sec is not None and anc_sec is not tgt_sec:
            tgt_sec["motif_group"] = anc_sec["motif_group"]
            tgt_sec["motif_anchor_beat"] = int(anc_sec["beat_start"])
            tgt_sec["motif_occurrence"] = max(2, int(tgt_sec.get("motif_occurrence", 1)))
            tgt_sec["motif_variation"] = "key_change_evolve"
            tgt_sec["key_change_semitones"] = int(ev_kc.get("meta", {}).get("semitones", 1))

    # 7. v14〜v17: ステム別主役度サマリー・フレーズ主役・ボーカル音節楽譜・主役発音イベント列を確定
    if stem_sal_res is not None:
        stem_analysis = stem_sal_res["stem_analysis"]
        phrase_focus = stem_sal_res["phrase_focus"]
        salient_events = stem_sal_res["salient_events"]
        vocal_sustain_spans = stem_sal_res["vocal_sustain_spans"]
        vocal_notes = stem_sal_res.get("vocal_notes", [])
        vocal_phrases = stem_sal_res.get("vocal_phrases", [])
        vocal_summary = stem_sal_res.get("vocal_summary", {})
    else:
        fb_sal = stem_mod.build_saliency_from_beat_features(beat_features, sections)
        stem_analysis = fb_sal["stem_analysis"]
        phrase_focus = fb_sal["phrase_focus"]
        salient_events = fb_sal["salient_events"]
        vocal_sustain_spans = fb_sal["vocal_sustain_spans"]
        vocal_notes = fb_sal.get("vocal_notes", [])
        vocal_phrases = fb_sal.get("vocal_phrases", [])
        vocal_summary = fb_sal.get("vocal_summary", {})

    # 各セクションに代表主役パート・ボーカル比率を付与
    for rs in sections:
        sb0_i = int(rs["beat_start"])
        sb1_i = int(rs["beat_end"])
        pfs_in = [pf for pf in phrase_focus if int(pf["beat_start"]) < sb1_i and int(pf["beat_end"]) > sb0_i]
        if pfs_in:
            stem_w_sum: dict[str, float] = {}
            for pf in pfs_in:
                for p_k, w_v in (pf.get("weights") or {}).items():
                    stem_w_sum[p_k] = stem_w_sum.get(p_k, 0.0) + float(w_v)
            rs["primary_stem"] = max(stem_w_sum.items(), key=lambda kv: kv[1])[0] if stem_w_sum else "vocals"
            rs["vocal_ratio"] = round(float(np.mean([float(pf.get("vocal_ratio", 0.0)) for pf in pfs_in])), 3)
        else:
            rs["primary_stem"] = "vocals" if float(rs.get("vocal", 0.0)) >= 0.35 else "drums"
            rs["vocal_ratio"] = round(float(rs.get("vocal", 0.0)), 3)

    # 8. v16: 曲の終わり方プロファイル（ending_profile）を精密抽出（爆音キメ残響／ビタ止め／静寂フェード自動判定）
    ending_profile = analyze_ending_profile(
        beat_features=beat_features,
        sections=sections,
        bpm=bpm,
        offset_sec=offset_sec,
        last_sound_sec=last_sound_sec,
    )

    result: dict[str, Any] = {
        "source_file": str(audio_path.name),
        "duration_sec": round(duration, 3),
        "bpm": round(bpm, 3),
        "librosa_bpm": round(librosa_bpm, 3),
        "offset_ms": offset_ms,
        "offset_refinement_ms": offset_refine_info["refinement_ms"],
        "attack_phase_iqr_ms": offset_refine_info["iqr_ms"],
        "offset_refinement_source": offset_refine_info["source"],
        "first_sound_sec": round(first_sound_sec, 3),
        "last_sound_sec": round(last_sound_sec, 3),
        "grid_hit_pct": grid_est["grid_hit_pct"],
        "bpm_method": grid_est["method"],
        "rhythm_profile": rhythm_profile,
        "mood_profile": mood_profile,
        "ending_profile": ending_profile,
        "stem_analysis": stem_analysis,
        "vocal_summary": vocal_summary,
        "arrangement_summary": arrangement_summary,
        "arrangement_events": arrangement_events,
        "beat_count": int(len(beat_times)),
        "first_beat_sec": round(float(beat_times[0]), 3) if len(beat_times) else 0.0,
        "beats": [round(float(bt), 3) for bt in beat_times],
        "onsets": [
            {"t": round(float(ot), 3), "strength": round(float(os_), 3)}
            for ot, os_ in zip(onset_times, onset_strengths)
        ],
        "sections": sections,
        "phrase_focus": phrase_focus,
        "vocal_notes": vocal_notes,
        "vocal_phrases": vocal_phrases,
        "vocal_sustain_spans": vocal_sustain_spans,
        "salient_events": salient_events,
        "beat_features": beat_features,
        "energy_curve": energy_curve,
    }

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = ANALYSIS_DIR / f"{audio_path.stem}.analysis.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def analyze_ending_profile(
    beat_features: list[dict[str, Any]],
    sections: list[dict[str, Any]],
    bpm: float,
    offset_sec: float,
    last_sound_sec: float,
) -> dict[str, Any]:
    """曲の終わり方（爆音キメ残響 / ビタ止め / 静寂フェードアウト）と最終キメ拍・余韻終端を精密抽出する (v16)。"""
    spb = 60.0 / max(40.0, float(bpm))
    if not beat_features:
        return {
            "type": "hard_stop",
            "fade_start_beat": 0.0,
            "final_hit_beat": 0.0,
            "finish_start_beat": 0.0,
            "finish_end_beat": 0.0,
            "last_active_beat": 0.0,
            "tail_peak_energy": 0.0,
            "sustain_tail_beats": 0.0,
        }

    last_bf_beat = float(beat_features[-1]["beat"])
    last_sound_beat = (float(last_sound_sec) - float(offset_sec)) / spb if last_sound_sec > offset_sec else last_bf_beat
    # build_synth.py が last_sound_sec + 2.0s で末尾余白を付与するため、last_sound_beat - 0.55s で OGG 末尾から >=2.5s 安全確保
    safe_max_beat = min(last_sound_beat - max(1.0, 0.55 / spb), last_bf_beat - 0.5)
    safe_max_beat = max(16.0, round(safe_max_beat * 2.0) / 2.0)

    # 1. 実際に音楽が鳴っている最終拍 (last_active_beat)
    last_active_beat = min(last_bf_beat, last_sound_beat)
    for bf in reversed(beat_features):
        b = float(bf["beat"])
        if b > last_sound_beat + 0.5:
            continue
        if float(bf.get("energy", 0.0)) >= 0.16 and not bool(bf.get("is_musical_rest", False)):
            last_active_beat = b
            break

    # 2. 終盤 36 拍の中から最後のバンド・ドラム・ボーカル強打拍 (final_band_beat) を特定
    scan_lo = max(0.0, last_active_beat - 36.0)
    final_band_beat = max(0.0, last_active_beat - 4.0)
    for bf in beat_features:
        b = float(bf["beat"])
        if b < scan_lo or b > last_active_beat:
            continue
        ses = bf.get("sub_events") or []
        drm_m = max((float(s.get("drums", 0.0)) for s in ses), default=float(bf.get("drum_active", 0.0)))
        voc_m = max((float(s.get("vocal", 0.0)) for s in ses), default=float(bf.get("vocal", 0.0)))
        e_v = float(bf.get("energy", 0.0))
        dr_a = float(bf.get("drum_active", 0.0))
        if drm_m >= 0.50 or voc_m >= 0.62 or (e_v >= 0.58 and dr_a >= 0.45):
            final_band_beat = b

    # 3. final_band_beat 付近のピークエネルギーと、その後の余韻長 (sustain_tail_beats)
    near_es = [
        float(bf.get("energy", 0.0))
        for bf in beat_features
        if final_band_beat - 6.0 <= float(bf["beat"]) <= final_band_beat + 2.0
    ]
    tail_peak_e = max(near_es) if near_es else 0.0
    sustain_tail_beats = max(0.0, last_active_beat - final_band_beat)

    is_power_end = (tail_peak_e >= 0.56) and (sustain_tail_beats <= 10.5)
    fade_start_beat = float(final_band_beat)

    if is_power_end:
        if sustain_tail_beats >= 2.0:
            ending_type = "power_sustain"
            f_start = round(min(safe_max_beat - 2.0, final_band_beat) * 2.0) / 2.0
            f_end = round(min(safe_max_beat, last_active_beat - 1.0, f_start + 4.0) * 2.0) / 2.0
            if f_end < f_start + 2.0:
                f_end = min(safe_max_beat, f_start + 2.0)
        else:
            ending_type = "hard_stop"
            f_start = round(min(safe_max_beat, final_band_beat) * 2.0) / 2.0
            f_end = f_start
    else:
        ending_type = "fade_out"
        # 音が聴こえている静かな終端拍（energy >= 0.20）を探し、その直前 3.5 拍を両手収束ロングリボンで美しく締める
        fade_aud_end = last_active_beat
        for bf in reversed(beat_features):
            b = float(bf["beat"])
            if b > safe_max_beat:
                continue
            if float(bf.get("energy", 0.0)) >= 0.20 and not bool(bf.get("is_musical_rest", False)):
                fade_aud_end = b
                break
        f_end = round(min(safe_max_beat, fade_aud_end - 0.5) * 2.0) / 2.0
        raw_start = max(fade_start_beat + 2.0, f_end - 3.5)
        # 音楽的に自然な 2 拍（できれば 4 拍小節頭）へスナップ
        f_start = round(raw_start / 2.0) * 2.0
        if f_end - f_start < 2.0:
            f_start = max(16.0, round((f_end - 3.0) * 2.0) / 2.0)
        if f_end - f_start > 4.0:
            f_start = round((f_end - 3.5) * 2.0) / 2.0

    return {
        "type": ending_type,
        "fade_start_beat": round(fade_start_beat, 2),
        "final_hit_beat": round(final_band_beat, 2),
        "finish_start_beat": round(f_start, 2),
        "finish_end_beat": round(f_end, 2),
        "last_active_beat": round(last_active_beat, 2),
        "tail_peak_energy": round(tail_peak_e, 3),
        "sustain_tail_beats": round(sustain_tail_beats, 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="音源を6ステム分離・主役度(Saliency)・HPSS解析してAI譜面生成用JSONを出力")
    parser.add_argument("audio", type=Path, help="入力音源ファイル（MP3等）")
    parser.add_argument("-o", "--output", type=Path, default=None, help="出力JSONパス")
    parser.add_argument("--bpm", type=float, default=None, help="BPMを手動指定（省略時は自動推定）")
    tempo_grp = parser.add_mutually_exclusive_group()
    tempo_grp.add_argument("--double-time", action="store_true", help="検出BPMを倍テン解釈で強制固定")
    tempo_grp.add_argument("--half-time", action="store_true", help="検出BPMを半減解釈で強制固定")
    parser.add_argument(
        "--stem-model",
        default="htdemucs_6s",
        choices=["htdemucs_6s", "htdemucs", "htdemucs_ft", "none"],
        help="音源分離モデル（デフォルト: htdemucs_6s の6ステム分離＋上モノ統合）",
    )
    parser.add_argument("--no-stems", action="store_true", help="音源分離を無効化して高速 HPSS フォールバックで解析")
    parser.add_argument("--stem-device", default="auto", help="音源分離の実行デバイス（auto/cuda/cpu）")
    parser.add_argument("--no-stem-cache", action="store_true", help="分離済みステムキャッシュを使わず毎回再分離")
    args = parser.parse_args()

    tempo_mode = "double" if args.double_time else ("half" if args.half_time else "auto")
    result = analyze_audio(
        args.audio,
        args.output,
        bpm_override=args.bpm,
        tempo_mode=tempo_mode,
        use_stems=not args.no_stems,
        stem_model=args.stem_model,
        stem_device=args.stem_device,
        use_stem_cache=not args.no_stem_cache,
    )
    summary = {
        "source_file": result["source_file"],
        "duration_sec": result["duration_sec"],
        "bpm": result["bpm"],
        "bpm_method": result["bpm_method"],
        "librosa_bpm": result["librosa_bpm"],
        "offset_ms": result["offset_ms"],
        "offset_refinement_ms": result.get("offset_refinement_ms", 0.0),
        "attack_phase_iqr_ms": result.get("attack_phase_iqr_ms", 0.0),
        "first_sound_sec": result["first_sound_sec"],
        "last_sound_sec": result["last_sound_sec"],
        "grid_hit_pct": result["grid_hit_pct"],
        "mood_profile": result["mood_profile"],
        "ending_profile": result.get("ending_profile", {}),
        "stem_analysis": result.get("stem_analysis", {}),
        "vocal_summary": result.get("vocal_summary", {}),
        "arrangement_summary": result.get("arrangement_summary", {}),
        "beat_features_count": len(result["beat_features"]),
        "section_count": len(result["sections"]),
        "section_roles": [
            (s["bar_start"], s["bars"], s["role"], s.get("primary_stem", "?"), s["energy"], s["starts_with_drop"], s["ends_with_buildup"])
            for s in result["sections"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
