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
) -> dict[str, Any]:
    """強オンセットのグリッド一致率スキャンで定数BPMと先頭拍オフセットを推定する。"""
    strong = onset_times[onset_strengths >= 0.25]
    if len(strong) < 20:
        return {
            "bpm": round(librosa_bpm, 3),
            "offset_ms": int(round(first_sound_sec * 1000)),
            "grid_hit_pct": 0.0,
            "method": "librosa_fallback",
        }

    tol_sec = 0.045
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
        "method": "onset_grid_scan",
    }


def analyze_audio(audio_path: Path, output_path: Path | None = None, sr: int = 22050) -> dict[str, Any]:
    """BPM・オフセットに加え、HPSS分離(メロディ/ドラム)・メロディ高低・サステイン・拍単位表現を抽出する。"""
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
    kick_mask = (freqs >= 35) & (freqs < 160)
    mid_mask = (freqs >= 250) & (freqs < 2500)
    snare_mask = (freqs >= 1200) & (freqs < 6500)
    high_mask = freqs >= 2500

    rms = librosa.feature.rms(S=stft_all, frame_length=2048, hop_length=hop_length)[0]
    rms_harm = librosa.feature.rms(S=stft_harm, frame_length=2048, hop_length=hop_length)[0]
    rms_perc = librosa.feature.rms(S=stft_perc, frame_length=2048, hop_length=hop_length)[0]

    # 最初の有音位置と終端有音位置
    sound_thresh = max(0.01, float(np.max(rms)) * 0.03)
    sound_idx = np.where(rms > sound_thresh)[0]
    first_sound_sec = float(frame_times[sound_idx[0]]) if len(sound_idx) else 0.0
    last_sound_sec = float(frame_times[sound_idx[-1]]) if len(sound_idx) else duration

    grid_est = _estimate_grid_bpm_and_offset(onset_times, onset_strengths, first_sound_sec, librosa_bpm)
    bpm = float(grid_est["bpm"])
    offset_ms = int(grid_est["offset_ms"])
    offset_sec = offset_ms / 1000.0
    spb = 60.0 / bpm

    # 正規化エネルギー系列
    rms_n = _normalize(rms)
    harm_n = _normalize(rms_harm)
    perc_n = _normalize(rms_perc)
    low_n = _normalize(np.mean(stft_all[low_mask], axis=0))
    mid_n = _normalize(np.mean(stft_all[mid_mask], axis=0))
    high_n = _normalize(np.mean(stft_all[high_mask], axis=0))
    kick_n = _normalize(np.mean(stft_perc[kick_mask], axis=0))
    snare_n = _normalize(np.mean(stft_perc[snare_mask], axis=0))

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
    # オンセットを 1/4拍 (16分) グリッドにマッピング（従来全体オンセット＋局所フラックス統合）
    subbeat_onset_map: dict[float, float] = {}
    for ot, os_ in zip(onset_times, onset_strengths):
        b_raw = (float(ot) - offset_sec) / spb
        if b_raw < -0.15:
            continue
        b_snap = round(b_raw * 4.0) / 4.0
        if abs(b_raw - b_snap) <= 0.14:
            subbeat_onset_map[b_snap] = max(subbeat_onset_map.get(b_snap, 0.0), float(os_))

    # 曲全体のリズム解像度プロファイル（実音源に32分裏拍が存在するか自動判定）
    sub8_counts = {round(i / 8.0, 3): 0 for i in range(8)}
    for ot, os_ in zip(onset_times, onset_strengths):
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

    def _sample_window_max(arr: np.ndarray, t_center: float, half_w: float = 0.052) -> float:
        wm = (frame_times >= t_center - half_w) & (frame_times <= t_center + half_w)
        return float(np.max(arr[wm])) if np.any(wm) else 0.0

    def _sample_window_mean(arr: np.ndarray, t_center: float, half_w: float = 0.075) -> float:
        wm = (frame_times >= t_center - half_w) & (frame_times <= t_center + half_w)
        return float(np.mean(arr[wm])) if np.any(wm) else 0.0

    total_beats = max(0, int((last_sound_sec - offset_sec) / spb) + 1)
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
        k_val = float(np.max(kick_n[m]))
        s_val = float(np.max(snare_n[m]))
        mh_val = float(np.mean(melody_height[m]))
        # サステイン指標：ハーモニック成分が強く安定しており、かつ打撃の鋭い変化が少ない＝伸びるメロディ（レール好適）
        h_std = float(np.std(harm_n[m]))
        sustain = float(np.clip(h_val * (1.0 - min(1.0, h_std * 2.5)) * (1.0 - 0.35 * p_val), 0.0, 1.0))

        # この拍の 16分 4スロット (0.0, 0.25, 0.5, 0.75) の実ドラム(kick/snare/hat)＋メロディ発音＆音程
        sub_events: list[dict[str, Any]] = []
        subs: list[dict[str, float]] = []
        perc_hits_in_beat = 0
        perc_flux_sum = 0.0
        for sub in (0.0, 0.25, 0.5, 0.75):
            ts = bt0 + sub * spb
            kf = _sample_window_max(kick_flux, ts)
            sf = _sample_window_max(snare_flux, ts)
            hf = _sample_window_max(hat_flux, ts)
            mf_v = _sample_window_max(melody_flux, ts)
            mh_s = _sample_window_mean(melody_height, ts)
            key = round((b + sub) * 4.0) / 4.0
            global_on = subbeat_onset_map.get(key, 0.0)
            # 総合発音強度：全体オンセットと局所帯域フラックスの最大値を組み合わせ、サビ爆音下でも実音を逃さない
            combined_str = max(global_on, kf * 0.92, sf * 0.92, mf_v * 0.85)
            # 静音時の微小ノイズはエネルギーで減衰
            if e_val < 0.14:
                combined_str *= e_val / 0.14
            perc_peak = max(kf, sf)
            if perc_peak >= 0.26:
                perc_hits_in_beat += 1
            perc_flux_sum += perc_peak
            sub_events.append(
                {
                    "sub": sub,
                    "kick": round(kf, 3),
                    "snare": round(sf, 3),
                    "hat": round(hf, 3),
                    "melody": round(mf_v, 3),
                    "pitch": round(mh_s, 3),
                    "str": round(combined_str, 3),
                }
            )
            if combined_str >= 0.20:
                subs.append({"sub": sub, "str": round(combined_str, 3)})

        # ドラムフィル度：1拍内にパーカッシブ発音が3〜4スロット密集し、かつ平均立ち上がりが鋭い拍
        fill_score = float(np.clip((perc_flux_sum / 4.0) * (0.45 + 0.22 * perc_hits_in_beat), 0.0, 1.0))
        if e_val < 0.25:
            fill_score *= 0.3

        beat_features.append(
            {
                "beat": b,
                "t": round(bt0, 3),
                "energy": round(e_val, 3),
                "harmonic": round(h_val, 3),
                "percussive": round(p_val, 3),
                "kick": round(k_val, 3),
                "snare": round(s_val, 3),
                "kick_peak": round(max(se["kick"] for se in sub_events), 3),
                "snare_peak": round(max(se["snare"] for se in sub_events), 3),
                "melody_h": round(mh_val, 3),
                "sustain": round(sustain, 3),
                "fill_score": round(fill_score, 3),
                "is_quiet": e_val < 0.22,
                "onsets": subs,
                "sub_events": sub_events,
            }
        )

    # 3. 4小節(16ビート)単位のセクション特徴＆音楽ロール自動推定
    sections: list[dict[str, Any]] = []
    sec_energies: list[float] = []
    raw_secs: list[dict[str, Any]] = []
    for bar_start in range(0, max(1, total_beats // 4), 4):
        b0 = bar_start * 4
        b1 = min(total_beats, b0 + 16)
        chunk = [bf for bf in beat_features if b0 <= bf["beat"] < b1]
        if not chunk:
            continue
        avg_e = float(np.mean([c["energy"] for c in chunk]))
        avg_k = float(np.mean([c["kick"] for c in chunk]))
        avg_h = float(np.mean([c["harmonic"] for c in chunk]))
        avg_p = float(np.mean([c["percussive"] for c in chunk]))
        avg_mh = float(np.mean([c["melody_h"] for c in chunk]))
        start_t = offset_sec + b0 * spb
        end_t = min(duration, offset_sec + b1 * spb)
        onset_count = int(np.sum((onset_times >= start_t) & (onset_times < end_t)))
        sec_energies.append(avg_e)
        raw_secs.append(
            {
                "bar_start": bar_start + 1,
                "beat_start": b0,
                "beat_end": b1,
                "start_sec": round(start_t, 3),
                "end_sec": round(end_t, 3),
                "energy": round(avg_e, 3),
                "kick": round(avg_k, 3),
                "harmonic": round(avg_h, 3),
                "percussive": round(avg_p, 3),
                "melody_h": round(avg_mh, 3),
                "onset_count": onset_count,
            }
        )

    p75_e = float(np.percentile(sec_energies, 75)) if sec_energies else 0.7
    p30_e = float(np.percentile(sec_energies, 30)) if sec_energies else 0.35
    for idx, rs in enumerate(raw_secs):
        e = rs["energy"]
        if idx == 0 and e < p75_e:
            role, intensity = "intro", "low"
        elif idx >= len(raw_secs) - 2 and e < min(0.52, p30_e * 1.15):
            role, intensity = "outro", "low"
        elif idx == len(raw_secs) - 1 and e < p75_e:
            role, intensity = "outro", "mid"
        elif e >= p75_e:
            role, intensity = "chorus", "high"
        elif rs["kick"] < 0.30 and e < p75_e:
            role, intensity = "break", "low"
        elif idx + 1 < len(raw_secs) and raw_secs[idx + 1]["energy"] >= p75_e and e < p75_e:
            role, intensity = "pre_chorus", "mid"
        else:
            role, intensity = "verse", "mid"
        rs["role"] = role
        rs["intensity"] = intensity
        sections.append(rs)

    result: dict[str, Any] = {
        "source_file": str(audio_path.name),
        "duration_sec": round(duration, 3),
        "bpm": round(bpm, 3),
        "librosa_bpm": round(librosa_bpm, 3),
        "offset_ms": offset_ms,
        "first_sound_sec": round(first_sound_sec, 3),
        "last_sound_sec": round(last_sound_sec, 3),
        "grid_hit_pct": grid_est["grid_hit_pct"],
        "bpm_method": grid_est["method"],
        "rhythm_profile": rhythm_profile,
        "beat_count": int(len(beat_times)),
        "first_beat_sec": round(float(beat_times[0]), 3) if len(beat_times) else 0.0,
        "beats": [round(float(bt), 3) for bt in beat_times],
        "onsets": [
            {"t": round(float(ot), 3), "strength": round(float(os_), 3)}
            for ot, os_ in zip(onset_times, onset_strengths)
        ],
        "sections": sections,
        "beat_features": beat_features,
        "energy_curve": energy_curve,
    }

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = ANALYSIS_DIR / f"{audio_path.stem}.analysis.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="音源をHPSS解析してAI譜面生成用JSONを出力")
    parser.add_argument("audio", type=Path, help="入力音源ファイル（MP3等）")
    parser.add_argument("-o", "--output", type=Path, default=None, help="出力JSONパス")
    args = parser.parse_args()

    result = analyze_audio(args.audio, args.output)
    summary = {
        "source_file": result["source_file"],
        "duration_sec": result["duration_sec"],
        "bpm": result["bpm"],
        "librosa_bpm": result["librosa_bpm"],
        "offset_ms": result["offset_ms"],
        "first_sound_sec": result["first_sound_sec"],
        "last_sound_sec": result["last_sound_sec"],
        "grid_hit_pct": result["grid_hit_pct"],
        "beat_features_count": len(result["beat_features"]),
        "section_count": len(result["sections"]),
        "section_roles": [(s["bar_start"], s["role"], s["energy"]) for s in result["sections"]],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
