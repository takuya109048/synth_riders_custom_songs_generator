"""音源(MP3/WAV/OGG)を解析し、AI譜面生成用の構造化JSONを出力するスクリプト。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import librosa
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
ANALYSIS_DIR = REPO_ROOT / "analysis"


def _normalize(arr: np.ndarray) -> np.ndarray:
    if arr.size == 0:
        return arr
    hi = float(np.percentile(arr, 98))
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

    # 1. 粗スキャン (65〜155 BPM, 0.5刻み)
    # ウィンドウ幅に比例するランダム期待値を差し引き、倍速過大評価を防ぐ
    tol_sec = 0.045
    coarse_candidates: list[tuple[float, float]] = []
    for bpm in np.arange(65.0, 155.1, 0.5):
        spb = 60.0 / bpm
        half = spb / 2.0
        p = strong % half
        hist, _ = np.histogram(p, bins=24, range=(0.0, half))
        peak_ratio = float(np.max(hist)) / len(strong)
        # 24ビン中の1ビン期待値(1/24)を差し引き、自然なテンポ帯(75-145)を軽く優遇
        score = peak_ratio - (1.0 / 24.0)
        coarse_candidates.append((score, float(bpm)))
    coarse_candidates.sort(reverse=True)

    # 上位8候補の周辺を0.05刻みで精密スキャン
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

    # 2. 位相を1ms刻みで精密化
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

    # 3. 最初の音の立ち上がり(first_sound_sec)に最も近いグリッド拍をbeat 0とする
    n0 = round((first_sound_sec - best_ph) / spb)
    offset_sec = best_ph + n0 * spb
    while offset_sec < 0.0:
        offset_sec += spb

    return {
        "bpm": round(best_bpm, 3),
        "offset_ms": int(round(offset_sec * 1000)),
        "grid_hit_pct": round(best_hit * 100.0, 1),
        "method": "onset_grid_scan",
    }


def analyze_audio(audio_path: Path, output_path: Path | None = None, sr: int = 22050) -> dict[str, Any]:
    """BPM、ビート、オンセット、周波数帯域エネルギー、セクションを抽出する。"""
    if not audio_path.is_file():
        raise FileNotFoundError(f"音源ファイルが見つかりません: {audio_path}")

    y, sample_rate = librosa.load(str(audio_path), sr=sr, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sample_rate))

    hop_length = 512
    # テンポとビート
    tempo_raw, beat_frames = librosa.beat.beat_track(y=y, sr=sample_rate, hop_length=hop_length)
    librosa_bpm = float(np.atleast_1d(tempo_raw)[0])
    beat_times = librosa.frames_to_time(beat_frames, sr=sample_rate, hop_length=hop_length)

    # オンセット検出（強度つき）
    onset_env = librosa.onset.onset_strength(y=y, sr=sample_rate, hop_length=hop_length)
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env, sr=sample_rate, hop_length=hop_length, backtrack=False
    )
    onset_times = librosa.frames_to_time(onset_frames, sr=sample_rate, hop_length=hop_length)
    onset_strengths_raw = onset_env[onset_frames] if len(onset_frames) else np.array([])
    onset_strengths = _normalize(onset_strengths_raw)

    # スペクトログラムで低/中/高音帯域のエネルギーを計算
    stft = np.abs(librosa.stft(y, n_fft=2048, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sample_rate, n_fft=2048)
    frame_times = librosa.frames_to_time(np.arange(stft.shape[1]), sr=sample_rate, hop_length=hop_length)

    low_mask = (freqs >= 20) & (freqs < 250)
    mid_mask = (freqs >= 250) & (freqs < 2500)
    high_mask = freqs >= 2500

    rms = librosa.feature.rms(S=stft, frame_length=2048, hop_length=hop_length)[0]
    first_sound_idx = np.where(rms > max(0.01, float(np.max(rms)) * 0.03))[0]
    first_sound_sec = float(frame_times[first_sound_idx[0]]) if len(first_sound_idx) else (
        float(onset_times[0]) if len(onset_times) else 0.0
    )

    grid_est = _estimate_grid_bpm_and_offset(onset_times, onset_strengths, first_sound_sec, librosa_bpm)
    bpm = float(grid_est["bpm"])
    offset_ms = int(grid_est["offset_ms"])
    offset_sec = offset_ms / 1000.0
    spb = 60.0 / bpm

    low_e = np.mean(stft[low_mask], axis=0) if np.any(low_mask) else np.zeros_like(rms)
    mid_e = np.mean(stft[mid_mask], axis=0) if np.any(mid_mask) else np.zeros_like(rms)
    high_e = np.mean(stft[high_mask], axis=0) if np.any(high_mask) else np.zeros_like(rms)

    rms_n = _normalize(rms)
    low_n = _normalize(low_e)
    mid_n = _normalize(mid_e)
    high_n = _normalize(high_e)

    # 1秒単位のエネルギーサマリー（AIが曲全体の流れを把握しやすい）
    energy_curve: list[dict[str, float]] = []
    sec_step = 1.0
    t = 0.0
    while t < duration:
        mask = (frame_times >= t) & (frame_times < t + sec_step)
        if np.any(mask):
            energy_curve.append(
                {
                    "t": round(t, 2),
                    "energy": round(float(np.mean(rms_n[mask])), 3),
                    "low": round(float(np.mean(low_n[mask])), 3),
                    "mid": round(float(np.mean(mid_n[mask])), 3),
                    "high": round(float(np.mean(high_n[mask])), 3),
                }
            )
        t += sec_step

    # 推定グリッド(bpm + offset_sec)基準で4小節(16ビート)単位のセクション特徴を算出
    sections: list[dict[str, Any]] = []
    total_beats = max(0, int((duration - offset_sec) / spb))
    for bar_start in range(0, max(1, total_beats // 4), 4):
        start_t = offset_sec + bar_start * 4 * spb
        end_t = min(duration, start_t + 16 * spb)
        if end_t <= start_t:
            continue
        mask = (frame_times >= start_t) & (frame_times < end_t)
        avg_e = float(np.mean(rms_n[mask])) if np.any(mask) else 0.0
        if avg_e >= 0.7:
            label = "high"
        elif avg_e >= 0.42:
            label = "mid"
        else:
            label = "low"
        onset_count = int(np.sum((onset_times >= start_t) & (onset_times < end_t)))
        sections.append(
            {
                "bar_start": bar_start + 1,
                "start_sec": round(start_t, 3),
                "end_sec": round(end_t, 3),
                "energy": round(avg_e, 3),
                "intensity": label,
                "onset_count": onset_count,
            }
        )

    result: dict[str, Any] = {
        "source_file": str(audio_path.name),
        "duration_sec": round(duration, 3),
        "bpm": round(bpm, 3),
        "librosa_bpm": round(librosa_bpm, 3),
        "offset_ms": offset_ms,
        "first_sound_sec": round(first_sound_sec, 3),
        "grid_hit_pct": grid_est["grid_hit_pct"],
        "bpm_method": grid_est["method"],
        "beat_count": int(len(beat_times)),
        "first_beat_sec": round(float(beat_times[0]), 3) if len(beat_times) else 0.0,
        "beats": [round(float(bt), 3) for bt in beat_times],
        "onsets": [
            {"t": round(float(ot), 3), "strength": round(float(os_), 3)}
            for ot, os_ in zip(onset_times, onset_strengths)
        ],
        "sections": sections,
        "energy_curve": energy_curve,
    }

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    if output_path is None:
        output_path = ANALYSIS_DIR / f"{audio_path.stem}.analysis.json"
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="音源を解析してAI譜面生成用JSONを出力")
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
        "grid_hit_pct": result["grid_hit_pct"],
        "bpm_method": result["bpm_method"],
        "beat_count": result["beat_count"],
        "onset_count": len(result["onsets"]),
        "section_count": len(result["sections"]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
