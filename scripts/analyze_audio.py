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


def analyze_audio(audio_path: Path, output_path: Path | None = None, sr: int = 22050) -> dict[str, Any]:
    """BPM、ビート、オンセット、周波数帯域エネルギー、セクションを抽出する。"""
    if not audio_path.is_file():
        raise FileNotFoundError(f"音源ファイルが見つかりません: {audio_path}")

    y, sample_rate = librosa.load(str(audio_path), sr=sr, mono=True)
    duration = float(librosa.get_duration(y=y, sr=sample_rate))

    hop_length = 512
    # テンポとビート
    tempo_raw, beat_frames = librosa.beat.beat_track(y=y, sr=sample_rate, hop_length=hop_length)
    bpm = float(np.atleast_1d(tempo_raw)[0])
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

    # 4小節(16ビート)単位の簡易セクション特徴
    sections: list[dict[str, Any]] = []
    chunk_beats = 16
    for idx in range(0, len(beat_times), chunk_beats):
        start_t = float(beat_times[idx])
        end_t = float(beat_times[min(idx + chunk_beats, len(beat_times) - 1)])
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
                "bar_start": idx // 4 + 1,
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
        "beat_count": result["beat_count"],
        "onset_count": len(result["onsets"]),
        "section_count": len(result["sections"]),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
