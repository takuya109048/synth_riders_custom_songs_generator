"""6ステム音源分離（htdemucs_6s + 上モノ統合）× パート別発音・持続・音程抽出
× 2層「主役度（Musical Saliency）」解析エンジン (v14)。

曲の中で「今どのパート（ボーカル／ドラム／ギター／リード／ベース）が一番目立つか」を
聴覚心理に近い 2 層モデル（フレーズ単位の安定主役 + 16分スロット単位の瞬間割り込み・ユニゾン）で
構造化抽出し、Synth Riders 譜面生成の「主役イベント駆動採音（Focus-Driven Timing & Rails）」の
直接的な根拠データ（stem_analysis / phrase_focus / salient_events / vocal_sustain_spans）を生成する。

設計ポイント:
  1. 6ステム分離 (`htdemucs_6s`: vocals/drums/bass/guitar/piano/other) を主軸に、
     滲み対策として上モノ統合波形 (`lead_inst = guitar + piano + other`) も併用する。
  2. ミックス全体 RMS に対する相対ゲートを適用し、無音区間のリークノイズを主役誤認しない。
  3. ボーカル最優先チューニング:
     - ボーカル単体への YIN ピッチ推定で音程カーブ＋音程ジャンプ発音（スラー/音節移動）を捕捉
     - 子音先行を考慮した非対称スナップ窓で「母音の芯がジャスト拍に乗る」打点を抽出
     - 連続有声区間からボーカル・ロングトーン（`vocal_sustain_spans`）を抽出しレール長へ直結
  4. 歌の隙間（息継ぎ・休符・イントロ・間奏）では、裏のドラムフィル・ギターリフ・ベース跳ねへ
     自然に主役フォーカスが移り、複数パート同時アタックはユニゾンキメ（`is_unison`）として捕捉する。
  5. `--no-stems` や旧形式 `analysis.json` に対しても、同一スキーマを返すフォールバック関数
     `build_saliency_from_beat_features()` を提供し、下流パイプラインの完全後方互換を保証する。
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d, median_filter
from scipy.signal import resample_poly

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_STEM_CACHE_DIR = REPO_ROOT / "sources" / ".stems_cache"
DEFAULT_STEM_MODEL = "htdemucs_6s"
SALIENCY_PARTS = ("vocals", "drums", "guitar", "lead", "bass")


def _norm_pct(arr: np.ndarray, pct_hi: float = 98.0) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.size == 0:
        return arr
    hi = float(np.percentile(arr, pct_hi))
    lo = float(np.min(arr))
    if hi <= lo + 1e-9:
        return np.zeros_like(arr, dtype=np.float64)
    return np.clip((arr - lo) / (hi - lo), 0.0, 1.0)


def _file_fingerprint(audio_path: Path) -> str:
    """ファイルパス・サイズ・先頭/末尾チャンクからキャッシュキーを生成する。"""
    st = audio_path.stat()
    h = hashlib.sha256()
    h.update(f"{audio_path.name}:{st.st_size}:{int(st.st_mtime)}".encode("utf-8"))
    with audio_path.open("rb") as fp:
        head = fp.read(65536)
        h.update(head)
        if st.st_size > 65536:
            fp.seek(max(0, st.st_size - 65536))
            h.update(fp.read(65536))
    return h.hexdigest()[:16]


def _resolve_device(device: str = "auto") -> str:
    if device and device != "auto":
        return device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def separate_audio_stems(
    audio_path: Path,
    *,
    model_name: str = DEFAULT_STEM_MODEL,
    device: str = "auto",
    target_sr: int = 22050,
    cache_dir: Path | None = DEFAULT_STEM_CACHE_DIR,
    use_cache: bool = True,
) -> dict[str, Any]:
    """demucs-infer を用いて音源を 6 ステム（または 4 ステム）分離し、22050Hz モノラル波形辞書を返す。

    Returns:
        {
            "available": bool,
            "model": str,
            "device": str,
            "cached": bool,
            "sr": int,
            "sources": list[str],
            "stems": dict[str, np.ndarray],   # vocals, drums, bass, guitar, piano, other, lead_inst
            "error": str | None,
        }
    """
    if not audio_path.is_file():
        return {
            "available": False,
            "model": model_name,
            "device": "none",
            "cached": False,
            "sr": target_sr,
            "sources": [],
            "stems": {},
            "error": f"音源ファイルが見つかりません: {audio_path}",
        }

    cache_path: Path | None = None
    if use_cache and cache_dir is not None:
        fp = _file_fingerprint(audio_path)
        cache_path = cache_dir / f"{fp}_{model_name}_{target_sr}hz.npz"
        if cache_path.is_file():
            try:
                loaded = np.load(cache_path)
                stems_cached: dict[str, np.ndarray] = {
                    k: loaded[k].astype(np.float32) for k in loaded.files
                }
                if "vocals" in stems_cached and "drums" in stems_cached and "bass" in stems_cached:
                    if "lead_inst" not in stems_cached:
                        stems_cached["lead_inst"] = _compose_lead_inst(stems_cached)
                    raw_sources = [k for k in ("drums", "bass", "other", "vocals", "guitar", "piano") if k in stems_cached]
                    return {
                        "available": True,
                        "model": model_name,
                        "device": "cache",
                        "cached": True,
                        "sr": target_sr,
                        "sources": raw_sources,
                        "stems": stems_cached,
                        "error": None,
                    }
            except Exception:
                pass

    try:
        import torch
        from demucs_infer import DemucsSeparator
    except Exception as exc:
        return {
            "available": False,
            "model": model_name,
            "device": "none",
            "cached": False,
            "sr": target_sr,
            "sources": [],
            "stems": {},
            "error": f"demucs-infer を読み込めません: {exc}",
        }

    dev = _resolve_device(device)
    try:
        # torchaudio に依存せず librosa/soundfile でステレオ 44100Hz 波形を取得して直接 Tensor 推論
        wav_np, in_sr = librosa.load(str(audio_path), sr=44100, mono=False)
        if wav_np.ndim == 1:
            wav_np = np.stack([wav_np, wav_np], axis=0)
        elif wav_np.shape[0] == 1:
            wav_np = np.repeat(wav_np, 2, axis=0)
        elif wav_np.shape[0] > 2:
            wav_np = wav_np[:2]
        wav_tensor = torch.from_numpy(np.ascontiguousarray(wav_np, dtype=np.float32))

        separator = DemucsSeparator(model=model_name, device=dev, progress=False)
        _, sep_stems = separator(wav_tensor, sample_rate=int(in_sr))
        model_sr = int(getattr(separator, "samplerate", 44100))

        stems_mono: dict[str, np.ndarray] = {}
        raw_sources: list[str] = []
        for s_name, s_tensor in sep_stems.items():
            raw_sources.append(str(s_name))
            arr = s_tensor.detach().cpu().numpy().astype(np.float32)
            mono = np.mean(arr, axis=0) if arr.ndim >= 2 else arr
            if model_sr == 44100 and target_sr == 22050:
                mono_rs = resample_poly(mono, 1, 2).astype(np.float32)
            elif model_sr != target_sr:
                mono_rs = librosa.resample(mono, orig_sr=model_sr, target_sr=target_sr).astype(np.float32)
            else:
                mono_rs = mono.astype(np.float32)
            stems_mono[str(s_name)] = mono_rs

        # 長さ統一 & 欠損ステム（4ステムモデル時の guitar/piano）をゼロ補完
        ref_len = max((len(v) for v in stems_mono.values()), default=0)
        for req_k in ("vocals", "drums", "bass", "guitar", "piano", "other"):
            if req_k not in stems_mono:
                stems_mono[req_k] = np.zeros(ref_len, dtype=np.float32)
            elif len(stems_mono[req_k]) != ref_len:
                padded = np.zeros(ref_len, dtype=np.float32)
                n_copy = min(ref_len, len(stems_mono[req_k]))
                padded[:n_copy] = stems_mono[req_k][:n_copy]
                stems_mono[req_k] = padded

        # 滲み対策: ギター・ピアノ・その他を統合した上モノ波形も同時生成
        stems_mono["lead_inst"] = _compose_lead_inst(stems_mono)

        if cache_path is not None:
            try:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    cache_path,
                    **{k: v.astype(np.float16) for k, v in stems_mono.items()},
                )
            except Exception:
                pass

        return {
            "available": True,
            "model": model_name,
            "device": dev,
            "cached": False,
            "sr": target_sr,
            "sources": raw_sources,
            "stems": stems_mono,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "model": model_name,
            "device": dev,
            "cached": False,
            "sr": target_sr,
            "sources": [],
            "stems": {},
            "error": f"音源分離に失敗しました: {exc}",
        }


def _compose_lead_inst(stems: dict[str, np.ndarray]) -> np.ndarray:
    """htdemucs_6s の guitar/piano/other 間のリーク滲みを吸収する上モノ統合波形を合成する。"""
    parts = [stems[k] for k in ("guitar", "piano", "other") if k in stems and stems[k].size > 0]
    if not parts:
        return np.zeros(0, dtype=np.float32)
    n = min(len(p) for p in parts)
    out = np.zeros(n, dtype=np.float32)
    for p in parts:
        out += p[:n].astype(np.float32)
    return out


def _band_local_flux(
    y_sig: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    fmin: float,
    fmax: float,
    bands: list[tuple[float, float]],
    n_mels: int = 64,
    ref_max: float | None = None,
) -> list[np.ndarray]:
    """局所中央値ベースライン除去付きの帯域別スペクトルフラックス（アタック検出）。"""
    if y_sig.size < hop_length * 2 or float(np.max(np.abs(y_sig))) < 1e-6:
        n_frames = max(1, 1 + len(y_sig) // hop_length)
        return [np.zeros(n_frames, dtype=np.float64) for _ in bands]

    S = librosa.feature.melspectrogram(
        y=y_sig.astype(np.float32),
        sr=sr,
        n_fft=2048,
        hop_length=hop_length,
        n_mels=n_mels,
        fmin=fmin,
        fmax=min(fmax, sr * 0.48),
    )
    S_max = float(ref_max) if (ref_max is not None and ref_max > 1e-12) else (float(np.max(S)) + 1e-12)
    S_comp = np.log1p(25.0 * (S / S_max))
    mf = librosa.mel_frequencies(n_mels=n_mels, fmin=fmin, fmax=min(fmax, sr * 0.48))
    out: list[np.ndarray] = []
    for lo_f, hi_f in bands:
        bmask = (mf >= lo_f) & (mf <= hi_f)
        sub_S = S_comp[bmask] if np.any(bmask) else S_comp
        diff = np.maximum(0.0, np.diff(sub_S, axis=1, prepend=sub_S[:, :1]))
        raw = np.mean(diff, axis=0)
        local_base = median_filter(raw, size=45)
        peaked = np.maximum(0.0, raw - local_base * 0.50)
        hi = float(np.percentile(peaked, 98.5))
        out.append(np.clip(peaked / max(hi, 1e-6), 0.0, 1.0))
    return out


def _align_len(arr: np.ndarray, n: int) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if len(arr) == n:
        return arr
    if len(arr) > n:
        return arr[:n]
    out = np.zeros(n, dtype=np.float64)
    if len(arr) > 0:
        out[: len(arr)] = arr
        out[len(arr) :] = arr[-1]
    return out


def _band_rms(
    y_sig: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    fmin: float,
    fmax: float,
    n_frames: int,
) -> np.ndarray:
    if y_sig.size < hop_length * 2 or float(np.max(np.abs(y_sig))) < 1e-6:
        return np.zeros(n_frames, dtype=np.float64)
    S = np.abs(librosa.stft(y_sig.astype(np.float32), n_fft=2048, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    mask = (freqs >= fmin) & (freqs <= min(fmax, sr * 0.49))
    sub = S[mask] if np.any(mask) else S
    # 帯域 RMS（エネルギー保存のため二乗平均平方根）
    val = np.sqrt(np.mean(sub**2, axis=0) + 1e-12)
    return _align_len(val, n_frames)


def _extract_pitch_curve_and_jumps(
    y_sig: np.ndarray,
    *,
    sr: int,
    hop_length: int,
    fmin: float,
    fmax: float,
    active_mask: np.ndarray,
    n_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """単体ステムから YIN で音程輪郭 ([-1, +1]) と音程ジャンプ発音 ([0, 1]) を抽出する。"""
    if y_sig.size < 2048 or not np.any(active_mask):
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=np.float64)
    try:
        f0 = librosa.yin(
            y_sig.astype(np.float32),
            fmin=fmin,
            fmax=min(fmax, sr * 0.45),
            sr=sr,
            frame_length=2048,
            hop_length=hop_length,
        )
    except Exception:
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=np.float64)

    f0 = _align_len(f0, n_frames)
    valid = active_mask & np.isfinite(f0) & (f0 >= fmin * 1.03) & (f0 <= fmax * 0.97)
    if int(np.sum(valid)) < 6:
        return np.zeros(n_frames, dtype=np.float64), np.zeros(n_frames, dtype=np.float64)

    midi = np.full(n_frames, np.nan, dtype=np.float64)
    midi[valid] = 69.0 + 12.0 * np.log2(np.maximum(f0[valid], 1e-3) / 440.0)
    # 孤立オクターブ飛びを中央値フィルタで抑制
    valid_idx = np.where(valid)[0]
    midi_interp = np.interp(np.arange(n_frames), valid_idx, midi[valid_idx])
    midi_med = median_filter(midi_interp, size=3)

    v_vals = midi_med[valid]
    p10 = float(np.percentile(v_vals, 10))
    p90 = float(np.percentile(v_vals, 90))
    span = max(4.0, p90 - p10)
    pitch_norm = np.clip(2.0 * (midi_med - p10) / span - 1.0, -1.0, 1.0)
    # 無声区間はゆっくり 0 方向へ減衰させる
    pitch_norm = np.where(valid, pitch_norm, pitch_norm * 0.35)
    pitch_norm = gaussian_filter1d(pitch_norm, sigma=1.2, mode="nearest")

    # 2フレーム差分で音程ジャンプ（1.6半音以上の明確な音節・音高移動）を発音スコア化
    d_semi = np.zeros(n_frames, dtype=np.float64)
    if n_frames > 2:
        step_diff = np.abs(midi_med[2:] - midi_med[:-2])
        # オクターブ誤検出 (>=11.5半音かつ直後に戻るスパイク) は 12半音上限でクリップ
        step_diff = np.where(step_diff >= 14.0, 0.0, step_diff)
        d_semi[2:] = np.where(valid[2:] & valid[:-2], step_diff, 0.0)
    pitch_jump = np.clip((d_semi - 1.55) / 3.8, 0.0, 1.0)
    return pitch_norm, pitch_jump


def analyze_stems_saliency(
    stems: dict[str, np.ndarray],
    *,
    y_mix: np.ndarray,
    sr: int,
    hop_length: int,
    frame_times: np.ndarray,
    bpm: float,
    offset_sec: float,
    total_beats: int,
    model_name: str = DEFAULT_STEM_MODEL,
) -> dict[str, Any]:
    """6ステム波形からパート別発音・持続・音程・2層主役度タイムラインを解析する。"""
    n_frames = len(frame_times)
    spb = 60.0 / max(1e-6, float(bpm))

    y_voc = stems.get("vocals", np.zeros_like(y_mix))
    y_drm = stems.get("drums", np.zeros_like(y_mix))
    y_bas = stems.get("bass", np.zeros_like(y_mix))
    y_gtr = stems.get("guitar", np.zeros_like(y_mix))
    y_pno = stems.get("piano", np.zeros_like(y_mix))
    y_oth = stems.get("other", np.zeros_like(y_mix))
    y_lead = stems.get("lead_inst")
    if y_lead is None or y_lead.size == 0:
        y_lead = _compose_lead_inst({"guitar": y_gtr, "piano": y_pno, "other": y_oth})

    # 1. ミックス基準 RMS（リークノイズを主役誤認しないための絶対存在感ゲート）
    mix_rms = _align_len(librosa.feature.rms(y=y_mix.astype(np.float32), frame_length=2048, hop_length=hop_length)[0], n_frames)
    mix_ref = max(float(np.percentile(mix_rms, 92)), 1e-4)

    voc_rms_raw = _align_len(librosa.feature.rms(y=y_voc.astype(np.float32), frame_length=2048, hop_length=hop_length)[0], n_frames)
    drm_rms_raw = _align_len(librosa.feature.rms(y=y_drm.astype(np.float32), frame_length=2048, hop_length=hop_length)[0], n_frames)
    bas_rms_raw = _align_len(librosa.feature.rms(y=y_bas.astype(np.float32), frame_length=2048, hop_length=hop_length)[0], n_frames)
    gtr_rms_raw = _align_len(librosa.feature.rms(y=y_gtr.astype(np.float32), frame_length=2048, hop_length=hop_length)[0], n_frames)
    lead_rms_raw = _align_len(librosa.feature.rms(y=y_lead.astype(np.float32), frame_length=2048, hop_length=hop_length)[0], n_frames)

    # 相対存在ゲート（ミックス基準の 3% 未満の微小リークはスムーズに 0 へ落とす）
    voc_rel = voc_rms_raw / mix_ref
    drm_rel = drm_rms_raw / mix_ref
    bas_rel = bas_rms_raw / mix_ref
    gtr_rel = gtr_rms_raw / mix_ref
    lead_rel = lead_rms_raw / mix_ref

    voc_gate = np.clip((voc_rel - 0.025) / 0.11, 0.0, 1.0)
    drm_gate = np.clip((drm_rel - 0.045) / 0.16, 0.0, 1.0)
    bas_gate = np.clip((bas_rel - 0.045) / 0.16, 0.0, 1.0)
    gtr_gate = np.clip((gtr_rel - 0.045) / 0.15, 0.0, 1.0)
    lead_gate = np.clip((lead_rel - 0.045) / 0.15, 0.0, 1.0)

    # パート別知覚正規化レベル（パート内正規化 × 絶対存在ゲート）
    voc_lvl = _norm_pct(voc_rms_raw, 96.0) * voc_gate
    drm_lvl = _norm_pct(drm_rms_raw, 96.0) * drm_gate
    bas_lvl = _norm_pct(bas_rms_raw, 96.0) * bas_gate
    gtr_lvl = _norm_pct(gtr_rms_raw, 96.0) * gtr_gate
    lead_lvl = _norm_pct(lead_rms_raw, 96.0) * lead_gate

    # 2. ボーカル有声判定（VAD: エネルギー + 声の調波性＝フラットネスの低さ）
    if y_voc.size >= 2048 and float(np.max(np.abs(y_voc))) > 1e-5:
        voc_flat = _align_len(
            librosa.feature.spectral_flatness(y=y_voc.astype(np.float32), n_fft=2048, hop_length=hop_length)[0],
            n_frames,
        )
        tonality = np.clip(1.0 - voc_flat * 4.5, 0.15, 1.0)
    else:
        tonality = np.zeros(n_frames, dtype=np.float64)
    voc_vad = np.clip(voc_lvl * (0.45 + 0.55 * tonality), 0.0, 1.0)
    voc_active_mask = (voc_vad >= 0.16) & (voc_rel >= 0.055)

    # 3. パート別スペクトルフラックス（純粋ステムから直接アタック抽出）
    kick_flux, snare_flux, hat_flux = _band_local_flux(
        y_drm,
        sr=sr,
        hop_length=hop_length,
        fmin=30.0,
        fmax=10500.0,
        bands=[(35.0, 165.0), (240.0, 3400.0), (4000.0, 10500.0)],
    )
    kick_flux = _align_len(kick_flux, n_frames) * drm_gate
    snare_flux = _align_len(snare_flux, n_frames) * drm_gate
    hat_flux = _align_len(hat_flux, n_frames) * drm_gate
    drm_attack = np.maximum(np.maximum(kick_flux, snare_flux), 0.65 * hat_flux)

    (voc_flux_raw,) = _band_local_flux(
        y_voc, sr=sr, hop_length=hop_length, fmin=160.0, fmax=4800.0, bands=[(180.0, 4600.0)]
    )
    voc_flux_raw = _align_len(voc_flux_raw, n_frames) * voc_gate

    (bas_flux_raw,) = _band_local_flux(
        y_bas, sr=sr, hop_length=hop_length, fmin=35.0, fmax=1600.0, bands=[(40.0, 1200.0)]
    )
    bas_flux_raw = _align_len(bas_flux_raw, n_frames) * bas_gate

    (gtr_flux_raw,) = _band_local_flux(
        y_gtr, sr=sr, hop_length=hop_length, fmin=100.0, fmax=5500.0, bands=[(120.0, 5000.0)]
    )
    gtr_flux_raw = _align_len(gtr_flux_raw, n_frames) * gtr_gate

    (lead_flux_raw,) = _band_local_flux(
        y_lead, sr=sr, hop_length=hop_length, fmin=110.0, fmax=6800.0, bands=[(140.0, 6200.0)]
    )
    lead_flux_raw = _align_len(lead_flux_raw, n_frames) * lead_gate

    # 滲み対策: ギターが上モノ全体の 40% 以上を占める区間では lead_inst の鋭いアタックもギターへ補完
    gtr_share = np.clip(gtr_rel / np.maximum(lead_rel, 1e-4), 0.0, 1.0)
    gtr_dominant_frame = (gtr_share >= 0.40) & (gtr_rel >= 0.065)
    gtr_attack = np.where(gtr_dominant_frame, np.maximum(gtr_flux_raw, 0.82 * lead_flux_raw), gtr_flux_raw)
    # 逆にギター優勢区間では lead（非ギター上モノ）の重複カウントを抑え、シンセ・ピアノ区間だけ lead が立つようにする
    non_gtr_share = np.clip(1.0 - gtr_share * 0.90, 0.15, 1.0)
    lead_lvl_eff = lead_lvl * np.where(gtr_dominant_frame, non_gtr_share * 0.72, 1.0)
    lead_attack = lead_flux_raw * np.where(gtr_dominant_frame, non_gtr_share * 0.78, 1.0)

    # 4. ボーカル・リード・ベースの音程輪郭＆音程ジャンプ発音
    voc_pitch, voc_pitch_jump = _extract_pitch_curve_and_jumps(
        y_voc, sr=sr, hop_length=hop_length, fmin=95.0, fmax=1100.0, active_mask=voc_active_mask, n_frames=n_frames
    )
    bas_active_mask = (bas_lvl >= 0.18) & (bas_rel >= 0.06)
    bas_pitch, bas_pitch_jump = _extract_pitch_curve_and_jumps(
        y_bas, sr=sr, hop_length=hop_length, fmin=36.0, fmax=260.0, active_mask=bas_active_mask, n_frames=n_frames
    )
    lead_active_mask = (lead_lvl >= 0.16) & (lead_rel >= 0.06)
    lead_pitch, lead_pitch_jump = _extract_pitch_curve_and_jumps(
        y_lead, sr=sr, hop_length=hop_length, fmin=110.0, fmax=1400.0, active_mask=lead_active_mask, n_frames=n_frames
    )

    # ボーカル実アタック = 語頭フラックス + 音程移動ジャンプ（スラー・レガートの音節切り替えも捕捉！）
    voc_attack = np.clip(np.maximum(voc_flux_raw, 0.80 * voc_pitch_jump) * np.where(voc_vad >= 0.12, 1.0, 0.35), 0.0, 1.0)
    bas_attack = np.clip(np.maximum(bas_flux_raw, 0.68 * bas_pitch_jump), 0.0, 1.0)
    gtr_attack = np.clip(np.maximum(gtr_attack, np.where(gtr_dominant_frame, 0.62 * lead_pitch_jump, 0.0)), 0.0, 1.0)
    lead_attack = np.clip(np.maximum(lead_attack, 0.62 * lead_pitch_jump * np.where(gtr_dominant_frame, 0.6, 1.0)), 0.0, 1.0)

    # ドラム帯域別 RMS（既存 beat_features の kick / snare / bass / vocal 高精度化用）
    kick_rms_n = _norm_pct(_band_rms(y_drm, sr=sr, hop_length=hop_length, fmin=35.0, fmax=160.0, n_frames=n_frames), 96.0) * drm_gate
    snare_rms_n = _norm_pct(_band_rms(y_drm, sr=sr, hop_length=hop_length, fmin=240.0, fmax=3800.0, n_frames=n_frames), 96.0) * drm_gate

    # 5. 16分スロット配列へのマッピング（ボーカルのみ子音先行を吸収する非対称スナップ窓を使用！）
    n_slots = max(1, total_beats * 4)
    half_w = min(0.052, max(0.026, spb * 0.14))
    # ボーカル子音は母音の芯（拍頭）より約 25〜35ms 先行しやすい → 前寄りに広く、後ろは締めてジャスト拍へ寄せる
    voc_pre_w = min(0.064, max(0.036, spb * 0.17))
    voc_post_w = min(0.038, max(0.020, spb * 0.10))

    def _w_max(arr: np.ndarray, t0: float, pre: float = half_w, post: float = half_w) -> float:
        i0 = int(np.searchsorted(frame_times, t0 - pre, side="left"))
        i1 = int(np.searchsorted(frame_times, t0 + post, side="right"))
        if i1 <= i0 or i0 >= n_frames:
            return 0.0
        return float(np.max(arr[i0 : min(n_frames, i1)]))

    def _w_mean(arr: np.ndarray, t0: float, pre: float = 0.055, post: float = 0.055) -> float:
        i0 = int(np.searchsorted(frame_times, t0 - pre, side="left"))
        i1 = int(np.searchsorted(frame_times, t0 + post, side="right"))
        if i1 <= i0 or i0 >= n_frames:
            return 0.0
        return float(np.mean(arr[i0 : min(n_frames, i1)]))

    slot_lvl: dict[str, np.ndarray] = {p: np.zeros(n_slots, dtype=np.float64) for p in SALIENCY_PARTS}
    slot_rel: dict[str, np.ndarray] = {p: np.zeros(n_slots, dtype=np.float64) for p in SALIENCY_PARTS}
    slot_atk: dict[str, np.ndarray] = {p: np.zeros(n_slots, dtype=np.float64) for p in SALIENCY_PARTS}
    slot_kick = np.zeros(n_slots, dtype=np.float64)
    slot_snare = np.zeros(n_slots, dtype=np.float64)
    slot_hat = np.zeros(n_slots, dtype=np.float64)
    slot_voc_vad = np.zeros(n_slots, dtype=np.float64)
    slot_voc_pitch = np.zeros(n_slots, dtype=np.float64)
    slot_lead_pitch = np.zeros(n_slots, dtype=np.float64)
    slot_bas_pitch = np.zeros(n_slots, dtype=np.float64)
    slot_gtr_share = np.zeros(n_slots, dtype=np.float64)

    for si in range(n_slots):
        ts = offset_sec + (si * 0.25) * spb
        slot_lvl["vocals"][si] = _w_mean(voc_lvl, ts, 0.045, 0.065)
        slot_lvl["drums"][si] = _w_mean(drm_lvl, ts, 0.045, 0.045)
        slot_lvl["guitar"][si] = _w_mean(gtr_lvl, ts, 0.045, 0.055)
        slot_lvl["lead"][si] = _w_mean(lead_lvl_eff, ts, 0.045, 0.055)
        slot_lvl["bass"][si] = _w_mean(bas_lvl, ts, 0.050, 0.050)

        slot_rel["vocals"][si] = _w_mean(voc_rel, ts, 0.045, 0.065)
        slot_rel["drums"][si] = _w_mean(drm_rel, ts, 0.045, 0.045)
        slot_rel["guitar"][si] = _w_mean(gtr_rel, ts, 0.045, 0.055)
        slot_rel["lead"][si] = _w_mean(lead_rel, ts, 0.045, 0.055)
        slot_rel["bass"][si] = _w_mean(bas_rel, ts, 0.050, 0.050)

        slot_atk["vocals"][si] = _w_max(voc_attack, ts, voc_pre_w, voc_post_w)
        slot_atk["drums"][si] = _w_max(drm_attack, ts, half_w, half_w)
        slot_atk["guitar"][si] = _w_max(gtr_attack, ts, half_w, half_w)
        slot_atk["lead"][si] = _w_max(lead_attack, ts, half_w, half_w)
        slot_atk["bass"][si] = _w_max(bas_attack, ts, half_w, half_w)

        slot_kick[si] = _w_max(kick_flux, ts, half_w, half_w)
        slot_snare[si] = _w_max(snare_flux, ts, half_w, half_w)
        slot_hat[si] = _w_max(hat_flux, ts, half_w, half_w)
        slot_voc_vad[si] = _w_mean(voc_vad, ts, 0.045, 0.065)
        slot_voc_pitch[si] = _w_mean(voc_pitch, ts, 0.045, 0.065)
        slot_lead_pitch[si] = _w_mean(lead_pitch, ts, 0.045, 0.065)
        slot_bas_pitch[si] = _w_mean(bas_pitch, ts, 0.050, 0.050)
        slot_gtr_share[si] = _w_mean(gtr_share, ts, 0.045, 0.055)

    # 6. ボーカルおよびギター/リードの連続ロングトーン（サステイン拍数）計測
    def _compute_sustain_beats(active_arr: np.ndarray, atk_arr: np.ndarray, act_th: float, reatk_th: float) -> np.ndarray:
        sus = np.zeros(n_slots, dtype=np.float64)
        for i in range(n_slots):
            if active_arr[i] < act_th:
                continue
            j = i + 1
            max_j = min(n_slots, i + 16)  # 最大 4 拍
            while j < max_j and active_arr[j] >= act_th * 0.78:
                # 明確な次の語頭アタックが来たら 1 音節の終わり（ただし始点直後の 0.25 拍の残響はスキップ）
                if j >= i + 2 and atk_arr[j] >= reatk_th:
                    break
                j += 1
            dur_b = (j - i) * 0.25
            if dur_b >= 0.75:
                sus[i] = dur_b
        return sus

    voc_sustain_b = _compute_sustain_beats(slot_voc_vad, slot_atk["vocals"], act_th=0.22, reatk_th=0.44)
    gtr_sustain_b = _compute_sustain_beats(slot_lvl["guitar"], slot_atk["guitar"], act_th=0.26, reatk_th=0.46)
    lead_sustain_b = _compute_sustain_beats(slot_lvl["lead"], slot_atk["lead"], act_th=0.26, reatk_th=0.46)

    # ボーカル・ロングトーンの非重複スパン一覧（レール配置へ直接参照可能！）
    vocal_sustain_spans: list[dict[str, Any]] = []
    si_cur = 0
    while si_cur < n_slots:
        if voc_sustain_b[si_cur] >= 1.0 and (slot_atk["vocals"][si_cur] >= 0.18 or si_cur == 0 or slot_voc_vad[si_cur - 1] < 0.18):
            dur_b = float(voc_sustain_b[si_cur])
            span_slots = max(4, int(round(dur_b * 4.0)))
            end_si = min(n_slots - 1, si_cur + span_slots)
            p_slice = slot_voc_pitch[si_cur : end_si + 1]
            # 輪郭を 3〜5 点に要約
            contour_idx = np.linspace(0, max(0, len(p_slice) - 1), min(5, max(2, len(p_slice)))).astype(int)
            vocal_sustain_spans.append(
                {
                    "start_beat": round(si_cur * 0.25, 3),
                    "end_beat": round(end_si * 0.25, 3),
                    "duration_beats": round((end_si - si_cur) * 0.25, 3),
                    "strength": round(float(np.mean(slot_voc_vad[si_cur : end_si + 1])), 3),
                    "pitch_start": round(float(p_slice[0]), 3) if len(p_slice) else 0.0,
                    "pitch_end": round(float(p_slice[-1]), 3) if len(p_slice) else 0.0,
                    "pitch_contour": [round(float(p_slice[k]), 3) for k in contour_idx] if len(p_slice) else [0.0, 0.0],
                }
            )
            si_cur = end_si
        else:
            si_cur += 1

    # 7. Layer 1: 4拍フレーズ（1小節）単位の「主役度（Musical Saliency）」＋ヒステリシス判定
    song_mean = {p: float(np.mean(slot_lvl[p])) for p in SALIENCY_PARTS}
    song_std = {p: max(0.10, float(np.std(slot_lvl[p]))) for p in SALIENCY_PARTS}

    n_bars = max(1, int(math.ceil(total_beats / 4.0)))
    phrase_focus: list[dict[str, Any]] = []
    prev_primary: str | None = None

    for bar_i in range(n_bars):
        b0 = bar_i * 4
        b1 = min(total_beats, b0 + 4)
        s0 = b0 * 4
        s1 = min(n_slots, b1 * 4)
        if s1 <= s0:
            continue

        voc_ratio = float(np.mean(slot_voc_vad[s0:s1] >= 0.18))
        raw_scores: dict[str, float] = {}
        for p in SALIENCY_PARTS:
            lv = slot_lvl[p][s0:s1]
            at = slot_atk[p][s0:s1]
            rl = slot_rel[p][s0:s1]
            mean_lv = float(np.mean(lv))
            mean_rl = float(np.mean(rl))
            if mean_lv < 0.03 and float(np.max(at)) < 0.12:
                raw_scores[p] = 0.0
                continue
            # 飛び出し度（曲平均より今どれだけ前に出ているか）
            z_prom = float(np.clip(0.5 + (mean_lv - song_mean[p]) / song_std[p] * 0.26, 0.0, 1.0))
            # 動きの情報量（アタックの強さ＋強弱の抑揚）
            act_sc = float(np.clip(0.60 * float(np.percentile(at, 85)) + 0.40 * float(np.std(lv)) * 3.2, 0.0, 1.0))
            # 実エネルギー比（極小パートが相対正規化だけで勝たないようにする）
            rel_sc = float(np.clip(mean_rl / 0.28, 0.0, 1.0))
            sc = 0.36 * mean_lv + 0.24 * z_prom + 0.24 * act_sc + 0.16 * rel_sc

            # 聴覚心理プライア（ユーザー選択: ボーカル主体重視、非ボーカル区間では楽器主役へ即切替！）
            if p == "vocals":
                if voc_ratio >= 0.28 and mean_lv >= 0.18:
                    sc += 0.22 + 0.10 * voc_ratio
                elif voc_ratio < 0.12:
                    sc *= 0.45
            elif p == "drums":
                # ドラム単体主張・フィルイン密集（1拍内に強い打撃が集中）を評価
                drm_hits = float(np.mean(at >= 0.32))
                if drm_hits >= 0.35 and voc_ratio < 0.30:
                    sc += 0.12
                elif drm_hits >= 0.50:
                    sc += 0.08
            elif p == "guitar":
                mean_gs = float(np.mean(slot_gtr_share[s0:s1]))
                if mean_gs >= 0.42 and voc_ratio < 0.35:
                    sc += 0.11
                elif mean_gs < 0.25:
                    sc *= 0.55
            elif p == "lead":
                if voc_ratio < 0.35 and mean_lv >= 0.24:
                    sc += 0.09
            elif p == "bass":
                # ベースが他の上モノを引かせて前に出たとき（ベースソロ・Aメロのベース跳ね）にしっかり主役浮上！
                other_top = max(float(np.mean(slot_lvl["vocals"][s0:s1])), float(np.mean(slot_lvl["guitar"][s0:s1])), float(np.mean(slot_lvl["lead"][s0:s1])))
                if mean_lv >= 0.26 and mean_lv >= other_top * 0.85:
                    sc += 0.16
                elif voc_ratio < 0.20 and act_sc >= 0.42:
                    sc += 0.08

            # ちらつき防止の軽いヒステリシス（ただし歌が新しく入った／抜けた境界では即追従）
            if prev_primary == p and not (p != "vocals" and voc_ratio >= 0.40) and not (p == "vocals" and voc_ratio < 0.15):
                sc += 0.055
            raw_scores[p] = max(0.0, sc)

        tot_sc = sum(raw_scores.values())
        if tot_sc <= 1e-6:
            weights = {p: 0.20 for p in SALIENCY_PARTS}
            primary_stem = "drums"
            secondary_stem = "vocals"
        else:
            weights = {p: round(raw_scores[p] / tot_sc, 3) for p in SALIENCY_PARTS}
            ranked = sorted(SALIENCY_PARTS, key=lambda p: raw_scores[p], reverse=True)
            primary_stem = ranked[0]
            secondary_stem = ranked[1]

        prev_primary = primary_stem
        phrase_focus.append(
            {
                "bar": bar_i + 1,
                "beat_start": b0,
                "beat_end": b1,
                "primary_stem": primary_stem,
                "secondary_stem": secondary_stem,
                "vocal_ratio": round(voc_ratio, 3),
                "weights": weights,
            }
        )

    # 8. Layer 2: 16分スロット単位の主役決定・瞬間割り込み・ユニゾンキメ・salient_events 構築
    pf_by_bar = {int(pf["bar"]) - 1: pf for pf in phrase_focus}
    slot_dominant_stem: list[str] = ["drums"] * n_slots
    slot_salience = np.zeros(n_slots, dtype=np.float64)
    slot_sustain_out = np.zeros(n_slots, dtype=np.float64)
    slot_pitch_out = np.zeros(n_slots, dtype=np.float64)
    slot_is_unison = np.zeros(n_slots, dtype=bool)
    salient_events: list[dict[str, Any]] = []

    for si in range(n_slots):
        b_f = si * 0.25
        bar_i = min(n_bars - 1, si // 16)
        pf = pf_by_bar.get(bar_i)
        prim = str(pf["primary_stem"]) if pf else "vocals"
        w_bar = (pf.get("weights") or {}) if pf else {}

        # 独立4系統（vocals, drums, bass, upper=max(guitar, lead)）の同時強アタックによるユニゾンキメ判定
        upper_atk = max(float(slot_atk["guitar"][si]), float(slot_atk["lead"][si]))
        sys_atks = [
            float(slot_atk["vocals"][si]),
            float(slot_atk["drums"][si]),
            float(slot_atk["bass"][si]),
            upper_atk,
        ]
        strong_cnt = sum(1 for v in sys_atks if v >= 0.42)
        is_unison = bool(strong_cnt >= 2 and max(sys_atks) >= 0.50)

        voc_a = float(slot_atk["vocals"][si])
        voc_sus = float(voc_sustain_b[si])
        voc_act = bool(slot_voc_vad[si] >= 0.18)

        # スロット単位のパート別スコア
        part_sc: dict[str, float] = {}
        for p in SALIENCY_PARTS:
            a_p = float(slot_atk[p][si])
            l_p = float(slot_lvl[p][si])
            wp = float(w_bar.get(p, 0.20))
            base = (0.68 * a_p + 0.32 * l_p) * (0.62 + 0.78 * wp)
            if p == prim:
                base *= 1.15
            part_sc[p] = base

        # 瞬間オーバーライド規則:
        # 1) ボーカルの明瞭な語頭発音・ロングトーン開始は最優先でボーカル主役（歌の食い・入りを逃さない！）
        if voc_a >= 0.28 or (voc_sus >= 1.0 and voc_a >= 0.16):
            dom = "vocals"
            sal_v = max(part_sc["vocals"], 0.78 * voc_a + 0.22 * float(slot_voc_vad[si]) + (0.14 if voc_sus >= 1.0 else 0.0))
        # 2) 全員のキメ（複数パート同時強アタック）
        elif is_unison:
            dom = "unison"
            sal_v = min(1.0, max(sys_atks) * 0.92 + 0.12)
        # 3) ボーカル主役フレーズだが「歌の隙間（発音なし＆無声）」→ 裏で強い楽器アタック（ドラムフィル/ギター/ベース）に瞬間バトンタッチ！
        elif prim == "vocals" and (not voc_act) and voc_a < 0.16:
            inst_best = max(("drums", "guitar", "lead", "bass"), key=lambda p: part_sc[p])
            dom = inst_best
            sal_v = max(part_sc[inst_best], float(slot_atk[inst_best][si]) * 0.85)
        else:
            dom = max(SALIENCY_PARTS, key=lambda p: part_sc[p])
            sal_v = max(part_sc[dom], float(slot_atk[dom][si]) * 0.82)

        sal_v = float(np.clip(sal_v, 0.0, 1.0))
        if dom == "vocals":
            sus_here = voc_sus
            pitch_here = float(slot_voc_pitch[si])
            atk_here = voc_a
        elif dom == "guitar":
            sus_here = float(gtr_sustain_b[si])
            pitch_here = float(slot_lead_pitch[si])
            atk_here = float(slot_atk["guitar"][si])
        elif dom == "lead":
            sus_here = float(lead_sustain_b[si])
            pitch_here = float(slot_lead_pitch[si])
            atk_here = float(slot_atk["lead"][si])
        elif dom == "bass":
            sus_here = 0.0
            pitch_here = float(slot_bas_pitch[si])
            atk_here = float(slot_atk["bass"][si])
        elif dom == "unison":
            sus_here = voc_sus if voc_sus >= 1.0 else max(float(gtr_sustain_b[si]), float(lead_sustain_b[si]))
            pitch_here = float(slot_voc_pitch[si]) if voc_act else float(slot_lead_pitch[si])
            atk_here = float(max(sys_atks))
        else:  # drums
            sus_here = 0.0
            pitch_here = float(slot_voc_pitch[si]) if voc_act else float(slot_lead_pitch[si])
            atk_here = float(slot_atk["drums"][si])

        slot_dominant_stem[si] = dom
        slot_salience[si] = sal_v
        slot_sustain_out[si] = sus_here
        slot_pitch_out[si] = pitch_here
        slot_is_unison[si] = is_unison

        sub_phase = si % 4
        is_syncopation = bool(sub_phase in (1, 3) or (sub_phase == 2 and dom == "vocals" and voc_a >= 0.30))
        if sal_v >= 0.22 or is_unison or sus_here >= 1.0:
            salient_events.append(
                {
                    "beat": round(b_f, 3),
                    "stem": dom,
                    "phrase_stem": prim,
                    "salience": round(sal_v, 3),
                    "attack": round(float(np.clip(atk_here, 0.0, 1.0)), 3),
                    "sustain_beats": round(sus_here, 3),
                    "pitch": round(pitch_here, 3),
                    "is_syncopation": is_syncopation,
                    "is_unison": is_unison,
                    "vocal_active": voc_act,
                    "drum_accent": round(float(slot_atk["drums"][si]), 3),
                }
            )

    # 9. 曲全体のパート別主役分布サマリー
    pf_counts = {p: 0 for p in SALIENCY_PARTS}
    for pf in phrase_focus:
        pf_counts[pf["primary_stem"]] = pf_counts.get(pf["primary_stem"], 0) + 1
    n_pf = max(1, len(phrase_focus))
    stem_focus_pct = {p: round(100.0 * pf_counts[p] / n_pf, 1) for p in SALIENCY_PARTS}

    ev_counts: dict[str, int] = {}
    for ev in salient_events:
        st_name = str(ev["stem"])
        ev_counts[st_name] = ev_counts.get(st_name, 0) + 1

    stem_analysis = {
        "mode": "demucs_6stem",
        "model": model_name,
        "parts": list(SALIENCY_PARTS),
        "phrase_focus_pct": stem_focus_pct,
        "salient_event_count": len(salient_events),
        "salient_event_by_stem": ev_counts,
        "vocal_sustain_span_count": len(vocal_sustain_spans),
        "unison_event_count": int(np.sum(slot_is_unison)),
        "mean_presence": {p: round(float(np.mean(slot_lvl[p])), 3) for p in SALIENCY_PARTS},
    }

    return {
        "stem_analysis": stem_analysis,
        "phrase_focus": phrase_focus,
        "salient_events": salient_events,
        "vocal_sustain_spans": vocal_sustain_spans,
        # analyze_audio.py の beat_features / sub_events 高精度化用スロット・フレーム配列
        "slot_arrays": {
            "lvl": slot_lvl,
            "atk": slot_atk,
            "kick": slot_kick,
            "snare": slot_snare,
            "hat": slot_hat,
            "voc_vad": slot_voc_vad,
            "voc_pitch": slot_voc_pitch,
            "lead_pitch": slot_lead_pitch,
            "dominant_stem": slot_dominant_stem,
            "salience": slot_salience,
            "sustain_beats": slot_sustain_out,
            "pitch": slot_pitch_out,
            "is_unison": slot_is_unison,
        },
        "frame_arrays": {
            "voc_lvl": voc_lvl,
            "drm_lvl": drm_lvl,
            "bas_lvl": bas_lvl,
            "gtr_lvl": gtr_lvl,
            "lead_lvl": lead_lvl_eff,
            "kick_rms": kick_rms_n,
            "snare_rms": snare_rms_n,
            "voc_pitch": voc_pitch,
            "lead_pitch": lead_pitch,
            "voc_vad": voc_vad,
        },
    }


def build_saliency_from_beat_features(
    beat_features: list[dict[str, Any]],
    sections: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """音源分離未実行時（--no-stems や旧 analysis.json）向けの完全互換フォールバック主役度推定。"""
    if not beat_features:
        return {
            "stem_analysis": {
                "mode": "hpss_fallback",
                "model": "none",
                "parts": list(SALIENCY_PARTS),
                "phrase_focus_pct": {p: 0.0 for p in SALIENCY_PARTS},
                "salient_event_count": 0,
                "salient_event_by_stem": {},
                "vocal_sustain_span_count": 0,
                "unison_event_count": 0,
                "mean_presence": {p: 0.0 for p in SALIENCY_PARTS},
            },
            "phrase_focus": [],
            "salient_events": [],
            "vocal_sustain_spans": [],
        }

    bf_map = {int(bf["beat"]): bf for bf in beat_features}
    max_beat = max(bf_map.keys()) + 1
    n_bars = max(1, int(math.ceil(max_beat / 4.0)))
    sec_by_beat: dict[int, str] = {}
    for s in sections or []:
        r = str(s.get("role", "verse"))
        for b in range(int(s.get("beat_start", 0)), int(s.get("beat_end", 0))):
            sec_by_beat[b] = r

    phrase_focus: list[dict[str, Any]] = []
    salient_events: list[dict[str, Any]] = []
    vocal_sustain_spans: list[dict[str, Any]] = []
    prev_prim: str | None = None

    for bar_i in range(n_bars):
        b0 = bar_i * 4
        b1 = min(max_beat, b0 + 4)
        chunk = [bf_map[b] for b in range(b0, b1) if b in bf_map]
        if not chunk:
            continue
        m_voc = float(np.mean([float(c.get("vocal", 0.0)) for c in chunk]))
        m_drm = float(np.mean([float(c.get("drum_active", 0.0)) for c in chunk]))
        m_bas = float(np.mean([float(c.get("bass", 0.0)) for c in chunk]))
        m_brt = float(np.mean([float(c.get("brightness", 0.0)) for c in chunk]))
        m_hrm = float(np.mean([float(c.get("harmonic", 0.0)) for c in chunk]))
        m_fill = float(np.mean([float(c.get("fill_score", 0.0)) for c in chunk]))
        role_b = sec_by_beat.get(b0, "verse")

        voc_ratio = float(np.mean([1.0 if float(c.get("vocal", 0.0)) >= 0.34 else 0.0 for c in chunk]))
        sc_map = {
            "vocals": m_voc * (1.28 if (voc_ratio >= 0.25 and role_b not in ("intro", "solo")) else 0.72),
            "drums": m_drm * (1.12 if (m_fill >= 0.35 or role_b == "intro") else 0.88),
            "guitar": m_hrm * m_brt * (1.25 if role_b == "solo" else 0.90),
            "lead": m_hrm * (0.95 if role_b in ("intro", "solo", "outro") else 0.72),
            "bass": m_bas * (1.10 if (m_voc < 0.34 and m_drm < 0.55) else 0.74),
        }
        if prev_prim in sc_map:
            sc_map[prev_prim] += 0.05
        tot = max(1e-6, sum(sc_map.values()))
        weights = {p: round(sc_map[p] / tot, 3) for p in SALIENCY_PARTS}
        ranked = sorted(SALIENCY_PARTS, key=lambda p: sc_map[p], reverse=True)
        prim, sec = ranked[0], ranked[1]
        prev_prim = prim

        phrase_focus.append(
            {
                "bar": bar_i + 1,
                "beat_start": b0,
                "beat_end": b1,
                "primary_stem": prim,
                "secondary_stem": sec,
                "vocal_ratio": round(voc_ratio, 3),
                "weights": weights,
            }
        )

        # スロット単位のフォールバック salient_events
        for bf in chunk:
            b_int = int(bf["beat"])
            if bf.get("is_musical_rest"):
                continue
            sus_run = int(bf.get("melody_sustain_run", 0))
            v_lvl = float(bf.get("vocal", 0.0))
            b_lvl = float(bf.get("bass", 0.0))
            for se in bf.get("sub_events") or []:
                sub = float(se.get("sub", 0.0))
                kf = float(se.get("kick", 0.0))
                sf = float(se.get("snare", 0.0))
                mf = float(se.get("melody", 0.0))
                st = float(se.get("str", 0.0))
                pi = float(se.get("pitch", 0.0))
                drm_a = max(kf, sf)
                is_uni = bool(drm_a >= 0.48 and mf >= 0.42)
                if mf >= 0.32 and v_lvl >= 0.34 and prim == "vocals":
                    dom = "vocals"
                    sal_v = min(1.0, 0.65 * mf + 0.35 * v_lvl)
                    atk_v = mf
                elif is_uni:
                    dom = "unison"
                    sal_v = min(1.0, max(drm_a, mf, st))
                    atk_v = max(drm_a, mf)
                elif drm_a >= max(mf, 0.34):
                    dom = "drums"
                    sal_v = min(1.0, 0.72 * drm_a + 0.28 * st)
                    atk_v = drm_a
                elif mf >= 0.28:
                    dom = "vocals" if v_lvl >= 0.38 else ("guitar" if prim == "guitar" else "lead")
                    sal_v = min(1.0, 0.68 * mf + 0.32 * st)
                    atk_v = mf
                elif b_lvl >= 0.45 and st >= 0.28:
                    dom = "bass"
                    sal_v = min(1.0, 0.60 * st + 0.40 * b_lvl)
                    atk_v = st
                else:
                    continue

                sus_b = float(min(3.5, sus_run)) if (sub == 0.0 and sus_run >= 2 and dom in ("vocals", "lead", "guitar")) else 0.0
                if sal_v >= 0.24 or is_uni or sus_b >= 1.0:
                    salient_events.append(
                        {
                            "beat": round(b_int + sub, 3),
                            "stem": dom,
                            "phrase_stem": prim,
                            "salience": round(sal_v, 3),
                            "attack": round(atk_v, 3),
                            "sustain_beats": round(sus_b, 3),
                            "pitch": round(pi, 3),
                            "is_syncopation": bool(abs((sub * 4.0) % 2.0 - 1.0) < 0.05),
                            "is_unison": is_uni,
                            "vocal_active": bool(v_lvl >= 0.34),
                            "drum_accent": round(drm_a, 3),
                        }
                    )

    # フォールバック時のボーカル持続スパン抽出
    b_cur = 0
    while b_cur < max_beat:
        bf = bf_map.get(b_cur)
        if bf and (not bf.get("is_musical_rest")) and int(bf.get("melody_sustain_run", 0)) >= 2 and float(bf.get("vocal", 0.0)) >= 0.34:
            run_len = min(4, int(bf["melody_sustain_run"]))
            p_list = [float(bf_map[k].get("melody_h", 0.0)) for k in range(b_cur, min(max_beat, b_cur + run_len)) if k in bf_map]
            vocal_sustain_spans.append(
                {
                    "start_beat": float(b_cur),
                    "end_beat": float(b_cur + run_len),
                    "duration_beats": float(run_len),
                    "strength": round(float(bf.get("sustain", 0.4)), 3),
                    "pitch_start": round(p_list[0], 3) if p_list else 0.0,
                    "pitch_end": round(p_list[-1], 3) if p_list else 0.0,
                    "pitch_contour": [round(x, 3) for x in p_list[:5]] if p_list else [0.0, 0.0],
                }
            )
            b_cur += run_len
        else:
            b_cur += 1

    pf_counts = {p: 0 for p in SALIENCY_PARTS}
    for pf in phrase_focus:
        pf_counts[pf["primary_stem"]] += 1
    n_pf = max(1, len(phrase_focus))
    ev_counts: dict[str, int] = {}
    for ev in salient_events:
        ev_counts[ev["stem"]] = ev_counts.get(ev["stem"], 0) + 1

    return {
        "stem_analysis": {
            "mode": "hpss_fallback",
            "model": "none",
            "parts": list(SALIENCY_PARTS),
            "phrase_focus_pct": {p: round(100.0 * pf_counts[p] / n_pf, 1) for p in SALIENCY_PARTS},
            "salient_event_count": len(salient_events),
            "salient_event_by_stem": ev_counts,
            "vocal_sustain_span_count": len(vocal_sustain_spans),
            "unison_event_count": sum(1 for ev in salient_events if ev.get("is_unison")),
            "mean_presence": {
                "vocals": round(float(np.mean([float(bf.get("vocal", 0.0)) for bf in beat_features])), 3),
                "drums": round(float(np.mean([float(bf.get("drum_active", 0.0)) for bf in beat_features])), 3),
                "guitar": 0.0,
                "lead": round(float(np.mean([float(bf.get("harmonic", 0.0)) for bf in beat_features])), 3),
                "bass": round(float(np.mean([float(bf.get("bass", 0.0)) for bf in beat_features])), 3),
            },
        },
        "phrase_focus": phrase_focus,
        "salient_events": salient_events,
        "vocal_sustain_spans": vocal_sustain_spans,
    }
