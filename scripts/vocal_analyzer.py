"""音響心理ベース「ボーカル音節・P-center・声量・持続・フレーズ」専用解析エンジン (v17)。

`htdemucs_6s` により分離されたクリーンなボーカル単体波形（S/N +60dB超）から、
従来の単純スペクトルフラックス＋YINピッチ飛び誤爆＋90ms窓滲みを完全に廃止し、
人間が実際に「歌に合わせて手を叩く・体を動かす」音節単位のボーカル楽譜（`vocal_notes`）と
歌唱フレーズ構造（`vocal_phrases`）を高精度抽出する。

設計の 5 原則:
  1. 高時間分解能（hop=256 ≈ 11.6ms @ 22050Hz）と絶対存在ゲート（ミックス基準）＋曲内ボーカル dB 基準。
  2. フォルマント帯域（220〜3800Hz）SuperFlux（ビブラート耐性）＋母音エンベロープ立上り微分＋
     厳格4条件ゲート付きレガート音程遷移のみを融合し、語尾の消え際・息継ぎ誤爆をゼロにする。
  3. 音響心理 P-center（Perceptual Center）補正: 子音の先行（20〜45ms）から母音エネルギーの芯
     （立上り 50% 到達点）へ重心を移動し、人間の打感ジャストへ一致させる。
  4. 発音（Onset）・知覚声量（Loudness / Intensity）・伸び長（Sustain）・音程（Pitch）・
     息継ぎ休符（Breath / Rest）を完全に独立した物理量として抽出・出力する。
  5. 16分グリッドへのヒステリシス量子化（表拍/8分裏拍の自然な揺れを誤って16分へ逃がさない）と、
     「1音節＝1スロットのみ発火（滲みゼロ）」のクリーンなスロット配列を提供する。
"""

from __future__ import annotations

import math
from typing import Any

import librosa
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter, maximum_filter1d, median_filter
from scipy.signal import find_peaks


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


def _snap_vocal_to_musical_grid(
    b_musical: float,
    spb: float,
    *,
    allow_16th: bool = True,
) -> tuple[float, str, float]:
    """v20 音楽的リズムグリッド量子化（4分・8分主軸＋明確な16分食いのみ許可、32分・3連は完全撤廃！）。

    人間の歌の自然なレイドバック補正済み連続拍 b_musical を受け取り、
    曲のドラム・ベース・リフと完全に一体化する 4分/8分/16分グリッドのみへスナップする。
    """
    b8 = round(b_musical * 2.0) / 2.0
    err8_ms = abs(b_musical - b8) * spb * 1000.0
    # 8分拍（.00 / .50）から ±42ms 以内なら迷わず 8分拍へロック！（ビートとのヨレを完全根絶！）
    if (not allow_16th) or err8_ms <= 42.0:
        return round(b8, 4), "8th", err8_ms

    b16 = round(b_musical * 4.0) / 4.0
    err16_ms = abs(b_musical - b16) * spb * 1000.0
    if err16_ms + 8.0 < err8_ms:
        kind16 = "8th" if (int(round(b16 * 4.0)) % 2 == 0) else "16th"
        return round(b16, 4), kind16, err16_ms
    return round(b8, 4), "8th", err8_ms


def analyze_vocal_transcription(
    y_voc: np.ndarray,
    y_mix: np.ndarray,
    *,
    sr: int,
    bpm: float,
    offset_sec: float,
    total_beats: int,
    hop_length: int = 256,
) -> dict[str, Any]:
    """分離ボーカル波形から音節単位の楽譜 (`vocal_notes`)・フレーズ (`vocal_phrases`)・
    高解像度 16 分スロット配列（滲みゼロの onset / 連続声量 / 有声マスク / 伸び長 / 音程）を抽出する。
    """
    spb = 60.0 / max(40.0, float(bpm))
    n_slots = max(1, int(total_beats) * 4)

    empty_slots = {
        "onset": np.zeros(n_slots, dtype=np.float64),
        "loudness": np.zeros(n_slots, dtype=np.float64),
        "intensity": np.zeros(n_slots, dtype=np.float64),
        "sounding": np.zeros(n_slots, dtype=bool),
        "vad": np.zeros(n_slots, dtype=np.float64),
        "sustain_beats": np.zeros(n_slots, dtype=np.float64),
        "pitch": np.zeros(n_slots, dtype=np.float64),
        "is_strong": np.zeros(n_slots, dtype=bool),
        "is_phrase_start": np.zeros(n_slots, dtype=bool),
        "is_phrase_end": np.zeros(n_slots, dtype=bool),
        "note_index": np.full(n_slots, -1, dtype=np.int32),
    }

    if y_voc.size < 2048 or float(np.max(np.abs(y_voc))) < 1e-5:
        return {
            "vocal_notes": [],
            "vocal_phrases": [],
            "vocal_sustain_spans": [],
            "vocal_summary": {
                "note_count": 0,
                "phrase_count": 0,
                "longtone_count": 0,
                "strong_note_count": 0,
                "pcenter_shift_median_ms": 0.0,
                "grid_err_median_ms": 0.0,
                "active_ratio": 0.0,
            },
            "slot_arrays": empty_slots,
        }

    # 1. 高時間分解能 STFT & Mel (hop=256 ≈ 11.6ms @ 22050Hz)
    n_fft = 1024
    y_voc_f = y_voc.astype(np.float32)
    y_mix_f = y_mix.astype(np.float32)

    S_stft = np.abs(librosa.stft(y_voc_f, n_fft=n_fft, hop_length=hop_length))
    n_frames = S_stft.shape[1]
    ft = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length)
    dt_frame = hop_length / float(sr)  # ~0.0116s
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    voc_rms = _align_len(
        librosa.feature.rms(y=y_voc_f, frame_length=n_fft, hop_length=hop_length)[0], n_frames
    )
    mix_rms = _align_len(
        librosa.feature.rms(y=y_mix_f, frame_length=n_fft, hop_length=hop_length)[0], n_frames
    )
    mix_ref = max(float(np.percentile(mix_rms, 92)), 1e-4)
    voc_rel = voc_rms / mix_ref

    # 母音フォルマント帯域（240〜3600Hz）の RMS ＝ 人間の聴感上の「声の大きさ・母音の芯」
    vowel_mask = (freqs >= 240.0) & (freqs <= 3600.0)
    vowel_rms = np.sqrt(np.mean(S_stft[vowel_mask] ** 2, axis=0) + 1e-12)
    # 歯擦音・息ノイズ帯域（4500〜9500Hz）比で無声子音のみの誤発火を抑制
    sibilant_mask = (freqs >= 4500.0) & (freqs <= min(9500.0, sr * 0.48))
    sib_rms = np.sqrt(np.mean(S_stft[sibilant_mask] ** 2, axis=0) + 1e-12) if np.any(sibilant_mask) else np.zeros(n_frames)

    # ボーカル存在区間のみで基準 0dB (v95) を定義（インストが長い曲での過正規化を防止）
    active_ref_mask = voc_rel >= 0.045
    if int(np.sum(active_ref_mask)) < 25:
        return {
            "vocal_notes": [],
            "vocal_phrases": [],
            "vocal_sustain_spans": [],
            "vocal_summary": {
                "note_count": 0,
                "phrase_count": 0,
                "longtone_count": 0,
                "strong_note_count": 0,
                "pcenter_shift_median_ms": 0.0,
                "grid_err_median_ms": 0.0,
                "active_ratio": 0.0,
            },
            "slot_arrays": empty_slots,
        }

    v95 = max(float(np.percentile(vowel_rms[active_ref_mask], 95)), 1e-5)
    vr95 = max(float(np.percentile(voc_rms[active_ref_mask], 95)), 1e-5)
    vowel_db = 20.0 * np.log10(np.maximum(vowel_rms, 1e-8) / v95)
    voc_db = 20.0 * np.log10(np.maximum(voc_rms, 1e-8) / vr95)

    # 調波性（フラットネスが低いほど声らしい）
    voc_flat = _align_len(
        librosa.feature.spectral_flatness(S=S_stft + 1e-10)[0], n_frames
    )
    tonality = np.clip(1.0 - voc_flat * 5.0, 0.0, 1.0)

    # 知覚ラウドネス (0..1): -32dB -> 0.0, +2dB -> 1.0
    loud_abs = np.clip((vowel_db + 32.0) / 34.0, 0.0, 1.0) * np.clip((voc_rel - 0.020) / 0.08, 0.0, 1.0)
    # 真の歌唱有声マスク（息継ぎ無音・極小リークを明確に遮断）
    is_sounding = (vowel_db > -26.5) & (voc_db > -28.0) & (voc_rel > 0.032) & (tonality >= 0.12)
    voc_vad = np.clip(loud_abs * (0.45 + 0.55 * tonality), 0.0, 1.0)
    voc_vad = np.where(is_sounding, voc_vad, 0.0)

    # 2. 3成分ハイブリッド音節オンセット検出関数（ビブラート・語尾消え際誤爆ゼロ設計！）
    # (2a) フォルマント帯域（180〜4200Hz）SuperFlux（周波数3ビン最大フィルタでビブラート偽陽性を除去）
    S_mel = librosa.feature.melspectrogram(
        y=y_voc_f, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=64, fmin=180.0, fmax=4200.0
    )
    S_mel = S_mel[:, :n_frames] if S_mel.shape[1] >= n_frames else np.pad(S_mel, ((0, 0), (0, n_frames - S_mel.shape[1])))
    mel_ref = max(float(np.percentile(S_mel[:, active_ref_mask], 99)), 1e-7)
    S_mel_db = 10.0 * np.log10(np.maximum(S_mel, 1e-10) / mel_ref)
    S_01 = np.clip((S_mel_db + 42.0) / 42.0, 0.0, 1.0)
    S_maxf = maximum_filter(S_01, size=(3, 1))
    lag_f = 3  # ~35ms: 子音→母音の立ち上がりを鋭く捉えつつフレーム雑音を抑制
    sf_diff = np.zeros_like(S_01)
    sf_diff[:, lag_f:] = np.maximum(0.0, S_01[:, lag_f:] - S_maxf[:, :-lag_f])
    # フォルマント中心（300〜3000Hz）へ高重み
    mel_freqs = librosa.mel_frequencies(n_mels=64, fmin=180.0, fmax=4200.0)
    band_w = np.where((mel_freqs >= 280.0) & (mel_freqs <= 3200.0), 1.25, 0.65)[:, None]
    superflux_raw = np.sum(sf_diff * band_w, axis=0) / float(np.sum(band_w))
    sf_hi = max(float(np.percentile(superflux_raw[active_ref_mask], 98.5)), 1e-5)
    superflux_n = np.clip(superflux_raw / sf_hi, 0.0, 1.5)

    # (2b) 母音エネルギー立上り（音節頭・子音→母音爆発・強拍アクセントの核心！）
    vowel_env = gaussian_filter1d(np.clip((vowel_db + 34.0) / 34.0, 0.0, 1.0), sigma=0.8)
    env_rise = np.zeros(n_frames, dtype=np.float64)
    env_rise[lag_f:] = np.maximum(0.0, vowel_env[lag_f:] - vowel_env[:-lag_f])
    er_hi = max(float(np.percentile(env_rise[active_ref_mask], 98.5)), 1e-5)
    env_rise_n = np.clip(env_rise / er_hi, 0.0, 1.5)

    # (2c) 厳格4条件ゲート付きレガート音程遷移（スラー音節移動のみ捕捉・消え際誤爆100%ゼロ！）
    pitch_norm = np.zeros(n_frames, dtype=np.float64)
    midi_med = np.full(n_frames, np.nan, dtype=np.float64)
    legato_jump_n = np.zeros(n_frames, dtype=np.float64)
    try:
        f0 = librosa.yin(
            y_voc_f,
            fmin=95.0,
            fmax=min(1050.0, sr * 0.45),
            sr=sr,
            frame_length=2048,
            hop_length=hop_length,
        )
        f0 = _align_len(f0, n_frames)
        # 厳格な有声・高確信ピッチマスク（声の消え際・息・無声子音を完全除外）
        valid_f0 = (
            is_sounding
            & (vowel_db > -18.5)
            & (tonality >= 0.35)
            & (sib_rms < vowel_rms * 1.15)
            & np.isfinite(f0)
            & (f0 >= 100.0)
            & (f0 <= 980.0)
        )
        if int(np.sum(valid_f0)) >= 12:
            midi_raw = np.full(n_frames, np.nan, dtype=np.float64)
            midi_raw[valid_f0] = 69.0 + 12.0 * np.log2(np.maximum(f0[valid_f0], 1e-3) / 440.0)
            vidx = np.where(valid_f0)[0]
            midi_interp = np.interp(np.arange(n_frames), vidx, midi_raw[vidx])
            midi_med = median_filter(midi_interp, size=5)
            v_vals = midi_med[valid_f0]
            p10 = float(np.percentile(v_vals, 10))
            p90 = float(np.percentile(v_vals, 90))
            span = max(4.0, p90 - p10)
            pitch_norm = np.clip(2.0 * (midi_med - p10) / span - 1.0, -1.0, 1.0)
            pitch_norm = np.where(is_sounding, pitch_norm, 0.0)
            pitch_norm = gaussian_filter1d(pitch_norm, sigma=1.6, mode="nearest")

            # レガート音程遷移: 前3フレームと後3フレームが両方とも安定有声・音量維持・1.6〜10.5半音移動時のみ！
            win = 3
            for i in range(win + 1, n_frames - win - 1):
                if not (
                    np.all(valid_f0[i - win : i])
                    and np.all(valid_f0[i + 1 : i + 1 + win])
                ):
                    continue
                # 消え際厳禁: 遷移後の声量が遷移前より 3.5dB 以上落ちていれば却下！
                if float(np.mean(vowel_db[i + 1 : i + 1 + win])) < float(np.mean(vowel_db[i - win : i])) - 3.5:
                    continue
                pre_m = midi_med[i - win : i]
                post_m = midi_med[i + 1 : i + 1 + win]
                # 両側が安定音程（ビブラート崩れ・ノイズ飛びでない）
                if float(np.std(pre_m)) > 0.70 or float(np.std(post_m)) > 0.70:
                    continue
                diff_semi = abs(float(np.median(post_m)) - float(np.median(pre_m)))
                if 1.65 <= diff_semi <= 10.5:
                    legato_jump_n[i] = min(1.0, (diff_semi - 1.40) / 3.2)
    except Exception:
        pass

    # 3成分合成＋局所ベースライン引き＋「直後母音実在ゲート」（消え際ゼロ保証！）
    odf_raw = 0.58 * superflux_n + 0.34 * env_rise_n + 0.32 * legato_jump_n
    # レガート単独発火でも直後母音が強い場合は活かす
    odf_raw = np.maximum(odf_raw, 0.52 * legato_jump_n)
    odf_smooth = gaussian_filter1d(odf_raw, sigma=1.15)
    # 局所中央値ベースライン（約0.8秒窓）を薄く引いてノイズ底を抑える
    local_floor = median_filter(odf_smooth, size=max(15, int(round(0.75 / dt_frame)) | 1))
    odf_clean = np.maximum(0.0, odf_smooth - local_floor * 0.35)

    # 発音成立ゲート: ピーク直後 12〜80ms の間に必ず明確な母音エネルギーが存在すること！
    future_vowel_db = maximum_filter1d(vowel_db, size=7, origin=-3)
    future_rel = maximum_filter1d(voc_rel, size=7, origin=-3)
    odf_gated = np.where((future_vowel_db > -22.5) & (future_rel > 0.042), odf_clean, 0.0)

    # 曲全体正規化（上位99% = 1.0）
    nz_odf = odf_gated[odf_gated > 1e-4]
    odf_scale = max(float(np.percentile(nz_odf, 99.0)) if len(nz_odf) >= 10 else 1.0, 1e-4)
    odf_norm = np.clip(odf_gated / odf_scale, 0.0, 1.25)

    # 3. 1音節 = 1点の厳密ピーク検出 + 高分解能（hop=128 ≈ 5.8ms）母音立ち上がり芯 (rise35%) 精密測定 (v18)
    # 最小音節間隔: 16分音符の 0.85 倍、かつ最低 78ms（早口16分も拾いつつ1音節の二重検出を防止）
    min_dist_sec = max(0.078, min(0.115, spb * 0.22))
    min_dist_frames = max(6, int(round(min_dist_sec / dt_frame)))
    peaks, props = find_peaks(
        odf_norm,
        height=0.175,
        prominence=0.078,
        distance=min_dist_frames,
    )

    # 高分解能フォルマント帯域（240〜3600Hz）母音 RMS（hop=128 ≈ 5.8ms）で二重遅延なしの真の立ち上がり芯を計測
    hop_hi = 128
    S_hi = np.abs(librosa.stft(y_voc_f, n_fft=512, hop_length=hop_hi))
    freqs_hi = librosa.fft_frequencies(sr=sr, n_fft=512)
    vmask_hi = (freqs_hi >= 240.0) & (freqs_hi <= 3600.0)
    vowel_rms_hi = np.sqrt(np.mean(S_hi[vmask_hi] ** 2, axis=0) + 1e-12)
    ft_hi = librosa.frames_to_time(np.arange(len(vowel_rms_hi)), sr=sr, hop_length=hop_hi)

    raw_notes: list[dict[str, Any]] = []
    pcenter_shifts_ms: list[float] = []

    for idx_k, pk in enumerate(peaks):
        pk_i = int(pk)
        next_pk_i = int(peaks[idx_k + 1]) if (idx_k + 1 < len(peaks)) else n_frames - 1
        t_pk = float(ft[pk_i])

        # --- v18 母音立ち上がり芯（Sharp Vowel-Attack 35% 到達点）測定 ---
        # レガート単独遷移（音量谷がない音程変化）は逆走すると前音節頭へ戻るため t_pk を維持する
        is_pure_legato = bool(legato_jump_n[pk_i] >= 0.42 and superflux_n[pk_i] < 0.26 and env_rise_n[pk_i] < 0.25)
        if is_pure_legato:
            t_pc = t_pk
        else:
            t_next_lim = float(ft[max(pk_i + 1, next_pk_i - 1)]) if (idx_k + 1 < len(peaks)) else (t_pk + 0.080)
            hi_lo = max(0, int(np.searchsorted(ft_hi, t_pk - 0.048)))
            hi_hi = min(len(vowel_rms_hi), int(np.searchsorted(ft_hi, min(t_pk + 0.055, t_next_lim))))
            if hi_hi - hi_lo >= 4:
                seg_hi = vowel_rms_hi[hi_lo:hi_hi]
                c_rel = int(np.clip(int(np.searchsorted(ft_hi[hi_lo:hi_hi], t_pk)), 0, len(seg_hi) - 1))
                # t_pk 付近から後ろの局所母音ピークを探し、そこから逆走して 35% 立ち上がり点へ着地
                pk_search_lo = max(0, c_rel - 2)
                pk_rel = pk_search_lo + int(np.argmax(seg_hi[pk_search_lo:]))
                v_pk = float(seg_hi[pk_rel])
                v_min = float(np.min(seg_hi[: pk_rel + 1]))
                if v_pk > v_min * 1.25:
                    lvl35 = v_min + 0.35 * (v_pk - v_min)
                    r35 = pk_rel
                    while r35 > 0 and float(seg_hi[r35 - 1]) >= lvl35:
                        r35 -= 1
                    t_cand = float(ft_hi[hi_lo + r35])
                    # 異常飛び防止クランプ [-38ms, +24ms]
                    t_pc = float(np.clip(t_cand, t_pk - 0.038, t_pk + 0.024))
                else:
                    t_pc = t_pk
            else:
                t_pc = t_pk

        pc_i = int(np.clip(int(np.searchsorted(ft, t_pc)), 0, n_frames - 1))
        if t_pc < offset_sec - spb * 0.25:
            continue
        pcenter_shifts_ms.append((t_pc - t_pk) * 1000.0)

        # --- 音節の終了位置（sustain）計測 ---
        # 母音ピーク強度を音節先頭 0..160ms（または次音節まで）から測定
        body_end_i = min(n_frames, next_pk_i, pc_i + int(round(0.165 / dt_frame)))
        body_end_i = max(pc_i + 1, body_end_i)
        note_vdb_peak = float(np.max(vowel_db[pc_i:body_end_i]))
        note_loud_abs = float(np.percentile(loud_abs[pc_i:body_end_i], 80))

        # もし母音ボディ自体が極小なら偽陽性（息の音・語尾抜け・カス音節）として厳密破棄 (v20)
        atk_val_pre = float(np.clip(odf_norm[pk_i], 0.0, 1.0))
        if note_vdb_peak < -20.0 or note_loud_abs < 0.24 or (note_loud_abs < 0.36 and atk_val_pre < 0.34):
            continue

        # 音の伸び終了点: 次の音節の 25ms 手前、または音量がピークから -11.5dB 以下 / 絶対 -25dB 以下へ落ちた点
        drop_thresh_db = max(-25.5, note_vdb_peak - 11.5)
        max_sus_i = min(n_frames - 1, max(pc_i + 1, next_pk_i - 2), pc_i + int(round(4.0 * spb / dt_frame)))
        end_i = pc_i + 1
        below_cnt = 0
        while end_i < max_sus_i:
            if vowel_db[end_i] < drop_thresh_db or (not is_sounding[end_i]):
                below_cnt += 1
                if below_cnt >= 3:  # 約35ms連続で落ちたら音節終了（瞬間ビブラート谷は無視）
                    end_i = max(pc_i + 1, end_i - 2)
                    break
            else:
                below_cnt = 0
            end_i += 1
        t_end = float(ft[min(n_frames - 1, end_i)])
        sus_beats = max(0.15, (t_end - t_pc) / spb)

        # 音節の代表音程（母音部の中央値）
        p_slice = pitch_norm[pc_i : max(pc_i + 1, min(end_i, body_end_i))]
        m_slice = midi_med[pc_i : max(pc_i + 1, min(end_i, body_end_i))]
        m_valid = m_slice[np.isfinite(m_slice)]
        p_norm_val = float(np.median(p_slice)) if len(p_slice) else 0.0
        p_midi_val = float(np.median(m_valid)) if len(m_valid) else 0.0

        # 局所相対ラウドネス（前後 ±3.5 秒の有声区間に対する相対的な張り上げ度）
        loc_w = int(round(3.5 / dt_frame))
        loc_lo = max(0, pc_i - loc_w)
        loc_hi = min(n_frames, pc_i + loc_w)
        loc_snd = loud_abs[loc_lo:loc_hi][is_sounding[loc_lo:loc_hi]]
        if len(loc_snd) >= 12:
            loc_p25 = float(np.percentile(loc_snd, 25))
            loc_p88 = float(np.percentile(loc_snd, 88))
            loud_rel = float(np.clip((note_loud_abs - loc_p25) / max(0.10, loc_p88 - loc_p25), 0.0, 1.0))
        else:
            loud_rel = note_loud_abs

        atk_val = float(np.clip(odf_norm[pk_i], 0.0, 1.0))
        b_raw = (t_pc - offset_sec) / spb
        raw_notes.append(
            {
                "pk_i": pk_i,
                "pc_i": pc_i,
                "end_i": end_i,
                "time_sec": t_pc,
                "end_sec": t_end,
                "b_raw": b_raw,
                "sustain_beats": sus_beats,
                "onset_strength": atk_val,
                "loudness_abs": note_loud_abs,
                "loudness_rel": loud_rel,
                "pitch_norm": p_norm_val,
                "pitch_midi": p_midi_val,
            }
        )

    if not raw_notes:
        return {
            "vocal_notes": [],
            "vocal_phrases": [],
            "vocal_sustain_spans": [],
            "vocal_summary": {
                "note_count": 0,
                "phrase_count": 0,
                "longtone_count": 0,
                "strong_note_count": 0,
                "pcenter_shift_median_ms": 0.0,
                "grid_err_median_ms": 0.0,
                "active_ratio": round(float(np.mean(is_sounding)), 3),
            },
            "slot_arrays": empty_slots,
        }

    # 4. v20: 人間の歌の自然なレイドバック（ドラム拍に対する後ろノリ中央値）を自動推定して
    #    「音楽的意図拍（b_musical）」を求め、曲のビート（4分/8分/16分）と完全に一体化させる！
    raw_b_arr = np.array([rn["b_raw"] for rn in raw_notes], dtype=np.float64)
    err_to_8th_s = ((((raw_b_arr * 2.0 + 0.5) % 1.0) - 0.5) / 2.0) * spb
    near8_ms = err_to_8th_s[np.abs(err_to_8th_s) <= 0.070] * 1000.0
    raw_phase_med_ms = float(np.median(near8_ms)) if len(near8_ms) >= 10 else float(np.median(err_to_8th_s)) * 1000.0
    layback_comp_ms = float(np.clip(raw_phase_med_ms, -8.0, 26.0))
    layback_beats = (layback_comp_ms / 1000.0) / spb

    # 5. フレーズ分割（息継ぎ無音ギャップ >= 0.30s、または音節間隔 >= 0.85s）＆強弱スコア (intensity) 算出
    for idx_n, rn in enumerate(raw_notes):
        if idx_n == 0:
            rn["is_phrase_start"] = True
        else:
            prev_n = raw_notes[idx_n - 1]
            silence_gap = rn["time_sec"] - prev_n["end_sec"]
            ioi_prev = rn["time_sec"] - prev_n["time_sec"]
            rn["is_phrase_start"] = bool(silence_gap >= 0.30 or ioi_prev >= 0.85)
        if idx_n == len(raw_notes) - 1:
            rn["is_phrase_end"] = True
        else:
            next_n = raw_notes[idx_n + 1]
            silence_after = next_n["time_sec"] - rn["end_sec"]
            ioi_next = next_n["time_sec"] - rn["time_sec"]
            rn["is_phrase_end"] = bool(silence_after >= 0.30 or ioi_next >= 0.85)

    # v20: 各音節を 100% 4分/8分/16分グリッド（32分・3連ゼロ！）へスナップし、
    #      16分スロット単位（si = round(beat * 4)）でクリーンに衝突解決する
    grid_errs_ms: list[float] = []
    grid_kind_counts: dict[str, int] = {"8th": 0, "16th": 0}
    snapped_by_si: dict[int, dict[str, Any]] = {}

    for idx_rn, rn in enumerate(raw_notes):
        b_mus = float(rn["b_raw"]) - layback_beats
        b_grid, g_kind, err_ms = _snap_vocal_to_musical_grid(b_mus, spb, allow_16th=True)
        si = int(round(b_grid * 4.0))
        if si < 0 or si >= n_slots or b_grid < 0.0 or b_grid >= float(total_beats):
            continue

        # もし直前の実音節と実際の間隔が 16分 (0.18〜0.34拍) なのに同一8分スロットへ衝突した場合は
        # 早口16分語感ペアとして隣接16分スロット (si+1) へ自然に展開する！
        if si in snapped_by_si:
            prev_obj = snapped_by_si[si]
            raw_gap_b = float(rn["b_raw"]) - float(prev_obj["raw_beat"])
            if 0.18 <= raw_gap_b <= 0.36 and (si + 1) < n_slots and ((si + 1) not in snapped_by_si):
                si = si + 1
                b_grid = round(si * 0.25, 4)
                g_kind = "8th" if (si % 2 == 0) else "16th"
                err_ms = abs(b_mus - b_grid) * spb * 1000.0

        grid_errs_ms.append(err_ms)

        p_hi_bonus = max(0.0, rn["pitch_norm"]) * 0.06
        ph_bonus = 0.05 if rn["is_phrase_start"] else 0.0
        sus_bonus = 0.05 if rn["sustain_beats"] >= 1.15 else 0.0
        intensity = float(
            np.clip(
                0.50 * rn["loudness_abs"]
                + 0.30 * rn["loudness_rel"]
                + 0.14 * rn["onset_strength"]
                + p_hi_bonus
                + ph_bonus
                + sus_bonus,
                0.0,
                1.0,
            )
        )
        end_b_grid = round((b_grid + rn["sustain_beats"]) * 4.0) / 4.0
        end_b_grid = min(float(total_beats), max(b_grid + 0.25, end_b_grid))
        sus_grid = round(end_b_grid - b_grid, 3)

        note_obj = {
            "beat": round(b_grid, 4),
            "raw_beat": round(rn["b_raw"], 4),
            "grid_kind": g_kind,
            "grid_err_ms": round(err_ms, 1),
            "time_sec": round(rn["time_sec"], 4),
            "end_beat": round(end_b_grid, 3),
            "sustain_beats": sus_grid,
            "raw_sustain_beats": round(rn["sustain_beats"], 3),
            "onset_strength": round(rn["onset_strength"], 3),
            "loudness": round(rn["loudness_abs"], 3),
            "loudness_rel": round(rn["loudness_rel"], 3),
            "intensity": round(intensity, 3),
            "pitch_norm": round(rn["pitch_norm"], 3),
            "pitch_midi": round(rn["pitch_midi"], 1),
            "is_phrase_start": bool(rn["is_phrase_start"]),
            "is_phrase_end": bool(rn["is_phrase_end"]),
            "is_longtone": bool(rn["sustain_beats"] >= 1.05),
            "is_strong": bool(intensity >= 0.68),
            "_si": si,
        }

        if si not in snapped_by_si:
            snapped_by_si[si] = note_obj
        else:
            prev_obj = snapped_by_si[si]
            if note_obj["intensity"] > prev_obj["intensity"]:
                if prev_obj["is_phrase_start"]:
                    note_obj["is_phrase_start"] = True
                snapped_by_si[si] = note_obj

    sorted_sis = sorted(snapped_by_si.keys())
    # 子音前触れ二重検出の吸収: 0.26拍 (≈88ms) 以内の直後に明確な本命音節があり前側が弱い場合は統合除去！
    cleaned_sis: list[int] = []
    for k_i, si_k in enumerate(sorted_sis):
        obj = snapped_by_si[si_k]
        if k_i + 1 < len(sorted_sis):
            nxt = snapped_by_si[sorted_sis[k_i + 1]]
            dt_b = float(nxt["beat"]) - float(obj["beat"])
            if dt_b <= 0.26 and (dt_b * spb) <= 0.095:
                is_weak_pre = (
                    (obj["onset_strength"] < 0.38 and nxt["onset_strength"] >= obj["onset_strength"] + 0.10)
                    or (obj["loudness"] < 0.56 and nxt["loudness"] >= obj["loudness"] + 0.16)
                    or (dt_b * spb <= 0.062 and nxt["intensity"] >= obj["intensity"])
                )
                if is_weak_pre:
                    if obj["is_phrase_start"]:
                        nxt["is_phrase_start"] = True
                    continue
        cleaned_sis.append(si_k)
    sorted_sis = cleaned_sis

    vocal_notes: list[dict[str, Any]] = []
    for k_i, si_k in enumerate(sorted_sis):
        obj = snapped_by_si[si_k]
        if k_i + 1 < len(sorted_sis):
            next_b = snapped_by_si[sorted_sis[k_i + 1]]["beat"]
            if obj["end_beat"] > next_b:
                obj["end_beat"] = round(next_b, 4)
                obj["sustain_beats"] = round(max(0.25, obj["end_beat"] - obj["beat"]), 3)
                obj["is_longtone"] = bool(obj["sustain_beats"] >= 1.0 and obj["raw_sustain_beats"] >= 0.95)
        gk = str(obj.get("grid_kind", "8th"))
        grid_kind_counts[gk] = grid_kind_counts.get(gk, 0) + 1
        vocal_notes.append(obj)

    # 強弱のダイナミックレンジ校正（曲内で明確に「弱 30% / 中 38% / 強 32%」のメリハリがつく知覚スケール！）
    if len(vocal_notes) >= 20:
        # 絶対声量(48%) + 局所相対声量(26%) + アタック(16%) + 高音/フレーズ頭/ロングトーン(10%) で順位付け
        raw_i = np.array([n["intensity"] for n in vocal_notes], dtype=np.float64)
        p10 = float(np.percentile(raw_i, 10))
        p92 = float(np.percentile(raw_i, 92))
        span_i = max(0.18, p92 - p10)
        cal_vals: list[float] = []
        for n in vocal_notes:
            # 0.10..0.98 へ自然なS字レンジ展開しつつ、絶対的に静かな声は強拍へ上げない
            lin = float(np.clip((n["intensity"] - p10) / span_i, 0.0, 1.0))
            cal_i = float(np.clip(0.25 * n["intensity"] + 0.75 * (0.12 + 0.86 * lin), 0.0, 1.0))
            if n["loudness"] < 0.36:
                cal_i = min(cal_i, 0.42)
            elif n["loudness"] < 0.55:
                cal_i = min(cal_i, 0.66)
            cal_vals.append(cal_i)
        cal_arr = np.array(cal_vals, dtype=np.float64)
        # 上位約 32〜36% を本命強拍 (is_strong) とする（サビ絶唱・フレーズ頭・張り上げがくっきり際立つ！）
        strong_cut = float(np.clip(np.percentile(cal_arr, 66), 0.68, 0.80))
        for n, cv in zip(vocal_notes, cal_vals):
            n["intensity"] = round(cv, 3)
            n["is_strong"] = bool(cv >= strong_cut and n["loudness"] >= 0.45)

    # 6. 歌唱フレーズ一覧 (`vocal_phrases`) とロングトーンスパン一覧 (`vocal_sustain_spans`) の構築
    vocal_phrases: list[dict[str, Any]] = []
    cur_ph: list[dict[str, Any]] = []
    for vn in vocal_notes:
        if cur_ph and vn["is_phrase_start"]:
            peak_n = max(cur_ph, key=lambda x: x["intensity"])
            vocal_phrases.append(
                {
                    "start_beat": cur_ph[0]["beat"],
                    "end_beat": cur_ph[-1]["end_beat"],
                    "note_count": len(cur_ph),
                    "mean_loudness": round(float(np.mean([x["loudness"] for x in cur_ph])), 3),
                    "max_loudness": round(float(max(x["loudness"] for x in cur_ph)), 3),
                    "peak_beat": peak_n["beat"],
                }
            )
            cur_ph = [vn]
        else:
            cur_ph.append(vn)
    if cur_ph:
        peak_n = max(cur_ph, key=lambda x: x["intensity"])
        vocal_phrases.append(
            {
                "start_beat": cur_ph[0]["beat"],
                "end_beat": cur_ph[-1]["end_beat"],
                "note_count": len(cur_ph),
                "mean_loudness": round(float(np.mean([x["loudness"] for x in cur_ph])), 3),
                "max_loudness": round(float(max(x["loudness"] for x in cur_ph)), 3),
                "peak_beat": peak_n["beat"],
            }
        )

    vocal_sustain_spans: list[dict[str, Any]] = []
    for vn in vocal_notes:
        if vn["is_longtone"] and vn["sustain_beats"] >= 1.0:
            t0_sp = offset_sec + vn["beat"] * spb
            t1_sp = offset_sec + vn["end_beat"] * spb
            f0_i = int(np.clip(np.searchsorted(ft, t0_sp), 0, n_frames - 1))
            f1_i = int(np.clip(np.searchsorted(ft, t1_sp), f0_i + 1, n_frames))
            ps = pitch_norm[f0_i:f1_i]
            c_idx = np.linspace(0, max(0, len(ps) - 1), min(5, max(2, len(ps)))).astype(int)
            vocal_sustain_spans.append(
                {
                    "start_beat": vn["beat"],
                    "end_beat": vn["end_beat"],
                    "duration_beats": vn["sustain_beats"],
                    "strength": vn["loudness"],
                    "intensity": vn["intensity"],
                    "pitch_start": round(float(ps[0]), 3) if len(ps) else vn["pitch_norm"],
                    "pitch_end": round(float(ps[-1]), 3) if len(ps) else vn["pitch_norm"],
                    "pitch_contour": [round(float(ps[k]), 3) for k in c_idx] if len(ps) else [vn["pitch_norm"], vn["pitch_norm"]],
                }
            )

    # 7. 16分スロット配列の構築（★滲みゼロ：onset は vocal_notes の正確な1点のみに立てる！）
    slot_onset = np.zeros(n_slots, dtype=np.float64)
    slot_loud = np.zeros(n_slots, dtype=np.float64)
    slot_int = np.zeros(n_slots, dtype=np.float64)
    slot_snd = np.zeros(n_slots, dtype=bool)
    slot_vad = np.zeros(n_slots, dtype=np.float64)
    slot_sus = np.zeros(n_slots, dtype=np.float64)
    slot_pitch = np.zeros(n_slots, dtype=np.float64)
    slot_strong = np.zeros(n_slots, dtype=bool)
    slot_ph_s = np.zeros(n_slots, dtype=bool)
    slot_ph_e = np.zeros(n_slots, dtype=bool)
    slot_nidx = np.full(n_slots, -1, dtype=np.int32)

    # 連続量（声量・有声・音程）は狭い窓 (±30ms) で正確にサンプリング
    w_s = min(0.032, spb * 0.10)
    for si in range(n_slots):
        ts = offset_sec + (si * 0.25) * spb
        i0 = int(np.searchsorted(ft, ts - w_s, side="left"))
        i1 = int(np.searchsorted(ft, ts + w_s, side="right"))
        if i1 > i0 and i0 < n_frames:
            sl_end = min(n_frames, i1)
            slot_loud[si] = float(np.mean(loud_abs[i0:sl_end]))
            slot_vad[si] = float(np.mean(voc_vad[i0:sl_end]))
            slot_snd[si] = bool(np.mean(is_sounding[i0:sl_end]) >= 0.40)
            slot_pitch[si] = float(np.mean(pitch_norm[i0:sl_end]))

    # 離散音節イベント（1音節＝1スロット厳守！滲みゼロ！）
    for ni, vn in enumerate(vocal_notes):
        si = int(vn.pop("_si"))
        vn.pop("_t24", None)
        if 0 <= si < n_slots:
            # onset 強度 = アタックと知覚声量の融合（本当に聴こえる音節の強さを直接反映！）
            val_on = float(np.clip(0.55 * vn["onset_strength"] + 0.45 * vn["intensity"], 0.25, 1.0))
            if val_on >= slot_onset[si]:
                slot_onset[si] = val_on
                slot_int[si] = float(vn["intensity"])
                slot_sus[si] = max(slot_sus[si], float(vn["sustain_beats"]))
                slot_pitch[si] = float(vn["pitch_norm"])
                slot_nidx[si] = ni
            slot_loud[si] = max(slot_loud[si], float(vn["loudness"]))
            slot_snd[si] = True
            slot_strong[si] = bool(slot_strong[si] or vn["is_strong"])
            slot_ph_s[si] = bool(slot_ph_s[si] or vn["is_phrase_start"])
            slot_ph_e[si] = bool(slot_ph_e[si] or vn["is_phrase_end"])

    # 発音のない持続中スロットには控えめな連続強弱のみ保持（onset は厳密に 0.0 のまま！）
    slot_int = np.where(slot_nidx >= 0, slot_int, slot_loud * 0.55)

    final_errs_ms = [float(n["grid_err_ms"]) for n in vocal_notes] if vocal_notes else [0.0]
    vocal_summary = {
        "mode": "vocal_musical_grid_v20",
        "note_count": len(vocal_notes),
        "phrase_count": len(vocal_phrases),
        "longtone_count": len(vocal_sustain_spans),
        "strong_note_count": sum(1 for n in vocal_notes if n["is_strong"]),
        "pcenter_shift_median_ms": round(float(np.median(pcenter_shifts_ms)) if pcenter_shifts_ms else 0.0, 1),
        "raw_phase_median_ms": round(raw_phase_med_ms, 1),
        "layback_comp_ms": round(layback_comp_ms, 1),
        "grid_err_median_ms": round(float(np.median(final_errs_ms)), 1),
        "grid_err_p90_ms": round(float(np.percentile(final_errs_ms, 90)), 1),
        "within_20ms_pct": round(float(np.mean(np.asarray(final_errs_ms) <= 20.0)) * 100.0, 1),
        "grid_kind_counts": grid_kind_counts,
        "active_ratio": round(float(np.mean(is_sounding)), 3),
    }

    return {
        "vocal_notes": vocal_notes,
        "vocal_phrases": vocal_phrases,
        "vocal_sustain_spans": vocal_sustain_spans,
        "vocal_summary": vocal_summary,
        "slot_arrays": {
            "onset": slot_onset,
            "loudness": slot_loud,
            "intensity": slot_int,
            "sounding": slot_snd,
            "vad": slot_vad,
            "sustain_beats": slot_sus,
            "pitch": slot_pitch,
            "is_strong": slot_strong,
            "is_phrase_start": slot_ph_s,
            "is_phrase_end": slot_ph_e,
            "note_index": slot_nidx,
        },
        "frame_arrays": {
            "ft": ft,
            "loud_abs": loud_abs,
            "voc_vad": voc_vad,
            "is_sounding": is_sounding,
            "pitch_norm": pitch_norm,
        },
    }
