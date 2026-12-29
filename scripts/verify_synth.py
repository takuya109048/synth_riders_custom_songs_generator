"""生成済み .synth ファイルを入念に検査するスクリプト（OGG実波形との同期・無音・内部整合性）。"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from synth_mapping_helper import analysis as smh_analysis
from synth_mapping_helper import synth_format


def detect_sound_bounds(y: np.ndarray, sr: int, threshold_rms: float = 0.008) -> tuple[float, float]:
    """音声波形から最初の有音時刻・最後の有音時刻（秒）を検出する。"""
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=256)
    nz = np.where(rms > threshold_rms)[0]
    if len(nz) == 0:
        return -1.0, -1.0
    return float(times[nz[0]]), float(times[nz[-1]])


def detect_physical_attacks(y: np.ndarray, sr: int) -> np.ndarray:
    """高時間分解能（hop=128 検出 + hop=64 ≈ 2.9ms RMS 25% 立ち上がり）で
    同梱 OGG 波形から真の物理アタック時刻列（秒）を抽出する (v18)。
    """
    hop_det = 128
    hop_rms = 64
    oenv = librosa.onset.onset_strength(y=y, sr=sr, hop_length=hop_det)
    pks = librosa.onset.onset_detect(onset_envelope=oenv, sr=sr, hop_length=hop_det, backtrack=False)
    if len(pks) == 0:
        return np.array([], dtype=np.float64)
    rms_hi = librosa.feature.rms(y=y, frame_length=256, hop_length=hop_rms)[0]
    rms_ref = max(float(np.percentile(rms_hi, 95)), 1e-5)
    vals = oenv[pks]
    thr = float(np.percentile(vals, 45))
    out: list[float] = []
    for pk in pks:
        if float(oenv[pk]) < thr:
            continue
        c64 = int(pk) * 2
        lo = max(0, c64 - 16)
        hi = min(len(rms_hi), c64 + 6)
        seg = rms_hi[lo:hi]
        if len(seg) < 4:
            continue
        pk_r = int(np.argmax(seg))
        v_pk = float(seg[pk_r])
        if v_pk < rms_ref * 0.10:
            continue
        v_min = float(np.min(seg[: pk_r + 1]))
        lvl50 = v_min + 0.50 * (v_pk - v_min)
        ar = pk_r
        while ar > 0 and float(seg[ar - 1]) >= lvl50:
            ar -= 1
        out.append((lo + ar) * hop_rms / float(sr))
    return np.sort(np.asarray(out, dtype=np.float64))


def verify_synth_strict(
    synth_path: Path,
    *,
    max_leading_silence_sec: float = 2.5,
    max_trailing_silence_sec: float = 4.5,
    max_first_note_diff_sec: float = 0.15,
    max_drift_median_ms: float = 18.0,
    require_zero_offset_meta: bool = True,
    expected_difficulties: dict[str, Any] | None = None,
    strict_grid: bool = False,
) -> dict[str, Any]:
    """同梱OGG実波形と全ノーツ・壁・ブックマークの整合性を7観点で入念に検査する。"""
    if not synth_path.is_file():
        raise FileNotFoundError(f".synth ファイルが見つかりません: {synth_path}")

    errors: list[str] = []
    warnings: list[str] = []

    # 1. SynthFile 往復読み込み
    loaded = synth_format.SynthFile.from_synth(synth_path)
    if loaded.errors:
        errors.append(f"SynthFile.from_synth パースエラー: {loaded.errors}")
    if expected_difficulties is not None:
        for name, spec in expected_difficulties.items():
            if name not in loaded.difficulties:
                errors.append(f"[{name}] 往復読み込み後に難易度が欠落しました")
                continue
            counts = loaded.difficulties[name].get_counts()
            heads = spec.get("notes", [])
            rails = sum(bool(n.get("rail")) for n in heads)
            expected = {"notes": len(heads) - rails, "rails": rails, "walls": len(spec.get("walls", []))}
            for key, target in expected.items():
                if counts[key]["total"] != target:
                    errors.append(f"[{name}] {key} 件数が元譜面と不一致: {counts[key]['total']} != {target}")

    with zipfile.ZipFile(synth_path) as zf:
        names = set(zf.namelist())
        if "beatmap.meta.bin" not in names or "track.data.json" not in names:
            errors.append(f"必須ファイル不足: {sorted(names)}")
        bm_raw = zf.read("beatmap.meta.bin")
        td_raw = zf.read("track.data.json")
        if not bm_raw.startswith(b"\xef\xbb\xbf"):
            warnings.append("beatmap.meta.bin に UTF-8 BOM がありません")
        if not td_raw.startswith(b"\xff\xfe"):
            warnings.append("track.data.json に UTF-16 LE BOM がありません")
        bm = json.loads(bm_raw.decode("utf-8-sig"))
        ogg_bytes = zf.read(bm["AudioName"])

    bpm = float(bm["BPM"])
    spb = 60.0 / bpm
    meta_offset_ms = int(bm["Offset"])

    # 2. Offset 二重適用防止チェック
    if require_zero_offset_meta and meta_offset_ms != 0:
        errors.append(
            f"beatmap.meta.bin の Offset が 0 ではありません ({meta_offset_ms}ms)。"
            "二重加算リスクを避けるため音源側をトリムして Offset=0 に統一してください。"
        )

    # 3. 同梱 OGG 実波形の無音長チェック
    ainfo = sf.info(io.BytesIO(ogg_bytes))
    audio_dur = float(ainfo.duration)
    y_full, sr_full = librosa.load(io.BytesIO(ogg_bytes), sr=22050, mono=True)
    first_sound_s, last_sound_s = detect_sound_bounds(y_full, sr_full, threshold_rms=0.008)
    leading_silence_s = first_sound_s
    trailing_silence_s = max(0.0, audio_dur - last_sound_s)

    if first_sound_s < 0:
        errors.append("同梱 OGG 音源が完全無音です")
    else:
        if leading_silence_s > max_leading_silence_sec:
            errors.append(
                f"冒頭無音が長すぎます: {leading_silence_s:.3f}s (上限 {max_leading_silence_sec:.3f}s)"
            )
        if trailing_silence_s > max_trailing_silence_sec:
            warnings.append(
                f"末尾無音がやや長めです: {trailing_silence_s:.3f}s (目安 {max_trailing_silence_sec:.3f}s)"
            )

    # 4. 実波形から高分解能・物理アタック立ち上がり (v18: hop=128 + RMS25%@hop=64) を検出
    #    ※旧 hop=512 backtrack=False の「遅れ同士の自己比較」を完全廃止！
    strong_onsets = detect_physical_attacks(y_full, sr_full)

    diff_reports: dict[str, Any] = {}
    for diff_name, dc in loaded.difficulties.items():
        track = bm["Track"][diff_name]
        note_heads: list[float] = []
        max_key_pos_diff = 0.0
        max_wall_key_pos_diff = 0.0
        hand_pts: dict[int, list[tuple[float, float, float]]] = {0: [], 1: []}

        # 5. 内部時刻の二重整合性 & 終端チェック
        for key_str, items in track.items():
            t_key = float(key_str) / 64.0 * spb
            for n in items:
                t_pos = float(n["Position"][2]) / 20.0
                diff_kp = abs(t_pos - t_key)
                if diff_kp > max_key_pos_diff:
                    max_key_pos_diff = diff_kp
                if diff_kp > 0.01:
                    errors.append(f"[{diff_name}] key/Position[2] 不一致: {n['Id']} diff={diff_kp:.4f}s")
                if t_pos < 0.0:
                    errors.append(f"[{diff_name}] 負の時刻のノート: {n['Id']} ({t_pos:.3f}s)")
                if t_pos > audio_dur:
                    errors.append(f"[{diff_name}] 音声終端超過ノート: {n['Id']} ({t_pos:.3f}s > {audio_dur:.3f}s)")
                note_heads.append(t_pos)

                prev_t = t_pos
                for seg in n["Segments"] or []:
                    st = float(seg[2]) / 20.0
                    if st <= prev_t:
                        errors.append(f"[{diff_name}] レール節の時刻が非単調: {n['Id']} ({st:.3f}s <= {prev_t:.3f}s)")
                    if st > audio_dur:
                        errors.append(f"[{diff_name}] 音声終端超過レール節: {n['Id']} ({st:.3f}s > {audio_dur:.3f}s)")
                    prev_t = st

                ntype = int(n["Type"])
                if ntype in (0, 1):
                    gx = float(n["Position"][0]) / 0.1365
                    gy = float(n["Position"][1]) / 0.1365
                    hand_pts[ntype].append((t_pos, gx, gy))

        for wcat in ("Slides", "Crouchs", "Squares", "Triangles"):
            for w in bm[wcat][diff_name]:
                wt_key = float(w["time"]) / 64.0 * spb
                wt_pos = float(w["position"][2]) / 20.0
                wx_pos = float(w["position"][0])
                wy_pos = float(w["position"][1])
                wd = abs(wt_pos - wt_key)
                if wd > max_wall_key_pos_diff:
                    max_wall_key_pos_diff = wd
                if wd > 0.02:
                    errors.append(f"[{diff_name}] 壁 time/position[2] 不一致: {wcat} diff={wd:.4f}s")
                if wt_pos < 0.0 or wt_pos > audio_dur:
                    errors.append(f"[{diff_name}] 範囲外の壁: {wcat} ({wt_pos:.3f}s)")
                # 壁の回避可能性チェック（エディタ標準位置 position=(0,0) からの極端な逸脱を検知）
                if wcat == "Crouchs" and wy_pos < -0.18:
                    errors.append(
                        f"[{diff_name}] 回避不能な crouch 壁 (position[1]={wy_pos:.3f}m < -0.18m, t={wt_pos:.2f}s)"
                    )
                if wcat == "Slides":
                    stype = int(w.get("slideType", -1))
                    if stype == 0 and wx_pos < -0.15:  # wall_right が中央側へ越境
                        errors.append(f"[{diff_name}] 中央越境した wall_right (position[0]={wx_pos:.3f}m, t={wt_pos:.2f}s)")
                    elif stype == 1 and wx_pos > 0.15:  # wall_left が中央側へ越境
                        errors.append(f"[{diff_name}] 中央越境した wall_left (position[0]={wx_pos:.3f}m, t={wt_pos:.2f}s)")
                    elif abs(wy_pos) > 0.25:
                        errors.append(f"[{diff_name}] 縦ズレ過大な Slide 壁 (position[1]={wy_pos:.3f}m, t={wt_pos:.2f}s)")

        note_heads.sort()
        first_note_s = note_heads[0] if note_heads else -1.0
        last_note_s = note_heads[-1] if note_heads else -1.0
        first_note_diff = abs(first_note_s - first_sound_s) if (first_note_s >= 0 and first_sound_s >= 0) else -1.0

        # 5b. 厳密な音楽グリッド＆整数 Track キー一致チェック (v20: 140+ BPM は 16分グリッド厳守・32分/小数キー 0件！)
        off_grid_count = 0
        non_int_keys = sum(1 for k in track.keys() if not str(k).isdigit())
        if require_zero_offset_meta and non_int_keys > 0:
            errors.append(
                f"[{diff_name}] beatmap.meta.bin の Track キーに非整数キーが {non_int_keys} 件あります（整数拍リードイン必須）"
            )
        if first_note_s >= 0:
            for nt in note_heads:
                rel_beat = (nt - first_note_s) / spb
                if strict_grid:
                    # v20 では先頭ごとずれた譜面も検出するため、絶対拍で検査する。
                    if abs(nt / spb * 4 - round(nt / spb * 4)) > 1e-4:
                        off_grid_count += 1
                elif bpm >= 140.0:
                    err_4 = abs(rel_beat * 4.0 - round(rel_beat * 4.0))
                    if err_4 > 0.025:
                        off_grid_count += 1
                else:
                    err_8 = abs(rel_beat * 8.0 - round(rel_beat * 8.0))
                    err_6 = abs(rel_beat * 6.0 - round(rel_beat * 6.0))
                    if min(err_8, err_6) > 0.035:
                        off_grid_count += 1
            if off_grid_count > 0:
                grid_label = "16分グリッド(1/4拍)" if strict_grid or bpm >= 140.0 else "音楽グリッド(1/8拍・1/6拍3連)"
                errors.append(
                    f"[{diff_name}] {grid_label}から外れた非音楽的タイミングのノートが "
                    f"{off_grid_count}/{len(note_heads)} 件あります（音ズレ原因）"
                )

        # 5c. SMH公式物理警告チェック（spiral_breakdown / spiral_distortion / head_area）
        smh_warns = smh_analysis.warnings(dc, last_beat=audio_dur / spb)
        from collections import Counter as _Counter
        smh_wc = _Counter(w.type for w in smh_warns)
        if smh_wc.get("spiral_breakdown", 0) > 0:
            errors.append(f"[{diff_name}] SMH公式警告: 到達不可能 spiral_breakdown が {smh_wc['spiral_breakdown']} 件")
        if smh_wc.get("spiral_distortion", 0) > 0:
            errors.append(f"[{diff_name}] SMH公式警告: 過遠距離 spiral_distortion が {smh_wc['spiral_distortion']} 件")
        if smh_wc.get("head_area", 0) > 0:
            errors.append(f"[{diff_name}] SMH公式警告: 顔面視界ブロック head_area が {smh_wc['head_area']} 件")

        # 6. 先頭ノートと実音開始の一致チェック
        if first_note_s >= 0 and first_sound_s >= 0 and first_note_diff > max_first_note_diff_sec:
            errors.append(
                f"[{diff_name}] 先頭ノート({first_note_s:.3f}s)と実音開始({first_sound_s:.3f}s)の差が過大: "
                f"{first_note_diff:.3f}s > {max_first_note_diff_sec:.3f}s"
            )

        # 7. 区間別ドリフト検査（同梱OGG高分解能物理アタック立ち上がり vs 先頭ノート基準BPMグリッド）
        #    ※signed = grid_time - sound_time (+ms = ノーツが遅れ, -ms = ノーツが早い)
        drift_segments: list[dict[str, Any]] = []
        global_attack_bias_ms = 0.0
        if first_note_s >= 0 and len(strong_onsets) >= 20:
            usable_dur = max(10.0, last_sound_s - first_sound_s)
            all_phase = -((((strong_onsets - first_note_s + spb / 4.0) % (spb / 2.0)) - spb / 4.0) * 1000.0)
            global_attack_bias_ms = round(float(np.median(all_phase)), 1)
            if abs(global_attack_bias_ms) > 15.0:
                errors.append(
                    f"[{diff_name}] 同梱OGG物理アタックに対する全体タイミングバイアスが過大: {global_attack_bias_ms:+.1f}ms (> ±15.0ms)"
                )
            n_seg = 4
            for i in range(n_seg):
                t0 = first_sound_s + usable_dur * (i / n_seg)
                t1 = first_sound_s + usable_dur * ((i + 1) / n_seg)
                seg_onsets = strong_onsets[(strong_onsets >= t0) & (strong_onsets < t1)]
                if len(seg_onsets) < 8:
                    continue
                phase = -((((seg_onsets - first_note_s + spb / 4.0) % (spb / 2.0)) - spb / 4.0))
                med_ms = float(np.median(phase)) * 1000.0
                hit_25 = float(np.mean(np.abs(phase) < 0.025)) * 100.0
                hit_40 = float(np.mean(np.abs(phase) < 0.040)) * 100.0
                drift_segments.append(
                    {
                        "range_sec": [round(t0, 1), round(t1, 1)],
                        "onsets": int(len(seg_onsets)),
                        "median_signed_err_ms": round(med_ms, 1),
                        "within_25ms_pct": round(hit_25, 1),
                        "within_40ms_pct": round(hit_40, 1),
                    }
                )
                if abs(med_ms) > max_drift_median_ms:
                    errors.append(
                        f"[{diff_name}] 区間 {t0:.1f}-{t1:.1f}s の物理アタック位相ドリフトが過大: {med_ms:+.1f}ms (> ±{max_drift_median_ms:.0f}ms)"
                    )

        # 高速大ジャンプ検査
        fast_moves = 0
        for pts in hand_pts.values():
            pts.sort()
            for (t1, x1, y1), (t2, x2, y2) in zip(pts, pts[1:]):
                dt = t2 - t1
                dist = float(np.hypot(x2 - x1, y2 - y1))
                if 0 < dt < 0.45 and dist > 4.0:
                    fast_moves += 1

        counts = dc.get_counts()
        diff_reports[diff_name] = {
            "notes": counts["notes"]["total"],
            "rails": counts["rails"]["total"],
            "walls": counts["walls"]["total"],
            "first_note_sec": round(first_note_s, 3),
            "last_note_sec": round(last_note_s, 3),
            "first_note_vs_sound_diff_ms": round(first_note_diff * 1000.0, 1),
            "non_int_track_keys": non_int_keys,
            "off_16th_grid_notes": off_grid_count,
            "max_key_pos_diff_ms": round(max_key_pos_diff * 1000.0, 2),
            "max_wall_key_pos_diff_ms": round(max_wall_key_pos_diff * 1000.0, 2),
            "fast_moves": fast_moves,
            "global_attack_bias_ms": global_attack_bias_ms,
            "drift_segments": drift_segments,
        }

    report: dict[str, Any] = {
        "file": str(synth_path),
        "bpm": bpm,
        "meta_offset_ms": meta_offset_ms,
        "audio_duration_sec": round(audio_dur, 3),
        "audio_first_sound_sec": round(first_sound_s, 3),
        "audio_last_sound_sec": round(last_sound_s, 3),
        "leading_silence_sec": round(leading_silence_s, 3),
        "trailing_silence_sec": round(trailing_silence_s, 3),
        "difficulties": diff_reports,
        "warnings": warnings,
        "errors": errors,
        "passed": len(errors) == 0,
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=".synth ファイルの無音・同期・整合性を入念に検査")
    parser.add_argument("synth", type=Path, help="検査対象の .synth ファイル")
    args = parser.parse_args()

    report = verify_synth_strict(args.synth)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
