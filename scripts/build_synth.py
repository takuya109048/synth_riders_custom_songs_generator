"""AI生成の譜面JSONからSynth Ridersカスタム曲(.synth)をビルドするスクリプト。"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from synth_mapping_helper import synth_format

sys.path.insert(0, str(Path(__file__).resolve().parent))
import verify_synth as verifier

REPO_ROOT = Path(__file__).resolve().parent.parent

VALID_NOTE_TYPES = set(synth_format.NOTE_TYPES)
VALID_DIFFICULTIES = set(synth_format.DIFFICULTIES)
VALID_WALL_TYPES = set(synth_format.WALL_TYPES.keys())


def slugify(text: str, max_len: int = 80) -> str:
    text = text.strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"\s+", " ", text).strip(" ._")
    return (text[:max_len].strip(" ._") or "untitled")


def load_cover_png(cover_path: Path | None, size: int = 512) -> bytes:
    """ジャケット画像を正方形PNGバイト列に変換して返す。"""
    if cover_path is None or not cover_path.is_file():
        return b""
    with Image.open(cover_path) as img:
        img = img.convert("RGB")
        w, h = img.size
        side = min(w, h)
        left = (w - side) // 2
        top = (h - side) // 2
        img = img.crop((left, top, left + side, top + side))
        img = img.resize((size, size), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


def find_ffmpeg_exe() -> str | None:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    local_app_data = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet"
    candidates = [
        local_app_data / "Links" / "ffmpeg.exe",
        *local_app_data.glob("Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"),
    ]
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


def convert_to_ogg_bytes(
    audio_path: Path,
    trim_start_sec: float = 0.0,
    trim_end_sec: float | None = None,
) -> bytes:
    """音声ファイルを必要に応じて無音カットし、FFmpegで高品質OGG(Vorbis q6)バイト列に変換する。"""
    if audio_path.suffix.lower() == ".ogg" and trim_start_sec <= 0.0 and trim_end_sec is None:
        return audio_path.read_bytes()
    ffmpeg_exe = find_ffmpeg_exe()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg が見つかりません。")

    cmd = [ffmpeg_exe, "-y", "-i", str(audio_path)]
    if trim_start_sec > 0.0:
        cmd += ["-ss", f"{trim_start_sec:.6f}"]
    if trim_end_sec is not None:
        cmd += ["-to", f"{trim_end_sec:.6f}"]
    cmd += [
        "-vn",
        "-c:a",
        "libvorbis",
        "-q:a",
        "6",
        "-f",
        "ogg",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return proc.stdout


def detect_audio_end_sec(audio_path: Path, threshold_rms: float = 0.006) -> float | None:
    """末尾の無音開始位置（秒）を検出する。"""
    import librosa

    y, sr = librosa.load(str(audio_path), sr=22050, mono=True)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=512)[0]
    times = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=512)
    nz = np.where(rms > threshold_rms)[0]
    if len(nz) == 0:
        return None
    return float(times[nz[-1]])


def build_data_container(bpm: float, diff_spec: dict[str, Any]) -> synth_format.DataContainer:
    dc = synth_format.DataContainer(bpm=bpm)

    for note in diff_spec.get("notes", []):
        ntype = note["type"]
        if ntype not in VALID_NOTE_TYPES:
            raise ValueError(f"不正なノート種別: {ntype} (許可値: {sorted(VALID_NOTE_TYPES)})")
        beat = float(note["beat"])
        x = float(note["x"])
        y = float(note["y"])
        if not math.isfinite(beat) or not (-9.0 <= x <= 9.0 and -6.0 <= y <= 6.0):
            raise ValueError(f"座標が範囲外です: beat={beat}, x={x}, y={y}")
        if beat in getattr(dc, ntype):
            raise ValueError(f"同色・同拍のノートが重複しています: {ntype} beat={beat}")

        points = [[x, y, beat]]
        for seg in note.get("rail", []):
            sx, sy, sb = float(seg[0]), float(seg[1]), float(seg[2])
            if not math.isfinite(sb) or sb <= points[-1][2]:
                raise ValueError(f"レール節の時刻が単調増加ではありません: {seg}")
            if not (-9.0 <= sx <= 9.0 and -6.0 <= sy <= 6.0):
                raise ValueError(f"レール節の座標が範囲外です: {seg}")
            points.append([sx, sy, sb])

        nodes = np.array(points, dtype=float)
        getattr(dc, ntype)[beat] = nodes

    for wall in diff_spec.get("walls", []):
        wtype = wall["type"]
        if wtype not in VALID_WALL_TYPES:
            raise ValueError(f"不正な壁種別: {wtype} (許可値: {sorted(VALID_WALL_TYPES)})")
        beat = float(wall["beat"])
        if not math.isfinite(beat) or beat in dc.walls:
            raise ValueError(f"壁の拍が不正または重複しています: beat={beat}")
        # chart.json の壁 x, y は公式エディタ標準位置 (WALL_OFFSETS) からの相対オフセットとする。
        # (0.0, 0.0) を指定すれば公式エディタと同じ安全で避けやすい標準位置に配置される。
        rel_x = float(wall.get("x", wall.get("offset_x", 0.0)))
        rel_y = float(wall.get("y", wall.get("offset_y", 0.0)))
        angle = float(wall.get("angle", 0.0))
        wid, default_offset = synth_format.WALL_TYPES[wtype]
        grid_x = default_offset[0] + rel_x
        grid_y = default_offset[1] + rel_y
        dc.walls[beat] = np.array([[grid_x, grid_y, beat, wid, angle]], dtype=float)

    for b in diff_spec.get("lights", []):
        fb = float(b)
        dc.lights[fb] = np.array([[0.0, 0.0, fb]], dtype=float)

    for b in diff_spec.get("effects", []):
        fb = float(b)
        dc.effects[fb] = np.array([[0.0, 0.0, fb]], dtype=float)

    return dc


def build_synth(
    chart_path: Path,
    output_path: Path | None = None,
    *,
    trim_silence: bool = True,
    lead_in_sec: float = 1.0,
    tail_pad_sec: float = 2.0,
    audio_delay_ms: int = 0,
) -> Path:
    chart = json.loads(chart_path.read_text(encoding="utf-8"))

    name = str(chart["name"])
    artist = str(chart.get("artist", "Unknown"))
    mapper = str(chart.get("mapper", "AI Mapper"))
    bpm = float(chart["bpm"])
    offset_ms = int(chart.get("offset_ms", 0))

    audio_rel = Path(chart["audio_path"])
    audio_path = audio_rel if audio_rel.is_absolute() else (REPO_ROOT / audio_rel)
    if not audio_path.is_file():
        raise FileNotFoundError(f"音源ファイルが見つかりません: {audio_path}")

    cover_path: Path | None = None
    if chart.get("cover_path"):
        crel = Path(chart["cover_path"])
        cover_path = crel if crel.is_absolute() else (REPO_ROOT / crel)

    # 冒頭・末尾の無音カット計算 (v20: 整数拍リードイン化により Track キーの小数点化を完全根絶！)
    # Offset の二重適用リスクを完全に排除するため、音源側を精密にトリム/パディングして beatmap.meta.bin の Offset は 0 に統一する。
    spb = 60.0 / bpm
    lead_in_beats = 0
    effective_offset_ms = offset_ms
    trim_start_sec = 0.0
    pad_before_sec = 0.0
    trim_end_sec: float | None = None
    if trim_silence and offset_ms > 0:
        lead_in_beats = max(4, int(math.ceil(max(0.0, float(lead_in_sec)) / spb)))
        target_lead = lead_in_beats * spb
        raw_offset_sec = (offset_ms - audio_delay_ms) / 1000.0
        if raw_offset_sec >= target_lead:
            trim_start_sec = raw_offset_sec - target_lead
        else:
            pad_before_sec = target_lead - raw_offset_sec
        effective_offset_ms = 0
        last_sound_sec = detect_audio_end_sec(audio_path)
        if last_sound_sec is not None:
            trim_end_sec = last_sound_sec + max(0.5, float(tail_pad_sec))

    ogg_bytes = convert_to_ogg_bytes(audio_path, trim_start_sec=trim_start_sec, trim_end_sec=trim_end_sec)
    audio_data = synth_format.AudioData.from_raw(ogg_bytes, allow_conversion=False)
    if pad_before_sec > 0.001:
        audio_data = audio_data.with_silence(before_start_s=pad_before_sec)

    difficulties: dict[str, synth_format.DataContainer] = {}
    for diff_name, diff_spec in chart.get("difficulties", {}).items():
        if diff_name not in VALID_DIFFICULTIES:
            raise ValueError(f"不正な難易度名: {diff_name} (許可値: {sorted(VALID_DIFFICULTIES)})")
        difficulties[diff_name] = build_data_container(bpm, diff_spec)

    if not difficulties:
        raise ValueError("difficulties が空です。最低1つの難易度を定義してください。")

    bookmarks: dict[float, str] = {}
    for bm in chart.get("bookmarks", []):
        bookmarks[float(bm["beat"])] = str(bm["name"])

    cover_png = load_cover_png(cover_path)
    safe_base = slugify(f"{artist} - {name}")

    synth_file = synth_format.SynthFile(
        meta=synth_format.SynthFileMeta(
            name=name,
            artist=artist,
            mapper=mapper,
            audio_name=f"{safe_base}.ogg",
            cover_name=f"{safe_base}.png" if cover_png else "No cover",
            cover_data=cover_png,
            custom_difficulty_name=str(chart.get("custom_difficulty_name", "Custom")),
            custom_difficulty_speed=float(chart.get("custom_difficulty_speed", 1.0)),
        ),
        audio=audio_data,
        bookmarks=bookmarks,
        difficulties=difficulties,
        errors={},
        offset_ms=0,
    )
    # ノート・壁・ブックマークの実時間位置だけを整数拍リードイン分シフトし、meta の Offset は 0 のまま保持する
    if lead_in_beats > 0:
        synth_file.offset_everything(delta_b=float(lead_in_beats))
        synth_file.offset_ms = 0
    elif effective_offset_ms != 0:
        synth_file.offset_everything(delta_s=effective_offset_ms / 1000.0)
        synth_file.offset_ms = 0

    if output_path is None:
        output_path = REPO_ROOT.parent / f"{safe_base}.synth"
    synth_file.save_as(output_path)
    return output_path


def _suggest_audio_delay(report: dict[str, Any]) -> int:
    """全難易度の区間誤差の最大絶対値を最小化する、微小な一括補正のみ許可。"""
    if report["passed"] or not report["difficulties"]:
        return 0
    errors = []
    biases = []
    for diff in report["difficulties"].values():
        if len(diff["drift_segments"]) != 4:
            return 0
        errors.extend(seg["median_signed_err_ms"] for seg in diff["drift_segments"])
        biases.append(diff["global_attack_bias_ms"])
    if max(map(abs, errors)) <= 18 and max(map(abs, biases)) <= 15:
        return 0
    # 一様なシフトで全区間を直せないテンポ変動や、大きな位相違いは再解析に回す。
    delay = round((min(errors) + max(errors)) / 2)
    if abs(delay) > 10 or any(abs(err - delay) > 18 for err in errors):
        return 0
    if any(abs(bias - delay) > 15 for bias in biases):
        return 0
    return delay


def main() -> int:
    parser = argparse.ArgumentParser(description="譜面JSONから.synthファイルを生成・厳密検証")
    parser.add_argument("chart", type=Path, help="入力譜面JSONパス")
    parser.add_argument("-o", "--output", type=Path, default=None, help="出力.synthパス")
    parser.add_argument("--no-trim", action="store_true", help="無音カットを無効化")
    parser.add_argument("--lead-in", type=float, default=1.0, help="冒頭に残すリードイン秒数 (既定: 1.0)")
    args = parser.parse_args()

    chart = json.loads(args.chart.read_text(encoding="utf-8"))
    mode = chart.get("generation_meta", {}).get("vocal_summary", {}).get("mode")
    strict = not args.no_trim and mode == "vocal_musical_grid_v20"
    base = slugify(f"{chart.get('artist', 'Unknown')} - {chart['name']}")
    out = args.output or REPO_ROOT.parent / f"{base}.synth"
    # ゲームから見えない作業領域で往復検証し、不合格ファイルで既存曲を上書きしない。
    with tempfile.TemporaryDirectory() as tmp:
        candidate = Path(tmp) / "candidate.synth"
        delay = 0
        for attempt in range(2):
            build_synth(args.chart, candidate, trim_silence=not args.no_trim,
                        lead_in_sec=args.lead_in, audio_delay_ms=delay)
            report = verifier.verify_synth_strict(
                candidate, require_zero_offset_meta=not args.no_trim,
                expected_difficulties=chart["difficulties"], strict_grid=strict,
            )
            report["file"] = str(out)
            report["audio_delay_ms"] = delay
            if report["passed"]:
                shutil.copyfile(candidate, out)
                break
            if attempt or not strict or int(chart.get("offset_ms", 0)) <= 0:
                break
            delay = _suggest_audio_delay(report)
            if not delay:
                break
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
