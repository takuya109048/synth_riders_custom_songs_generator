"""AI生成の譜面JSONからSynth Ridersカスタム曲(.synth)をビルドするスクリプト。"""

from __future__ import annotations

import argparse
import io
import json
import re
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from synth_mapping_helper import synth_format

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


def convert_to_ogg_bytes(audio_path: Path) -> bytes:
    """音声ファイルをFFmpegで高品質OGG(Vorbis q6)バイト列に変換する。"""
    if audio_path.suffix.lower() == ".ogg":
        return audio_path.read_bytes()
    ffmpeg_exe = find_ffmpeg_exe()
    if not ffmpeg_exe:
        raise RuntimeError("ffmpeg が見つかりません。")
    proc = subprocess.run(
        [
            ffmpeg_exe,
            "-y",
            "-i",
            str(audio_path),
            "-vn",
            "-c:a",
            "libvorbis",
            "-q:a",
            "6",
            "-f",
            "ogg",
            "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return proc.stdout


def build_data_container(bpm: float, diff_spec: dict[str, Any]) -> synth_format.DataContainer:
    dc = synth_format.DataContainer(bpm=bpm)

    for note in diff_spec.get("notes", []):
        ntype = note["type"]
        if ntype not in VALID_NOTE_TYPES:
            raise ValueError(f"不正なノート種別: {ntype} (許可値: {sorted(VALID_NOTE_TYPES)})")
        beat = float(note["beat"])
        x = float(note["x"])
        y = float(note["y"])
        if not (-9.0 <= x <= 9.0 and -6.0 <= y <= 6.0):
            raise ValueError(f"座標が範囲外です: beat={beat}, x={x}, y={y}")

        points = [[x, y, beat]]
        for seg in note.get("rail", []):
            sx, sy, sb = float(seg[0]), float(seg[1]), float(seg[2])
            if sb <= points[-1][2]:
                raise ValueError(f"レール節の時刻が単調増加ではありません: {seg}")
            points.append([sx, sy, sb])

        nodes = np.array(points, dtype=float)
        getattr(dc, ntype)[beat] = nodes

    for wall in diff_spec.get("walls", []):
        wtype = wall["type"]
        if wtype not in VALID_WALL_TYPES:
            raise ValueError(f"不正な壁種別: {wtype} (許可値: {sorted(VALID_WALL_TYPES)})")
        beat = float(wall["beat"])
        x = float(wall.get("x", 0.0))
        y = float(wall.get("y", 0.0))
        angle = float(wall.get("angle", 0.0))
        wid = synth_format.WALL_TYPES[wtype][0]
        dc.walls[beat] = np.array([[x, y, beat, wid, angle]], dtype=float)

    for b in diff_spec.get("lights", []):
        fb = float(b)
        dc.lights[fb] = np.array([[0.0, 0.0, fb]], dtype=float)

    for b in diff_spec.get("effects", []):
        fb = float(b)
        dc.effects[fb] = np.array([[0.0, 0.0, fb]], dtype=float)

    return dc


def build_synth(chart_path: Path, output_path: Path | None = None) -> Path:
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

    ogg_bytes = convert_to_ogg_bytes(audio_path)
    audio_data = synth_format.AudioData.from_raw(ogg_bytes, allow_conversion=False)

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
    if offset_ms > 0:
        synth_file.change_offset(offset_ms)
    elif offset_ms < 0:
        synth_file.offset_everything(delta_s=offset_ms / 1000.0)
        synth_file.offset_ms = offset_ms

    if output_path is None:
        output_path = REPO_ROOT.parent / f"{safe_base}.synth"
    synth_file.save_as(output_path)
    return output_path


def verify_synth(synth_path: Path, expected_offset_ms: int) -> dict[str, Any]:
    """生成された.synthを往復読み込みし、パースエラー・オフセット適用・終端はみ出しを検証する。"""
    loaded = synth_format.SynthFile.from_synth(synth_path)
    if loaded.errors:
        raise RuntimeError(f".synth 往復読み込みエラー: {loaded.errors}")

    audio_dur = float(loaded.audio.duration)
    expected_offset_s = expected_offset_ms / 1000.0
    issues: list[str] = []
    summary: dict[str, Any] = {
        "file": str(synth_path),
        "bpm": loaded.bpm,
        "offset_ms": loaded.offset_ms,
        "audio_duration_sec": round(audio_dur, 3),
        "difficulties": {},
    }

    with zipfile.ZipFile(synth_path) as zf:
        bm = json.loads(zf.read("beatmap.meta.bin").decode("utf-8-sig"))

    for diff_name, dc in loaded.difficulties.items():
        track = bm["Track"][diff_name]
        times: list[float] = []
        for items in track.values():
            for n in items:
                t_s = float(n["Position"][2]) / 20.0
                times.append(t_s)
                if t_s < expected_offset_s - 0.1:
                    issues.append(f"[{diff_name}] オフセットより前のノート: {n['Id']} ({t_s:.3f}s < {expected_offset_s:.3f}s)")
                if t_s > audio_dur:
                    issues.append(f"[{diff_name}] 音声終端を超えたノート: {n['Id']} ({t_s:.3f}s > {audio_dur:.3f}s)")
                for seg in n["Segments"] or []:
                    st = float(seg[2]) / 20.0
                    if st > audio_dur:
                        issues.append(f"[{diff_name}] 音声終端を超えたレール節: {n['Id']} ({st:.3f}s > {audio_dur:.3f}s)")

        for wcat in ("Slides", "Crouchs", "Squares", "Triangles"):
            for w in bm[wcat][diff_name]:
                wt = float(w["position"][2]) / 20.0
                if wt < expected_offset_s - 0.1 or wt > audio_dur:
                    issues.append(f"[{diff_name}] 範囲外の壁: {wcat} ({wt:.3f}s)")

        counts = dc.get_counts()
        summary["difficulties"][diff_name] = {
            "first_note_sec": round(min(times), 3) if times else None,
            "last_note_sec": round(max(times), 3) if times else None,
            "notes": counts["notes"]["total"],
            "rails": counts["rails"]["total"],
            "walls": counts["walls"]["total"],
        }

    if issues:
        raise RuntimeError(".synth 自動検証で問題を検出しました:\n  - " + "\n  - ".join(issues[:10]))

    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="譜面JSONから.synthファイルを生成")
    parser.add_argument("chart", type=Path, help="入力譜面JSONパス")
    parser.add_argument("-o", "--output", type=Path, default=None, help="出力.synthパス")
    args = parser.parse_args()

    chart_data = json.loads(args.chart.read_text(encoding="utf-8"))
    out = build_synth(args.chart, args.output)
    summary = verify_synth(out, int(chart_data.get("offset_ms", 0)))
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
