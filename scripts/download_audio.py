"""YouTube動画の音源を高音質MP3(320kbps)としてダウンロードするスクリプト。"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Any

import yt_dlp

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCES_DIR = REPO_ROOT / "sources"
COVERS_DIR = REPO_ROOT / "covers"


def find_ffmpeg_location() -> str | None:
    """PATHまたはWinGetの既定ディレクトリからffmpegの配置ディレクトリを探す。"""
    ffmpeg_path = shutil.which("ffmpeg")
    if ffmpeg_path:
        return str(Path(ffmpeg_path).parent)

    local_app_data = Path.home() / "AppData" / "Local" / "Microsoft" / "WinGet"
    candidates = [
        local_app_data / "Links" / "ffmpeg.exe",
        *local_app_data.glob("Packages/Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"),
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.parent)
    return None


def slugify(text: str, max_len: int = 80) -> str:
    """ファイル名に安全に使える文字列へ変換する。"""
    text = text.strip()
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", text)
    text = re.sub(r"\s+", " ", text).strip(" ._")
    if not text:
        return "untitled"
    return text[:max_len].strip(" ._")


def download_audio(url: str, output_name: str | None = None, bitrate: str = "320") -> dict[str, Any]:
    """YouTube URLから高音質MP3とメタデータ・サムネイルを取得する。"""
    SOURCES_DIR.mkdir(parents=True, exist_ok=True)
    COVERS_DIR.mkdir(parents=True, exist_ok=True)

    ffmpeg_loc = find_ffmpeg_location()
    if not ffmpeg_loc:
        raise RuntimeError(
            "ffmpeg が見つかりませんでした。ターミナルを再起動するか、"
            "`winget install Gyan.FFmpeg` でインストールしてください。"
        )

    # まずメタデータだけ取得してファイル名を決定
    probe_opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(probe_opts) as ydl:
        info = ydl.extract_info(url, download=False)

    title = info.get("track") or info.get("title") or "untitled"
    artist = info.get("artist") or info.get("uploader") or info.get("channel") or "Unknown"
    video_id = info.get("id") or "unknown"
    safe_name = slugify(output_name) if output_name else slugify(f"{artist} - {title}")

    outtmpl = str(SOURCES_DIR / f"{safe_name}.%(ext)s")
    ydl_opts: dict[str, Any] = {
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
        "noplaylist": True,
        "ffmpeg_location": ffmpeg_loc,
        "writethumbnail": True,
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": bitrate,
            },
            {
                "key": "FFmpegMetadata",
                "add_metadata": True,
            },
        ],
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])

    mp3_path = SOURCES_DIR / f"{safe_name}.mp3"
    if not mp3_path.is_file():
        raise FileNotFoundError(f"MP3の生成に失敗しました: {mp3_path}")

    # サムネイルを covers/ へ移動
    cover_path: Path | None = None
    for ext in ("jpg", "jpeg", "png", "webp"):
        cand = SOURCES_DIR / f"{safe_name}.{ext}"
        if cand.is_file():
            target = COVERS_DIR / f"{safe_name}.{ext}"
            shutil.move(str(cand), str(target))
            cover_path = target
            break

    meta: dict[str, Any] = {
        "id": video_id,
        "url": url,
        "title": title,
        "artist": artist,
        "duration_sec": round(float(info.get("duration") or 0.0), 3),
        "bitrate_kbps": int(bitrate),
        "mp3_path": str(mp3_path.relative_to(REPO_ROOT)).replace("\\", "/"),
        "cover_path": str(cover_path.relative_to(REPO_ROOT)).replace("\\", "/") if cover_path else None,
        "slug": safe_name,
    }
    meta_path = SOURCES_DIR / f"{safe_name}.meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description="YouTube動画の音源を高音質MP3でダウンロード")
    parser.add_argument("url", help="YouTube動画のURL")
    parser.add_argument("-o", "--name", help="保存ファイル名（拡張子なし）", default=None)
    parser.add_argument("-b", "--bitrate", help="MP3ビットレート(kbps)", default="320")
    args = parser.parse_args()

    meta = download_audio(args.url, output_name=args.name, bitrate=args.bitrate)
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
