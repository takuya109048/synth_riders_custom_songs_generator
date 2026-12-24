"""AIST++ 公式 3D プロダンサーモーションデータセット (keypoints3d.zip) と
AIST Dance Video Database 公式 60 曲 MP3 音源を一括ダウンロード・展開するスクリプト。

出力先: ml_data/aist_plusplus/ （.gitignore により Git 管理対象外）
  - keypoints3d/     : 約 1,408 本の 60fps 3D 骨格キーポイント (.pkl, [T, 17, 3])
  - music/           : 全 60 曲 (10 ジャンル × 6 曲) の公式 MP3
  - ignore_list.txt  : 公式の除外リスト（異常トラッキング等のフィルタ用）
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import urllib.request
import zipfile
from pathlib import Path

KEYPOINTS3D_URL = "https://github.com/google/aistplusplus_dataset/releases/download/v1.0/keypoints3d.zip"
MUSIC_CSV_URL = "https://aistdancedb.ongaaccel.jp/v1.0.0/data/all_music_mp3_url.csv"
IGNORE_LIST_URL = "https://raw.githubusercontent.com/google/aistplusplus_api/main/aist_plusplus/ignore_list.txt"

# AIST++ 公式 60 曲の確定 BPM（論文 / 公式ドキュメントのテンポ設定: 各ジャンル 6 曲 = 80〜135 BPM）
AIST_GENRE_NAMES = {
    "BR": "break",
    "PO": "pop",
    "LO": "lock",
    "MH": "middle_hiphop",
    "LH": "la_hiphop",
    "HO": "house",
    "WA": "waack",
    "KR": "krump",
    "JS": "street_jazz",
    "JB": "ballet_jazz",
}


def _download_file(url: str, dst: Path, timeout: float = 180.0) -> int:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as f:
        total = 0
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            f.write(chunk)
            total += len(chunk)
    tmp.replace(dst)
    return total


def main() -> None:
    ap = argparse.ArgumentParser(description="AIST++ 3D キーポイント＆公式 60 曲 MP3 ダウンロード")
    ap.add_argument("--out-dir", type=Path, default=Path("ml_data/aist_plusplus"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    kp_dir = out / "keypoints3d"
    music_dir = out / "music"
    music_dir.mkdir(parents=True, exist_ok=True)

    # 1. 公式 ignore_list.txt（取得できなければ空で続行）
    ignore_path = out / "ignore_list.txt"
    if not ignore_path.exists():
        try:
            _download_file(IGNORE_LIST_URL, ignore_path, timeout=30.0)
            print(f"[aist] Downloaded ignore_list.txt ({ignore_path.stat().st_size} bytes)")
        except Exception as e:
            print(f"[aist] Note: ignore_list.txt not fetched ({e}); continuing.")
            ignore_path.write_text("", encoding="utf-8")

    # 2. 公式 60 曲 MP3 のダウンロード
    req = urllib.request.Request(MUSIC_CSV_URL, headers={"User-Agent": "Mozilla/5.0"})
    music_urls = [
        line.strip()
        for line in urllib.request.urlopen(req, timeout=30).read().decode("utf-8").splitlines()
        if line.strip().startswith("http")
    ]
    print(f"[aist] Downloading {len(music_urls)} official AIST music MP3s...")

    def _dl_music(url: str) -> str:
        fname = url.rsplit("/", 1)[-1]
        dst = music_dir / fname
        if dst.exists() and dst.stat().st_size > 20_000:
            return fname
        _download_file(url, dst, timeout=90.0)
        return fname

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        done_music = list(ex.map(_dl_music, music_urls))
    print(f"[aist] Music ready: {len(done_music)} MP3 files in {music_dir}")

    # 3. 公式 keypoints3d.zip のダウンロード＆展開
    kp_zip = out / "keypoints3d.zip"
    existing_pkls = list(kp_dir.glob("*.pkl")) if kp_dir.exists() else []
    if len(existing_pkls) < 1000:
        if not kp_zip.exists() or kp_zip.stat().st_size < 100_000_000:
            print(f"[aist] Downloading keypoints3d.zip (~834 MB) from GitHub Releases...")
            sz = _download_file(KEYPOINTS3D_URL, kp_zip, timeout=600.0)
            print(f"[aist] Downloaded keypoints3d.zip ({sz / (1024 * 1024):.1f} MB)")
        print(f"[aist] Extracting keypoints3d.zip to {out}...")
        with zipfile.ZipFile(kp_zip, "r") as z:
            z.extractall(out)
        # ZIP 展開後は巨大アーカイブを削除してディスクを節約
        kp_zip.unlink(missing_ok=True)

    pkls = sorted(kp_dir.glob("*.pkl"))
    mp3s = sorted(music_dir.glob("*.mp3"))
    summary = {
        "keypoints3d_count": len(pkls),
        "music_count": len(mp3s),
        "sample_pkl": pkls[0].name if pkls else None,
        "sample_mp3": mp3s[0].name if mp3s else None,
    }
    (out / "download_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[aist] DONE: {summary}")


if __name__ == "__main__":
    main()
