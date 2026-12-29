"""既存 charts/*.chart.json を自動検出し、現行パイプライン
（6ステム音源分離・RMS 50% 知覚アタック校正・ボーカルレイドバック補正＋4分/8分/厳選16分の音楽グリッド解析（32分・3連撤廃） → v18 フルダンス振り付け（9大パターン・13種編曲演出・AIST++・強弱・フィニッシュ）× v20 音楽グリッド同期譜面再生成 → 厳格 ±40ms 音節＆実アタック一致率 >= 86%＋v18 ダンス基準監査 → 整数拍リードイン .synth ビルド＆OGG 実音検証）
を一括実行するバッチ再生成スクリプト。

使用例:
  # 既存曲すべてを v20 解析〜.synth ビルドまで一括再生成
  uv run python scripts/rebuild_charts.py

  # 実行内容だけ事前確認（ドライラン）
  uv run python scripts/rebuild_charts.py --dry-run

  # 特定の曲だけ再生成（部分一致フィルタ）
  uv run python scripts/rebuild_charts.py --filter STONE --filter SAKURA

  # すでに v20 解析済みの場合、解析工程をスキップして譜面生成〜ビルドのみ再実行
  uv run python scripts/rebuild_charts.py --skip-analyze
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
CHARTS_DIR = REPO_ROOT / "charts"
ANALYSIS_DIR = REPO_ROOT / "analysis"
DEFAULT_DANCE_CKPT = REPO_ROOT / "models" / "aist_dance_dit.pt"


@dataclass
class SongJob:
    chart_path: Path
    name: str
    artist: str
    audio_path: Path
    cover_path: Path | None
    analysis_path: Path
    synth_path: Path | None = None


def preview_job(job: SongJob, folder: Path, *, skip_analyze: bool) -> SongJob:
    """入力音源とカバーを共有し、出力だけを比較用の新規フォルダに分ける。"""
    base = job.chart_path.name.removesuffix(".chart.json")
    return replace(
        job,
        chart_path=folder / job.chart_path.name,
        analysis_path=job.analysis_path if skip_analyze else folder / f"{base}.analysis.json",
        synth_path=folder / f"{base}.synth",
    )


def _resolve_repo_path(raw: str | None) -> Path | None:
    if not raw or not str(raw).strip():
        return None
    p = Path(str(raw).strip())
    return p if p.is_absolute() else (REPO_ROOT / p)


def discover_song_jobs(filters: list[str] | None = None) -> list[SongJob]:
    """charts/*.chart.json から既存曲のメタデータと入出力パスを自動収集する。"""
    jobs: list[SongJob] = []
    norm_filters = [f.lower() for f in (filters or []) if f.strip()]

    for chart_path in sorted(CHARTS_DIR.glob("*.chart.json")):
        data: dict[str, Any] = json.loads(chart_path.read_text(encoding="utf-8"))
        name = str(data.get("name") or chart_path.stem.replace(".chart", ""))
        artist = str(data.get("artist") or "Unknown")
        audio_raw = data.get("audio_path")
        if not audio_raw:
            continue
        audio_path = _resolve_repo_path(str(audio_raw))
        assert audio_path is not None
        cover_path = _resolve_repo_path(data.get("cover_path"))
        analysis_path = ANALYSIS_DIR / f"{audio_path.stem}.analysis.json"

        haystack = f"{chart_path.name} {name} {artist} {audio_path.name}".lower()
        if norm_filters and not any(f in haystack for f in norm_filters):
            continue

        jobs.append(
            SongJob(
                chart_path=chart_path,
                name=name,
                artist=artist,
                audio_path=audio_path,
                cover_path=cover_path,
                analysis_path=analysis_path,
            )
        )
    return jobs


def _format_cmd(cmd: list[str]) -> str:
    return " ".join(shlex.quote(c) for c in cmd)


def _run_step(label: str, cmd: list[str], *, dry_run: bool) -> int:
    print(f"  [{label}] {_format_cmd(cmd)}")
    if dry_run:
        return 0
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=False)
    return int(proc.returncode)


def _to_repo_rel_posix(p: Path) -> str:
    try:
        return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
    except ValueError:
        return p.as_posix()


def build_pipeline_commands(job: SongJob, args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """1 曲分の実行コマンド列（解析 → 生成 → 監査 → ビルド）を構築する。"""
    py = sys.executable
    steps: list[tuple[str, list[str]]] = []

    audio_arg = _to_repo_rel_posix(job.audio_path)
    analysis_arg = _to_repo_rel_posix(job.analysis_path)
    chart_arg = _to_repo_rel_posix(job.chart_path)
    cover_arg = _to_repo_rel_posix(job.cover_path) if job.cover_path else None
    ckpt_arg = _to_repo_rel_posix(args.ckpt)

    if not args.skip_analyze:
        analyze_cmd = [
            py,
            "scripts/analyze_audio.py",
            audio_arg,
            "-o",
            analysis_arg,
            "--stem-model",
            str(args.stem_model),
            "--stem-device",
            str(args.stem_device),
        ]
        if args.no_stems:
            analyze_cmd.append("--no-stems")
        if args.no_stem_cache:
            analyze_cmd.append("--no-stem-cache")
        steps.append(("analyze", analyze_cmd))

    if args.fallback_rule_based:
        gen_cmd = [
            py,
            "scripts/generate_chart.py",
            analysis_arg,
            "--name",
            job.name,
            "--artist",
            job.artist,
            "--audio",
            audio_arg,
            "-o",
            chart_arg,
        ]
        if cover_arg and job.cover_path and (args.dry_run or job.cover_path.exists()):
            gen_cmd.extend(["--cover", cover_arg])
    else:
        gen_cmd = [
            py,
            "scripts/generate_dance_chart.py",
            analysis_arg,
            "--name",
            job.name,
            "--artist",
            job.artist,
            "--audio",
            audio_arg,
            "--ckpt",
            ckpt_arg,
            "--out",
            chart_arg,
        ]
        if cover_arg and job.cover_path and (args.dry_run or job.cover_path.exists()):
            gen_cmd.extend(["--cover", cover_arg])
        if args.seed is not None:
            gen_cmd.extend(["--seed", str(args.seed)])
    steps.append(("generate", gen_cmd))

    if not args.skip_audit:
        audit_cmd = [
            py,
            "scripts/audit_choreography.py",
            chart_arg,
            "--analysis",
            analysis_arg,
        ]
        steps.append(("audit", audit_cmd))

    if not args.skip_build:
        build_cmd = [
            py,
            "scripts/build_synth.py",
            chart_arg,
        ]
        if job.synth_path:
            build_cmd.extend(["--output", _to_repo_rel_posix(job.synth_path)])
        steps.append(("build", build_cmd))

    return steps


def main() -> int:
    ap = argparse.ArgumentParser(
        description="既存 charts/*.chart.json を現行パイプライン（レイドバック補正＋音楽グリッド解析・v18 フルダンス振り付け×v20 タイミング同期・整数拍リードイン）で一括再解析・再生成・監査・.synth ビルドする"
    )
    ap.add_argument(
        "--filter",
        action="append",
        default=[],
        help="対象曲を曲名・アーティスト・ファイル名の部分一致で絞り込む（複数指定可）",
    )
    ap.add_argument(
        "--stem-model",
        default="htdemucs_6s",
        choices=("htdemucs_6s", "htdemucs", "htdemucs_ft", "none"),
        help="analyze_audio.py に渡す音源分離モデル（既定: htdemucs_6s）",
    )
    ap.add_argument(
        "--stem-device",
        default="auto",
        help="音源分離の実行デバイス（auto/cuda/cpu、既定: auto）",
    )
    ap.add_argument("--no-stems", action="store_true", help="音源分離をスキップして HPSS フォールバックで解析")
    ap.add_argument("--no-stem-cache", action="store_true", help="分離済みステムキャッシュを使わず再分離")
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_DANCE_CKPT, help="DanceFlowDiT 重みファイルパス")
    ap.add_argument("--seed", type=int, default=None, help="generate_dance_chart.py の生成シード固定")
    ap.add_argument(
        "--fallback-rule-based",
        action="store_true",
        help="AIST++ ダンスモデルを使わずルールベース版 generate_chart.py で再生成する（モデル未配置環境向け）",
    )
    ap.add_argument("--skip-analyze", action="store_true", help="analyze_audio.py をスキップし既存 analysis JSON を利用")
    ap.add_argument("--skip-audit", action="store_true", help="audit_choreography.py をスキップ")
    ap.add_argument("--skip-build", action="store_true", help="build_synth.py（.synth 生成）をスキップ")
    ap.add_argument(
        "--build-even-if-audit-fails",
        action="store_true",
        help="監査不合格時でもデバッグ用に .synth ビルドを続行する（通常は未指定を推奨）",
    )
    ap.add_argument("--continue-on-error", action="store_true", help="1 曲失敗しても残りの曲の処理を続行する")
    ap.add_argument("--dry-run", action="store_true", help="実行せずに全コマンドとファイル有無チェックだけ表示する")
    ap.add_argument("--preview", metavar="NAME", help="既存曲を変更せず previews/NAME に比較用の新規出力を作る")
    args = ap.parse_args()

    jobs = discover_song_jobs(args.filter)
    if not jobs:
        print("対象の譜面 JSON が見つかりませんでした（charts/*.chart.json を確認してください）。")
        return 1

    print(f"=== v21 既存曲一括再生成 ({len(jobs)} 曲, dry_run={args.dry_run}) ===")
    if (not args.fallback_rule_based) and (not args.ckpt.exists()):
        msg = (
            f"学習済みダンスモデルが見つかりません: {args.ckpt}\n"
            "  - ローカル PC の models/aist_dance_dit.pt が配置された環境で実行するか、\n"
            "  - ルールベース版で試す場合のみ --fallback-rule-based を明示指定してください。"
        )
        if args.dry_run:
            print(f"[DRY-RUN 警告] {msg}")
        else:
            print(f"[ERROR] {msg}", file=sys.stderr)
            return 2

    if args.preview is not None:
        root = REPO_ROOT / "previews"
        folder = (root / args.preview).resolve()
        if folder.parent != root or not args.preview or Path(args.preview).name != args.preview:
            ap.error("--preview にはフォルダ名を1つだけ指定してください")
        if not args.dry_run:
            if folder.exists():
                ap.error(f"比較先が既に存在します。別の名前を指定してください: {folder}")
            folder.mkdir(parents=True, exist_ok=False)
        jobs = [preview_job(job, folder, skip_analyze=args.skip_analyze) for job in jobs]

    results: list[tuple[str, str, float]] = []
    any_failed = False

    for idx, job in enumerate(jobs, start=1):
        t0 = time.perf_counter()
        label = f"{job.artist} - {job.name}"
        print(f"\n[{idx}/{len(jobs)}] {label}")
        print(f"  audio   : {job.audio_path} ({'OK' if job.audio_path.exists() else 'MISSING'})")
        print(f"  analysis: {job.analysis_path} ({'OK' if job.analysis_path.exists() else 'NEW'})")
        if job.cover_path:
            print(f"  cover   : {job.cover_path} ({'OK' if job.cover_path.exists() else 'MISSING - skipped'})")
        print(f"  chart   : {job.chart_path}")

        need_audio = (not args.skip_analyze) or (not args.fallback_rule_based) or (not args.skip_build)
        if need_audio and (not job.audio_path.exists()):
            if args.dry_run:
                print(f"  [DRY-RUN 警告] 元音源が未配置です: {job.audio_path}")
            else:
                print(f"  [ERROR] 元音源が見つかりません: {job.audio_path}", file=sys.stderr)
                results.append((label, "MISSING_AUDIO", time.perf_counter() - t0))
                any_failed = True
                if not args.continue_on_error:
                    break
                continue

        if args.skip_analyze and (not job.analysis_path.exists()) and (not args.dry_run):
            print(f"  [ERROR] --skip-analyze 指定ですが解析 JSON が見つかりません: {job.analysis_path}", file=sys.stderr)
            results.append((label, "MISSING_ANALYSIS", time.perf_counter() - t0))
            any_failed = True
            if not args.continue_on_error:
                break
            continue

        steps = build_pipeline_commands(job, args)
        status = "DRY_RUN" if args.dry_run else "OK"
        for step_name, cmd in steps:
            rc = _run_step(step_name, cmd, dry_run=args.dry_run)
            if rc != 0:
                if step_name == "audit" and args.build_even_if_audit_fails:
                    print(f"  [WARN] audit failed (exit={rc}) — --build-even-if-audit-fails により続行します。")
                    status = "AUDIT_FAIL_BUILT"
                    any_failed = True
                    continue
                print(f"  [ERROR] {step_name} failed (exit={rc})", file=sys.stderr)
                status = f"FAIL({step_name})"
                any_failed = True
                break

        elapsed = time.perf_counter() - t0
        results.append((label, status, elapsed))
        if status.startswith("FAIL") and not args.continue_on_error:
            break

    print("\n=== サマリー ===")
    for label, status, elapsed in results:
        print(f"  {status:18s} | {elapsed:6.1f}s | {label}")

    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
