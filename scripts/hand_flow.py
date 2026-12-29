"""実際に同じ手がたどる打点・レールの接続を測り、時刻を変えずに整える。"""

from __future__ import annotations

import math
from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from synth_mapping_helper import analysis as smh
from synth_mapping_helper import rails

REVERSAL = -math.cos(math.radians(125))


@dataclass(eq=False)
class Point:
    owner: int
    kind: str
    beat: float
    time: float
    xy: complex


def _turn(a: Point, b: Point, c: Point) -> float:
    """短時間の往復だけを評価。角度が鋭いほど大きい（完全な反転で 1）。"""
    u, v = b.xy - a.xy, c.xy - b.xy
    if min(abs(u), abs(v)) < 0.5:
        return 0.0
    return max(0.0, -(u.conjugate() * v).real / (abs(u) * abs(v)))


def _curve(points: list[Point], spb: float) -> tuple[np.ndarray, float]:
    data = np.array([(p.xy.real, p.xy.imag, p.beat) for p in points])
    curve = rails.synth_curve(data)
    dx, dy, db = np.diff(curve, axis=0).T
    if np.any(db <= 0):
        return curve, math.inf
    return curve, float(np.max(np.hypot(dx, dy) / db) / spb)


class HandFlow:
    """黄色は左右双方に接続し、手を選べる緑は独立に扱う。親レール上の点は二重計上しない。"""

    def __init__(self, notes: list[dict], parents: dict[int, int], spb: float, cap: float):
        self.notes = notes
        self.spb = spb
        self.cap = cap
        self.paths: dict[int, list[Point]] = {}
        self.plots = defaultdict(list)
        tracks = defaultdict(list)
        for i, n in enumerate(notes):
            if i in parents:
                self.plots[parents[i]].append(n)
                continue
            kind = n["type"]
            nodes = [(n["x"], n["y"], n["beat"]), *n.get("rail", [])]
            path = [Point(i, kind, b, b * spb, complex(x, y)) for x, y, b in nodes]
            self.paths[i] = path
            tracks[kind].extend(path)
        self.edges = {}
        self.turns = {}
        for hand in ("left", "right", "single"):
            seq = sorted(tracks[hand] + (tracks["both"] if hand != "single" else []), key=lambda p: p.time)
            for a, b in zip(seq, seq[1:]):
                self.edges[a, b] = b.time - a.time
            for a, b, c in zip(seq, seq[1:], seq[2:]):
                if 0.01 < b.time - a.time <= 0.45 and 0.01 < c.time - b.time <= 0.45:
                    self.turns[a, b, c] = None

    def metrics(self) -> dict[str, Any]:
        transfers = [(a, b, dt) for (a, b), dt in self.edges.items() if a.kind != b.kind]
        speeds = [abs(a.xy - b.xy) / dt for a, b, dt in transfers if dt > 0]
        peaks = {path[0]: _curve(path, self.spb)[1] for path in self.paths.values() if len(path) > 1}
        fast = [t for t in self.turns if _turn(*t) > REVERSAL]
        bad_transfers = [b.beat for a, b, dt in transfers if dt <= 0 or abs(a.xy - b.xy) > self.cap * dt]
        bad_rails = [p.beat for p, v in peaks.items() if v > self.cap]
        peak = max(peaks.values(), default=0.0)
        return {
            "both_transition_overspeed": len(bad_transfers),
            "both_transition_issue_beats": bad_transfers,
            "both_transition_max_sq_s": round(max(speeds, default=0.0), 2),
            "rail_curve_overspeed": len(bad_rails),
            "rail_curve_issue_beats": bad_rails,
            "rail_curve_max_sq_s": round(peak, 2) if math.isfinite(peak) else None,
            "fast_reversals": len(fast),
            "fast_rail_junction_reversals": sum((a.owner == b.owner) != (b.owner == c.owner) for a, b, c in fast),
        }

    def refine(self, project: Callable[[str, float, float, float], tuple[float, float]]) -> int:
        """前後を同時に評価し、速度超過、次に急反転を局所的に解消する。"""
        neighbors = defaultdict(list)
        nearby_turns = defaultdict(list)
        for (a, b), dt in self.edges.items():
            neighbors[a].append((b, dt))
            neighbors[b].append((a, dt))
        for triple in self.turns:
            for p in triple:
                nearby_turns[p].append(triple)

        timeline = sorted((p for path in self.paths.values() for p in path), key=lambda p: p.time)
        times = [p.time for p in timeline]
        original = {p: p.xy for p in timeline}
        speeds = [abs(a.xy - b.xy) / dt for (a, b), dt in self.edges.items()
                  if a.kind == b.kind and 0 < dt <= 1.2]
        accent_speed = float(np.percentile(speeds, 88)) if speeds else self.cap
        last = max(times, default=0)
        changed = set()

        def clearance(p: Point, pos: complex, time: float) -> bool:
            lo, hi = bisect_left(times, time - 0.34), bisect_right(times, time + 0.34)
            for q in timeline[lo:hi]:
                if q.owner == p.owner:
                    continue
                dt = abs(time - q.time)
                if abs(q.xy - pos) < (1.50 if dt <= 0.11 else 0.75):
                    return False
                if {p.kind, q.kind} == {"left", "right"}:
                    # 保持していた左右関係を逆転させない。
                    if (pos.real - q.xy.real) * (original[p].real - original[q].real) < 0:
                        return False
            return True

        def cost(p: Point) -> float:
            # 反転角だけでなく減速・再加速の負荷と元の振付からの変位も評価する。
            value = 0.14 * abs(p.xy - original[p]) ** 2
            for q, dt in neighbors[p]:
                value += 1000 * max(0.0, abs(q.xy - p.xy) - self.cap * dt * 0.97) ** 2
            for a, b, c in nearby_turns[p]:
                speed = min(abs(a.xy - b.xy) / (b.time - a.time), abs(c.xy - b.xy) / (c.time - b.time))
                value += (1 + speed / self.cap) * max(0.0, _turn(a, b, c) - 0.32) ** 2
            return value

        def move(p: Point, targets: list[complex], urgent: bool) -> None:
            n = self.notes[p.owner]
            path = self.paths[p.owner]
            if n.get("_ending_lock") or path[-1].time == last:
                return
            if not urgent and (n.get("_pose_lock") or n.get("_cross")):
                return
            old = p.xy
            best = cost(p)
            best_xy = old
            for target in targets:
                x, y = project(p.kind, p.beat, target.real, target.imag)
                pos = complex(round(x, 3), round(y, 3))
                if pos == old or (not urgent and abs(pos - original[p]) > 1.15):
                    continue
                if not clearance(p, pos, p.time):
                    continue
                # 難易度を特徴づける速いスイングは長さを保ち、方向だけ調整する。
                if not urgent and any(
                    abs(pos - q.xy) < dt * accent_speed <= abs(old - q.xy)
                    for q, dt in neighbors[p] if 0 < dt <= 1.2
                ):
                    continue
                if any(abs(pos - q.xy) < min(abs(old - q.xy) * (0.55 if urgent else 0.81),
                                             1.5 if urgent else 3.6) for q, dt in neighbors[p] if dt <= 0.65):
                    continue
                p.xy = pos
                score = cost(p)
                if score < best and len(path) > 1:
                    curve, peak = _curve(path, self.spb)
                    if peak > self.cap or np.min(np.linalg.norm(curve[:, :2] - smh.HEAD_POSITION[:2], axis=1)) < 1.65:
                        continue
                    if not all(clearance(p, complex(x, y), b * self.spb) for x, y, b in
                               rails.interpolate_linear(curve, [n["beat"] for n in self.plots[p.owner]])):
                        continue
                if score < best:
                    best_xy, best = pos, score
            p.xy = best_xy
            if old != best_xy:
                changed.add(p.owner)

        # レール内の補間速度が上限を超す場合だけ、中心に向かって弧を縮める。
        for i, path in self.paths.items():
            if len(path) < 2 or self.notes[i].get("_ending_lock") or path[-1].time == last:
                continue
            peak = _curve(path, self.spb)[1]
            if math.isfinite(peak) and peak > self.cap:
                center = sum(p.xy for p in path) / len(path)
                for p in path:
                    pos = center + (p.xy - center) * (0.96 * self.cap / peak)
                    x, y = project(p.kind, p.beat, pos.real, pos.imag)
                    p.xy = complex(round(x, 3), round(y, 3))
                changed.add(i)

        for _ in range(2):
            for (a, b), dt in self.edges.items():
                if dt <= 0 or abs(a.xy - b.xy) <= self.cap * dt:
                    continue
                for p, q in sorted(((a, b), (b, a)), key=lambda pair: len(self.paths[pair[0].owner])):
                    gap = abs(p.xy - q.xy)
                    if gap <= self.cap * dt:
                        break
                    delta = (q.xy - p.xy) * (1 - self.cap * dt * 0.96 / gap)
                    move(p, [p.xy + delta * f for f in (1.0, 0.75, 0.5, 0.25)], True)

        for a, b, c in self.turns:
            if _turn(a, b, c) <= REVERSAL:
                continue
            # 向きの切替点を前後の時間比で内側へ寄せ、横方向の膨らみで弧を残す。
            center = a.xy + (c.xy - a.xy) * ((b.time - a.time) / (c.time - a.time))
            vec = center - b.xy
            side = 1j * vec / max(abs(vec), 0.01)
            move(b, [b.xy + vec * f + side * s for f in (0.0, 0.12, 0.24, 0.38) for s in (0, 0.5, -0.5)], False)

        for i in changed:
            path = self.paths[i]
            n = self.notes[i]
            n["x"], n["y"] = path[0].xy.real, path[0].xy.imag
            for seg, p in zip(n.get("rail", []), path[1:]):
                seg[0], seg[1] = p.xy.real, p.xy.imag
            if self.plots[i]:
                curve, _ = _curve(path, self.spb)
                for plot in self.plots[i]:
                    x, y, _ = rails.interpolate_linear(curve, [plot["beat"]])[0]
                    plot["x"], plot["y"] = round(float(x), 3), round(float(y), 3)
        return len(changed)
