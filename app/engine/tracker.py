"""A small tracker that links detections across sampled video frames.

Each animal gets a numbered track ("Red squirrel #1"). Matching is greedy by
overlap, falling back to distance for small, fast-moving animals whose boxes
don't overlap between sampled frames. A track only counts once it has been
seen in at least `min_hits` frames, which removes one-frame flickers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

Box = Tuple[float, float, float, float]


def iou(a: Box, b: Box) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _centre_distance(a: Box, b: Box) -> float:
    """Distance between centres, relative to the larger box's diagonal."""
    ax, ay = (a[0] + a[2]) / 2, (a[1] + a[3]) / 2
    bx, by = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
    diag = max(((a[2] - a[0]) ** 2 + (a[3] - a[1]) ** 2) ** 0.5,
               ((b[2] - b[0]) ** 2 + (b[3] - b[1]) ** 2) ** 0.5, 1.0)
    return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5 / diag


@dataclass
class Track:
    id: int
    name: str
    points: List[Dict] = field(default_factory=list)   # {"t", "box", "conf", "name"}
    misses: float = 0.0

    @property
    def last_box(self) -> Box:
        return tuple(self.points[-1]["box"])

    @property
    def hits(self) -> int:
        return len(self.points)

    @property
    def start(self) -> float:
        return self.points[0]["t"]

    @property
    def end(self) -> float:
        return self.points[-1]["t"]

    @property
    def best_conf(self) -> float:
        return max(p["conf"] for p in self.points)

    @property
    def mean_conf(self) -> float:
        return sum(p["conf"] for p in self.points) / len(self.points)

    def majority_name(self) -> str:
        """The class most of the track's detections agree on, weighted by confidence."""
        votes: Dict[str, float] = {}
        for p in self.points:
            votes[p["name"]] = votes.get(p["name"], 0.0) + p["conf"]
        return max(votes, key=votes.get)


class Tracker:
    def __init__(self, *, max_gap_s: float = 1.5, min_hits: int = 2, iou_thr: float = 0.15,
                 dist_thr: float = 1.2):
        self.max_gap_s = max_gap_s
        self.min_hits = min_hits
        self.iou_thr = iou_thr
        self.dist_thr = dist_thr
        self.active: List[Track] = []
        self.finished: List[Track] = []
        self._next = 1

    def update(self, t: float, detections: Sequence[Dict]) -> List[Track]:
        """detections: dicts with "box", "conf", "name". Returns tracks seen in this frame."""
        pairs = []
        for ti, tr in enumerate(self.active):
            for di, d in enumerate(detections):
                ov = iou(tr.last_box, d["box"])
                dist = _centre_distance(tr.last_box, d["box"])
                if ov >= self.iou_thr or dist <= self.dist_thr:
                    pairs.append((ov - 0.1 * dist, ti, di))     # prefer overlap, then closeness
        pairs.sort(reverse=True)
        used_t, used_d = set(), set()
        seen: List[Track] = []
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti); used_d.add(di)
            tr = self.active[ti]
            tr.points.append({"t": t, **_point(detections[di])})
            tr.misses = 0.0
            seen.append(tr)
        for di, d in enumerate(detections):
            if di in used_d:
                continue
            tr = Track(id=0, name=d["name"], points=[{"t": t, **_point(d)}])
            self.active.append(tr)
            seen.append(tr)
        still = []
        for tr in self.active:
            if tr in seen:
                still.append(tr)
            elif t - tr.end > self.max_gap_s:
                self._finish(tr)
            else:
                still.append(tr)
        self.active = still
        for tr in seen:   # number tracks only once they are real
            if tr.id == 0 and tr.hits >= self.min_hits:
                tr.id = self._next; self._next += 1
        return [tr for tr in seen if tr.id]

    def _finish(self, tr: Track) -> None:
        if tr.hits >= self.min_hits and tr.id:
            self.finished.append(tr)

    def close(self) -> List[Track]:
        for tr in self.active:
            self._finish(tr)
        self.active = []
        for tr in self.finished:
            tr.name = tr.majority_name()
        return sorted(self.finished, key=lambda tr: tr.start)


def _point(d: Dict) -> Dict:
    p = {"box": [round(float(v), 1) for v in d["box"]], "conf": round(float(d["conf"]), 4), "name": d["name"]}
    if d.get("blur"):
        p["blur"] = True
    return p
