"""The counting state machine.

Each PHYSICAL bag has its own record (`Bag`), separate from the temporary
ByteTrack ID and from the worker carrying it:

   origin zone known --travel--> other zone confirmed for N frames --> 1 event
                                                    |
                        new origin = that zone (so a later return is counted
                        as a reverse transfer, but jitter is not)

An event is "confirmed" when all checks pass, or "pending" when the system is
unsure; pending events never change totals until an operator approves them.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from counting.association import Associator
from counting.geometry import Layout
from detection.detector import iou_matrix

STATIONARY, STACKED, CARRIED, MOVING, LOADING, UNLOADING = (
    "stationary", "stacked", "carried", "moving", "loading", "unloading")


@dataclass
class CountEvent:
    bag_id: int
    track_id: int
    direction: str           # "unloading" (A->B) or "loading" (B->A)
    status: str              # "confirmed" or "pending"
    reasons: list[str]
    t: float
    frame: int
    conf: float
    carrier_ids: list[int]
    box: list[float]
    path: list[list[float]]


@dataclass
class Bag:
    id: int
    track_id: int
    box: np.ndarray
    conf: float
    t: float
    born: np.ndarray
    history: deque = field(default_factory=lambda: deque(maxlen=90))  # (t, x, y, camera x, camera y)
    confs: deque = field(default_factory=lambda: deque(maxlen=30))
    zone: str | None = None          # last believed zone
    cand: str | None = None          # zone being confirmed
    cand_n: int = 0
    since: float = -1e9              # when it reached its current zone
    gate_ok: bool = False
    frames_out: int = 0              # frames since leaving the origin
    frames_carried: int = 0
    frames_moving: int = 0
    state: str = STATIONARY
    carriers: list[int] = field(default_factory=list)
    last_carried_t: float = -1e9
    offset: np.ndarray | None = None # position relative to the carrier
    doubts: set[str] = field(default_factory=set)
    visible: bool = True
    lost_checked: float = -1e9       # which disappearance was already judged

    @property
    def center(self):
        return np.array([(self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2])

    @property
    def diag(self):
        return max(float(np.hypot(self.box[2] - self.box[0], self.box[3] - self.box[1])), 1.0)


class BagCounter:
    def __init__(self, cfg: dict, layout: Layout):
        self.c, self.m, self.a = cfg["counting"], cfg["motion"], cfg["association"]
        self.assoc = Associator(self.a)
        self.layout = layout
        self.bags: dict[int, Bag] = {}
        self.by_track: dict[int, int] = {}
        self.recent: deque[tuple[CountEvent, np.ndarray]] = deque(maxlen=20)
        self.next_id = 1
        self.camera = np.zeros(2)             # total camera movement so far

    def set_layout(self, layout: Layout) -> None:
        """New lines/zones: forget zone memory so nothing is counted by the edit."""
        self.layout = layout
        for b in self.bags.values():
            b.zone = b.cand = None
            b.since = b.t
            b.cand_n = 0
            b.born = b.center
            self._reset_travel(b)

    def swap_sides(self, layout: Layout) -> None:
        """Same line, but truck and warehouse trade places. Bags on their way
        keep their history, so none is lost."""
        self.layout = layout
        other = {"A": "B", "B": "A", None: None}
        for b in self.bags.values():
            b.zone, b.cand = other[b.zone], other[b.cand]

    # ---------------------------------------------------------------- update
    def update(self, frame: int, t: float, bags, persons, keypoints=None, camera_shift=(0, 0)) -> list[CountEvent]:
        self.camera = self.camera + np.asarray(camera_shift, float)
        people = {p.id: p for p in persons}
        for b in self.bags.values():
            b.visible = False
        fresh = []
        for tr in bags:
            b = self.bags.get(self.by_track.get(tr.id, -1))
            if b is not None:
                c = np.array([(tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2])
                gap = max(t - b.t, 1e-3)
                if gap < 0.5 and np.hypot(*(c - b.center)) > self.c["jump_bag_diag"] * b.diag:
                    del self.by_track[tr.id]     # the ID jumped to another bag
                    b = None
            if b is None:
                fresh.append(tr)
            else:
                self._observe(b, tr, t)
        for tr in fresh:                          # after known bags are marked visible
            b = self._stitch(tr, t, people) or self._new_bag(tr, t)
            self.by_track[tr.id] = b.id
            self._observe(b, tr, t)

        events = []
        live = [b for b in self.bags.values() if b.visible]
        for b in live:
            self._classify(b, t, persons, people, keypoints)
        self._mark_stacks(live)
        for b in live:
            ev = self._advance(b, frame, t)
            if ev:
                events.append(ev)
        events += self._lost_at_line(frame, t)
        self._forget(t)
        return events

    def _new_bag(self, tr, t) -> Bag:
        c = np.array([(tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2])
        b = Bag(self.next_id, tr.id, tr.box, tr.conf, t, born=c)
        self.bags[b.id] = b
        self.next_id += 1
        return b

    def _observe(self, b: Bag, tr, t):
        prev = b.center if b.history else None
        b.box, b.conf, b.t, b.track_id, b.visible = np.asarray(tr.box, float), tr.conf, t, tr.id, True
        c = b.center
        if prev is not None and self.layout.type == "line" and self.layout.passes_gate(prev, c, self.c["line_end_bag_diag"] * b.diag):
            b.gate_ok = True
        b.history.append((t, c[0], c[1], *self.camera))
        b.confs.append(tr.conf)

    def _stitch(self, tr, t, people) -> Bag | None:
        """Rejoin a bag that vanished briefly and came back with a new ID."""
        c = np.array([(tr.box[0] + tr.box[2]) / 2, (tr.box[1] + tr.box[3]) / 2])
        diag = np.hypot(tr.box[2] - tr.box[0], tr.box[3] - tr.box[1])
        best = []
        for b in self.bags.values():
            gap = t - b.t
            if b.visible or not 0 < gap <= self.c["stitch_seconds"]:
                continue
            if not 0.4 < diag / b.diag < 2.5:
                continue
            guesses = [b.center, b.center + self._velocity(b) * gap]
            if b.offset is not None and b.carriers and b.carriers[0] in people:
                p = people[b.carriers[0]].box     # where the carrier would hold it now
                guesses.append(np.array([(p[0] + p[2]) / 2, (p[1] + p[3]) / 2]) + b.offset)
            best.append((min(np.hypot(*(c - g)) for g in guesses) / max(b.diag, diag), b))
        if not best:
            return None
        best.sort(key=lambda x: x[0])
        d, b = best[0]
        near = self.c["stitch_bag_diag"]
        if b.state in (STATIONARY, STACKED) and d > self.c["stitch_still_bag_diag"]:
            return None                         # a neighbour in the stack, not this bag
        if d > near * self.c["stitch_loose_factor"]:
            return None
        if d > near:
            b.doubts.add("lost_track_rejoined")
        elif len(best) > 1 and best[1][0] < min(near, d + 0.3) and best[1][1].zone != b.zone:
            b.doubts.add("ambiguous_identity")
        self.by_track.pop(b.track_id, None)
        return b

    # -------------------------------------------------------------- what is it doing?
    def _velocity(self, b: Bag) -> np.ndarray:
        h = [x for x in b.history if b.t - x[0] <= 0.5]
        if len(h) < 2 or h[-1][0] - h[0][0] < 1e-3:
            return np.zeros(2)
        return (np.array(h[-1][1:3]) - np.array(h[0][1:3])) / (h[-1][0] - h[0][0])

    def _is_moving(self, b: Bag, t) -> bool:
        # Position minus camera movement = real movement of the bag.
        pts = np.array([(x[1] - x[3], x[2] - x[4]) for x in b.history if t - x[0] <= self.m["window_seconds"]])
        k = max(1, len(pts) // 4)                 # averages hide box jitter
        return len(pts) >= 3 and np.hypot(*(pts[-k:].mean(0) - pts[:k].mean(0))) > self.m["min_move_bag_diag"] * b.diag

    def _classify(self, b: Bag, t, persons, people, keypoints):
        moving = self._is_moving(b, t)
        found = self.assoc.carriers(b.box, persons, keypoints)
        ids = [i for i, _ in found]
        paused = bool(set(ids) & set(b.carriers)) and t - b.last_carried_t <= self.a["hold_seconds"]
        if ids and (moving or paused):
            b.state, b.carriers = CARRIED, ids
            if moving:
                b.last_carried_t = t
            p = people[ids[0]].box
            b.offset = b.center - np.array([(p[0] + p[2]) / 2, (p[1] + p[3]) / 2])
        else:
            b.state, b.carriers = (MOVING if moving else STATIONARY), []
            b.offset = None

    def _mark_stacks(self, live):
        still = [b for b in live if b.state == STATIONARY]
        if len(still) < 2:
            return
        grow = np.array([[b.box[0] - .1 * b.diag, b.box[1] - .1 * b.diag,
                          b.box[2] + .1 * b.diag, b.box[3] + .1 * b.diag] for b in still])
        touch = iou_matrix(grow, grow) > 0
        for i, b in enumerate(still):
            if touch[i].sum() > 1:
                b.state = STACKED

    # -------------------------------------------------------------- zone logic
    def _reset_travel(self, b: Bag):
        b.frames_out, b.frames_carried, b.frames_moving = 0, 0, 0
        b.gate_ok = False
        b.doubts.clear()

    def _advance(self, b: Bag, frame, t) -> CountEvent | None:
        here = self.layout.locate(b.center)
        b.frames_out += 1
        b.frames_carried += b.state == CARRIED
        b.frames_moving += b.state in (CARRIED, MOVING)
        if here is not None and here == b.zone:
            # Still (or back) at the origin: cancel any half-finished journey.
            b.cand, b.cand_n = None, 0
            self._reset_travel(b)
        elif here is not None:
            b.cand_n = b.cand_n + 1 if b.cand == here else 1
            b.cand = here
            # A bag jittering on the line never travels, so it simply waits here.
            if b.cand_n >= self.c["confirm_frames"] and (b.zone is None or self._travelled(b)):
                return self._arrive(b, here, frame, t)
        if b.state in (CARRIED, MOVING) and b.zone:
            b.state = self._heading(b)
        return None

    def _travelled(self, b: Bag) -> bool:
        """Has it really moved since reaching its zone (recent history only)?"""
        pts = np.array([x[1:3] for x in b.history if x[0] >= b.since])
        far = np.hypot(*(pts - b.center).T).max() if len(pts) else 0.0
        return far >= self.c["min_travel_bag_diag"] * b.diag

    def _heading(self, b: Bag) -> str:
        """Label a travelling bag once it has left its origin zone."""
        if self.layout.locate(b.center) == b.zone:
            return b.state
        return UNLOADING if b.zone == "A" else LOADING

    def _arrive(self, b: Bag, zone, frame, t) -> CountEvent | None:
        origin, travelled = b.zone, self._travelled(b)
        gate = self.layout.type != "line" or b.gate_ok
        n = max(b.frames_out, 1)
        carried, moving = b.frames_carried / n, b.frames_moving / n
        doubts, born_outside = set(b.doubts), origin is None and self.layout.locate(b.born) is None
        conf = float(np.mean(b.confs))
        b.zone, b.cand, b.cand_n, b.since = zone, None, 0, t
        self._reset_travel(b)
        if origin is None and not (born_outside and travelled and self.layout.type == "zones"):
            return None                           # simply first seen in this zone
        if not travelled or not gate:
            return None
        if origin is None:
            doubts.add("origin_not_seen")
        need = self.c["min_carried_ratio"]
        if carried < need and not (self.c["allow_unattended_motion"] and moving >= need):
            doubts.add("no_carrier_seen")
        if conf < self.c["min_event_conf"]:
            doubts.add("low_confidence")
        direction = "unloading" if zone == "B" else "loading"
        if self.c["mode"] not in ("bidirectional", direction):
            return None
        for ev, box in self.recent:
            if (ev.bag_id != b.id and ev.direction == direction and t - ev.t <= self.c["duplicate_seconds"]
                    and self._same_place(b, ev, box)):
                doubts.add("possible_duplicate")
        ev = CountEvent(b.id, b.track_id, direction, "pending" if doubts else "confirmed", sorted(doubts), t,
                        frame, conf, list(b.carriers), [round(float(v), 1) for v in b.box],
                        [[round(x, 1), round(y, 1)] for _, x, y, *_ in list(b.history)[::3]])
        self.recent.append((ev, b.box.copy()))
        return ev

    def _lost_at_line(self, frame, t) -> list[CountEvent]:
        """A travelling bag that vanishes right at the line probably crossed it
        unseen. Nobody can be sure, so a person decides: always "pending"."""
        out = []
        for b in self.bags.values():
            if b.visible or b.zone is None or b.lost_checked == b.t or t - b.t < self.c["lost_at_line_seconds"] or len(b.history) < 3:
                continue
            b.lost_checked = b.t                 # judge each disappearance once
            if b.state in (STATIONARY, STACKED):
                continue
            gap = self.layout.gap(b.center, b.zone)
            before = max(self.layout.gap(x[1:3], b.zone) for x in b.history if b.t - x[0] <= 0.5)
            if gap > self.c["lost_at_line_bag_diag"] * b.diag or before - gap < 0.2 * b.diag:
                continue
            direction = "unloading" if b.zone == "A" else "loading"
            b.zone = "B" if b.zone == "A" else "A"   # so reappearing there adds nothing
            b.since = t
            if self.c["mode"] not in ("bidirectional", direction):
                continue
            out.append(CountEvent(b.id, b.track_id, direction, "pending", sorted(b.doubts | {"lost_at_line"}), b.t, frame,
                                  float(np.mean(b.confs)), list(b.carriers), [round(float(v), 1) for v in b.box],
                                  [[round(x[1], 1), round(x[2], 1)] for x in list(b.history)[::3]]))
            self._reset_travel(b)
        return out

    def _same_place(self, b: Bag, ev: CountEvent, box) -> bool:
        """Two bags counted together at the same spot are probably one bag."""
        other = self.bags.get(ev.bag_id)
        # Where that bag is now (or was last seen), not where it was counted:
        # on a conveyor every bag is counted at the same spot.
        now = other.box if other is not None else box
        return float(iou_matrix(b.box[None], now[None])[0, 0]) > self.c["duplicate_iou"]

    def _forget(self, t):
        for i in [i for i, b in self.bags.items() if t - b.t > max(self.c["stitch_seconds"], 5.0)]:
            self.by_track.pop(self.bags[i].track_id, None)
            del self.bags[i]
