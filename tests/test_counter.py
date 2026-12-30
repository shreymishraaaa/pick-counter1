"""Logic tests. The boxes are hand-written trajectories: they test the counting
RULES only and say nothing about how well the AI model sees real bags."""
from types import SimpleNamespace as T

import numpy as np
import pytest

from config.loader import load_settings
from counting.counter import BagCounter
from counting.geometry import Layout

W, H, FPS = 1280, 720, 25
LINE = {"type": "line", "line": [[.5, 0], [.5, 1]], "flip": True}  # A = left, B = right
ZONES = {"type": "zones", "zone_a": [[0, 0], [.35, 0], [.35, 1], [0, 1]], "zone_b": [[.65, 0], [1, 0], [1, 1], [.65, 1]]}


def obj(i, x, y, w, h, conf=.8):
    return T(id=i, box=np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2], float), conf=conf)


def bag(i, x, y=250, conf=.8): return obj(i, x, y, 90, 60, conf)
def person(i, x, y=400): return obj(i, x, y, 90, 300)


def run(script, layout=LINE, mode="bidirectional", over=None):
    """script(frame) -> (bags, persons) or None to finish."""
    cfg = load_settings({"counting": {"mode": mode, **(over or {})}})
    c = BagCounter(cfg, Layout(layout, W, H, cfg["counting"]["margin_frac"]))
    out, f = [], 0
    while (s := script(f)) is not None:
        out += c.update(f, f / FPS, *s)
        f += 1
    c.last = c
    return out, c


def walk(f, a=200, b=1080, n=80):
    return a + (b - a) * min(max(f / n, 0), 1)


def tally(ev, status="confirmed"):
    return tuple(sum(e.direction == d and e.status == status for e in ev) for d in ("unloading", "loading"))


@pytest.mark.parametrize("layout", [LINE, ZONES])
def test_single_worker_one_bag(layout):
    ev, _ = run(lambda f: ([bag(1, walk(f))], [person(9, walk(f))]) if f < 100 else None, layout)
    assert tally(ev) == (1, 0) and tally(ev, "pending") == (0, 0)


@pytest.mark.parametrize("layout", [LINE, ZONES])
def test_reverse_is_loading(layout):
    ev, _ = run(lambda f: ([bag(1, walk(f, 1080, 200))], [person(9, walk(f, 1080, 200))]) if f < 100 else None, layout)
    assert tally(ev) == (0, 1)


def test_multiple_workers():
    def s(f):
        xs = [walk(f - 25 * k) for k in range(4)]
        return ([bag(k + 1, x) for k, x in enumerate(xs)], [person(k + 11, x) for k, x in enumerate(xs)]) if f < 180 else None
    assert tally(run(s)[0]) == (4, 0)


def test_worker_with_two_bags():
    ev, _ = run(lambda f: ([bag(1, walk(f), 230), bag(2, walk(f), 400)], [person(9, walk(f))]) if f < 100 else None)
    assert tally(ev) == (2, 0)


def test_empty_handed_worker_and_stationary_stack():
    stack = [bag(1, 660, 500), bag(2, 670, 555), bag(3, 300, 600)]
    ev, c = run(lambda f: (stack, [person(9, walk(f))]) if f < 100 else None)
    assert ev == [] and c.bags[1].state == "stacked" and c.bags[3].state == "stationary"


def test_jitter_on_the_line_is_not_counted():
    rng = np.random.default_rng(0)
    assert run(lambda f: ([bag(1, 640 + rng.normal(0, 14))], []) if f < 300 else None)[0] == []


def test_hesitating_at_the_line_counts_once():
    def s(f):
        x = walk(f, 200, 680, 40) if f < 40 else 640 + 45 * np.cos((f - 40) / 6) if f < 120 else walk(f - 120, 680, 1080, 40)
        return ([bag(1, x)], [person(9, x)]) if f < 180 else None
    ev, _ = run(s)
    u, l = tally(ev)
    assert u - l == 1


def test_there_and_back():
    def s(f):
        x = walk(f) if f < 100 else walk(f - 100, 1080, 200)
        return ([bag(1, x)], [person(9, x)]) if f < 200 else None
    assert tally(run(s)[0]) == (1, 1)


def test_same_zone_movement():
    assert run(lambda f: ([bag(1, walk(f, 60, 400))], [person(9, walk(f, 60, 400))]) if f < 100 else None, ZONES)[0] == []


def test_id_switch_and_short_disappearance():
    def s(f):
        if f >= 100: return None
        bags = [] if 36 <= f < 48 else [bag(1 if f < 36 else 2, walk(f))]
        return bags, [person(9, walk(f))]
    ev, c = run(s)
    assert tally(ev) == (1, 0) and c.next_id == 2


def test_handover_between_workers_counts_once():
    def s(f):
        x = walk(f)
        return ([bag(1, x)], [person(9, x if f < 35 else walk(35)), person(10, x if f >= 35 else walk(35) + 60)]) if f < 100 else None
    assert tally(run(s)[0]) == (1, 0)


def test_conveyor_without_worker():
    s = lambda f: ([bag(1, walk(f))], []) if f < 100 else None
    assert tally(run(s)[0]) == (1, 0)
    assert tally(run(s, over={"allow_unattended_motion": False})[0], "pending") == (1, 0)


def test_low_confidence_goes_to_review():
    ev, _ = run(lambda f: ([bag(1, walk(f), conf=.15)], [person(9, walk(f))]) if f < 100 else None)
    assert tally(ev) == (0, 0) and ev[0].reasons == ["low_confidence"]


def test_two_boxes_on_one_bag_not_confirmed_twice():
    ev, _ = run(lambda f: ([bag(1, walk(f)), bag(2, walk(f) + 8)], [person(9, walk(f))]) if f < 100 else None)
    assert tally(ev) == (1, 0) and tally(ev, "pending") == (1, 0)


def test_origin_not_seen_is_pending():
    ev, _ = run(lambda f: ([bag(1, walk(f, 560, 1080))], [person(9, walk(f, 560, 1080))]) if f < 100 else None, ZONES)
    assert tally(ev, "pending") == (1, 0) and "origin_not_seen" in ev[0].reasons


def test_bag_whose_edge_crosses_the_line_end_counts():
    # Real case: the line was drawn a little short, so the bag's centre passed just outside it.
    short = {"type": "line", "line": [[.5, 0], [.5, .33]], "flip": True}   # ends at y=238, bag centre y=250
    ev, _ = run(lambda f: ([bag(1, walk(f))], [person(9, walk(f))]) if f < 100 else None, short)
    assert tally(ev) == (1, 0)


def test_walking_around_the_line_end():
    short = {"type": "line", "line": [[.5, .6], [.5, 1]], "flip": True}
    assert run(lambda f: ([bag(1, walk(f), 100)], [person(9, walk(f), 250)]) if f < 100 else None, short)[0] == []


@pytest.mark.parametrize("mode,want", [("loading", (0, 1)), ("unloading", (1, 0))])
def test_modes(mode, want):
    def s(f):
        x = walk(f) if f < 100 else walk(f - 100, 1080, 200)
        return ([bag(1, x)], [person(9, x)]) if f < 200 else None
    assert tally(run(s, mode=mode)[0]) == want


def test_stolen_track_id_starts_a_new_bag():
    """ByteTrack hands ID 1 from a dropped bag to a different, distant bag."""
    ev, c = run(lambda f: ([bag(1, 200 if f < 40 else 1100)], []) if f < 80 else None)
    assert ev == [] and c.next_id == 3


def test_editing_the_line_does_not_count():
    cfg = load_settings()
    c = BagCounter(cfg, Layout(LINE, W, H, .012))
    for f in range(20): assert not c.update(f, f / FPS, [bag(1, 500)], [])
    c.set_layout(Layout({"type": "line", "line": [[.3, 0], [.3, 1]], "flip": True}, W, H, .012))
    for f in range(20, 60): assert not c.update(f, f / FPS, [bag(1, 500)], [])


def test_flickering_stacked_bag_is_not_joined_to_its_neighbour():
    def s(f):
        a, b = bag(1, 300, 500), bag(2, 300, 560)
        return ([a, b] if f < 30 else [b, bag(3, 395, 500)], []) if f < 60 else None
    ev, c = run(s)
    assert ev == [] and c.next_id == 4          # the new box is a new bag


def test_shaking_camera_does_not_make_parked_bags_move():
    cfg = load_settings()
    c, x = BagCounter(cfg, Layout(LINE, W, H, .012)), 500.0
    for f in range(60):
        dx = 12 * np.cos(f / 5)
        x += dx
        assert not c.update(f, f / FPS, [bag(1, x)], [], camera_shift=(dx, 0))
        assert c.bags[1].state == "stationary"


def test_camera_motion_is_measured():
    from tracking.camera_motion import CameraMotion
    import cv2
    img = cv2.GaussianBlur(np.random.default_rng(0).integers(0, 255, (480, 700, 3), np.uint8), (0, 0), 4)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    cam = CameraMotion()
    cam(img[:, 20:660], [])
    assert np.allclose(cam(img[:, 12:652], []), (8, 0), atol=1)


def test_carried_bag_that_vanishes_at_the_line_goes_to_review():
    def s(f):                                    # crosses x=640 at frame 40
        return ([bag(1, walk(f))] if f < 37 else [], [person(9, walk(f))]) if f < 100 else None
    ev, _ = run(s)
    assert tally(ev, "pending") == (1, 0) and "lost_at_line" in ev[0].reasons and tally(ev) == (0, 0)


def test_vanishing_far_from_the_line_or_reappearing_adds_nothing():
    assert run(lambda f: ([bag(1, walk(f))] if f < 20 else [], [person(9, walk(f))]) if f < 100 else None)[0] == []
    ev, _ = run(lambda f: ([] if 37 <= f < 60 else [bag(1, walk(f))], [person(9, walk(f))]) if f < 100 else None)
    assert len(ev) == 1                          # one bag, one event


def test_fast_conveyor_bags_are_not_called_duplicates():
    """A bag every 0.6 s; each disappears from view shortly after the line."""
    def s(f):
        out = []
        for k in range(5):
            x = 200 + (f - 15 * k) * 14
            if 200 <= x < 860: out.append(bag(k + 1, x))
        return (out, []) if f < 130 else None
    ev, _ = run(s)
    assert tally(ev) == (5, 0) and tally(ev, "pending") == (0, 0)
