import math
from collections import Counter, deque

import cv2

# --- Settings --------------------------------------------------------------
# Distances are relative to the width of the top-down view.
MATCH_DIST = 0.10      # max distance between a track's predicted position and a new detection
POT_DISTANCE = 0.10    # a lost ball counts as potted if it vanished this close to a pocket
MIN_TRAVEL = 0.015     # min distance a ball must have moved (filters static false detections
                       # sitting in a pocket); set to 0 to switch it off
MAX_MISSING = 5        # frames a ball may be undetected before it is considered gone
MIN_HITS = 3           # min number of frames a ball must have been seen (filters flicker)

MAX_MESSAGES = 4       # max number of messages shown at once per detector
TEXT_COLOR = (0, 255, 255)
# ---------------------------------------------------------------------------


class PotEvent:
    def __init__(self, source, label, track_id, pocket_name, frame):
        self.source = source
        self.label = label
        self.track_id = track_id
        self.pocket_name = pocket_name
        self.frame = frame

    @property
    def text(self):
        return f"[{self.source}] {self.label} #{self.track_id} fell into {self.pocket_name} pocket"


class _Track:
    def __init__(self, track_id, label, center):
        self.id = track_id
        self.labels = Counter([label])
        self.center = center
        self.velocity = (0.0, 0.0)
        self.hits = 1
        self.missing = 0
        self.travel = 0.0

    @property
    def label(self):
        return self.labels.most_common(1)[0][0]

    def predicted(self, steps=1):
        return (self.center[0] + self.velocity[0] * steps,
                self.center[1] + self.velocity[1] * steps)

    def update(self, label, center):
        frames = self.missing + 1
        vx = (center[0] - self.center[0]) / frames
        vy = (center[1] - self.center[1]) / frames
        self.velocity = (0.5 * self.velocity[0] + 0.5 * vx, 0.5 * self.velocity[1] + 0.5 * vy)
        self.travel += math.hypot(center[0] - self.center[0], center[1] - self.center[1])
        self.center = center
        self.labels[label] += 1
        self.hits += 1
        self.missing = 0


class PocketEventDetector:
    """Follows the balls of ONE detector and reports when a ball falls into a pocket.

    A ball "falls into a pocket" when its track disappears (not detected for MAX_MISSING
    frames) while its last known position was next to a pocket.

    The detectors give no per-ball id (class_id is only the class), so a simple
    nearest-neighbour tracker assigns one: "ball #3", "red #2", ...

    update(detections, pockets, view_width, valid) -> list of PotEvent
        detections: [(label, (x, y)), ...] of the current frame
        pockets:    PocketManager.pockets
    draw(image, y) -> draws the active messages from row y, returns the next free row
    """

    def __init__(self, source, fps=30.0, display_seconds=2.0):
        self.source = source
        self.display_frames = max(1, int(round(fps * display_seconds)))
        self.tracks = []
        self._next_id = 1
        self.frame = 0
        self.messages = deque(maxlen=MAX_MESSAGES)   # (text, expire_frame)

    # -- tracking -------------------------------------------------------
    def update(self, detections, pockets, view_width, valid=True):
        self.frame += 1
        if not valid:           # e.g. the table is not found yet: do not age the tracks
            return []

        gate = MATCH_DIST * view_width
        pairs = []
        for ti, t in enumerate(self.tracks):
            px, py = t.predicted(t.missing + 1)
            for di, (_, (cx, cy)) in enumerate(detections):
                d = math.hypot(cx - px, cy - py)
                if d <= gate:
                    pairs.append((d, ti, di))
        pairs.sort()

        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            label, center = detections[di]
            self.tracks[ti].update(label, center)
            used_t.add(ti)
            used_d.add(di)

        events, alive = [], []
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missing += 1
                if t.missing > MAX_MISSING:
                    event = self._check_pot(t, pockets, view_width)
                    if event is not None:
                        events.append(event)
                    continue
            alive.append(t)

        for di, (label, center) in enumerate(detections):
            if di not in used_d:
                alive.append(_Track(self._next_id, label, center))
                self._next_id += 1
        self.tracks = alive

        for e in events:
            self.messages.append((e.text, self.frame + self.display_frames))
            print(e.text)
        return events

    def _check_pot(self, track, pockets, view_width):
        if track.hits < MIN_HITS or track.travel < MIN_TRAVEL * view_width:
            return None

        # last seen position, plus where the ball would be 1-2 frames later
        points = [track.center, track.predicted(1), track.predicted(2)]
        best_name, best_d = None, None
        for p in pockets:
            pos = p.center if (p.found and p.center is not None) else p.expected
            for pt in points:
                d = math.hypot(pt[0] - pos[0], pt[1] - pos[1])
                if best_d is None or d < best_d:
                    best_name, best_d = p.name, d

        if best_d is None or best_d > POT_DISTANCE * view_width:
            return None
        return PotEvent(self.source, track.label, track.id, best_name, self.frame)

    # -- visualisation --------------------------------------------------
    def draw(self, image, y=60):
        while self.messages and self.messages[0][1] < self.frame:
            self.messages.popleft()

        for text, _ in self.messages:
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(image, (6, y - th - 6), (14 + tw, y + base), (0, 0, 0), -1)
            cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        TEXT_COLOR, 2, cv2.LINE_AA)
            y += th + base + 12
        return y
