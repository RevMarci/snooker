import math
from collections import Counter, deque

import cv2

# --- Settings --------------------------------------------------------------
# Distances are relative to the width of the top-down view, speeds are per frame.
MATCH_DIST = 0.10      # max distance between a track's predicted position and a new detection
MOVING_GATE = 0.04     # a ball that is moving fast is predicted well -> tight gate (min size)
GATE_SPEED_FACTOR = 2.5  # ... gate = max(MOVING_GATE, GATE_SPEED_FACTOR * speed), at most MATCH_DIST
SLOW_SPEED = 0.012     # below this the ball counts as (almost) standing still
LABEL_MISMATCH_COST = 0.5  # a different colour is a penalty (x gate), NOT a reason to lose the ball
MOVING_VOTE = 0.15     # weight of a colour seen while the ball moves fast (motion blur mixes the
                       # ball with the cloth and the colour comes out wrong, e.g. red -> brown)

MOVE_SPEED = 0.005    # a ball faster than this (per frame) counts as moving (for the shot detection)

POT_DISTANCE = 0.10    # a lost ball counts as potted if it vanished this close to a pocket
MIN_TRAVEL = 0.015     # min distance a ball must have moved (filters static false detections
                       # sitting in a pocket); set to 0 to switch it off
MAX_MISSING = 5        # frames a ball may be undetected before it is considered gone
MIN_HITS = 3           # min number of frames a ball must have been seen (filters flicker)

DUP_FRAMES = 15        # the same pocket + the same spot within this many frames = one pot
DUP_DIST = 0.05

MAX_MESSAGES = 4       # max number of messages shown at once per detector
TEXT_COLOR = (0, 255, 255)
GENERIC_LABELS = {"ball", "unknown"}
# ---------------------------------------------------------------------------


class PotEvent:
    def __init__(self, source, label, track_id, pocket_name, frame, pos=(0, 0)):
        self.source = source
        self.label = label
        self.track_id = track_id
        self.pocket_name = pocket_name
        self.frame = frame
        self.pos = pos

    @property
    def text(self):
        return f"[{self.source}] {self.label} #{self.track_id} fell into {self.pocket_name} pocket"


class _Track:
    def __init__(self, track_id, label, center):
        self.id = track_id
        self.votes = Counter({label: 1.0})   # colour votes over the WHOLE life of the ball
        self.center = center
        self.velocity = (0.0, 0.0)
        self.hits = 1
        self.missing = 0
        self.travel = 0.0

    @property
    def label(self):
        specific = {k: v for k, v in self.votes.items() if k not in GENERIC_LABELS}
        pool = specific if specific else self.votes
        return max(pool, key=pool.get)

    @property
    def speed(self):
        return math.hypot(self.velocity[0], self.velocity[1])

    def predicted(self, steps=1):
        return (self.center[0] + self.velocity[0] * steps,
                self.center[1] + self.velocity[1] * steps)

    def update(self, label, center, view_width):
        frames = self.missing + 1
        vx = (center[0] - self.center[0]) / frames
        vy = (center[1] - self.center[1]) / frames
        self.velocity = (0.5 * self.velocity[0] + 0.5 * vx, 0.5 * self.velocity[1] + 0.5 * vy)
        self.travel += math.hypot(center[0] - self.center[0], center[1] - self.center[1])
        self.center = center

        # a colour read while the ball rushes along is unreliable: it votes with a small weight
        moving = self.speed > SLOW_SPEED * view_width
        self.votes[label] += MOVING_VOTE if moving else 1.0
        self.hits += 1
        self.missing = 0


class PocketEventDetector:
    """Follows the balls of ONE detector and reports when a ball falls into a pocket."""

    def __init__(self, source, fps=30.0, display_seconds=2.0):
        self.source = source
        self.display_frames = max(1, int(round(fps * display_seconds)))
        self.tracks = []
        self._next_id = 1
        self.frame = 0
        self.messages = deque(maxlen=MAX_MESSAGES)   # (text, expire_frame)
        self._recent_pots = []                       # (frame, pocket_name, pos)

    def moving_balls(self, view_width):
        """Number of balls that are moving right now (used to find the start and end of a shot)."""
        return sum(1 for t in self.tracks
                   if t.missing == 0 and t.hits >= 2 and t.speed > MOVE_SPEED * view_width)

    @staticmethod
    def _compatible_labels(track_label: str, det_label: str) -> bool:
        if track_label in GENERIC_LABELS or det_label in GENERIC_LABELS:
            return True
        return track_label == det_label

    def _gate(self, track, view_width):
        """Search radius around the predicted position.
        A ball that is standing still may start to move fast -> wide gate.
        A ball that is rolling fast is predicted well -> tight gate, so a false detection
        a little further away (e.g. the jaw of a pocket) is not taken for the ball."""
        wide = MATCH_DIST * view_width
        if track.speed <= SLOW_SPEED * view_width:
            return wide
        tight = max(MOVING_GATE * view_width, GATE_SPEED_FACTOR * track.speed * (track.missing + 1))
        return min(wide, tight)

    # -- tracking -------------------------------------------------------
    def update(self, detections, pockets, view_width, valid=True):
        self.frame += 1
        if not valid:           # e.g. the table is not found yet: do not age the tracks
            return []

        pairs = []
        for ti, t in enumerate(self.tracks):
            px, py = t.predicted(t.missing + 1)
            gate = self._gate(t, view_width)
            for di, (det_label, (cx, cy)) in enumerate(detections):
                d = math.hypot(cx - px, cy - py)
                if d > gate:
                    continue
                cost = d
                if not self._compatible_labels(t.label, det_label):
                    cost += LABEL_MISMATCH_COST * gate      # soft: only a preference
                pairs.append((cost, ti, di))
        pairs.sort()

        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            label, center = detections[di]
            self.tracks[ti].update(label, center, view_width)
            used_t.add(ti)
            used_d.add(di)

        events, alive = [], []
        for ti, t in enumerate(self.tracks):
            if ti not in used_t:
                t.missing += 1
                if t.missing > MAX_MISSING:
                    event = self._check_pot(t, pockets, view_width)
                    if event is not None and not self._is_duplicate(event, view_width):
                        events.append(event)
                        self._recent_pots.append((self.frame, event.pocket_name, event.pos))
                    continue
            alive.append(t)

        for di, (label, center) in enumerate(detections):
            if di not in used_d:
                alive.append(_Track(self._next_id, label, center))
                self._next_id += 1
        self.tracks = alive

        self._recent_pots = [r for r in self._recent_pots if self.frame - r[0] <= DUP_FRAMES]

        for e in events:
            self.messages.append((e.text, self.frame + self.display_frames))
            print(e.text)
        return events

    def _is_duplicate(self, event, view_width):
        """Two tracks of the same ball (e.g. a lost and a re-found one) must give ONE pot."""
        for frame, pocket, pos in self._recent_pots:
            if (pocket == event.pocket_name and self.frame - frame <= DUP_FRAMES
                    and math.hypot(pos[0] - event.pos[0], pos[1] - event.pos[1]) <= DUP_DIST * view_width):
                return True
        return False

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
        return PotEvent(self.source, track.label, track.id, best_name, self.frame, track.center)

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