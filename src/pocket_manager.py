import math
from collections import deque

import cv2
import numpy as np

from src.table_top_view import _margin as TABLE_MARGIN_PX

# --- Settings --------------------------------------------------------------
# A pixel is "dark" if its HSV value is below DARK_RATIO * (brightness of the cloth),
# limited to the [DARK_MIN, DARK_MAX] range. Relative -> works with different lighting,
# and also catches dark-green pockets, not only black ones.
DARK_RATIO = 0.45
DARK_MIN = 25
DARK_MAX = 90

# All sizes are relative to the cloth width.
ROI_HALF = 0.11            # half-size of the search window around the expected pocket position
MAX_SHIFT = 0.09           # max distance of a found centre from the expected one
PROX_SIGMA = 0.06          # blobs closer to the expected position are preferred
MIN_RADIUS = 0.012         # min radius of the circle that fits into the dark blob (rejects thin rails)
DRAW_RADIUS = 0.03         # radius of the circle drawn for a found pocket
MAX_DARK_FRACTION = 0.90   # an ROI that is (almost) completely dark is rejected (e.g. black frame)

HISTORY = 30               # number of frames used for smoothing
MIN_DETECTIONS = 3         # min number of successful frames to call a pocket "found"
MIN_RATIO = 0.5            # min fraction of successful frames in the history

COLOR_FOUND = (0, 255, 0)
COLOR_MISSING = (0, 0, 255)
# ---------------------------------------------------------------------------


class Pocket:
    def __init__(self, name, expected):
        self.name = name
        self.expected = (float(expected[0]), float(expected[1]))
        self.history = deque(maxlen=HISTORY)   # (cx, cy, r) or None per frame
        self.center = None                      # smoothed centre (x, y)
        self.radius = 0.0                       # smoothed inscribed radius
        self.found = False

    def push(self, detection):
        self.history.append(detection)
        hits = [d for d in self.history if d is not None]

        if len(hits) >= MIN_DETECTIONS and len(hits) / len(self.history) >= MIN_RATIO:
            arr = np.array(hits, dtype=np.float32)
            self.center = (float(np.median(arr[:, 0])), float(np.median(arr[:, 1])))
            self.radius = float(np.median(arr[:, 2]))
            self.found = True
        else:
            self.center = None
            self.radius = 0.0
            self.found = False


class PocketManager:
    """Detects the 6 pockets on the top-down table view (output of table_top_view).

    update(table_frame) -> list of Pocket (found / center / radius)
    draw(image)         -> draws the result onto the given image (in place)
    debug_view(frame)   -> image showing the dark mask and the search windows (for tuning)
    """

    def __init__(self, margin=TABLE_MARGIN_PX):
        self.margin = margin
        self.pockets = []
        self._shape = None
        self.last_threshold = 0

    # -- layout ---------------------------------------------------------
    def _build_layout(self, h, w):
        m = self.margin
        cw, ch = w - 2 * m, h - 2 * m
        self.cloth_w = cw
        self.roi_half = int(round(ROI_HALF * cw))
        self.max_shift = MAX_SHIFT * cw
        self.sigma = PROX_SIGMA * cw
        self.min_radius = MIN_RADIUS * cw
        self.draw_radius = max(int(round(DRAW_RADIUS * cw)), 8)

        left, right, top, bottom = m, m + cw, m, m + ch
        pts = [
            ("TL", (left, top)), ("TR", (right, top)),
            ("BL", (left, bottom)), ("BR", (right, bottom)),
        ]
        # Middle pockets sit on the two long sides of the table.
        if ch >= cw:
            pts += [("ML", (left, m + ch / 2)), ("MR", (right, m + ch / 2))]
        else:
            pts += [("MT", (m + cw / 2, top)), ("MB", (m + cw / 2, bottom))]

        self.pockets = [Pocket(n, p) for n, p in pts]
        self._shape = (h, w)

    # -- detection ------------------------------------------------------
    def _roi(self, pocket, h, w):
        ex, ey = pocket.expected
        return (max(0, int(ex) - self.roi_half), max(0, int(ey) - self.roi_half),
                min(w, int(ex) + self.roi_half), min(h, int(ey) + self.roi_half))

    def _threshold(self, frame):
        """Dark limit from the brightness of the cloth (centre of the view, every 4th pixel).
        The V channel of HSV is simply the max of B, G, R."""
        h, w = frame.shape[:2]
        centre = frame[h // 3: 2 * h // 3: 4, w // 4: 3 * w // 4: 4]
        ref = float(np.median(centre.max(axis=2)))
        thr = min(DARK_MAX, max(DARK_MIN, DARK_RATIO * ref))
        self.last_threshold = thr
        return thr

    def _roi_value(self, frame, roi):
        """Blurred V channel of one search window only (not of the whole frame)."""
        h, w = frame.shape[:2]
        x0, y0, x1, y1 = roi
        e = 3   # extra border so the blur at the window edge sees the real neighbours
        ex0, ey0, ex1, ey1 = max(0, x0 - e), max(0, y0 - e), min(w, x1 + e), min(h, y1 + e)
        blurred = cv2.GaussianBlur(frame[ey0:ey1, ex0:ex1], (5, 5), 0)
        v = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)[:, :, 2]
        return v[y0 - ey0: y1 - ey0, x0 - ex0: x1 - ex0]

    def _detect_one(self, v_roi, thr, roi, pocket, h, w):
        x0, y0, x1, y1 = roi
        if x1 - x0 < 5 or y1 - y0 < 5:
            return None

        dark = (v_roi < thr).astype(np.uint8) * 255
        if dark.mean() / 255.0 > MAX_DARK_FRACTION:
            return None

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, k)

        # The image border counts as an obstacle (1 px zero padding on the sides that touch it),
        # so a pocket cut by the edge of the view is not pulled onto the edge.
        pt, pb = int(y0 == 0), int(y1 == h)
        pl, pr = int(x0 == 0), int(x1 == w)
        dark_p = cv2.copyMakeBorder(dark, pt, pb, pl, pr, cv2.BORDER_CONSTANT, value=0)

        # Radius of the largest circle that fits into the dark region: thin dark rails
        # and shadows get a small value, a pocket gets a big one.
        dt = cv2.distanceTransform(dark_p, cv2.DIST_L2, 5)
        dt = dt[pt:pt + dark.shape[0], pl:pl + dark.shape[1]]

        ex, ey = pocket.expected
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = (xx - ex) ** 2 + (yy - ey) ** 2
        score = dt * np.exp(-d2 / (2 * self.sigma ** 2))

        _, _, _, loc = cv2.minMaxLoc(score)
        r = float(dt[loc[1], loc[0]])
        cx, cy = loc[0] + x0, loc[1] + y0

        if r < self.min_radius:
            return None
        if math.hypot(cx - ex, cy - ey) > self.max_shift:
            return None
        return (cx, cy, r)

    def update(self, table_frame):
        h, w = table_frame.shape[:2]
        if self._shape != (h, w):
            self._build_layout(h, w)

        # table_top_view returns a black image until the table is found
        if table_frame[::16, ::16].mean() < 5:     # sub-sampled: the full mean() costs ~2 ms
            for p in self.pockets:
                p.push(None)
            return self.pockets

        # Only the 6 small search windows are processed, not the whole 960x1677 frame.
        thr = self._threshold(table_frame)
        for p in self.pockets:
            roi = self._roi(p, h, w)
            v_roi = self._roi_value(table_frame, roi)
            p.push(self._detect_one(v_roi, thr, roi, p, h, w))
        return self.pockets

    # -- visualisation --------------------------------------------------
    def draw(self, image):
        if not self.pockets:
            return image

        for p in self.pockets:
            if p.found:
                c = (int(round(p.center[0])), int(round(p.center[1])))
                r = self.draw_radius
                cv2.circle(image, c, r, COLOR_FOUND, 2)
                cv2.drawMarker(image, c, COLOR_FOUND, cv2.MARKER_CROSS, 12, 2)
                cv2.putText(image, p.name, (c[0] + r + 4, c[1] + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLOR_FOUND, 2)
            else:
                c = (int(round(p.expected[0])), int(round(p.expected[1])))
                r = self.draw_radius
                cv2.circle(image, c, r, COLOR_MISSING, 1)
                cv2.putText(image, p.name + "?", (c[0] + r + 4, c[1] + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_MISSING, 1)

        n_found = sum(p.found for p in self.pockets)
        color = COLOR_FOUND if n_found == len(self.pockets) else COLOR_MISSING
        cv2.putText(image, f"Pockets: {n_found}/{len(self.pockets)}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        return image

    def debug_view(self, table_frame):
        """Dark mask + search windows + expected positions, to tune the settings above."""
        h, w = table_frame.shape[:2]
        if self._shape != (h, w):
            self._build_layout(h, w)
        v = cv2.cvtColor(cv2.GaussianBlur(table_frame, (5, 5), 0), cv2.COLOR_BGR2HSV)[:, :, 2]
        dark = (v < self._threshold(table_frame)).astype(np.uint8) * 255
        view = cv2.cvtColor(dark, cv2.COLOR_GRAY2BGR)
        for p in self.pockets:
            x0, y0, x1, y1 = self._roi(p, h, w)
            cv2.rectangle(view, (x0, y0), (x1 - 1, y1 - 1), (255, 128, 0), 1)
            cv2.drawMarker(view, (int(p.expected[0]), int(p.expected[1])),
                           (0, 0, 255), cv2.MARKER_CROSS, 16, 2)
        cv2.putText(view, f"dark threshold: {self.last_threshold:.0f}", (10, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        return view