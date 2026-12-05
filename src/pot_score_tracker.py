from collections import Counter

import cv2

# Snooker ball values. The cue ball (white) is not worth anything.
POINTS = {
    "red": 1, "yellow": 2, "green": 3, "brown": 4,
    "blue": 5, "pink": 6, "black": 7,
}
COLOR_ORDER = ["red", "yellow", "green", "brown", "blue", "pink", "black"]
CUE_BALL = "white"
UNKNOWN = "unknown"

TITLE_COLOR = (0, 255, 255)
TEXT_COLOR = (255, 255, 255)


def normalize_label(label):
    """Colour name of a potted ball; anything unusable becomes 'unknown'."""
    if label is None:
        return UNKNOWN
    label = str(label).strip().lower()
    if label in POINTS or label == CUE_BALL:
        return label
    return UNKNOWN


class PotRecord:
    def __init__(self, time_s, label, track_id, pocket_name):
        self.time_s = time_s
        self.label = label
        self.track_id = track_id
        self.pocket_name = pocket_name
        self.points = POINTS.get(label, 0)


class PotScoreTracker:
    """Level 0 scoring: the sum of the values of the balls that fell into a pocket.

    It does NOT know about turns, fouls or re-spotted colours, so a potted white
    or an unrecognised ball is counted, but worth 0 points.

    One tracker per ball detector (each detector has its own pot events).

    add(events, time_s) -> store the PotEvents of this frame (time_s: video time in seconds)
    draw(image, y)      -> scoreboard in the top right corner, returns the next free row
    summary_text()      -> the summary of the whole clip
    """

    def __init__(self, source):
        self.source = source
        self.records = []

    # -- data -----------------------------------------------------------
    def add(self, events, time_s):
        for e in events:
            self.records.append(PotRecord(time_s, normalize_label(e.label),
                                          e.track_id, e.pocket_name))

    @property
    def total_points(self):
        return sum(r.points for r in self.records)

    @property
    def pot_count(self):
        return len(self.records)

    def counts(self):
        return Counter(r.label for r in self.records)

    # -- text -----------------------------------------------------------
    @staticmethod
    def _format_time(t):
        minutes, seconds = divmod(t, 60)
        return f"{int(minutes):02d}:{seconds:04.1f}"

    def summary_text(self):
        counts = self.counts()
        lines = [f"=== Pot summary [{self.source}] ===",
                 f"Pots: {self.pot_count}   Points: {self.total_points}"
                 "   (sum of the potted balls' values; no fouls, turns or re-spots)"]
        for name in COLOR_ORDER:
            if counts[name]:
                lines.append(f"  {name:<7} x{counts[name]}   {counts[name] * POINTS[name]} pts")
        if counts[CUE_BALL]:
            lines.append(f"  {'white':<7} x{counts[CUE_BALL]}   0 pts (cue ball)")
        if counts[UNKNOWN]:
            lines.append(f"  {'unknown':<7} x{counts[UNKNOWN]}   0 pts (colour not recognised)")
        if self.records:
            lines.append("Timeline:")
            for r in self.records:
                lines.append(f"  {self._format_time(r.time_s)}  {r.label} #{r.track_id}"
                             f" -> {r.pocket_name}  (+{r.points})")
        return "\n".join(lines)

    # -- visualisation --------------------------------------------------
    def _lines(self):
        counts = self.counts()
        lines = [f"{self.source}  pots: {self.pot_count}  points: {self.total_points}"]

        parts = [f"{n} x{counts[n]}" for n in COLOR_ORDER if counts[n]]
        for i in range(0, len(parts), 3):
            lines.append("  ".join(parts[i:i + 3]))

        extra = []
        if counts[CUE_BALL]:
            extra.append(f"cue ball x{counts[CUE_BALL]}")
        if counts[UNKNOWN]:
            extra.append(f"unknown x{counts[UNKNOWN]}")
        if extra:
            lines.append("  ".join(extra))
        return lines

    def draw(self, image, y=10, right_margin=70):
        """Top right, kept clear of the top-right pocket circle."""
        lines = self._lines()
        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2

        sizes = [cv2.getTextSize(t, font, scale, thick) for t in lines]
        box_w = max(s[0][0] for s in sizes) + 16
        line_h = max(s[0][1] + s[1] for s in sizes) + 8
        box_h = line_h * len(lines) + 8

        x = max(image.shape[1] - right_margin - box_w, 0)
        cv2.rectangle(image, (x, y), (x + box_w, y + box_h), (0, 0, 0), -1)
        cv2.rectangle(image, (x, y), (x + box_w, y + box_h), TITLE_COLOR, 1)

        for i, text in enumerate(lines):
            color = TITLE_COLOR if i == 0 else TEXT_COLOR
            cv2.putText(image, text, (x + 8, y + (i + 1) * line_h),
                        font, scale, color, thick, cv2.LINE_AA)
        return y + box_h + 6