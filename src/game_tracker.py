import math
from collections import Counter, deque

import cv2

from src.pot_score_tracker import POINTS, COLOR_ORDER, CUE_BALL, normalize_label

# --- Settings --------------------------------------------------------------
START_FRAMES = 3         # the balls must move this many frames in a row to start a shot
REST_SECONDS = 0.8       # ... and stand still this long to end it
MIN_SHOT_SECONDS = 0.4   # a shorter movement without any pot is noise, not a shot
FOUL_MIN = 4             # points for the opponent after a foul (at least 4 in snooker)
MESSAGE_SECONDS = 3.0    # how long the "miss / foul / pot" message stays on the screen
MAX_MESSAGES = 3

TITLE_COLOR = (0, 255, 255)
ACTIVE_COLOR = (0, 255, 0)
TEXT_COLOR = (255, 255, 255)
# ---------------------------------------------------------------------------


class Player:
    def __init__(self, name):
        self.name = name
        self.points = 0
        self.current_break = 0
        self.highest_break = 0
        self.pots = Counter()
        self.misses = 0
        self.fouls = 0

    def add_points(self, pts):
        self.points += pts
        self.current_break += pts
        self.highest_break = max(self.highest_break, self.current_break)

    def end_break(self):
        self.current_break = 0


class Shot:
    def __init__(self, number, player_index, start_s):
        self.number = number
        self.player_index = player_index
        self.start_s = start_s
        self.end_s = start_s
        self.pots = []              # labels of the balls that fell into a pocket
        self.outcome = ""           # "pot" | "miss" | "foul"
        self.points = 0             # points the shooter got
        self.foul_points = 0        # points the opponent got
        self.next_player_index = player_index


class GameTracker:
    """Level 1 game following for ONE ball detector: two players, shots, turns.

    * A shot starts when the balls begin to move and ends when everything stands still.
    * A shot with a pot: the shooter gets the value of the potted balls and goes on.
    * A shot without any pot (a miss): the turn goes to the other player.
    * The cue ball potted = foul: the opponent gets max(4, value of the highest ball
      potted), the shooter gets nothing, and the turn goes to the other player.

    Player 1 takes the first shot (the clip starts at 0-0).
    NOT checked yet: which ball is "on", the first ball hit, re-spotted colours, free ball.

    update(events, moving, time_s): events = PotEvents of this frame, moving = are any balls moving
    draw_board(image, y) / draw_messages(image, y) -> next free row
    """

    def __init__(self, source, frame_rate=30.0, names=("Player 1", "Player 2")):
        self.source = source
        self.frame_rate = max(1.0, float(frame_rate))
        self.players = [Player(names[0]), Player(names[1])]
        self.current = 0
        self.shots = []
        self.in_shot = False
        self.moving = False

        self._shot = None
        self._move_run = 0
        self._rest_run = 0
        self._first_move_time = 0.0
        self._rest_frames = max(1, int(math.ceil(REST_SECONDS * self.frame_rate)))
        self._message_frames = max(1, int(round(MESSAGE_SECONDS * self.frame_rate)))
        self._frame = 0
        self.messages = deque(maxlen=MAX_MESSAGES)    # (text, expire_frame)

    # -- helpers --------------------------------------------------------
    @property
    def opponent(self):
        return 1 - self.current

    def _say(self, text):
        self.messages.append((text, self._frame + self._message_frames))

    # -- main entry -----------------------------------------------------
    def update(self, events, moving, time_s):
        self._frame += 1
        self.moving = bool(moving)

        if not self.in_shot:
            self._move_run = self._move_run + 1 if moving else 0
            if self._move_run == 1:
                self._first_move_time = time_s
            if self._move_run >= START_FRAMES:
                self.in_shot = True
                self._rest_run = 0
                self._shot = Shot(len(self.shots) + 1, self.current, self._first_move_time)

        if self.in_shot:
            for e in events:
                self._shot.pots.append(normalize_label(e.label))
            self._rest_run = 0 if moving else self._rest_run + 1
            if self._rest_run >= self._rest_frames:
                end_s = time_s - self._rest_run / self.frame_rate
                self._finish_shot(max(end_s, self._shot.start_s))
        else:
            for e in events:                  # a pot while no shot is running: still count it
                self._pot_outside_shot(normalize_label(e.label))

    # -- rules ----------------------------------------------------------
    def _pot_outside_shot(self, label):
        player = self.players[self.current]
        pts = POINTS.get(label, 0)
        if label == CUE_BALL:
            return
        player.pots[label] += 1
        player.add_points(pts)
        self._say(f"{player.name}: {label} +{pts}")

    def _finish_shot(self, end_s):
        shot = self._shot
        self.in_shot = False
        self._shot = None
        self._move_run = 0
        shot.end_s = end_s

        duration = shot.end_s - shot.start_s
        if not shot.pots and duration < MIN_SHOT_SECONDS:
            return                              # noise, not a shot

        shooter = self.players[self.current]
        opponent = self.players[self.opponent]
        pots = shot.pots
        scoring = [p for p in pots if p in POINTS]
        n = shot.number

        if CUE_BALL in pots:
            shot.outcome = "foul"
            shot.foul_points = max(FOUL_MIN, max((POINTS[p] for p in scoring), default=0))
            opponent.points += shot.foul_points
            shooter.fouls += 1
            shooter.end_break()
            self.current = self.opponent
            self._say(f"Shot {n}: FOUL +{shot.foul_points} {opponent.name}")
        elif pots:
            shot.outcome = "pot"
            shot.points = sum(POINTS.get(p, 0) for p in pots)
            for p in pots:
                shooter.pots[p] += 1
            shooter.add_points(shot.points)
            self._say(f"Shot {n}: {shooter.name} +{shot.points} (break {shooter.current_break})")
        else:
            shot.outcome = "miss"
            shooter.misses += 1
            shooter.end_break()
            self.current = self.opponent
            self._say(f"Shot {n}: miss -> {self.players[self.current].name}")

        shot.next_player_index = self.current
        self.shots.append(shot)

    # -- text -----------------------------------------------------------
    @staticmethod
    def _format_time(t):
        minutes, seconds = divmod(max(t, 0.0), 60)
        return f"{int(minutes):02d}:{seconds:04.1f}"

    def summary_text(self):
        lines = [f"=== Game summary [{self.source}] ==="]
        for p in self.players:
            pots = ", ".join(f"{c} x{p.pots[c]}" for c in COLOR_ORDER if p.pots[c]) or "-"
            lines.append(f"{p.name}: {p.points} points | highest break {p.highest_break}"
                         f" | misses {p.misses} | fouls {p.fouls} | potted: {pots}")
        if self.shots:
            lines.append("Shots:")
            for s in self.shots:
                who = self.players[s.player_index].name
                if s.outcome == "pot":
                    what = f"pot {', '.join(s.pots)} (+{s.points})"
                elif s.outcome == "foul":
                    what = f"FOUL cue ball potted (+{s.foul_points} to the opponent)"
                else:
                    what = "miss"
                nxt = self.players[s.next_player_index].name
                lines.append(f"  #{s.number} {self._format_time(s.start_s)}-{self._format_time(s.end_s)}"
                             f"  {who}: {what}  -> next: {nxt}")
        lines.append("(Level 1: turns switch on a miss or a foul; the ball on, the first ball hit and"
                     " re-spotted colours are not checked yet.)")
        return "\n".join(lines)

    # -- visualisation --------------------------------------------------
    def draw_board(self, image, y=10, right_margin=70):
        """Scoreboard in the top right corner, kept clear of the top-right pocket circle."""
        number = len(self.shots) + 1
        title = f"{self.source}  shot {number}" + ("  (balls moving)" if self.in_shot else "")
        rows = [(title, TITLE_COLOR)]

        # points of the shot that is still running (counted for good when the balls stop)
        pending = [0, 0]
        if self.in_shot and self._shot is not None and self._shot.pots:
            pots = self._shot.pots
            if CUE_BALL in pots:
                scoring = [POINTS[q] for q in pots if q in POINTS]
                pending[self.opponent] = max(FOUL_MIN, max(scoring, default=0))
            else:
                pending[self.current] = sum(POINTS.get(q, 0) for q in pots)

        for i, p in enumerate(self.players):
            marker = ">" if i == self.current else " "
            extra = f" (+{pending[i]})" if pending[i] else ""
            rows.append((f"{marker} {p.name}   {p.points}{extra}", ACTIVE_COLOR if i == self.current else TEXT_COLOR))
        rows.append((f"break {self.players[self.current].current_break}", TEXT_COLOR))

        font, scale, thick = cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
        sizes = [cv2.getTextSize(t, font, scale, thick) for t, _ in rows]
        box_w = max(s[0][0] for s in sizes) + 16
        line_h = max(s[0][1] + s[1] for s in sizes) + 8
        box_h = line_h * len(rows) + 8

        x = max(image.shape[1] - right_margin - box_w, 0)
        cv2.rectangle(image, (x, y), (x + box_w, y + box_h), (0, 0, 0), -1)
        cv2.rectangle(image, (x, y), (x + box_w, y + box_h), TITLE_COLOR, 1)
        for i, (text, color) in enumerate(rows):
            cv2.putText(image, text, (x + 8, y + (i + 1) * line_h), font, scale, color, thick, cv2.LINE_AA)
        return y + box_h + 6

    def draw_messages(self, image, y=60):
        while self.messages and self.messages[0][1] < self._frame:
            self.messages.popleft()
        for text, _ in self.messages:
            (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
            cv2.rectangle(image, (6, y - th - 6), (14 + tw, y + base), (0, 0, 0), -1)
            cv2.putText(image, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        ACTIVE_COLOR, 2, cv2.LINE_AA)
            y += th + base + 12
        return y