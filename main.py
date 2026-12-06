import os
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
from src.youtube_clip_downloader import YouTubeClipDownloader
from src.video_handler import VideoHandler

from src.color_based_ball_detector import ColorBasedBallDetector
from src.neural_network.neural_network_ball_detector import NeuralNetworkBallDetector
from src.table_top_view import table_top_view
from src.pocket_manager import PocketManager
from src.Pocket_event_detector import  PocketEventDetector
from src.pot_score_tracker import PotScoreTracker
from src.game_tracker import GameTracker

# Adjust this to change the video speed
_skip_frames = 1  # Number of frames to skip for faster processing (1 = no skipping, 2 = process every other frame, etc.)
_video_speed = 1.00
_display_scale = 0.40

#Pot detection settings
_message_seconds = 2.0

SHOW_ORIGINAL = False
SHOW_table_detect = False

ENABLE_COLOR_DETECTOR = True
ENABLE_NEURAL_DETECTOR = True  # (needs ENABLE_POCKET_DETECTOR = True) for pot detection

ENABLE_POCKET_DETECTOR = True
ENABLE_POT_DETECTION = True # (needs ENABLE_POCKET_DETECTOR = True) to work, otherwise it will be ignored
POT_MESSAGE_SECONDS = _message_seconds
ENABLE_GAME_TRACKING = True   # two players, shots, turn switching (needs ENABLE_POT_DETECTION)
SHOW_POT_COUNTS = False       # also show the board with the potted balls per colour
SHOW_POCKET_DEBUG = False   # extra window: dark mask + search windows of the pocket detector for testing multiple pockets(work in progress)!!!

# Performance
PROFILE = True        # print the average time of every stage in the console
PROFILE_EVERY = 60    # ... every this many processed frames
PARALLEL_NN = True    # run the neural network in a worker thread while the colour detector works

MODEL_PATH = "src/neural_network/v1.pt"
NN_CONF_THRESHOLD = 0.30


def apply_overlay(base_frame, overlay):
    """Draws every non-black pixel of the overlay onto a copy of the frame (cv2.copyTo is ~6x
    faster than the numpy boolean-mask assignment and gives the same image)."""
    result = base_frame.copy()
    mask = cv2.cvtColor(overlay, cv2.COLOR_BGR2GRAY)
    cv2.copyTo(overlay, mask, result)
    return result


def draw_overlays(image, pot_detector, score_tracker, game_tracker):
    """Messages top left, scoreboard top right."""
    msg_y = pot_detector.draw(image, 60)
    board_y = 10
    if game_tracker is not None:
        game_tracker.draw_messages(image, msg_y)
        board_y = game_tracker.draw_board(image, board_y)
    if SHOW_POT_COUNTS or game_tracker is None:
        score_tracker.draw(image, board_y)


class StageTimer:
    """Average time of every stage of the main loop, printed every `every` frames."""

    def __init__(self, enabled=True, every=60):
        self.enabled = enabled
        self.every = every
        self.totals = {}
        self.count = 0
        self.last_end = None
        self.window_start = None
        self._t = None

    def begin(self):
        if not self.enabled:
            return
        now = time.perf_counter()
        if self.window_start is None:
            self.window_start = now
        if self.last_end is not None:
            self.totals["decode"] = self.totals.get("decode", 0.0) + (now - self.last_end) * 1000
        self._t = now

    def lap(self, name):
        if not self.enabled:
            return
        now = time.perf_counter()
        self.totals[name] = self.totals.get(name, 0.0) + (now - self._t) * 1000
        self._t = now

    def end(self):
        if not self.enabled:
            return
        now = time.perf_counter()
        self.last_end = now
        self.count += 1
        if self.count >= self.every:
            fps = self.count / (now - self.window_start)
            parts = " | ".join(f"{k} {v / self.count:.1f}" for k, v in self.totals.items())
            print(f"[perf] {fps:.1f} fps  (avg ms per frame)  {parts}")
            self.totals, self.count, self.window_start = {}, 0, now


def main():
    print("Run snooker detection...\n")
    
    user_input = input("Enter video file path or YouTube URL (e.g., clip1.mp4 or https://youtu.be/...): ").strip()
    
    video_to_process = None

    if user_input.startswith(("http://", "https://", "www.", "youtu.be")):
        print("\n> YouTube link detected...")
        downloader = YouTubeClipDownloader()
        
        downloader.read(provided_url=user_input)
        downloader.run()

        if not downloader.output:
            print("Error: No downloaded file found.")
            return
            
        video_to_process = downloader.output
        
    else:
        print("\n> Local file name detected. Searching for the file...")
        if not user_input.lower().endswith(".mp4"):
            user_input += ".mp4"
            
        if os.path.exists(user_input):
            video_to_process = user_input
        elif os.path.exists(os.path.join("source/clips", user_input)):
            video_to_process = os.path.join("source/clips", user_input)
        else:
            print(f"Error: The file '{user_input}' was not found in the current or 'source/clips/' directory.")
            return

    print(f"\n> Video selected for processing: {video_to_process}\n")
    
    # level 0 scoring: one tracker per ball detector (filled below)
    score_trackers = {}
    game_trackers = {}     # level 1: two players, shots, turn switching
    nn_executor = None

    # Process the video
    try:
        if ENABLE_NEURAL_DETECTOR:
            try:
                import torch
                device = f"CUDA ({torch.cuda.get_device_name(0)})" if torch.cuda.is_available() else "CPU only"
                print(f"Neural network runs on: {device}")
            except Exception:
                pass

        if ENABLE_NEURAL_DETECTOR and PARALLEL_NN:
            nn_executor = ThreadPoolExecutor(max_workers=1)

        color_based_detector = ColorBasedBallDetector()
        neural_network_detector = NeuralNetworkBallDetector(
            model_path=MODEL_PATH,
            conf_threshold=NN_CONF_THRESHOLD
        )
        pocket_manager = PocketManager() if ENABLE_POCKET_DETECTOR else None

        with VideoHandler(video_to_process) as video:
            print(f"Video paramaters: {video.width}x{video.height}, FPS: {video.fps}")

            # one pot detector per ball detector (each follows its own detections)
            pot_detectors = {}
            if ENABLE_POT_DETECTION and pocket_manager is not None:
                if ENABLE_NEURAL_DETECTOR:
                    pot_detectors["nn"] = PocketEventDetector("NN", video.fps, POT_MESSAGE_SECONDS)
                    score_trackers["nn"] = PotScoreTracker("NN")
                    if ENABLE_GAME_TRACKING:
                        game_trackers["nn"] = GameTracker("NN", video.fps / _skip_frames)
                if ENABLE_COLOR_DETECTOR:
                    pot_detectors["color"] = PocketEventDetector("COLOR", video.fps, POT_MESSAGE_SECONDS)
                    score_trackers["color"] = PotScoreTracker("COLOR")
                    if ENABLE_GAME_TRACKING:
                        game_trackers["color"] = GameTracker("COLOR", video.fps / _skip_frames)
            
            timer = StageTimer(PROFILE, PROFILE_EVERY)

            # real-time pacing: the wait after a frame is what is left of its time slot,
            # not a fixed extra delay on top of the processing time
            frame_period = _skip_frames / (video.fps * _video_speed)
            next_frame_time = time.perf_counter()

            for frame_index, frame in enumerate(video.frames()):
                if frame_index % _skip_frames != 0:
                    continue

                timer.begin()

                # Frame correction
                table_frame = table_top_view(frame)
                timer.lap("warp")
                
                # == MAIN PROCESSING ==
                color_frame = None
                neural_frame = None

                # the neural network starts first and works in the background ...
                nn_future = None
                if ENABLE_NEURAL_DETECTOR and nn_executor is not None:
                    nn_future = nn_executor.submit(neural_network_detector.process_frame, table_frame)

                # ... while the main thread does the colour detector and the pocket search
                if ENABLE_COLOR_DETECTOR:
                    overlay_color = color_based_detector.process_frame(table_frame)
                    color_frame = apply_overlay(table_frame, overlay_color)
                    timer.lap("color")

                if pocket_manager is not None:
                    # detection runs on the clean table view, drawing only on copies
                    pocket_manager.update(table_frame)
                    timer.lap("pockets")

                if ENABLE_NEURAL_DETECTOR:
                    if nn_future is not None:
                        overlay_neural = nn_future.result()      # only waits for what is left of it
                    else:
                        overlay_neural = neural_network_detector.process_frame(table_frame)
                    neural_frame = apply_overlay(table_frame, overlay_neural)
                    timer.lap("nn(wait)" if nn_future is not None else "nn")

                if pocket_manager is not None:
                    if color_frame is not None:
                        pocket_manager.draw(color_frame)
                    if neural_frame is not None:
                        pocket_manager.draw(neural_frame)

                    if pot_detectors:
                        view_w = table_frame.shape[1]
                        table_found = table_frame[::16, ::16].mean() >= 5   # black until the table is found
                        video_time = frame_index / video.fps    # seconds from the start of the clip
                        if "nn" in pot_detectors:
                            dets = [(d.label, d.center) for d in neural_network_detector.last_detections]
                            events = pot_detectors["nn"].update(dets, pocket_manager.pockets, view_w, table_found)
                            score_trackers["nn"].add(events, video_time)
                            if "nn" in game_trackers and table_found:
                                game_trackers["nn"].update(events, pot_detectors["nn"].moving_balls(view_w) > 0, video_time)
                            if neural_frame is not None:
                                draw_overlays(neural_frame, pot_detectors["nn"], score_trackers["nn"], game_trackers.get("nn"))

                        if "color" in pot_detectors:
                            # a ball without a recognised colour yet comes as None -> "unknown"
                            dets = [(name or "unknown", center) for name, center, _ in color_based_detector.detections]
                            events = pot_detectors["color"].update(dets, pocket_manager.pockets, view_w, table_found)
                            score_trackers["color"].add(events, video_time)
                            if "color" in game_trackers and table_found:
                                game_trackers["color"].update(events, pot_detectors["color"].moving_balls(view_w) > 0, video_time)
                            if color_frame is not None:
                                draw_overlays(color_frame, pot_detectors["color"], score_trackers["color"], game_trackers.get("color"))
                # == END OF MAIN PROCESSING ==
                timer.lap("pots")

                # Display selected windows
                if SHOW_ORIGINAL:
                    cv2.imshow("Snooker Video (Original)", scale_frame(frame, _display_scale))

                if SHOW_table_detect:
                    table_view = table_frame.copy()
                    if pocket_manager is not None:
                        pocket_manager.draw(table_view)
                        msg_y, board_y = 60, 10
                        for key, pot_detector in pot_detectors.items():
                            msg_y = pot_detector.draw(table_view, msg_y)
                            game = game_trackers.get(key)
                            if game is not None:
                                msg_y = game.draw_messages(table_view, msg_y)
                                board_y = game.draw_board(table_view, board_y)
                            if SHOW_POT_COUNTS or game is None:
                                board_y = score_trackers[key].draw(table_view, board_y)
                    cv2.imshow("Snooker Video (Table Detection)", scale_frame(table_view, _display_scale))

                if SHOW_POCKET_DEBUG and pocket_manager is not None:
                    cv2.imshow("Snooker Video (Pocket Debug)", scale_frame(pocket_manager.debug_view(table_frame), _display_scale))

                if ENABLE_COLOR_DETECTOR and color_frame is not None:
                    cv2.imshow("Snooker Video (Color Detection)", scale_frame(color_frame, _display_scale))

                if ENABLE_NEURAL_DETECTOR and neural_frame is not None:
                    cv2.imshow("Snooker Video (Neural Network)", scale_frame(neural_frame, _display_scale))

                timer.lap("draw+show")

                # Escape key: Q
                next_frame_time += frame_period
                now = time.perf_counter()
                if now - next_frame_time > 0.5:
                    next_frame_time = now       # far behind: do not sprint to catch up
                wait_ms = max(1, int((next_frame_time - now) * 1000))
                key = cv2.waitKey(wait_ms) & 0xFF
                timer.lap("wait")
                timer.end()
                if key == ord('q'):
                    print("Video playback interrupted by user.")
                    break
                    
    except Exception as e:
        print(f"Error: {e}")
    finally:
        if nn_executor is not None:
            nn_executor.shutdown(wait=False)
        cv2.destroyAllWindows()
    
    # summary of the whole clip (level 0: sum of the potted balls' values)
    for tracker in score_trackers.values():
        print("\n" + tracker.summary_text())
    for game in game_trackers.values():
        print("\n" + game.summary_text())

    print("\nProgram completed.")

def scale_frame(img, scale):
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)))

if __name__ == "__main__":
    main()