import os
import cv2
import numpy as np
from src.youtube_clip_downloader import YouTubeClipDownloader
from src.video_handler import VideoHandler

from src.color_based_ball_detector import ColorBasedBallDetector
from src.neural_network.neural_network_ball_detector import NeuralNetworkBallDetector
from src.table_top_view import table_top_view
from src.pocket_manager import PocketManager

# Adjust this to change the video speed
_video_speed = 1.0
_display_scale = 0.45

SHOW_ORIGINAL = False
SHOW_PROCESSED = True
SHOW_table_detect = True

ENABLE_COLOR_DETECTOR = False
ENABLE_NEURAL_DETECTOR = True

ENABLE_POCKET_DETECTOR = True
SHOW_POCKET_DEBUG = True   # extra window: dark mask + search windows of the pocket detector for testing multiple pockets(work in progress)!!!

MODEL_PATH = "src/neural_network/v1.pt"
NN_CONF_THRESHOLD = 0.30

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
    
    # Process the video
    try:
        color_based_detector = ColorBasedBallDetector()
        neural_network_detector = NeuralNetworkBallDetector(
            model_path=MODEL_PATH,
            conf_threshold=NN_CONF_THRESHOLD
        )
        pocket_manager = PocketManager() if ENABLE_POCKET_DETECTOR else None

        with VideoHandler(video_to_process) as video:
            print(f"Video paramaters: {video.width}x{video.height}, FPS: {video.fps}")
            
            for frame_index, frame in enumerate(video.frames()):
                # Frame correction
                table_frame = table_top_view(frame)
                
                # == MAIN PROCESSING ==
                combined_overlay = np.zeros_like(table_frame)

                if ENABLE_COLOR_DETECTOR:
                    overlay_color = color_based_detector.process_frame(table_frame)
                    combined_overlay = cv2.add(combined_overlay, overlay_color)

                if ENABLE_NEURAL_DETECTOR:
                    overlay_neural = neural_network_detector.process_frame(table_frame)
                    combined_overlay = cv2.add(combined_overlay, overlay_neural)

                mask = cv2.cvtColor(combined_overlay, cv2.COLOR_BGR2GRAY) > 0
                processed_frame = table_frame.copy()
                processed_frame[mask] = combined_overlay[mask]

                if pocket_manager is not None:
                    # detection runs on the clean table view, drawing only on copies
                    pocket_manager.update(table_frame)
                    pocket_manager.draw(processed_frame)
                # == END OF MAIN PROCESSING ==

                # Display selected windows
                if SHOW_ORIGINAL:
                    cv2.imshow("Snooker Video (Original)", scale_frame(frame, _display_scale))

                if SHOW_table_detect:
                    table_view = table_frame.copy()
                    if pocket_manager is not None:
                        pocket_manager.draw(table_view)
                    cv2.imshow("Snooker Video (Table Detection)", scale_frame(table_view, _display_scale))

                if SHOW_POCKET_DEBUG and pocket_manager is not None:
                    cv2.imshow("Snooker Video (Pocket Debug)", scale_frame(pocket_manager.debug_view(table_frame), _display_scale))

                if SHOW_PROCESSED:
                    cv2.imshow("Snooker Video (Processed)", scale_frame(processed_frame, _display_scale))

                # Escape key: Q
                if cv2.waitKey(int(1000 / video.fps / _video_speed)) & 0xFF == ord('q'):
                    print("Video playback interrupted by user.")
                    break
                    
    except Exception as e:
        print(f"Error: {e}")
    finally:
        cv2.destroyAllWindows()
    
    print("\nProgram completed.")

def scale_frame(img, scale):
    if scale == 1.0:
        return img
    h, w = img.shape[:2]
    return cv2.resize(img, (int(w * scale), int(h * scale)))

if __name__ == "__main__":
    main()