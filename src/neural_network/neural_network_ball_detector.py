import os
from typing import List
import numpy as np
from ultralytics import YOLO

from src.ball_detection import BallDetection
from src.detection_overlay_renderer import DetectionOverlayRenderer
from src.neural_network.ball_color_classifier import BallColorClassifier


class NeuralNetworkBallDetector:
    """YOLO-based snooker ball detector with color classification."""

    def __init__(
        self,
        model_path: str = "src/neural_network/v1.pt",
        conf_threshold: float = 0.30,
        iou_threshold: float = 0.50,
        renderer: DetectionOverlayRenderer | None = None,
        color_classifier: BallColorClassifier | None = None,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"YOLO model weights not found at: {model_path}")

        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.renderer = renderer or DetectionOverlayRenderer()
        self.color_classifier = color_classifier or BallColorClassifier()
        self.last_detections: List[BallDetection] = []

    def detect(self, frame: np.ndarray) -> List[BallDetection]:
        """Runs inference on the frame, classifies ball colors, and returns structured detections."""
        results = self.model.predict(
            source=frame,
            conf=self.conf_threshold,
            iou=self.iou_threshold,
            verbose=False,
        )

        detections: List[BallDetection] = []
        if not results:
            self.last_detections = detections
            return detections

        result = results[0]

        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx = (x1 + x2) // 2
            cy = (y1 + y2) // 2
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])

            bbox = (x1, y1, x2, y2)
            color_label = self.color_classifier.classify(frame, bbox)

            detections.append(
                BallDetection(
                    bbox=bbox,
                    center=(cx, cy),
                    confidence=conf,
                    class_id=cls_id,
                    label=color_label,
                )
            )

        self.last_detections = detections
        return detections

    def process_frame(self, frame: np.ndarray) -> np.ndarray:
        """Detects balls and returns a BGR overlay matching the pipeline contract."""
        detections = self.detect(frame)
        return self.renderer.render(frame.shape, detections)