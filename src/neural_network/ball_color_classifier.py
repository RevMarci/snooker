from typing import Tuple
import cv2
import numpy as np


class BallColorClassifier:
    """Determines the snooker ball color from a cropped bounding box."""

    def classify(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> str:
        """Crops the ball region from the frame and returns its snooker color name."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox

        # Clamp coordinates to frame boundaries
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))

        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return "unknown"

        return self._classify_crop(crop)

    def _classify_crop(self, crop: np.ndarray) -> str:
        ch, cw = crop.shape[:2]
        if ch < 4 or cw < 4:
            return "unknown"

        mask = np.zeros((ch, cw), dtype=np.uint8)
        center = (cw // 2, ch // 2)
        radius = max(1, int(min(cw, ch) * 0.38))
        cv2.circle(mask, center, radius, 255, -1)

        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        pixels = hsv[mask == 255]
        if len(pixels) == 0:
            return "unknown"

        med_h, med_s, med_v = np.median(pixels, axis=0)

        if med_v < 45:
            return "black"

        if med_s < 65 and med_v > 180:
            return "white"

        if med_h <= 8 or med_h >= 165:
            if med_s < 145 and med_v > 150:
                return "pink"
            return "red"

        if 11 <= med_h <= 32:
            if med_v < 155:
                return "brown"
            return "yellow"

        if 55 <= med_h <= 88:
            return "green"

        if 89 <= med_h <= 130:
            return "blue"

        return "ball"