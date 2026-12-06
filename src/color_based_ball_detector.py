import cv2
import numpy as np


class ColorBasedBallDetector:
    def __init__(self):
        self.cloth_lower = np.array([40, 80, 100])
        self.cloth_upper = np.array([80, 255, 255])

        self.color_ranges = {
            'red': [((0, 120, 70), (10, 255, 255)), ((170, 120, 70), (180, 255, 255))],
            'yellow': [((20, 100, 100), (30, 255, 255))],
            'brown': [((8, 100, 40), (20, 220, 140))],
            'green': [((70, 100, 40), (82, 255, 200))],
            'blue': [((90, 100, 50), (110, 255, 255))],
            'pink': [((0, 40, 150), (10, 120, 255)),((170, 40, 150), (180, 120, 255))],
            'black': [((0, 0, 0), (180, 255, 50))],
            'white': [((0, 0, 200), (180, 40, 255))],
        }

        self.bgr_colors = {
            'red': (0, 0, 255),
            'yellow': (0, 255, 255),
            'brown': (19, 69, 139),
            'green': (0, 255, 0),
            'blue': (255, 0, 0),
            'pink': (203, 192, 255),
            'black': (50, 50, 50),
            'white': (255, 255, 255),
        }

        self.min_area = 150
        self.max_area = 4000
        self.min_vote_ratio = 0.2

        self.kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(3, 3))

        self.detections = []

        # Debug ablakok (Cloth mask, Ball candidates): minden képkockán rajzolják, lassítanak
        self.show_debug_windows = True

        # Golyókövetés
        self.tracked_balls = []
        self.next_ball_id = 0

        self.max_missed_frames = 12

        # Szín rögzítéséhez szükséges megfigyelések
        self.color_lock_observations = 7

    def _cloth_overlapping_colors(self):
        """Colours whose HSV range can overlap the cloth range.

        Only these can add pixels to the ball candidates (everything else is already
        'not cloth'), so only these need a mask of the WHOLE image. The others are
        evaluated inside the candidate blobs only. Same result, far fewer pixels."""
        overlapping = []
        for name, ranges in self.color_ranges.items():
            for lo, hi in ranges:
                if all(lo[k] <= self.cloth_upper[k] and hi[k] >= self.cloth_lower[k] for k in range(3)):
                    overlapping.append(name)
                    break
        return overlapping

    def _color_masks(self, hsv, names=None):
        masks = {}

        for name, ranges in self.color_ranges.items():
            if names is not None and name not in names:
                continue
            mask = np.zeros(hsv.shape[:2], np.uint8)

            for lo, hi in ranges:
                mask |= cv2.inRange(hsv,np.array(lo),np.array(hi))

            masks[name] = mask

        shadow_like = cv2.inRange(hsv,np.array([45, 160, 0]),np.array([75, 255, 50]))

        if "black" in masks:
            masks["black"] = cv2.bitwise_and(masks["black"],cv2.bitwise_not(shadow_like))

        return masks

    def _update_color(self, ball, detected_name, ratio):
        """
        A golyó színének időbeli szavazás alapján történő meghatározása.
        A már rögzített színt nem változtatja meg.
        """

        if ball["locked_name"] is not None:
            return ball["locked_name"]

        if detected_name is not None and ratio >= self.min_vote_ratio:
            ball["color_votes"][detected_name] += 1

        total_votes = sum(ball["color_votes"].values())

        if total_votes >= self.color_lock_observations:

            sorted_votes = sorted(ball["color_votes"].items(),key=lambda item: item[1],reverse=True)

            best_name, best_count = sorted_votes[0]

            second_count = (sorted_votes[1][1] if len(sorted_votes) > 1 else 0)

            # Csak egyértelmű többség esetén rögzítjük a színt
            if best_count >= 4 and best_count - second_count >= 2:
                ball["locked_name"] = best_name

        if ball["locked_name"] is not None:
            return ball["locked_name"]

        # Amíg nincs végleges szín, a pillanatnyi többséget használjuk
        if ball["color_votes"]:
            return max(ball["color_votes"],key=ball["color_votes"].get)

        return None

    def _match_detections(self, detections):
        """
        Az összes golyó és korábbi követés globális párosítása.
        A mozgásirányt és a golyó méretét is figyelembe veszi.
        """

        pairs = []

        for track_index, ball in enumerate(self.tracked_balls):

            old_x, old_y = ball["center"]
            vx, vy = ball["velocity"]

            dt = ball["missed"] + 1

            # Becsült következő pozíció
            predicted_x = old_x + vx * dt
            predicted_y = old_y + vy * dt

            speed = np.hypot(vx, vy)

            # A keresési távolság a sebességgel együtt növekszik
            gate = max(80,ball["radius"] * 3 + speed * dt * 1.5)

            gate = min(gate, 220)

            for detection_index, detection in enumerate(detections):

                cx, cy = detection["center"]
                radius = detection["radius"]

                distance = np.hypot(cx - predicted_x,cy - predicted_y)

                radius_difference = abs(radius - ball["radius"])

                radius_gate = max(10,ball["radius"] * 0.75)

                if distance > gate:
                    continue

                if radius_difference > radius_gate:
                    continue

                # Kisebb költség = jobb párosítás
                cost = (distance / gate+ 0.35 * radius_difference / radius_gate)

                pairs.append((cost, track_index, detection_index))

        # A legjobb párosításokat választjuk ki először
        pairs.sort(key=lambda item: item[0])

        matched_tracks = set()
        matched_detections = set()

        matches = {}

        for cost, track_index, detection_index in pairs:

            if track_index in matched_tracks:
                continue

            if detection_index in matched_detections:
                continue

            matched_tracks.add(track_index)
            matched_detections.add(detection_index)

            matches[detection_index] = track_index

        return matches

    def process_frame(self, frame):
        overlay = np.zeros_like(frame)
        self.detections = []

        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)

        # 1. Posztómaszk
        cloth = cv2.inRange(hsv,self.cloth_lower,self.cloth_upper)

        cloth = cv2.morphologyEx(cloth,cv2.MORPH_OPEN,self.kernel)

        cloth = cv2.morphologyEx(cloth,cv2.MORPH_CLOSE,self.kernel)

        if self.show_debug_windows:
            cv2.imshow("Cloth mask",cv2.resize(cloth,None,fx=0.4,fy=0.4,interpolation=cv2.INTER_NEAREST))

        # 2. Asztalterület
        contours, _ = cv2.findContours(cloth,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

        if not contours:
            for ball in self.tracked_balls:
                ball["missed"] += 1

            self.tracked_balls = [
                ball for ball in self.tracked_balls
                if ball["missed"] <= self.max_missed_frames
            ]

            return overlay

        table = max(contours,key=cv2.contourArea)

        field = np.zeros_like(cloth)

        cv2.drawContours(field,[table],-1,255,-1)

        # 3. Színmaszkok
        if not hasattr(self, "_overlap_names"):
            self._overlap_names = self._cloth_overlapping_colors()
        wide_masks = self._color_masks(hsv, self._overlap_names)

        # 4. Jelöltek
        candidates = cv2.bitwise_and(cv2.bitwise_not(cloth),field)

        color_candidates = np.zeros_like(cloth)

        for mask in wide_masks.values():
            color_candidates = cv2.bitwise_or(color_candidates,mask)

        color_candidates = cv2.bitwise_and(color_candidates,field)

        candidates = cv2.bitwise_or(candidates,color_candidates)

        candidates = cv2.morphologyEx(candidates,cv2.MORPH_OPEN,self.kernel)

        if self.show_debug_windows:
            cv2.imshow("Ball candidates",cv2.resize(candidates,None,fx=0.4,fy=0.4,interpolation=cv2.INTER_NEAREST))

        # 5. Kontúrok
        contours, _ = cv2.findContours(candidates,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)

        # 6. Golyójelöltek geometriai feldolgozása
        detections = []

        for cnt in contours:

            area = cv2.contourArea(cnt)

            if not (self.min_area < area < self.max_area):
                continue

            if len(cnt) < 5:
                continue

            ellipse = cv2.fitEllipse(cnt)

            (cx, cy), (axis1, axis2), angle = ellipse

            major_axis = max(axis1, axis2)
            minor_axis = min(axis1, axis2)

            if minor_axis <= 0:
                continue

            x0, y0, w, h = cv2.boundingRect(cnt)

            blob = np.zeros((h, w), np.uint8)

            cv2.drawContours(blob,[cnt - np.array([x0, y0])],-1,255,-1)

            blob = cv2.erode(blob,self.kernel)

            total = cv2.countNonZero(blob)

            if total == 0:
                continue

            # 7. Színosztályozás
            best_name = None
            best_ratio = 0.0

            # a színmaszkokat csak a jelölt környezetében számoljuk (azonos eredmény)
            roi_masks = self._color_masks(hsv[y0:y0 + h, x0:x0 + w])

            for name, roi in roi_masks.items():

                ratio = cv2.countNonZero(cv2.bitwise_and(roi, blob)) / total

                if ratio > best_ratio:
                    best_name = name
                    best_ratio = ratio

            center = (int(cx),int(cy))

            radius = int((major_axis + minor_axis) / 4)

            detections.append({
                "center": center,
                "radius": radius,
                "ellipse": ellipse,
                "best_name": best_name,
                "best_ratio": best_ratio
            })

        # 8. Globális párosítás
        matches = self._match_detections(detections)

        matched_tracks = set()
        current_tracks = []

        # 9. Meglévő követések frissítése
        for detection_index, detection in enumerate(detections):

            center = detection["center"]
            radius = detection["radius"]

            best_name = detection["best_name"]
            best_ratio = detection["best_ratio"]

            if detection_index in matches:

                track_index = matches[detection_index]
                ball = self.tracked_balls[track_index]

                old_x, old_y = ball["center"]
                vx, vy = ball["velocity"]

                dt = ball["missed"] + 1

                # Mért sebesség
                measured_vx = (center[0] - old_x) / dt
                measured_vy = (center[1] - old_y) / dt

                # Sebesség simítása
                ball["velocity"] = (
                    0.6 * vx + 0.4 * measured_vx,
                    0.6 * vy + 0.4 * measured_vy
                )

                ball["center"] = center
                ball["radius"] = radius
                ball["missed"] = 0

                ball_name = self._update_color(
                    ball,
                    best_name,
                    best_ratio
                )

                matched_tracks.add(track_index)

            else:

                # Új követést csak értékelhető színű jelöltből indítunk
                if (
                    best_name is None
                    or best_ratio < self.min_vote_ratio
                ):
                    continue

                ball = {
                    "id": self.next_ball_id,
                    "center": center,
                    "radius": radius,
                    "velocity": (0.0, 0.0),
                    "missed": 0,
                    "color_votes": {
                        name: 0 for name in self.color_ranges
                    },
                    "locked_name": None
                }

                self.next_ball_id += 1

                ball_name = self._update_color(ball,best_name,best_ratio)

            current_tracks.append(ball)

            # 10. Megjelenítés
            if ball_name is not None:

                color = self.bgr_colors[ball_name]
                label = ball_name

            else:

                color = (180, 180, 180)
                label = "unknown"

            cv2.ellipse(overlay,detection["ellipse"],color,2)

            cv2.putText(overlay,f"{label} #{ball['id']}",(center[0] - 25,center[1] - int(max(detection["ellipse"][1]) / 2) - 8),cv2.FONT_HERSHEY_SIMPLEX,0.8,color,2)

            self.detections.append((ball_name, center, radius))

        # 11. Átmenetileg elveszett követések megtartása
        for track_index, ball in enumerate(self.tracked_balls):

            if track_index not in matched_tracks:

                ball["missed"] += 1

                if ball["missed"] <= self.max_missed_frames:
                    current_tracks.append(ball)

        self.tracked_balls = current_tracks

        return overlay