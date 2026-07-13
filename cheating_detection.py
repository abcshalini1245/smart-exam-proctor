# cheating_detection.py
# Simple & Reliable Cheating Detection (NO MediaPipe, NO Eye Gaze)
# Works perfectly with exam_proctor.py

import cv2
import time
import numpy as np
from ultralytics import YOLO
import winsound
import threading


class CheatingDetector:
    def __init__(self):
        print("Loading models...")
        
        # Load your trained face detection model
        self.face_model = YOLO("models/best.pt")  # ← Change path if needed
        
        # Optional: Phone detection using standard YOLOv8
        try:
            self.phone_model = YOLO("yolov8n.pt")
            self.can_detect_phone = True
            print("Phone detection: ENABLED")
        except:
            self.can_detect_phone = False
            print("Phone detection: DISABLED (yolov8n.pt not found)")
        
        # Thresholds
        self.FACE_AWAY_PIXELS = 130
        self.FACE_AWAY_SECONDS = 3
        self.NO_FACE_SECONDS = 3
        
        # State tracking
        self.face_away_start = None
        self.no_face_start = None
        self.violations = []
        self.current_status = "NORMAL"
        self.alert_playing = False

    def play_alert(self):
        if not self.alert_playing:
            self.alert_playing = True
            def beep():
                for _ in range(3):
                    winsound.Beep(1000, 200)
                    time.sleep(0.1)
                self.alert_playing = False
            threading.Thread(target=beep, daemon=True).start()

    def detect_phone(self, frame):
        if not self.can_detect_phone:
            return False
        results = self.phone_model.predict(frame, conf=0.4, verbose=False)
        for box in results[0].boxes:
            if int(box.cls) == 67:  # 67 = cell phone in COCO
                return True
        return False

    def detect(self, frame):
        h, w = frame.shape[:2]
        center_x, center_y = w // 2, h // 2

        # Face detection
        face_results = self.face_model.predict(frame, conf=0.3, verbose=False)
        boxes = face_results[0].boxes
        num_faces = len(boxes) if boxes is not None else 0

        # Phone detection
        phone_detected = self.detect_phone(frame)

        status = "NORMAL"
        color = (0, 255, 0)
        message = "All good - Stay focused!"
        cheat_type = None

        # 1. No face
        if num_faces == 0:
            if self.no_face_start is None:
                self.no_face_start = time.time()
            duration = time.time() - self.no_face_start
            if duration > self.NO_FACE_SECONDS:
                status = "CHEATING"
                color = (0, 0, 255)
                message = f"FACE MISSING! {duration:.1f}s"
                cheat_type = "NO_FACE"
                self.play_alert()
                self._log_violation("FACE_MISSING", duration)
            else:
                status = "WARNING"
                color = (0, 165, 255)
                message = f"Show your face! {duration:.1f}s"
            self.face_away_start = None
            return self._draw(frame, face_results[0], status, message, color, cheat_type)

        self.no_face_start = None

        # 2. Multiple faces
        if num_faces > 1:
            status = "CHEATING"
            color = (0, 0, 255)
            message = f"MULTIPLE PEOPLE ({num_faces})"
            cheat_type = "MULTIPLE_FACES"
            self.play_alert()
            self._log_violation("MULTIPLE_FACES", 0)
            self.face_away_start = None
            return self._draw(frame, face_results[0], status, message, color, cheat_type)

        # 3. Phone detected
        if phone_detected:
            status = "CHEATING"
            color = (0, 0, 255)
            message = "PHONE DETECTED!"
            cheat_type = "PHONE"
            self.play_alert()
            self._log_violation("PHONE_DETECTED", 0)
            self.face_away_start = None
            return self._draw(frame, face_results[0], status, message, color, cheat_type)

        # 4. Face position (head turned away)
        box = boxes[0]
        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
        face_cx = (x1 + x2) // 2
        face_cy = (y1 + y2) // 2
        distance = np.sqrt((face_cx - center_x)**2 + (face_cy - center_y)**2)

        if distance > self.FACE_AWAY_PIXELS:
            if self.face_away_start is None:
                self.face_away_start = time.time()
            duration = time.time() - self.face_away_start
            if duration > self.FACE_AWAY_SECONDS:
                direction = "LEFT" if face_cx < center_x else "RIGHT"
                if abs(face_cy - center_y) > abs(face_cx - center_x):
                    direction = "UP" if face_cy < center_y else "DOWN"
                status = "CHEATING"
                color = (0, 0, 255)
                message = f"HEAD TURNED {direction}! {duration:.1f}s"
                cheat_type = f"HEAD_{direction}"
                self.play_alert()
                self._log_violation(f"HEAD_TURNED_{direction}", duration)
            else:
                status = "WARNING"
                color = (0, 165, 255)
                message = f"Center your face! {duration:.1f}s"
        else:
            self.face_away_start = None
            self.current_status = "NORMAL"

        return self._draw(frame, face_results[0], status, message, color, cheat_type)

    def _log_violation(self, vtype, duration=0):
        if self.current_status != vtype:
            self.violations.append({
                'time': time.strftime("%H:%M:%S"),
                'type': vtype,
                'duration': f"{duration:.1f}s" if duration > 0 else "Instant"
            })
            print(f"VIOLATION: {vtype}")
            self.current_status = vtype

    def _draw(self, frame, result, status, message, color, cheat_type):
        annotated = result.plot() if result else frame.copy()
        h, w = annotated.shape[:2]

        # Center circle
        cv2.circle(annotated, (w//2, h//2), 5, (0, 255, 255), -1)
        cv2.circle(annotated, (w//2, h//2), self.FACE_AWAY_PIXELS, (100, 100, 100), 2)

        # Top status bar
        cv2.rectangle(annotated, (0, 0), (w, 100), (0, 0, 0), -1)
        cv2.putText(annotated, status, (15, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.4, color, 3)
        cv2.putText(annotated, message, (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # Violation count
        cv2.putText(annotated, f"Violations: {len(self.violations)}", 
                   (w - 230, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

        # Big warning if cheating
        if status == "CHEATING":
            cv2.rectangle(annotated, (10, 10), (w-10, h-10), (0, 0, 255), 10)
            cv2.putText(annotated, "CHEATING DETECTED!", (50, h//2), 
                       cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 6)

        return annotated

    def get_report(self):
        lines = [
            "="*60,
            "FINAL PROCTORING REPORT",
            "="*60,
            f"Total Violations: {len(self.violations)}",
            "-"*60
        ]
        for i, v in enumerate(self.violations, 1):
            lines.append(f"{i}. [{v['time']}] {v['type']} ({v['duration']})")

        if not self.violations:
            lines.append("No violations detected - Excellent conduct!")

        risk = "HIGH" if len(self.violations) > 8 else "MEDIUM" if len(self.violations) > 3 else "LOW"
        lines.extend(["-"*60, f"RISK LEVEL: {risk}", "="*60])
        return "\n".join(lines)

    def reset(self):
        self.violations = []
        self.face_away_start = None
        self.no_face_start = None
        self.current_status = "NORMAL"
        print("Reset complete")






# """
# Cheating Detection with Eye Tracking
# Detects: face position, eye gaze direction, multiple faces, phone use
# """

# import cv2
# import time
# import numpy as np
# from ultralytics import YOLO
# import mediapipe as mp
# import winsound
# import threading


# class CheatingDetector:
#     def __init__(self):
#         # Face detection model (your trained model)
#         self.face_model = YOLO("models/best.pt")
        
#         # MediaPipe Face Mesh for eye tracking
#         self.mp_face_mesh = mp.solutions.face_mesh
#         self.face_mesh = self.mp_face_mesh.FaceMesh(
#             static_image_mode=False,
#             max_num_faces=1,
#             refine_landmarks=True,  # Important for eyes
#             min_detection_confidence=0.5,
#             min_tracking_confidence=0.5
#         )
        
#         # Optional: Object detection for phone
#         try:
#             self.object_model = YOLO("yolov8n.pt")
#             self.can_detect_objects = True
#         except:
#             self.can_detect_objects = False
        
#         # Thresholds
#         self.FACE_AWAY_PIXELS = 120      # Face center distance
#         self.FACE_AWAY_SECONDS = 3
#         self.EYE_AWAY_THRESHOLD = 0.15   # Eye gaze offset (normalized)
#         self.EYE_AWAY_SECONDS = 3        # Must look away for 3 seconds
#         self.NO_FACE_SECONDS = 3
#         self.PHONE_CONFIDENCE = 0.3
        
#         # Tracking state
#         self.face_away_start = None
#         self.eye_away_start = None
#         self.no_face_start = None
#         self.eye_away_direction = None   # Which direction eyes are looking
        
#         self.violations = []
#         self.current_status = "NORMAL"
#         self.alert_playing = False
        
#         # Eye landmark indices (MediaPipe)
#         self.LEFT_EYE = [33, 133, 160, 144, 145, 153, 154, 155]  # Left eye corners + lid
#         self.RIGHT_EYE = [362, 263, 387, 373, 374, 380, 381, 382]  # Right eye corners + lid
#         self.LEFT_IRIS = [468, 469, 470, 471]  # Iris center + edges
#         self.RIGHT_IRIS = [473, 474, 475, 476]
    
#     def play_alert(self):
#         """Play beep sound"""
#         if not self.alert_playing:
#             self.alert_playing = True
#             def beep():
#                 for _ in range(3):
#                     winsound.Beep(1000, 200)
#                     time.sleep(0.1)
#                 self.alert_playing = False
#             threading.Thread(target=beep, daemon=True).start()
    
#     def detect(self, frame):
#         """Main detection with eye tracking"""
#         h, w = frame.shape[:2]
#         center_x, center_y = w // 2, h // 2
        
#         # Detect faces with YOLO
#         face_results = self.face_model.predict(frame, conf=0.25, verbose=False)
        
#         # Detect phone
#         phone_detected = False
#         if self.can_detect_objects:
#             obj_results = self.object_model.predict(frame, conf=0.3, verbose=False)
#             phone_detected = self._check_phone(obj_results)
        
#         num_faces = len(face_results[0].boxes) if face_results[0].boxes else 0
        
#         # Get eye tracking from MediaPipe
#         eye_data = self._get_eye_tracking(frame)
        
#         # Determine status
#         status = "NORMAL"
#         color = (0, 255, 0)
#         message = "Looking at screen ✓"
#         cheat_type = None
#         eye_violation = False
        
#         # Check 1: No face
#         if num_faces == 0:
#             if self.no_face_start is None:
#                 self.no_face_start = time.time()
            
#             no_face_duration = time.time() - self.no_face_start
            
#             if no_face_duration > self.NO_FACE_SECONDS:
#                 status = "CHEATING"
#                 color = (0, 0, 255)
#                 message = f"FACE MISSING! {no_face_duration:.1f}s"
#                 cheat_type = "NO_FACE"
#                 self.play_alert()
                
#                 if self.current_status != "NO_FACE":
#                     self._log_violation("FACE_MISSING", no_face_duration)
#                     self.current_status = "NO_FACE"
#             else:
#                 status = "WARNING"
#                 color = (0, 165, 255)
#                 message = f"Show face! {no_face_duration:.1f}s"
            
#             self._reset_timers(keep='no_face')
#             return self._draw_frame(frame, face_results, status, message, color, 
#                                    cheat_type, eye_data, center_x, center_y)
        
#         self.no_face_start = None
        
#         # Check 2: Multiple faces
#         if num_faces > 1:
#             status = "CHEATING"
#             color = (0, 0, 255)
#             message = f"MULTIPLE PEOPLE! ({num_faces})"
#             cheat_type = "MULTIPLE_FACES"
#             self.play_alert()
            
#             if self.current_status != "MULTIPLE_FACES":
#                 self._log_violation("MULTIPLE_FACES", 0)
#                 self.current_status = "MULTIPLE_FACES"
            
#             self._reset_timers()
#             return self._draw_frame(frame, face_results, status, message, color,
#                                    cheat_type, eye_data, center_x, center_y)
        
#         # Check 3: Phone
#         if phone_detected:
#             status = "CHEATING"
#             color = (0, 0, 255)
#             message = "PHONE DETECTED!"
#             cheat_type = "PHONE"
#             self.play_alert()
            
#             if self.current_status != "PHONE":
#                 self._log_violation("PHONE_DETECTED", 0)
#                 self.current_status = "PHONE"
            
#             self._reset_timers()
#             return self._draw_frame(frame, face_results, status, message, color,
#                                    cheat_type, eye_data, center_x, center_y)
        
#         # Get face position
#         box = face_results[0].boxes[0]
#         x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
#         face_cx = int((x1 + x2) / 2)
#         face_cy = int((y1 + y2) / 2)
        
#         # Calculate face distance from center
#         face_dx = face_cx - center_x
#         face_dy = face_cy - center_y
#         face_distance = np.sqrt(face_dx**2 + face_dy**2)
        
#         # Check 4: Face position (looking away by head turn)
#         face_looking_away = face_distance > self.FACE_AWAY_PIXELS
        
#         # Check 5: Eye gaze (looking away with eyes)
#         eye_looking_away = False
#         eye_direction = None
        
#         if eye_data['has_eyes']:
#             # Check if iris is away from eye center
#             left_eye_offset = eye_data['left_iris_offset']
#             right_eye_offset = eye_data['right_iris_offset']
            
#             # Average both eyes
#             avg_x_offset = (abs(left_eye_offset['x']) + abs(right_eye_offset['x'])) / 2
#             avg_y_offset = (abs(left_eye_offset['y']) + abs(right_eye_offset['y'])) / 2
            
#             # Determine direction
#             left_x = (left_eye_offset['x'] + right_eye_offset['x']) / 2
#             left_y = (left_eye_offset['y'] + right_eye_offset['y']) / 2
            
#             eye_looking_away = avg_x_offset > self.EYE_AWAY_THRESHOLD or avg_y_offset > self.EYE_AWAY_THRESHOLD
            
#             if eye_looking_away:
#                 # Determine direction
#                 if abs(left_x) > abs(left_y):
#                     eye_direction = "LEFT" if left_x < 0 else "RIGHT"
#                 else:
#                     eye_direction = "UP" if left_y < 0 else "DOWN"
        
#         # Handle violations with priority
#         if face_looking_away:
#             # Face turned away - higher priority
#             if self.face_away_start is None:
#                 self.face_away_start = time.time()
            
#             face_away_duration = time.time() - self.face_away_start
            
#             if face_away_duration > self.FACE_AWAY_SECONDS:
#                 status = "CHEATING"
#                 color = (0, 0, 255)
#                 direction = self._get_direction(face_dx, face_dy)
#                 message = f"HEAD TURNED {direction}! {face_away_duration:.1f}s"
#                 cheat_type = f"HEAD_{direction}"
#                 self.play_alert()
                
#                 if self.current_status != f"HEAD_{direction}":
#                     self._log_violation(f"HEAD_TURNED_{direction}", face_away_duration)
#                     self.current_status = f"HEAD_{direction}"
                
#                 self.eye_away_start = None  # Reset eye timer
#             else:
#                 status = "WARNING"
#                 color = (0, 165, 255)
#                 direction = self._get_direction(face_dx, face_dy)
#                 message = f"Turn back! {face_away_duration:.1f}s"
            
#             return self._draw_frame(frame, face_results, status, message, color,
#                                    cheat_type, eye_data, center_x, center_y)
        
#         self.face_away_start = None
        
#         # Check eye gaze violation (face centered but eyes away)
#         if eye_looking_away and eye_direction:
#             if self.eye_away_start is None:
#                 self.eye_away_start = time.time()
#                 self.eye_away_direction = eye_direction
            
#             eye_away_duration = time.time() - self.eye_away_start
            
#             # Must be same direction for 3 seconds
#             if self.eye_away_direction == eye_direction and eye_away_duration > self.EYE_AWAY_SECONDS:
#                 status = "CHEATING"
#                 color = (0, 0, 255)
#                 message = f"EYES LOOKING {eye_direction}! {eye_away_duration:.1f}s"
#                 cheat_type = f"EYES_{eye_direction}"
#                 self.play_alert()
                
#                 if self.current_status != f"EYES_{eye_direction}":
#                     self._log_violation(f"EYES_LOOKING_{eye_direction}", eye_away_duration)
#                     self.current_status = f"EYES_{eye_direction}"
#             else:
#                 status = "WARNING"
#                 color = (0, 165, 255)
#                 message = f"Look at screen! {eye_away_duration:.1f}s"
#         else:
#             # Eyes centered
#             self.eye_away_start = None
#             self.eye_away_direction = None
#             self.current_status = "NORMAL"
#             message = "Looking at screen ✓"
        
#         return self._draw_frame(frame, face_results, status, message, color,
#                                cheat_type, eye_data, center_x, center_y)
    
#     def _get_eye_tracking(self, frame):
#         """Get eye tracking data from MediaPipe"""
#         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#         results = self.face_mesh.process(rgb)
        
#         data = {
#             'has_eyes': False,
#             'left_iris_offset': {'x': 0, 'y': 0},
#             'right_iris_offset': {'x': 0, 'y': 0},
#             'landmarks': None
#         }
        
#         if not results.multi_face_landmarks:
#             return data
        
#         landmarks = results.multi_face_landmarks[0].landmark
#         data['landmarks'] = landmarks
#         data['has_eyes'] = True
        
#         h, w = frame.shape[:2]
        
#         def get_point(idx):
#             lm = landmarks[idx]
#             return np.array([lm.x * w, lm.y * h])
        
#         # Left eye
#         left_eye_center = np.mean([get_point(i) for i in [33, 133]], axis=0)
#         left_iris_center = get_point(468)  # Iris center
#         left_eye_size = np.linalg.norm(get_point(33) - get_point(133))
#         data['left_iris_offset'] = {
#             'x': (left_iris_center[0] - left_eye_center[0]) / left_eye_size,
#             'y': (left_iris_center[1] - left_eye_center[1]) / left_eye_size
#         }
        
#         # Right eye
#         right_eye_center = np.mean([get_point(i) for i in [362, 263]], axis=0)
#         right_iris_center = get_point(473)  # Iris center
#         right_eye_size = np.linalg.norm(get_point(362) - get_point(263))
#         data['right_iris_offset'] = {
#             'x': (right_iris_center[0] - right_eye_center[0]) / right_eye_size,
#             'y': (right_iris_center[1] - right_eye_center[1]) / right_eye_size
#         }
        
#         return data
    
#     def _check_phone(self, results):
#         """Check for phone in frame"""
#         if not results or not results[0].boxes:
#             return False
        
#         for box in results[0].boxes:
#             if int(box.cls[0]) == 67:  # COCO: cell phone
#                 return True
#         return False
    
#     def _get_direction(self, dx, dy):
#         """Get direction from offset"""
#         if abs(dx) > abs(dy):
#             return "LEFT" if dx < 0 else "RIGHT"
#         else:
#             return "UP" if dy < 0 else "DOWN"
    
#     def _reset_timers(self, keep=None):
#         """Reset all tracking timers"""
#         if keep != 'no_face':
#             self.no_face_start = None
#         self.face_away_start = None
#         self.eye_away_start = None
#         self.eye_away_direction = None
    
#     def _log_violation(self, vtype, duration):
#         """Log a violation"""
#         self.violations.append({
#             'time': time.strftime("%H:%M:%S"),
#             'type': vtype,
#             'duration': f"{duration:.1f}s" if duration > 0 else "N/A"
#         })
#         print(f"🚨 VIOLATION: {vtype}")
    
#     def _draw_frame(self, frame, face_results, status, message, color, 
#                    cheat_type, eye_data, center_x, center_y):
#         """Draw all visualizations"""
#         h, w = frame.shape[:2]
        
#         # Start with YOLO face boxes
#         if face_results[0].boxes:
#             annotated = face_results[0].plot()
#         else:
#             annotated = frame.copy()
        
#         # Draw eye tracking if available
#         if eye_data['landmarks'] is not None:
#             landmarks = eye_data['landmarks']
            
#             # Draw iris positions
#             for idx in [468, 473]:  # Left and right iris centers
#                 x = int(landmarks[idx].x * w)
#                 y = int(landmarks[idx].y * h)
#                 cv2.circle(annotated, (x, y), 3, (0, 255, 255), -1)
            
#             # Draw eye gaze indicator
#             left_offset = eye_data['left_iris_offset']
#             right_offset = eye_data['right_iris_offset']
            
#             # Average gaze direction
#             gaze_x = (left_offset['x'] + right_offset['x']) / 2
#             gaze_y = (left_offset['y'] + right_offset['y']) / 2
            
#             # Draw gaze arrow from center
#             arrow_start = (center_x, center_y + 100)
#             arrow_end = (int(center_x + gaze_x * 200), int(center_y + 100 + gaze_y * 100))
#             cv2.arrowedLine(annotated, arrow_start, arrow_end, (255, 0, 255), 2)
        
#         # Draw center zone
#         cv2.circle(annotated, (center_x, center_y), 5, (0, 255, 255), -1)
#         cv2.circle(annotated, (center_x, center_y), self.FACE_AWAY_PIXELS, (200, 200, 200), 1)
        
#         # Status bar
#         cv2.rectangle(annotated, (0, 0), (w, 110), (0, 0, 0), -1)
#         cv2.putText(annotated, status, (15, 45),
#                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
#         cv2.putText(annotated, message, (15, 85),
#                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
#         # Violation count
#         cv2.putText(annotated, f"Violations: {len(self.violations)}", 
#                    (w - 220, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
#         # Eye tracking info
#         if eye_data['has_eyes']:
#             left_x = eye_data['left_iris_offset']['x']
#             left_y = eye_data['left_iris_offset']['y']
#             eye_text = f"Eye X:{left_x:+.2f} Y:{left_y:+.2f}"
#             cv2.putText(annotated, eye_text, (w - 220, 85),
#                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
#         # Big CHEATING warning
#         if status == "CHEATING":
#             border = 15
#             cv2.rectangle(annotated, (border, border), (w-border, h-border), (0, 0, 255), 8)
            
#             text = "⚠ CHEATING DETECTED ⚠"
#             (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2, 5)
#             tx = (w - tw) // 2
#             ty = (h + th) // 2
            
#             cv2.rectangle(annotated, (tx-20, ty-th-20), (tx+tw+20, ty+20), (0, 0, 0), -1)
#             cv2.putText(annotated, text, (tx, ty),
#                        cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        
#         # Bottom instructions
#         cv2.rectangle(annotated, (0, h-35), (w, h), (0, 0, 0), -1)
#         cv2.putText(annotated, "Q=Quit | S=Report | R=Reset", 
#                    (10, h-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
#         return annotated
    
#     def get_report(self):
#         """Generate report"""
#         lines = [
#             "=" * 55,
#             "CHEATING DETECTION REPORT",
#             "=" * 55,
#             f"Total Violations: {len(self.violations)}",
#             "-" * 55
#         ]
        
#         for i, v in enumerate(self.violations, 1):
#             lines.append(f"{i}. [{v['time']}] {v['type']} ({v['duration']})")
        
#         if not self.violations:
#             lines.append("No violations - Excellent!")
        
#         risk = "LOW"
#         if len(self.violations) > 10:
#             risk = "HIGH"
#         elif len(self.violations) > 5:
#             risk = "MEDIUM"
        
#         lines.extend(["-" * 55, f"RISK LEVEL: {risk}", "=" * 55])
        
#         return "\n".join(lines)
    
#     def reset(self):
#         """Reset all"""
#         self.violations = []
#         self._reset_timers()
#         self.current_status = "NORMAL"
#         print("✓ Reset complete")


# def main():
#     print("=" * 65)
#     print("CHEATING DETECTION WITH EYE TRACKING")
#     print("=" * 65)
#     print("\nDetects:")
#     print("  • Face turned away from screen")
#     print("  • EYES looking away (even if face centered!) ← NEW")
#     print("  • Face missing")
#     print("  • Multiple people")
#     print("  • Phone/device usage")
#     print("\nControls: Q=Quit | S=Report | R=Reset")
#     print("=" * 65)
    
#     # Check dependencies
#     try:
#         import mediapipe
#         print("✓ MediaPipe loaded for eye tracking")
#     except ImportError:
#         print("❌ Installing MediaPipe...")
#         import subprocess
#         subprocess.check_call(["pip", "install", "mediapipe"])
#         print("✓ Installed! Please restart.")
#         return
    
#     detector = CheatingDetector()
    
#     cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
#     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
#     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
#     print("\n🎥 Starting camera...")
#     print("Keep your face centered and look at the screen\n")
    
#     while True:
#         ret, frame = cap.read()
#         if not ret:
#             break
        
#         frame = cv2.flip(frame, 1)
        
#         annotated, status, message, color = detector.detect(frame)
        
#         cv2.imshow('Cheating Detection - Eye Tracking Active', annotated)
        
#         key = cv2.waitKey(1) & 0xFF
#         if key == ord('q'):
#             break
#         elif key == ord('s'):
#             print("\n" + detector.get_report())
#         elif key == ord('r'):
#             detector.reset()
    
#     cap.release()
#     cv2.destroyAllWindows()
    
#     print("\n" + "=" * 65)
#     print(detector.get_report())
#     print("=" * 65)


# if __name__ == "__main__":
#     main()







































# """
# Complete Cheating Detection System
# Combines: Face position + Eye gaze + Multiple faces + Phone detection
# """

# # import cv2
# # import time
# # import numpy as np
# # from ultralytics import YOLO
# # import mediapipe as mp
# # import winsound
# # import threading


# # class CompleteCheatingDetector:
# #     def __init__(self):
# #         # Your trained face detection model
# #         self.face_model = YOLO("runs/train_n/weights/best.pt")
        
# #         # MediaPipe for eye tracking
# #         self.mp_face_mesh = mp.solutions.face_mesh
# #         self.face_mesh = self.mp_face_mesh.FaceMesh(
# #             static_image_mode=False,
# #             max_num_faces=1,
# #             refine_landmarks=True,
# #             min_detection_confidence=0.5,
# #             min_tracking_confidence=0.5
# #         )
        
# #         # Optional phone detection
# #         try:
# #             self.phone_model = YOLO("yolov8n.pt")
# #             self.can_detect_phone = True
# #         except:
# #             self.can_detect_phone = False
        
# #         # Thresholds
# #         self.FACE_AWAY_PIXELS = 120
# #         self.FACE_AWAY_SECONDS = 3
# #         self.EYE_GAZE_THRESHOLD = 0.25  # Iris offset threshold
# #         self.EYE_GAZE_SECONDS = 3
# #         self.NO_FACE_SECONDS = 3
        
# #         # Tracking state
# #         self.face_away_start = None
# #         self.eye_away_start = None
# #         self.eye_away_direction = None
# #         self.no_face_start = None
# #         self.violations = []
# #         self.current_violation = None
# #         self.alert_playing = False
        
# #         # Screen center
# #         self.center_x = 320
# #         self.center_y = 240
    
# #     def play_alert(self):
# #         """Play beep sound"""
# #         if not self.alert_playing:
# #             self.alert_playing = True
# #             def beep():
# #                 for _ in range(3):
# #                     winsound.Beep(1000, 200)
# #                     time.sleep(0.1)
# #                 self.alert_playing = False
# #             threading.Thread(target=beep, daemon=True).start()
    
# #     def detect_phone(self, frame):
# #         """Detect phone in frame"""
# #         if not self.can_detect_phone:
# #             return False
        
# #         results = self.phone_model.predict(frame, conf=0.3, verbose=False)
# #         if results[0].boxes:
# #             for box in results[0].boxes:
# #                 if int(box.cls[0]) == 67:  # COCO phone class
# #                     return True
# #         return False
    
# #     def get_eye_gaze(self, frame):
# #         """
# #         Calculate eye gaze direction
# #         Returns: (looking_away, direction, eye_data_dict)
# #         """
# #         rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
# #         results = self.face_mesh.process(rgb)
        
# #         if not results.multi_face_landmarks:
# #             return False, None, None
        
# #         landmarks = results.multi_face_landmarks[0].landmark
# #         h, w = frame.shape[:2]
        
# #         def get_point(idx):
# #             lm = landmarks[idx]
# #             return np.array([lm.x * w, lm.y * h])
        
# #         # Left eye
# #         left_iris = get_point(468)
# #         left_inner = get_point(33)
# #         left_outer = get_point(133)
# #         left_width = np.linalg.norm(left_outer - left_inner)
# #         left_center = (left_inner + left_outer) / 2
# #         left_offset = (left_iris - left_center) / left_width if left_width > 0 else np.array([0, 0])
        
# #         # Right eye
# #         right_iris = get_point(473)
# #         right_inner = get_point(362)
# #         right_outer = get_point(263)
# #         right_width = np.linalg.norm(right_outer - right_inner)
# #         right_center = (right_inner + right_outer) / 2
# #         right_offset = (right_iris - right_center) / right_width if right_width > 0 else np.array([0, 0])
        
# #         # Average
# #         avg_x = (left_offset[0] + right_offset[0]) / 2
# #         avg_y = (left_offset[1] + right_offset[1]) / 2
        
# #         # Check threshold
# #         looking_away = abs(avg_x) > self.EYE_GAZE_THRESHOLD or abs(avg_y) > self.EYE_GAZE_THRESHOLD
        
# #         direction = None
# #         if looking_away:
# #             if abs(avg_x) > abs(avg_y):
# #                 direction = "LEFT" if avg_x < 0 else "RIGHT"
# #             else:
# #                 direction = "UP" if avg_y < 0 else "DOWN"
        
# #         eye_data = {
# #             'left_iris': left_iris.astype(int),
# #             'right_iris': right_iris.astype(int),
# #             'gaze_x': avg_x,
# #             'gaze_y': avg_y,
# #             'looking_away': looking_away,
# #             'direction': direction
# #         }
        
# #         return looking_away, direction, eye_data
    
# #     def detect(self, frame):
# #         """Main detection combining all methods"""
# #         h, w = frame.shape[:2]
# #         self.center_x = w // 2
# #         self.center_y = h // 2
        
# #         # Get all detections
# #         face_results = self.face_model.predict(frame, conf=0.25, verbose=False)
# #         num_faces = len(face_results[0].boxes) if face_results[0].boxes else 0
        
# #         phone_detected = self.detect_phone(frame)
# #         eye_looking_away, eye_direction, eye_data = self.get_eye_gaze(frame)
        
# #         # Default status
# #         status = "NORMAL"
# #         color = (0, 255, 0)
# #         message = "Looking at screen ✓"
# #         cheat_type = None
        
# #         # === PRIORITY 1: No face ===
# #         if num_faces == 0:
# #             if self.no_face_start is None:
# #                 self.no_face_start = time.time()
            
# #             duration = time.time() - self.no_face_start
# #             if duration > self.NO_FACE_SECONDS:
# #                 status, color, message = "CHEATING", (0, 0, 255), f"FACE MISSING! {duration:.1f}s"
# #                 cheat_type = "NO_FACE"
# #                 self._trigger(cheat_type, duration)
# #             else:
# #                 status, color, message = "WARNING", (0, 165, 255), f"Show face! {duration:.1f}s"
            
# #             self._reset(keep='no_face')
# #             return self._draw(frame, face_results[0], status, message, color, cheat_type, eye_data)
        
# #         self.no_face_start = None
        
# #         # === PRIORITY 2: Multiple faces ===
# #         if num_faces > 1:
# #             status, color, message = "CHEATING", (0, 0, 255), f"MULTIPLE PEOPLE! ({num_faces})"
# #             cheat_type = "MULTIPLE_FACES"
# #             self._trigger(cheat_type, 0)
# #             self._reset()
# #             return self._draw(frame, face_results[0], status, message, color, cheat_type, eye_data)
        
# #         # === PRIORITY 3: Phone detected ===
# #         if phone_detected:
# #             status, color, message = "CHEATING", (0, 0, 255), "PHONE DETECTED!"
# #             cheat_type = "PHONE"
# #             self._trigger(cheat_type, 0)
# #             self._reset()
# #             return self._draw(frame, face_results[0], status, message, color, cheat_type, eye_data)
        
# #         # Get face position
# #         box = face_results[0].boxes[0]
# #         x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
# #         face_cx = (x1 + x2) / 2
# #         face_cy = (y1 + y2) / 2
        
# #         dx = face_cx - self.center_x
# #         dy = face_cy - self.center_y
# #         face_distance = np.sqrt(dx**2 + dy**2)
# #         face_looking_away = face_distance > self.FACE_AWAY_PIXELS
        
# #         # === PRIORITY 4: Face position (head turned) ===
# #         if face_looking_away:
# #             if self.face_away_start is None:
# #                 self.face_away_start = time.time()
            
# #             duration = time.time() - self.face_away_start
# #             if duration > self.FACE_AWAY_SECONDS:
# #                 direction = self._get_dir(dx, dy)
# #                 status, color, message = "CHEATING", (0, 0, 255), f"HEAD TURNED {direction}! {duration:.1f}s"
# #                 cheat_type = f"HEAD_{direction}"
# #                 self._trigger(cheat_type, duration)
# #                 self.eye_away_start = None  # Reset eye timer
# #             else:
# #                 status, color, message = "WARNING", (0, 165, 255), f"Turn back! {duration:.1f}s"
            
# #             return self._draw(frame, face_results[0], status, message, color, cheat_type, eye_data)
        
# #         self.face_away_start = None
        
# #         # === PRIORITY 5: Eye gaze (face centered, eyes away) ===
# #         if eye_looking_away and eye_direction:
# #             if self.eye_away_start is None:
# #                 self.eye_away_start = time.time()
# #                 self.eye_away_direction = eye_direction
            
# #             duration = time.time() - self.eye_away_start
            
# #             # Must be consistent direction for 3 seconds
# #             if self.eye_away_direction == eye_direction and duration > self.EYE_GAZE_SECONDS:
# #                 status, color, message = "CHEATING", (0, 0, 255), f"EYES LOOKING {eye_direction}! {duration:.1f}s"
# #                 cheat_type = f"EYES_{eye_direction}"
# #                 self._trigger(cheat_type, duration)
# #             else:
# #                 status, color, message = "WARNING", (0, 165, 255), f"Eyes on screen! {duration:.1f}s"
# #         else:
# #             # All good
# #             self.eye_away_start = None
# #             self.eye_away_direction = None
# #             self.current_violation = None
# #             message = "Looking at screen ✓"
        
# #         return self._draw(frame, face_results[0], status, message, color, cheat_type, eye_data)
    
# #     def _get_dir(self, dx, dy):
# #         """Get direction from offset"""
# #         if abs(dx) > abs(dy):
# #             return "LEFT" if dx < 0 else "RIGHT"
# #         else:
# #             return "UP" if dy < 0 else "DOWN"
    
# #     def _trigger(self, vtype, duration):
# #         """Trigger violation"""
# #         if self.current_violation != vtype:
# #             self.play_alert()
# #             self.violations.append({
# #                 'time': time.strftime("%H:%M:%S"),
# #                 'type': vtype,
# #                 'duration': f"{duration:.1f}s" if duration > 0 else "N/A"
# #             })
# #             print(f"🚨 VIOLATION: {vtype}")
# #             self.current_violation = vtype
    
# #     def _reset(self, keep=None):
# #         """Reset timers"""
# #         if keep != 'no_face':
# #             self.no_face_start = None
# #         self.face_away_start = None
# #         self.eye_away_start = None
# #         self.eye_away_direction = None
    
# #     def _draw(self, frame, face_result, status, message, color, cheat_type, eye_data):
# #         """Draw everything"""
# #         h, w = frame.shape[:2]
        
# #         # Start with face detection boxes
# #         annotated = face_result.plot() if face_result else frame.copy()
        
# #         # Draw eye tracking
# #         if eye_data:
# #             # Iris positions
# #             cv2.circle(annotated, tuple(eye_data['left_iris']), 5, (0, 255, 255), -1)
# #             cv2.circle(annotated, tuple(eye_data['right_iris']), 5, (0, 255, 255), -1)
            
# #             # Gaze arrow
# #             cx, cy = w // 2, h // 2 + 80
# #             gx, gy = eye_data['gaze_x'], eye_data['gaze_y']
# #             arrow_color = (0, 0, 255) if eye_data['looking_away'] else (0, 255, 0)
# #             cv2.arrowedLine(annotated, (cx, cy), (int(cx + gx * 150), int(cy + gy * 100)), 
# #                           arrow_color, 3, tipLength=0.3)
            
# #             # Gaze values
# #             cv2.putText(annotated, f"Gaze: X={gx:+.2f} Y={gy:+.2f}", (10, h - 50),
# #                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
# #         # Center zone
# #         cv2.circle(annotated, (self.center_x, self.center_y), 5, (0, 255, 255), -1)
# #         cv2.circle(annotated, (self.center_x, self.center_y), self.FACE_AWAY_PIXELS, (200, 200, 200), 2)
        
# #         # Status bar
# #         cv2.rectangle(annotated, (0, 0), (w, 110), (0, 0, 0), -1)
# #         cv2.putText(annotated, status, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3)
# #         cv2.putText(annotated, message, (15, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
# #         # Violation count
# #         cv2.putText(annotated, f"Violations: {len(self.violations)}", (w - 220, 45),
# #                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
# #         # Eye direction indicator
# #         if eye_data and eye_data['looking_away']:
# #             cv2.putText(annotated, f"Eyes: {eye_data['direction']}", (w - 220, 85),
# #                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
# #         # CHEATING warning
# #         if status == "CHEATING":
# #             border = 15
# #             cv2.rectangle(annotated, (border, border), (w-border, h-border), (0, 0, 255), 10)
            
# #             text = "⚠ CHEATING DETECTED ⚠"
# #             (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2, 5)
# #             tx, ty = (w - tw) // 2, (h + th) // 2
            
# #             cv2.rectangle(annotated, (tx-20, ty-th-20), (tx+tw+20, ty+20), (0, 0, 0), -1)
# #             cv2.putText(annotated, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        
# #         # Instructions
# #         cv2.rectangle(annotated, (0, h-35), (w, h), (0, 0, 0), -1)
# #         cv2.putText(annotated, "Q=Quit | S=Report | R=Reset", (10, h-10),
# #                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
# #         return annotated
    
# #     def get_report(self):
# #         """Generate report"""
# #         lines = [
# #             "=" * 60,
# #             "CHEATING DETECTION REPORT",
# #             "=" * 60,
# #             f"Total Violations: {len(self.violations)}",
# #             "-" * 60
# #         ]
        
# #         for i, v in enumerate(self.violations, 1):
# #             lines.append(f"{i}. [{v['time']}] {v['type']} ({v['duration']})")
        
# #         if not self.violations:
# #             lines.append("No violations!")
        
# #         # Categorize
# #         eye_v = len([v for v in self.violations if 'EYES' in v['type']])
# #         head_v = len([v for v in self.violations if 'HEAD' in v['type']])
        
# #         lines.extend([
# #             "-" * 60,
# #             f"Eye gaze violations: {eye_v}",
# #             f"Head turn violations: {head_v}",
# #         ])
        
# #         risk = "HIGH" if len(self.violations) > 10 else "MEDIUM" if len(self.violations) > 5 else "LOW"
# #         lines.extend(["-" * 60, f"RISK LEVEL: {risk}", "=" * 60])
        
# #         return "\n".join(lines)
    
# #     def reset(self):
# #         """Reset"""
# #         self.violations = []
# #         self._reset()
# #         self.current_violation = None
# #         print("✓ Reset")


# # def main():
# #     print("=" * 70)
# #     print("COMPLETE CHEATING DETECTION SYSTEM")
# #     print("=" * 70)
# #     print("\nDetects (in priority order):")
# #     print("  1. Face missing")
# #     print("  2. Multiple people")
# #     print("  3. Phone/device")
# #     print("  4. Head turned away")
# #     print("  5. EYES looking away (even if face centered!) ← KEY FEATURE")
# #     print("\nVisual indicators:")
# #     print("  • Yellow dots = your irises")
# #     print("  • Green arrow = looking at screen")
# #     print("  • Red arrow = looking away")
# #     print("=" * 70)
    
# #     detector = CompleteCheatingDetector()
    
# #     cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# #     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# #     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
# #     print("\n🎥 Starting... Look at camera\n")
    
# #     while True:
# #         ret, frame = cap.read()
# #         if not ret:
# #             break
        
# #         frame = cv2.flip(frame, 1)
        
# #         annotated, status, message, color = detector.detect(frame)
        
# #         cv2.imshow('Complete Cheating Detection', annotated)
        
# #         key = cv2.waitKey(1) & 0xFF
# #         if key == ord('q'):
# #             break
# #         elif key == ord('s'):
# #             print("\n" + detector.get_report())
# #         elif key == ord('r'):
# #             detector.reset()
    
# #     cap.release()
# #     cv2.destroyAllWindows()
    
# #     print("\n" + "=" * 70)
# #     print(detector.get_report())
# #     print("=" * 70)


# # if __name__ == "__main__":
# #     main()






















































# """
# Cheating Detection with Eye Gaze - Complete Working Version
# """


































# """
# Cheating Detection with Eye Gaze - FIXED VERSION
# """





# """
# Cheating Detection - Works Without MediaPipe!
# Uses face position + eye region analysis from YOLO
# """

# # import cv2
# # import time
# # import numpy as np
# # from ultralytics import YOLO
# # import winsound
# # import threading


# # class CheatingDetector:
# #     def __init__(self):
# #         print("Initializing...")
        
# #         # Your trained face detection model
# #         # Ensure this path is correct relative to where you run the script
# #         self.face_model = YOLO("models/best.pt")
# #         print("✓ Face model loaded")
        
# #         # Thresholds
# #         self.FACE_AWAY_PIXELS = 120      # Face center distance
# #         self.FACE_AWAY_SECONDS = 3
# #         self.EYE_AWAY_RATIO = 0.25       # Eye position ratio threshold
# #         self.EYE_AWAY_SECONDS = 3
# #         self.NO_FACE_SECONDS = 3
        
# #         # Tracking
# #         self.face_away_start = None
# #         self.eye_away_start = None
# #         self.eye_away_direction = None
# #         self.no_face_start = None
# #         self.violations = []
# #         self.current_status = "NORMAL"
# #         self.alert_playing = False
        
# #         # Screen center
# #         self.center_x = 320
# #         self.center_y = 240
        
# #         # For eye tracking without MediaPipe
# #         self.prev_face_center = None
# #         self.eye_offset_history = []
        
# #         print("✓ Ready!")
    
# #     def play_alert(self):
# #         """Play beep sound"""
# #         if not self.alert_playing:
# #             self.alert_playing = True
# #             def beep():
# #                 for _ in range(3):
# #                     winsound.Beep(1000, 200)
# #                     time.sleep(0.1)
# #                 self.alert_playing = False
# #             threading.Thread(target=beep, daemon=True).start()
    
# #     def analyze_eye_position(self, frame, face_box):
# #         """
# #         Analyze eye position using simple image processing
# #         Returns: (looking_away, direction, eye_data)
# #         """
# #         x1, y1, x2, y2 = map(int, face_box)
        
# #         # Extract face region
# #         face_roi = frame[y1:y2, x1:x2]
# #         if face_roi.size == 0:
# #             return False, None, None
        
# #         h, w = face_roi.shape[:2]
        
# #         # Convert to grayscale
# #         gray = cv2.cvtColor(face_roi, cv2.COLOR_BGR2GRAY)
        
# #         # Apply histogram equalization
# #         gray = cv2.equalizeHist(gray)
        
# #         # Detect eyes using Haar cascade (built into OpenCV)
# #         eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        
# #         if eye_cascade.empty():
# #             # Fallback: use simple brightness analysis
# #             return self._analyze_by_brightness(face_roi, x1, y1)
        
# #         eyes = eye_cascade.detectMultiScale(gray, 1.1, 5, minSize=(int(w*0.15), int(h*0.1)))
        
# #         if len(eyes) < 2:
# #             # Not enough eyes detected, use brightness method
# #             return self._analyze_by_brightness(face_roi, x1, y1)
        
# #         # Sort eyes by x position (left to right)
# #         eyes = sorted(eyes, key=lambda e: e[0])
        
# #         # Get eye centers
# #         left_eye = eyes[0]
# #         right_eye = eyes[1] if len(eyes) > 1 else eyes[0]
        
# #         left_cx = x1 + left_eye[0] + left_eye[2]//2
# #         left_cy = y1 + left_eye[1] + left_eye[3]//2
# #         right_cx = x1 + right_eye[0] + right_eye[2]//2
# #         right_cy = y1 + right_eye[1] + right_eye[3]//2
        
# #         # Face center
# #         face_cx = (x1 + x2) // 2
# #         face_cy = (y1 + y2) // 2
        
# #         # Calculate eye offset from face center (normalized)
# #         eye_center_x = (left_cx + right_cx) / 2
# #         eye_center_y = (left_cy + right_cy) / 2
        
# #         offset_x = (eye_center_x - face_cx) / (x2 - x1)
# #         offset_y = (eye_center_y - face_cy) / (y2 - y1)
        
# #         # Determine if looking away
# #         looking_away = abs(offset_x) > self.EYE_AWAY_RATIO or abs(offset_y) > self.EYE_AWAY_RATIO
        
# #         direction = None
# #         if looking_away:
# #             if abs(offset_x) > abs(offset_y):
# #                 direction = "LEFT" if offset_x < 0 else "RIGHT"
# #             else:
# #                 direction = "UP" if offset_y < 0 else "DOWN"
        
# #         eye_data = {
# #             'left_eye': (left_cx, left_cy),
# #             'right_eye': (right_cx, right_cy),
# #             'offset_x': offset_x,
# #             'offset_y': offset_y,
# #             'looking_away': looking_away,
# #             'direction': direction
# #         }
        
# #         return looking_away, direction, eye_data
    
# #     def _analyze_by_brightness(self, face_roi, face_x, face_y):
# #         """Fallback: Analyze face brightness distribution"""
# #         h, w = face_roi.shape[:2]
        
# #         # Split face into regions
# #         left_half = face_roi[:, :w//2]
# #         right_half = face_roi[:, w//2:]
# #         top_half = face_roi[:h//2, :]
# #         bottom_half = face_roi[h//2:, :]
        
# #         # Compare brightness
# #         left_brightness = np.mean(left_half)
# #         right_brightness = np.mean(right_half)
# #         top_brightness = np.mean(top_half)
# #         bottom_brightness = np.mean(bottom_half)
        
# #         # Determine direction based on brightness asymmetry
# #         h_diff = (right_brightness - left_brightness) / 255.0
# #         v_diff = (bottom_brightness - top_brightness) / 255.0
        
# #         looking_away = abs(h_diff) > 0.15 or abs(v_diff) > 0.15
        
# #         direction = None
# #         if looking_away:
# #             if abs(h_diff) > abs(v_diff):
# #                 direction = "LEFT" if h_diff > 0 else "RIGHT"  # Brighter side = looking away
# #             else:
# #                 direction = "UP" if v_diff > 0 else "DOWN"
        
# #         eye_data = {
# #             'method': 'brightness',
# #             'h_diff': h_diff,
# #             'v_diff': v_diff,
# #             'looking_away': looking_away,
# #             'direction': direction
# #         }
        
# #         return looking_away, direction, eye_data
    
# #     def detect(self, frame):
# #         """Main detection"""
# #         h, w = frame.shape[:2]
# #         self.center_x = w // 2
# #         self.center_y = h // 2
        
# #         # Detect faces
# #         results = self.face_model.predict(frame, conf=0.25, verbose=False)
# #         num_faces = len(results[0].boxes) if results[0].boxes else 0
        
# #         # Default
# #         status = "NORMAL"
# #         color = (0, 255, 0)
# #         message = "Looking at screen ✓"
# #         cheat_type = None
# #         eye_data = None
        
# #         # === CHECK 1: No face ===
# #         if num_faces == 0:
# #             if self.no_face_start is None:
# #                 self.no_face_start = time.time()
            
# #             duration = time.time() - self.no_face_start
            
# #             if duration > self.NO_FACE_SECONDS:
# #                 status = "CHEATING"
# #                 color = (0, 0, 255)
# #                 message = f"FACE MISSING! {duration:.1f}s"
# #                 cheat_type = "NO_FACE"
# #                 self._trigger("NO_FACE", duration)
# #             else:
# #                 status = "WARNING"
# #                 color = (0, 165, 255)
# #                 message = f"Show face! {duration:.1f}s"
            
# #             self._reset(keep='no_face')
# #             # FIX: Return tuple matching main() expectation
# #             annotated_frame = self._draw(frame, results[0] if results else None, status, message, color, cheat_type, eye_data)
# #             return annotated_frame, status, message, color
        
# #         self.no_face_start = None
        
# #         # === CHECK 2: Multiple faces ===
# #         if num_faces > 1:
# #             status = "CHEATING"
# #             color = (0, 0, 255)
# #             message = f"MULTIPLE PEOPLE! ({num_faces})"
# #             cheat_type = "MULTIPLE_FACES"
# #             self._trigger("MULTIPLE_FACES", 0)
# #             self._reset()
# #             # FIX: Return tuple matching main() expectation
# #             annotated_frame = self._draw(frame, results[0], status, message, color, cheat_type, eye_data)
# #             return annotated_frame, status, message, color
        
# #         # === CHECK 3: Single face - analyze ===
# #         box = results[0].boxes[0]
# #         x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
        
# #         face_cx = (x1 + x2) / 2
# #         face_cy = (y1 + y2) / 2
        
# #         # Check face position
# #         dx = face_cx - self.center_x
# #         dy = face_cy - self.center_y
# #         face_distance = np.sqrt(dx**2 + dy**2)
        
# #         face_looking_away = face_distance > self.FACE_AWAY_PIXELS
        
# #         # Analyze eye position
# #         eye_looking_away, eye_direction, eye_data = self.analyze_eye_position(frame, [x1, y1, x2, y2])
        
# #         # === PRIORITY: Face position ===
# #         if face_looking_away:
# #             if self.face_away_start is None:
# #                 self.face_away_start = time.time()
            
# #             duration = time.time() - self.face_away_start
            
# #             if duration > self.FACE_AWAY_SECONDS:
# #                 status = "CHEATING"
# #                 color = (0, 0, 255)
# #                 direction = self._get_dir(dx, dy)
# #                 message = f"HEAD TURNED {direction}! {duration:.1f}s"
# #                 cheat_type = f"HEAD_{direction}"
# #                 self._trigger(cheat_type, duration)
# #                 self.eye_away_start = None  # Reset eye timer
# #             else:
# #                 status = "WARNING"
# #                 color = (0, 165, 255)
# #                 message = f"Turn back! {duration:.1f}s"
            
# #             # FIX: Return tuple matching main() expectation
# #             annotated_frame = self._draw(frame, results[0], status, message, color, cheat_type, eye_data)
# #             return annotated_frame, status, message, color
        
# #         self.face_away_start = None
        
# #         # === CHECK 4: Eye gaze (face centered) ===
# #         if eye_looking_away and eye_direction:
# #             if self.eye_away_start is None:
# #                 self.eye_away_start = time.time()
# #                 self.eye_away_direction = eye_direction
            
# #             duration = time.time() - self.eye_away_start
            
# #             # Must be consistent for 3 seconds
# #             if self.eye_away_direction == eye_direction and duration > self.EYE_AWAY_SECONDS:
# #                 status = "CHEATING"
# #                 color = (0, 0, 255)
# #                 message = f"EYES LOOKING {eye_direction}! {duration:.1f}s"
# #                 cheat_type = f"EYES_{eye_direction}"
# #                 self._trigger(cheat_type, duration)
# #             else:
# #                 status = "WARNING"
# #                 color = (0, 165, 255)
# #                 message = f"Eyes on screen! {duration:.1f}s"
# #         else:
# #             # All good
# #             self.eye_away_start = None
# #             self.eye_away_direction = None
# #             self.current_status = "NORMAL"
# #             message = "Looking at screen ✓"
        
# #         # FIX: Return tuple matching main() expectation
# #         annotated_frame = self._draw(frame, results[0], status, message, color, cheat_type, eye_data)
# #         return annotated_frame, status, message, color
    
# #     def _get_dir(self, dx, dy):
# #         """Get direction from offset"""
# #         if abs(dx) > abs(dy):
# #             return "LEFT" if dx < 0 else "RIGHT"
# #         else:
# #             return "UP" if dy < 0 else "DOWN"
    
# #     def _trigger(self, vtype, duration):
# #         """Trigger violation"""
# #         if self.current_status != vtype:
# #             self.play_alert()
# #             self.violations.append({
# #                 'time': time.strftime("%H:%M:%S"),
# #                 'type': vtype,
# #                 'duration': f"{duration:.1f}s" if duration > 0 else "N/A"
# #             })
# #             print(f"🚨 VIOLATION: {vtype}")
# #             self.current_status = vtype
    
# #     def _reset(self, keep=None):
# #         """Reset timers"""
# #         if keep != 'no_face':
# #             self.no_face_start = None
# #         self.face_away_start = None
# #         self.eye_away_start = None
# #         self.eye_away_direction = None
    
# #     def _draw(self, frame, result, status, message, color, cheat_type, eye_data):
# #         """Draw visualization"""
# #         # Start with face boxes
# #         annotated = result.plot() if result else frame.copy()
        
# #         # Draw eye tracking if available
# #         if eye_data and 'left_eye' in eye_data:
# #             # Draw eye positions
# #             cv2.circle(annotated, eye_data['left_eye'], 5, (0, 255, 255), -1)
# #             cv2.circle(annotated, eye_data['right_eye'], 5, (0, 255, 255), -1)
            
# #             # Draw line between eyes
# #             cv2.line(annotated, eye_data['left_eye'], eye_data['right_eye'], (255, 255, 0), 2)
            
# #             # Draw gaze info
# #             h, w = frame.shape[:2]
# #             offset_text = f"Offset: X={eye_data['offset_x']:+.2f} Y={eye_data['offset_y']:+.2f}"
# #             cv2.putText(annotated, offset_text, (10, h - 50),
# #                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
# #         # Draw center zone
# #         cv2.circle(annotated, (self.center_x, self.center_y), 5, (0, 255, 255), -1)
# #         cv2.circle(annotated, (self.center_x, self.center_y), self.FACE_AWAY_PIXELS, (200, 200, 200), 2)
        
# #         # Status bar
# #         cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 100), (0, 0, 0), -1)
# #         cv2.putText(annotated, status, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)
# #         cv2.putText(annotated, message, (15, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        
# #         # Violation count
# #         cv2.putText(annotated, f"Violations: {len(self.violations)}",
# #                    (annotated.shape[1] - 200, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
# #         # Eye direction indicator
# #         if eye_data and eye_data.get('looking_away'):
# #             eye_dir = eye_data.get('direction', '?')
# #             cv2.putText(annotated, f"Eyes: {eye_dir}", (annotated.shape[1] - 200, 80),
# #                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        
# #         # CHEATING warning
# #         if status == "CHEATING":
# #             h, w = annotated.shape[:2]
# #             border = 15
# #             cv2.rectangle(annotated, (border, border), (w-border, h-border), (0, 0, 255), 10)
            
# #             text = "⚠ CHEATING DETECTED ⚠"
# #             (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 2, 5)
# #             tx, ty = (w - tw) // 2, (h + th) // 2
            
# #             cv2.rectangle(annotated, (tx-20, ty-th-20), (tx+tw+20, ty+20), (0, 0, 0), -1)
# #             cv2.putText(annotated, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 0, 255), 5)
        
# #         # Instructions
# #         h = annotated.shape[0]
# #         cv2.rectangle(annotated, (0, h-30), (annotated.shape[1], h), (0, 0, 0), -1)
# #         cv2.putText(annotated, "Q=Quit | S=Report | R=Reset", (10, h-8),
# #                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
# #         return annotated
    
# #     def get_report(self):
# #         """Generate report"""
# #         lines = [
# #             "=" * 60,
# #             "CHEATING DETECTION REPORT",
# #             "=" * 60,
# #             f"Total Violations: {len(self.violations)}",
# #             "-" * 60
# #         ]
        
# #         for i, v in enumerate(self.violations, 1):
# #             lines.append(f"{i}. [{v['time']}] {v['type']} ({v['duration']})")
        
# #         if not self.violations:
# #             lines.append("No violations detected!")
        
# #         eye_v = len([v for v in self.violations if 'EYES' in v['type']])
# #         head_v = len([v for v in self.violations if 'HEAD' in v['type']])
        
# #         lines.extend([
# #             "-" * 60,
# #             f"Eye gaze violations: {eye_v}",
# #             f"Head turn violations: {head_v}",
# #         ])
        
# #         risk = "HIGH" if len(self.violations) > 10 else "MEDIUM" if len(self.violations) > 5 else "LOW"
# #         lines.extend(["-" * 60, f"RISK LEVEL: {risk}", "=" * 60])
        
# #         return "\n".join(lines)
    
# #     def reset(self):
# #         """Reset all tracking"""
# #         self.violations = []
# #         self._reset()
# #         self.current_status = "NORMAL"
# #         print("✓ Reset complete")


# # def main():
# #     print("=" * 70)
# #     print("CHEATING DETECTION - NO MEDIAPIPE NEEDED!")
# #     print("=" * 70)
# #     print("\nDetects:")
# #     print("  • Head turned away from screen")
# #     print("  • EYES looking away (using OpenCV eye detection)")
# #     print("  • Face missing")
# #     print("  • Multiple faces")
# #     print("\nVisual indicators:")
# #     print("  • Yellow dots = detected eyes")
# #     print("  • Yellow line = between eyes")
# #     print("  • Offset values = bottom left")
# #     print("=" * 70)
    
# #     detector = CheatingDetector()
    
# #     cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
# #     cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
# #     cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
# #     print("\n🎥 Starting camera...")
# #     print("Look at the camera to begin\n")
    
# #     while True:
# #         ret, frame = cap.read()
# #         if not ret:
# #             print("❌ Camera error")
# #             break
        
# #         frame = cv2.flip(frame, 1)
        
# #         # FIX: Unpack exactly what detect() now returns
# #         annotated, status, message, color = detector.detect(frame)
        
# #         cv2.imshow('Cheating Detection (No MediaPipe)', annotated)
        
# #         key = cv2.waitKey(1) & 0xFF
# #         if key == ord('q'):
# #             print("\n👋 Quitting...")
# #             break
# #         elif key == ord('s'):
# #             print("\n" + detector.get_report())
# #         elif key == ord('r'):
# #             detector.reset()
    
# #     cap.release()
# #     cv2.destroyAllWindows()
    
# #     print("\n" + "=" * 70)
# #     print(detector.get_report())
# #     print("=" * 70)


# # if __name__ == "__main__":
# #     main()