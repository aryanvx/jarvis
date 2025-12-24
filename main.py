import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from collections import deque
import math
import threading
import queue
import time
import subprocess
import json
import os

class VideoQueue:
    def __init__(self):
        self.videos = queue.Queue()
        self.current_video = None
        self.liked_videos = []
        
    def add_video(self, video_path, metadata=None):
        self.videos.put({
            'path': video_path,
            'metadata': metadata or {}
        })
    
    def get_next(self):
        if not self.videos.empty():
            self.current_video = self.videos.get()
            return self.current_video
        return None
    
    def like_current(self):
        if self.current_video:
            self.liked_videos.append(self.current_video)
            print(f"liked: {self.current_video['metadata'].get('title', 'unknown')}")

class GestureDetector:
    def __init__(self):
        self.prev_wrist_y = None
        self.swipe_threshold = 0.1
        self.swipe_cooldown = 0
        self.circle_detected = False
        
    def calculate_distance(self, point1, point2):
        return math.sqrt((point1.x - point2.x)**2 + (point1.y - point2.y)**2 + (point1.z - point2.z)**2)
    
    def detect_pinch(self, hand_landmarks):
        thumb_tip = hand_landmarks[4]
        index_tip = hand_landmarks[8]
        distance = self.calculate_distance(thumb_tip, index_tip)
        return distance < 0.05
    
    def detect_swipe(self, hand_landmarks):
        if self.swipe_cooldown > 0:
            self.swipe_cooldown -= 1
            return None
            
        wrist = hand_landmarks[0]
        
        if self.prev_wrist_y is None:
            self.prev_wrist_y = wrist.y
            return None
        
        delta_y = wrist.y - self.prev_wrist_y
        
        swipe_direction = None
        if delta_y < -self.swipe_threshold:
            swipe_direction = "down"
            self.swipe_cooldown = 15
        elif delta_y > self.swipe_threshold:
            swipe_direction = "up"
            self.swipe_cooldown = 15
        
        self.prev_wrist_y = wrist.y
        return swipe_direction
    
    def detect_circle(self, hand_landmarks):
        thumb_tip = hand_landmarks[4]
        index_tip = hand_landmarks[8]
        thumb_knuckle = hand_landmarks[3]
        index_knuckle = hand_landmarks[7]
        
        tips_distance = self.calculate_distance(thumb_tip, index_tip)
        knuckles_distance = self.calculate_distance(thumb_knuckle, index_knuckle)
        
        is_circle = tips_distance < 0.05 and knuckles_distance > 0.08
        
        if is_circle and not self.circle_detected:
            self.circle_detected = True
            return True
        elif not is_circle:
            self.circle_detected = False
        
        return False

class VideoPlayer:
    def __init__(self, video_queue):
        self.video_queue = video_queue
        self.cap = None
        self.paused = False
        self.current_frame = None
        self.running = True
        
    def load_video(self, video_path):
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(video_path)
        self.paused = False
        
    def get_frame(self):
        if not self.cap or self.paused:
            return self.current_frame
        
        ret, frame = self.cap.read()
        if ret:
            self.current_frame = frame
            return frame
        else:
            next_video = self.video_queue.get_next()
            if next_video:
                self.load_video(next_video['path'])
                return self.get_frame()
            return None
    
    def toggle_pause(self):
        self.paused = not self.paused
        print(f"{'paused' if self.paused else 'playing'}")
    
    def next_video(self):
        next_video = self.video_queue.get_next()
        if next_video:
            self.load_video(next_video['path'])
            print(f"next: {next_video['metadata'].get('title', 'unknown')}")
    
    def prev_video(self):
        print("prev video (not implemented yet)")

def draw_landmarks_on_image(image, detection_result):
    hand_landmarks_list = detection_result.hand_landmarks
    h, w, _ = image.shape

    for hand_landmarks in hand_landmarks_list:
        connections = [
            (0, 1), (1, 2), (2, 3), (3, 4),             # thumb
            (0, 5), (5, 6), (6, 7), (7, 8),             # index
            (0, 9), (9, 10), (10, 11), (11, 12),        # middle
            (0, 13), (13, 14), (14, 15), (15, 16),      # ring
            (0, 17), (17, 18), (18, 19), (19, 20),      # pinky
            (5, 9), (9, 13), (13, 17)                   # palm
        ]

        for connection in connections:
            start_idx, end_idx = connection
            start = hand_landmarks[start_idx]
            end = hand_landmarks[end_idx]

            start_point = (int(start.x * w), int(start.y * h))
            end_point = (int(end.x * w), int(end.y * h))

            cv2.line(image, start_point, end_point, (0, 255, 0), 2)

        for landmark in hand_landmarks:
            x = int(landmark.x * w)
            y = int(landmark.y * h)
            cv2.circle(image, (x, y), 5, (0, 0, 255), -1)

    return image

def run_jarvis_doomscroll():
    video_queue = VideoQueue()
    player = VideoPlayer(video_queue)
    gesture_detector = GestureDetector()
    
    video_files = sorted([f for f in os.listdir('videos') if f.endswith('.mp4')])
    for video_file in video_files:
        video_queue.add_video(f'videos/{video_file}', {'title': video_file})
    
    print(f"loaded {len(video_files)} videos")
    
    # load first video
    first_video = video_queue.get_next()
    if first_video:
        player.load_video(first_video['path'])
    else:
        print("no videos in queue!")
        return
    
    base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    detector = vision.HandLandmarker.create_from_options(options)
    
    cam = cv2.VideoCapture(0)
    timestamp = 0
    
    was_pinching = False
    
    while cam.isOpened():
        video_frame = player.get_frame()
        
        success, hand_frame = cam.read()
        if not success:
            continue
        
        hand_frame_rgb = cv2.cvtColor(hand_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=hand_frame_rgb)
        
        detection_result = detector.detect_for_video(mp_image, timestamp)
        timestamp += 1
        
        if detection_result.hand_landmarks:
            hand_landmarks = detection_result.hand_landmarks[0]
            
            is_pinching = gesture_detector.detect_pinch(hand_landmarks)
            if is_pinching and not was_pinching:
                player.toggle_pause()
            was_pinching = is_pinching
            
            swipe = gesture_detector.detect_swipe(hand_landmarks)
            if swipe == "down":
                player.next_video()
            elif swipe == "up":
                player.prev_video()
            
            if gesture_detector.detect_circle(hand_landmarks):
                video_queue.like_current()
        
        if video_frame is not None:
            display_frame = cv2.resize(video_frame, (640, 480))
        else:
            display_frame = 0 * hand_frame
        
        hand_display = cv2.resize(hand_frame, (320, 240))
        hand_display = draw_landmarks_on_image(hand_display, detection_result)
        display_frame[10:250, 10:330] = hand_display
        
        cv2.imshow("jarvis doomscroll", display_frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    run_jarvis_doomscroll()