import cv2
import numpy as np
from config import *

def extract_frames(video_path):
    cap = cv2.VideoCapture(video_path)
    frames = []

    while len(frames) < SEQUENCE_LENGTH:
        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.resize(frame, (IMG_SIZE, IMG_SIZE))
        frame = frame / 255.0
        frames.append(frame)

    cap.release()

    # 🔥 FIX: handle empty frames safely
    if len(frames) == 0:
        print("⚠️ Error: Could not read video:", video_path)
        return np.zeros((SEQUENCE_LENGTH, IMG_SIZE, IMG_SIZE, 3))

    # Pad if needed
    while len(frames) < SEQUENCE_LENGTH:
        frames.append(frames[-1])

    return np.array(frames)