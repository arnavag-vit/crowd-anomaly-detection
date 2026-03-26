import cv2
import torch
import numpy as np
from models.transformer_model import TransformerModel
from utils.preprocessing import extract_frames
from config import *

# Load model
model = TransformerModel()
model.load_state_dict(torch.load("model.pth", map_location="cpu"))
model.eval()
def generate_caption(prob):
    if prob > 0.8:
        return "Violent activity detected with high intensity"
    elif prob > 0.6:
        return "People showing aggressive behavior"
    elif prob > 0.4:
        return "Slight disturbance in crowd"
    else:
        return "Normal crowd behavior"

def predict_video(video_path):
    cap = cv2.VideoCapture(video_path)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Resize for display
        display_frame = cv2.resize(frame, (640, 360))

        # Extract frames for model
        frames = extract_frames(video_path)
        frames = torch.tensor(frames).permute(3,0,1,2).unsqueeze(0).float()

        with torch.no_grad():
            output, _ = model(frames)

        prob = output.item()

        if prob > 0.5:
            label = "Violence"
            caption = generate_caption(prob)
            color = (0, 0, 255)
        else:
            label = "Non-Violence"
            caption = generate_caption(prob)
            color = (0, 255, 0)

        # Overlay text
        cv2.putText(display_frame, f"{label} ({prob:.2f})",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        cv2.putText(display_frame, caption,
                    (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        cv2.imshow("Crowd Analysis", display_frame)

        if cv2.waitKey(30) & 0xFF == 27:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    predict_video("data/train/violence/V_1.mp4")