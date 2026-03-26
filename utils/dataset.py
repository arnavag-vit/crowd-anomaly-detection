import os
import torch
from torch.utils.data import Dataset
from utils.preprocessing import extract_frames

class ViolenceDataset(Dataset):
    def __init__(self, root_dir):
        self.data = []

        for label, category in enumerate(["non_violence", "violence"]):
            path = os.path.join(root_dir, category)

            for file in os.listdir(path):
                self.data.append((os.path.join(path, file), label))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        video_path, label = self.data[idx]
        frames = extract_frames(video_path)

        frames = torch.tensor(frames).permute(3,0,1,2).float()
        # shape → (C, T, H, W)

        return frames, torch.tensor(label)