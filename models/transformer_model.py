import torch
import torch.nn as nn
from config import *

class C3D(nn.Module):
    def __init__(self):
        super().__init__()

        # 🔥 Improved C3D
        self.conv = nn.Sequential(
            nn.Conv3d(3, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),

            nn.Conv3d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),

            nn.Conv3d(64, 128, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool3d(2),
        )

    def forward(self, x):
        return self.conv(x)


class TransformerModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.c3d = C3D()

        # 🔥 Keep temporal info
        self.pool = nn.AdaptiveAvgPool3d((SEQUENCE_LENGTH, 1, 1))

        self.fc = nn.Linear(128, EMBED_DIM)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=EMBED_DIM,
            nhead=4,
            batch_first=True   # 🔥 IMPORTANT FIX
        )

        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

        self.classifier = nn.Linear(EMBED_DIM, 1)

    def forward(self, x):
        x = self.c3d(x)  # (B, C, T, H, W)

        x = self.pool(x)  # (B, C, T, 1, 1)

        x = x.squeeze(-1).squeeze(-1)  # (B, C, T)

        x = x.permute(0, 2, 1)  # (B, T, C)

        x = self.fc(x)  # (B, T, EMBED_DIM)

        x = self.transformer(x)  # (B, T, EMBED_DIM)

        x = x.mean(dim=1)  # temporal pooling

        out = torch.sigmoid(self.classifier(x))

        return out, x