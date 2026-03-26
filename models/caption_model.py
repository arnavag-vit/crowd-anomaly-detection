import torch
import torch.nn as nn
from config import *

class CaptionModel(nn.Module):
    def __init__(self):
        super().__init__()

        self.embedding = nn.Embedding(VOCAB_SIZE, EMBED_DIM)
        self.lstm = nn.LSTM(EMBED_DIM, 128, batch_first=True)

        self.fc = nn.Linear(128, VOCAB_SIZE)

    def forward(self, features, captions):
        x = self.embedding(captions)

        h0 = features.unsqueeze(0)
        c0 = torch.zeros_like(h0)

        out, _ = self.lstm(x, (h0, c0))

        out = self.fc(out)

        return out