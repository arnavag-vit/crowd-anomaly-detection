import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from models.transformer_model import TransformerModel
from utils.dataset import ViolenceDataset
from config import *

device = torch.device(DEVICE)

dataset = ViolenceDataset("data/train")
loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

model = TransformerModel().to(device)

criterion = torch.nn.BCELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LR)

losses = []

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0

    for videos, labels in loader:
        videos = videos.to(device)
        labels = labels.float().to(device)

        outputs, _ = model(videos)
        loss = criterion(outputs.squeeze(), labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)
    losses.append(avg_loss)

    print(f"Epoch {epoch+1}, Loss: {avg_loss:.4f}")
plt.plot(losses)
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training Loss Curve")
plt.show()
torch.save(model.state_dict(), "model.pth")