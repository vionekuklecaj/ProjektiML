import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from data_loader import DUTSDataset
from sod_model import UNetSOD
import os


TRAIN_IMAGE_DIR = "DUTS/DUTS-TR/DUTS-TR-Image"
TRAIN_MASK_DIR  = "DUTS/DUTS-TR/DUTS-TR-Mask"

IMAGE_SIZE    = 224
BATCH_SIZE    = 16
EPOCHS        = 20
LEARNING_RATE = 1e-4
SAVE_DIR      = "checkpoints"


def main():
    os.makedirs(SAVE_DIR, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on: {device}")

    train_dataset = DUTSDataset(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR, IMAGE_SIZE)
    train_loader  = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,     
        pin_memory=True
    )

    model     = UNetSOD().to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    best_loss = float('inf')

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0

        for images, masks in train_loader:
            images = images.to(device)
            masks  = masks.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss    = criterion(outputs, masks)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch [{epoch}/{EPOCHS}]  Loss: {avg_loss:.4f}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            best_path = os.path.join(SAVE_DIR, "model_best.pth")
            torch.save(model.state_dict(), best_path)
            print(f"  Best model saved (loss={best_loss:.4f}) → {best_path}")

        if epoch % 10 == 0:
            ckpt_path = os.path.join(SAVE_DIR, f"model_epoch_{epoch}.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  Checkpoint saved → {ckpt_path}")

        scheduler.step()


if __name__ == "__main__":
    main()
