"""Project 04 (Part 2) - PyTorch CNN on MNIST
===========================================
Covers: tensors, nn.Module, Conv2d, MaxPool2d, ReLU, Linear,
CrossEntropyLoss, Adam, DataLoader, training loop, evaluation, saving weights.

Run: python pytorch_mnist_cnn.py --epochs 1
(First run downloads MNIST ~12 MB, needs internet.)
"""

import argparse
from pathlib import Path

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms
except ImportError as exc:  # helpful message instead of a traceback
    print("Missing PyTorch. Install with: pip install torch torchvision")
    print("Original error:", exc)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "outputs"


class SimpleCNN(nn.Module):
    """2 conv layers + 2 fully connected layers."""

    def __init__(self):
        super().__init__()
        # input: 1 channel x 28 x 28
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)   # halves H and W
        self.fc1 = nn.Linear(32 * 7 * 7, 64)                 # after two pools: 28->14->7
        self.fc2 = nn.Linear(64, 10)                         # 10 digit classes

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))   # (B,16,14,14)
        x = self.pool(F.relu(self.conv2(x)))   # (B,32,7,7)
        x = x.view(x.size(0), -1)              # flatten -> (B, 1568)
        x = F.relu(self.fc1(x))
        return self.fc2(x)                     # raw logits (CrossEntropyLoss applies softmax)


def get_dataloaders(batch_size=64):
    transform = transforms.Compose([
        transforms.ToTensor(),                       # PIL image -> tensor in [0,1]
        transforms.Normalize((0.1307,), (0.3081,)),  # MNIST mean/std
    ])
    train_ds = datasets.MNIST(root=str(ROOT / "data"), train=True, download=True, transform=transform)
    test_ds = datasets.MNIST(root=str(ROOT / "data"), train=False, download=True, transform=transform)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1000, shuffle=False)
    return train_loader, test_loader


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()      # 1. clear old gradients
        loss.backward()            # 2. backpropagation
        optimizer.step()           # 3. update weights
        total_loss += loss.item() * labels.size(0)
        correct += (logits.argmax(dim=1) == labels).sum().item()
        seen += labels.size(0)
    return total_loss / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct, seen = 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        preds = model(images).argmax(dim=1)
        correct += (preds == labels).sum().item()
        seen += labels.size(0)
    return correct / seen


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device)
    torch.manual_seed(42)

    train_loader, test_loader = get_dataloaders(args.batch_size)
    model = SimpleCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"CNN trainable parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        test_acc = evaluate(model, test_loader, device)
        print(f"epoch {epoch}/{args.epochs} | train_loss={train_loss:.4f} | "
              f"train_acc={train_acc:.4f} | test_acc={test_acc:.4f}")

    OUT_DIR.mkdir(exist_ok=True)
    path = OUT_DIR / "mnist_cnn.pt"
    torch.save(model.state_dict(), path)
    print("saved weights to", path)
    print("\nDone. Part 3: run pytorch_rnn_text.py for sequence models.")


if __name__ == "__main__":
    main()
