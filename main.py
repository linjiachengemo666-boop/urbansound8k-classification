import csv
from datetime import datetime
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from cnn import SoundCNN
from data import load_log_mel, load_samples, split_samples


class AudioDataset(Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        features, frames = load_log_mel(row["path"])
        return features, frames, row["classID"]


def training_stats(loader):
    # One sum per Mel band. Only valid frames contribute to the statistics.
    total = torch.zeros(64, dtype=torch.float64)
    squares = torch.zeros_like(total)
    count = 0
    for x, frames, _ in loader:
        mask = torch.arange(x.size(-1)) < frames[:, None]
        valid = x[:, 0] * mask[:, None, :]
        total += valid.sum(dim=(0, 2), dtype=torch.float64)
        squares += valid.square().sum(dim=(0, 2), dtype=torch.float64)
        count += frames.sum().item()
    mean = total / count
    std = (squares / count - mean.square()).clamp_min(1e-12).sqrt()
    return mean.float().view(1, 1, -1, 1), std.float().view(1, 1, -1, 1)


def train_epoch(model, train_loader, optimizer, criterion, mean, std, device):
    model.train()
    train_loss = 0.0
    for x, frames, labels in train_loader:
        optimizer.zero_grad()
        logits = model(((x - mean) / std).to(device), frames.to(device))
        loss = criterion(logits, labels.to(device))
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * len(labels)
    return train_loss / len(train_loader.dataset)


def evaluate(model, val_loader, criterion, mean, std, device):
    model.eval()
    val_loss = 0.0
    confusion = torch.zeros(10, 10, dtype=torch.long)
    with torch.inference_mode():
        for x, frames, labels in val_loader:
            logits = model(((x - mean) / std).to(device), frames.to(device))
            val_loss += criterion(logits, labels.to(device)).item() * len(labels)
            predictions = logits.argmax(dim=1).cpu()
            confusion += torch.bincount(10 * labels + predictions, minlength=100).view(10, 10)

    correct = confusion.diag()
    accuracy = correct.sum().item() / len(val_loader.dataset)
    class_f1 = 2 * correct / (confusion.sum(0) + confusion.sum(1)).clamp_min(1)
    return val_loss / len(val_loader.dataset), accuracy, class_f1.mean().item()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = split_samples(load_samples(), test_fold=10, validation_fold=9)
    train = AudioDataset(split["train"])
    validation = AudioDataset(split["validation"])
    print(f"Device: {device} | Train: {len(train)} | Validation: {len(validation)}", flush=True)

    mean, std = training_stats(DataLoader(train, batch_size=32))
    train_loader = DataLoader(train, batch_size=32, shuffle=True)
    val_loader = DataLoader(validation, batch_size=32)
    model = SoundCNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    run_dir = Path(__file__).parent / "outputs" / datetime.now().strftime("cnn_%Y%m%d_%H%M%S_%f")
    run_dir.mkdir(parents=True)
    print(f"Results: {run_dir}", flush=True)
    epochs = 25
    best_f1 = -1.0
    with (run_dir / "history.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "train_loss", "val_loss", "val_accuracy", "val_macro_f1"])
        for epoch in range(1, epochs + 1):
            train_loss = train_epoch(model, train_loader, optimizer, criterion, mean, std, device)
            val_loss, accuracy, macro_f1 = evaluate(model, val_loader, criterion, mean, std, device)
            writer.writerow([epoch, train_loss, val_loss, accuracy, macro_f1])
            file.flush()
            if macro_f1 > best_f1:
                best_f1 = macro_f1
                torch.save({
                    "model_state_dict": model.state_dict(),
                    "mean": mean,
                    "std": std,
                    "epoch": epoch,
                    "val_macro_f1": macro_f1,
                }, run_dir / "best_cnn.pt")
            print(f"Epoch {epoch:2d}/{epochs} | Train loss {train_loss:.6f} | Val loss {val_loss:.6f} | "
                  f"Val accuracy {accuracy:.2%} | Val Macro-F1 {macro_f1:.6f}", flush=True)


if __name__ == "__main__":
    main()
