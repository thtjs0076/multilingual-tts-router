from pathlib import Path

import torch
from torch import optim, movedim
from torch.utils.data import DataLoader

from src.utils.losses import languageid_loss
from src.models.char_rnn_langid import LanguageIDModel
from src.data.langid_dataset import LanguageIDDataset


def train_languageid(model, dataset, checkpoint_path, patience=5):
    adam = optim.Adam(model.parameters(), lr=0.001)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    # keep the checkpoint that did best on dev, not whatever the last epoch
    # happened to land on. stop once dev stops improving for a while.
    best_acc = 0.0
    stale_epochs = 0

    while True:
        model.train()
        for data in loader:
            words = movedim(data["x"], 0, 1)
            labels = data["label"]

            adam.zero_grad()
            output = model(words)
            error = languageid_loss(output, labels)
            error.backward()
            adam.step()

        model.eval()
        acc = dataset.get_validation_accuracy()

        if acc > best_acc:
            best_acc = acc
            torch.save(model.state_dict(), checkpoint_path)
            stale_epochs = 0
            print(f"  dev acc {acc:.4f} -> new best, saved checkpoint")
        else:
            stale_epochs += 1
            print(f"  dev acc {acc:.4f} (no improvement, {stale_epochs}/{patience})")

        if stale_epochs >= patience:
            print(f"no improvement for {patience} epochs, stopping. best dev acc: {best_acc:.4f}")
            break


def main():
    model = LanguageIDModel()
    dataset = LanguageIDDataset(model)

    checkpoint_dir = Path("artifacts/checkpoints")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / "char_rnn_langid.pt"

    print(f"loaded {len(dataset)} training samples, starting training...")

    train_languageid(model, dataset, checkpoint_path)

    print(f"done. best checkpoint is at {checkpoint_path}")


if __name__ == "__main__":
    main()
