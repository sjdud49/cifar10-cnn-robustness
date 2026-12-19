"""Run three controlled CIFAR-10 training conditions and evaluate Gaussian noise."""
import argparse
import csv
import json
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from models import make_model

# Normalize all inputs identically. Noise is added in the original [0,1] pixel space.
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
SIGMAS = (0.0, 0.05, 0.10, 0.20, 0.30)
NAMES = ("mlp", "cnn", "cnn_aug")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def normalize(x):
    mean = x.new_tensor(MEAN).view(1, 3, 1, 1)
    std = x.new_tensor(STD).view(1, 3, 1, 1)
    return (x - mean) / std


def corrupt(x, sigma, generator):
    if sigma == 0:
        return x
    noise = torch.randn(x.shape, generator=generator, dtype=x.dtype)
    return (x + sigma * noise).clamp(0, 1)


def loaders(args, augment=False):
    clean = transforms.ToTensor()
    aug = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    train_clean = datasets.CIFAR10(args.data_dir, train=True, download=True, transform=clean)
    train_aug = datasets.CIFAR10(args.data_dir, train=True, download=False, transform=aug) if augment else train_clean
    test = datasets.CIFAR10(args.data_dir, train=False, download=True, transform=clean)
    # Fixed split generated before any training. Validation/test never augmented.
    ids = torch.randperm(len(train_clean), generator=torch.Generator().manual_seed(args.seed)).tolist()
    val_ids, train_ids = ids[:5000], ids[5000:]
    test_ids = list(range(len(test)))
    if args.quick:
        train_ids, val_ids, test_ids = train_ids[:4096], val_ids[:512], test_ids[:1024]
    def loader(data, indices, shuffle=False):
        return DataLoader(Subset(data, indices), batch_size=args.batch_size,
                          shuffle=shuffle, num_workers=args.workers,
                          pin_memory=torch.cuda.is_available(),
                          generator=torch.Generator().manual_seed(args.seed))
    return loader(train_aug, train_ids, True), loader(train_clean, val_ids), loader(test, test_ids), test.classes


def train_epoch(model, loader, optimizer, device):
    model.train()
    loss_sum = correct = total = 0
    for x, y in loader:
        x, y = normalize(x).to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()
        loss_sum += loss.item() * len(y)
        correct += (logits.argmax(1) == y).sum().item()
        total += len(y)
    return loss_sum / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device, sigma=0, noise_seed=123):
    model.eval()
    loss_sum = correct = total = 0
    matrix = torch.zeros((10, 10), dtype=torch.long)
    # Reset generator for each model/condition: same test images and noise realizations.
    generator = torch.Generator().manual_seed(noise_seed)
    for x, y in loader:
        x = normalize(corrupt(x, sigma, generator)).to(device)
        y_device = y.to(device)
        logits = model(x)
        pred = logits.argmax(1).cpu()
        loss_sum += F.cross_entropy(logits, y_device, reduction="sum").item()
        correct += (pred == y).sum().item()
        total += len(y)
        matrix += torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    return loss_sum / total, correct / total, matrix.numpy()


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(out, history, results, matrices, classes):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name in NAMES:
        rows = [r for r in history if r["model"] == name]
        for ax, metric in zip(axes, ("loss", "accuracy")):
            ax.plot([r["epoch"] for r in rows], [r[f"train_{metric}"] for r in rows],
                    label=f"{name} train", linestyle="--")
            ax.plot([r["epoch"] for r in rows], [r[f"val_{metric}"] for r in rows],
                    label=f"{name} val")
            ax.set(xlabel="Epoch", ylabel=metric.capitalize())
            ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for name in NAMES:
        rows = [r for r in results if r["model"] == name]
        ax.plot([r["sigma"] for r in rows], [100*r["accuracy"] for r in rows],
                marker="o", label=name)
    ax.set(xlabel="Gaussian noise sigma (pixel scale 0–1)", ylabel="Test accuracy (%)", ylim=(0, 100))
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "noise_robustness.png", dpi=150)
    plt.close(fig)
    for name, matrix in matrices.items():
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(10), classes, rotation=45, ha="right")
        ax.set_yticks(range(10), classes)
        ax.set(xlabel="Predicted", ylabel="True", title=f"{name}: clean test confusion matrix")
        for i in range(10):
            for j in range(10):
                ax.text(j, i, str(matrix[i,j]), ha="center", va="center",
                        color="white" if matrix[i,j] > matrix.max()/2 else "black", fontsize=7)
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(out / f"confusion_{name}.png", dpi=150)
        plt.close(fig)


def run(args):
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        raise ValueError("epochs and batch-size must be positive; workers cannot be negative")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    history, results, matrices = [], [], {}
    for name in NAMES:
        seed_all(args.seed)
        train_loader, val_loader, test_loader, classes = loaders(args, name == "cnn_aug")
        model = make_model(name).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        best_accuracy, best_state = -1.0, None
        for epoch in range(1, args.epochs + 1):
            tl, ta = train_epoch(model, train_loader, optimizer, device)
            vl, va, _ = evaluate(model, val_loader, device)
            history.append(dict(model=name, epoch=epoch, train_loss=tl,
                                train_accuracy=ta, val_loss=vl, val_accuracy=va))
            print(f"{name} {epoch}/{args.epochs} train={ta:.3f} val={va:.3f}", flush=True)
            # Choose checkpoint only by validation accuracy, never using test data.
            if va > best_accuracy:
                best_accuracy = va
                best_state = {k: v.detach().cpu().clone() for k,v in model.state_dict().items()}
        model.load_state_dict(best_state)
        torch.save(best_state, out / f"{name}.pt")
        # Evaluate the held-out test set after model selection.
        for sigma in SIGMAS:
            loss, accuracy, matrix = evaluate(model, test_loader, device, sigma, args.seed + 1000)
            results.append(dict(model=name, sigma=sigma, loss=loss, accuracy=accuracy))
            if sigma == 0:
                matrices[name] = matrix
    write_csv(out / "history.csv", history)
    write_csv(out / "test_metrics.csv", results)
    for name, matrix in matrices.items():
        np.savetxt(out / f"confusion_{name}.csv", matrix, delimiter=",", fmt="%d")
    config = vars(args) | {"device": str(device), "torch": torch.__version__,
                          "train_samples": len(train_loader.dataset),
                          "val_samples": len(val_loader.dataset),
                          "test_samples": len(test_loader.dataset)}
    (out / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    plot_results(out, history, results, matrices, classes)
    print(f"Saved results to {out.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--quick", action="store_true", help="Use a small fixed subset for a smoke run; not a final experiment")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
