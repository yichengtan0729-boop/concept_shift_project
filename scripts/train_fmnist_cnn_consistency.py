import os
import json
import argparse
import random
from typing import List, Dict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.metrics import accuracy_score


# ============================================================
# Utils
# ============================================================

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def parse_int_list(xs: List[str]) -> List[int]:
    return [int(x) for x in xs]


def parse_float_list(xs: List[str]) -> List[float]:
    return [float(x) for x in xs]


# ============================================================
# Shift definitions
# ============================================================

def remap_label(y: int, strength: float, num_classes: int = 10) -> int:
    if np.random.rand() < strength:
        return (y + 1) % num_classes
    return y


def apply_pixel_shift(x: torch.Tensor, strength: float) -> torch.Tensor:
    x = x.clone()
    s = min(max(strength, 0.0), 1.0)
    patch_val = 0.35 * s
    x[..., :8, :8] = torch.clamp(x[..., :8, :8] + patch_val, 0.0, 1.0)
    return x


def weak_aug_1(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    noise = torch.randn_like(x) * 0.03
    return torch.clamp(x + noise, 0.0, 1.0)


def weak_aug_2(x: torch.Tensor) -> torch.Tensor:
    x = x.clone()
    x = torch.roll(x, shifts=1, dims=-1)
    return x


# ============================================================
# Dataset wrappers
# ============================================================

class ShiftedVisionDataset(Dataset):
    def __init__(self, base_ds: Dataset, shift_type: str, shift_strength: float, split: str):
        self.base_ds = base_ds
        self.shift_type = shift_type
        self.shift_strength = shift_strength
        self.split = split

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        x, y = self.base_ds[idx]
        if self.split in ["test", "pseudo_val"]:
            if self.shift_type == "label_remap":
                y = remap_label(int(y), self.shift_strength, 10)
            elif self.shift_type == "pixel_patch":
                x = apply_pixel_shift(x, self.shift_strength)
            elif self.shift_type == "hybrid":
                x = apply_pixel_shift(x, self.shift_strength)
                y = remap_label(int(y), self.shift_strength, 10)
        return x, int(y)


class ConsistencyTrainWrapper(Dataset):
    def __init__(self, base_ds: Dataset):
        self.base_ds = base_ds

    def __len__(self):
        return len(self.base_ds)

    def __getitem__(self, idx: int):
        x, y = self.base_ds[idx]
        x1 = weak_aug_1(x)
        x2 = weak_aug_2(x)
        return x, x1, x2, int(y)


# ============================================================
# Model
# ============================================================

class SmallCNN(nn.Module):
    def __init__(self, num_classes=10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


# ============================================================
# Data helpers
# ============================================================

def build_dataset(name: str, data_root: str):
    tfm = transforms.ToTensor()
    if name == "fashion_mnist":
        train_ds = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=tfm)
        test_ds = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=tfm)
    elif name == "mnist":
        train_ds = datasets.MNIST(root=data_root, train=True, download=True, transform=tfm)
        test_ds = datasets.MNIST(root=data_root, train=False, download=True, transform=tfm)
    else:
        raise ValueError(f"Unsupported dataset: {name}")
    return train_ds, test_ds


def stratified_subset_indices(targets: List[int], n: int, seed: int, num_classes: int = 10):
    rng = np.random.RandomState(seed)
    targets = np.array(targets)
    per_class = n // num_classes
    remainder = n % num_classes
    idxs = []
    for c in range(num_classes):
        cands = np.where(targets == c)[0]
        rng.shuffle(cands)
        take = per_class + (1 if c < remainder else 0)
        idxs.extend(cands[:take].tolist())
    rng.shuffle(idxs)
    return idxs


def make_train_and_pseudoval_subsets(train_ds: Dataset, train_size: int, pseudoval_size: int, seed: int):
    all_targets = [int(y) for _, y in train_ds]
    train_idxs = stratified_subset_indices(all_targets, train_size, seed)

    remain_mask = np.ones(len(train_ds), dtype=bool)
    remain_mask[train_idxs] = False
    remain_idxs = np.where(remain_mask)[0]
    remain_targets = np.array(all_targets)[remain_idxs]

    rng = np.random.RandomState(seed + 123)
    pv_idxs = []
    per_class = pseudoval_size // 10
    remainder = pseudoval_size % 10
    for c in range(10):
        cands = remain_idxs[np.where(remain_targets == c)[0]]
        rng.shuffle(cands)
        take = per_class + (1 if c < remainder else 0)
        pv_idxs.extend(cands[:take].tolist())
    rng.shuffle(pv_idxs)
    return train_idxs, pv_idxs


# ============================================================
# Eval / train
# ============================================================

def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for batch in loader:
            if len(batch) == 4:
                x, _, _, y = batch
            else:
                x, y = batch
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            ys.extend(y.numpy().tolist())
            ps.extend(pred.tolist())
    return accuracy_score(ys, ps)


def train_one_setting(
    train_ds,
    test_ds,
    pseudo_val_ds,
    epochs,
    batch_size,
    lr,
    wd,
    device,
    selection,
    use_consistency,
    lambda_cons,
):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    pv_loader = DataLoader(pseudo_val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    model = SmallCNN().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    criterion = nn.CrossEntropyLoss()

    best_metric = -1.0
    best_state = None
    best_epoch = -1

    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            if use_consistency:
                x, x1, x2, y = batch
                x = x.to(device)
                x1 = x1.to(device)
                x2 = x2.to(device)
                y = y.to(device)

                logits = model(x)
                logits1 = model(x1)
                logits2 = model(x2)

                ce = criterion(logits, y)
                p1 = F.softmax(logits1, dim=1)
                p2 = F.softmax(logits2, dim=1)
                cons = F.mse_loss(p1, p2)
                loss = ce + lambda_cons * cons
            else:
                x, _, _, y = batch
                x = x.to(device)
                y = y.to(device)
                logits = model(x)
                loss = criterion(logits, y)

            opt.zero_grad()
            loss.backward()
            opt.step()

        if selection == "pseudo_shift":
            metric = evaluate(model, pv_loader, device)
        else:
            metric = evaluate(model, train_loader, device)

        if metric > best_metric:
            best_metric = metric
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch + 1

    model.load_state_dict(best_state)
    id_acc = evaluate(model, train_loader, device)
    shift_acc = evaluate(model, test_loader, device)

    return {
        "id_acc": float(id_acc),
        "shift_acc": float(shift_acc),
        "best_epoch": best_epoch,
    }


# ============================================================
# Plotting
# ============================================================

def plot_acc_vs_train_size(results: List[Dict], output_path: str, title: str):
    grouped = {}
    for row in results:
        key = row["shift_strength"]
        grouped.setdefault(key, []).append(row)

    plt.figure(figsize=(8, 5))
    for strength, rows in sorted(grouped.items(), key=lambda kv: kv[0]):
        rows = sorted(rows, key=lambda r: r["train_size"])
        xs = [r["train_size"] for r in rows]
        ys = [r["shift_acc"] for r in rows]
        plt.plot(xs, ys, marker="o", label=f"shift={strength:.2f}")
    plt.xlabel("Train size")
    plt.ylabel("Shifted accuracy")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def plot_acc_vs_shift(results: List[Dict], output_path: str, title: str):
    grouped = {}
    for row in results:
        key = row["train_size"]
        grouped.setdefault(key, []).append(row)

    plt.figure(figsize=(8, 5))
    for train_size, rows in sorted(grouped.items(), key=lambda kv: kv[0]):
        rows = sorted(rows, key=lambda r: r["shift_strength"])
        xs = [r["shift_strength"] for r in rows]
        ys = [r["shift_acc"] for r in rows]
        plt.plot(xs, ys, marker="o", label=f"n={train_size}")
    plt.xlabel("Shift strength")
    plt.ylabel("Shifted accuracy")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


# ============================================================
# Main
# ============================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="fashion_mnist", choices=["fashion_mnist", "mnist"])
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--train-sizes", nargs="+", default=["2000", "5000", "10000", "20000", "40000", "60000"])
    parser.add_argument("--shift-type", type=str, default="label_remap", choices=["label_remap", "pixel_patch", "hybrid"])
    parser.add_argument("--shift-strength", nargs="+", default=["0.0", "0.1", "0.2", "0.3", "0.4"])
    parser.add_argument("--pseudo-val-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", nargs="+", default=["1e-3", "3e-4"])
    parser.add_argument("--weight-decay", nargs="+", default=["0.0", "1e-4", "1e-3"])
    parser.add_argument("--selection", type=str, default="pseudo_shift", choices=["pseudo_shift", "train"])
    parser.add_argument("--lambda-cons", nargs="+", default=["0.0", "0.2", "0.5", "1.0"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output-dir", type=str, required=True)
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_dir)

    train_sizes = parse_int_list(args.train_sizes)
    shift_strengths = parse_float_list(args.shift_strength)
    lr_list = parse_float_list(args.lr)
    wd_list = parse_float_list(args.weight_decay)
    lambda_cons_list = parse_float_list(args.lambda_cons)

    train_base, test_base = build_dataset(args.dataset, args.data_root)
    all_results = []

    for train_size in train_sizes:
        train_idxs, pv_idxs = make_train_and_pseudoval_subsets(
            train_base, train_size=train_size, pseudoval_size=args.pseudo_val_size, seed=args.seed
        )
        train_clean = Subset(train_base, train_idxs)
        pv_clean = Subset(train_base, pv_idxs)
        train_wrapped = ConsistencyTrainWrapper(train_clean)

        for shift_strength in shift_strengths:
            test_shifted = ShiftedVisionDataset(test_base, args.shift_type, shift_strength, split="test")
            pv_shifted = ShiftedVisionDataset(pv_clean, args.shift_type, shift_strength, split="pseudo_val")

            best_out = None
            best_meta = None
            best_score = -1.0

            for lr in lr_list:
                for wd in wd_list:
                    for lambda_cons in lambda_cons_list:
                        out = train_one_setting(
                            train_ds=train_wrapped,
                            test_ds=test_shifted,
                            pseudo_val_ds=pv_shifted,
                            epochs=args.epochs,
                            batch_size=args.batch_size,
                            lr=lr,
                            wd=wd,
                            device=args.device,
                            selection=args.selection,
                            use_consistency=(lambda_cons > 0.0),
                            lambda_cons=lambda_cons,
                        )

                        model_select_score = out["shift_acc"] if args.selection == "pseudo_shift" else out["id_acc"]
                        if model_select_score > best_score:
                            best_score = model_select_score
                            best_out = out
                            best_meta = {
                                "best_lr": lr,
                                "best_wd": wd,
                                "best_lambda_cons": lambda_cons,
                            }

            row = {
                "dataset": args.dataset,
                "model": "cnn_consistency",
                "shift_type": args.shift_type,
                "shift_strength": float(shift_strength),
                "train_size": int(train_size),
                "selection": args.selection,
                "id_acc": best_out["id_acc"],
                "shift_acc": best_out["shift_acc"],
                "gap_id_minus_shift": float(best_out["id_acc"] - best_out["shift_acc"]),
                "best_epoch": best_out["best_epoch"],
                **best_meta,
            }
            all_results.append(row)
            print(json.dumps(row, ensure_ascii=False))

    with open(os.path.join(args.output_dir, "results.jsonl"), "w", encoding="utf-8") as f:
        for row in all_results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    title_prefix = f"{args.dataset} | cnn_consistency | {args.shift_type} | select={args.selection}"
    plot_acc_vs_train_size(
        all_results,
        os.path.join(args.output_dir, "curve_acc_vs_trainsize.png"),
        title=f"Shifted acc vs train size | {title_prefix}",
    )
    plot_acc_vs_shift(
        all_results,
        os.path.join(args.output_dir, "curve_acc_vs_shift.png"),
        title=f"Shifted acc vs shift strength | {title_prefix}",
    )

    summary = {
        "dataset": args.dataset,
        "model": "cnn_consistency",
        "shift_type": args.shift_type,
        "selection": args.selection,
        "best_shift_acc": max(r["shift_acc"] for r in all_results),
        "worst_shift_acc": min(r["shift_acc"] for r in all_results),
        "mean_shift_acc": float(np.mean([r["shift_acc"] for r in all_results])),
        "max_gap": max(r["gap_id_minus_shift"] for r in all_results),
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done. Saved to:", args.output_dir)


if __name__ == "__main__":
    main()
