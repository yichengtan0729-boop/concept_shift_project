import os
import json
import math
import argparse
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import datasets, transforms

from sklearn.linear_model import LogisticRegression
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


def flatten_uint8_image(x: torch.Tensor) -> np.ndarray:
    # x: [1, 28, 28] or [28, 28]
    if x.ndim == 3:
        x = x.view(-1)
    else:
        x = x.reshape(-1)
    return x.cpu().numpy().astype(np.float32)


# ============================================================
# Shift definitions
# ============================================================

def remap_label(y: int, strength: float, num_classes: int = 10) -> int:
    """
    Label-remap concept shift:
    with probability=strength, map y -> (y+1) mod K.
    This changes the test-time concept while keeping the input domain intact.
    """
    if np.random.rand() < strength:
        return (y + 1) % num_classes
    return y


def apply_pixel_shift(x: torch.Tensor, strength: float) -> torch.Tensor:
    """
    A mild feature perturbation that leaves the task recognizable but shifts emphasis.
    Adds a top-left patch brightening. Used only if desired.
    """
    x = x.clone()
    s = min(max(strength, 0.0), 1.0)
    patch_val = 0.35 * s
    x[..., :8, :8] = torch.clamp(x[..., :8, :8] + patch_val, 0.0, 1.0)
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

        # Only shift test / pseudo-val concept. Train remains original concept.
        if self.split in ["test", "pseudo_val"]:
            if self.shift_type == "label_remap":
                y = remap_label(int(y), self.shift_strength, 10)
            elif self.shift_type == "pixel_patch":
                x = apply_pixel_shift(x, self.shift_strength)
            elif self.shift_type == "hybrid":
                x = apply_pixel_shift(x, self.shift_strength)
                y = remap_label(int(y), self.shift_strength, 10)
        return x, int(y)


# ============================================================
# Models
# ============================================================

class MLP(nn.Module):
    def __init__(self, in_dim=784, hidden=256, num_classes=10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x):
        x = x.view(x.size(0), -1)
        return self.net(x)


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
    if name == "mnist":
        train_ds = datasets.MNIST(root=data_root, train=True, download=True, transform=tfm)
        test_ds = datasets.MNIST(root=data_root, train=False, download=True, transform=tfm)
    elif name == "fashion_mnist":
        train_ds = datasets.FashionMNIST(root=data_root, train=True, download=True, transform=tfm)
        test_ds = datasets.FashionMNIST(root=data_root, train=False, download=True, transform=tfm)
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
    # Use disjoint subsets from train split.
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


def extract_xy_numpy(ds: Dataset):
    xs, ys = [], []
    for x, y in ds:
        xs.append(flatten_uint8_image(x))
        ys.append(int(y))
    x = np.stack(xs, axis=0)
    y = np.array(ys, dtype=np.int64)
    return x, y


# ============================================================
# Logistic baseline
# ============================================================

def run_logistic(
    train_ds: Dataset,
    test_ds: Dataset,
    pseudo_val_ds: Dataset,
    c_list: List[float],
    use_pseudoshift_selection: bool,
):
    x_train, y_train = extract_xy_numpy(train_ds)
    x_test, y_test = extract_xy_numpy(test_ds)
    x_pv, y_pv = extract_xy_numpy(pseudo_val_ds)

    best_model = None
    best_metric = -1.0
    best_c = None

    for c in c_list:
        clf = LogisticRegression(
            C=c,
            max_iter=1000,            solver="lbfgs",
            n_jobs=None,
        )
        clf.fit(x_train, y_train)

        if use_pseudoshift_selection:
            pred = clf.predict(x_pv)
            metric = accuracy_score(y_pv, pred)
        else:
            pred = clf.predict(x_train)
            metric = accuracy_score(y_train, pred)

        if metric > best_metric:
            best_metric = metric
            best_model = clf
            best_c = c

    test_pred = best_model.predict(x_test)
    test_acc = accuracy_score(y_test, test_pred)

    id_pred = best_model.predict(x_train)
    id_acc = accuracy_score(y_train, id_pred)

    return {
        "model": best_model,
        "best_c": best_c,
        "id_acc": float(id_acc),
        "shift_acc": float(test_acc),
    }


# ============================================================
# Torch training
# ============================================================

def evaluate_torch(model, loader, device):
    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x)
            pred = logits.argmax(dim=1).cpu().numpy()
            ys.extend(y.numpy().tolist())
            ps.extend(pred.tolist())
    return accuracy_score(ys, ps)


def build_torch_model(name: str):
    if name == "mlp":
        return MLP()
    if name == "cnn":
        return SmallCNN()
    raise ValueError(f"Unsupported torch model: {name}")


def run_torch_model(
    model_name: str,
    train_ds: Dataset,
    test_ds: Dataset,
    pseudo_val_ds: Dataset,
    lr_list: List[float],
    wd_list: List[float],
    epochs: int,
    batch_size: int,
    device: str,
    use_pseudoshift_selection: bool,
):
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    pv_loader = DataLoader(pseudo_val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    best_state = None
    best_metric = -1.0
    best_cfg = None

    for lr in lr_list:
        for wd in wd_list:
            model = build_torch_model(model_name).to(device)
            opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
            criterion = nn.CrossEntropyLoss()

            local_best_metric = -1.0
            local_best_state = None

            for _ in range(epochs):
                model.train()
                for x, y in train_loader:
                    x = x.to(device)
                    y = y.to(device)
                    logits = model(x)
                    loss = criterion(logits, y)
                    opt.zero_grad()
                    loss.backward()
                    opt.step()

                if use_pseudoshift_selection:
                    metric = evaluate_torch(model, pv_loader, device)
                else:
                    metric = evaluate_torch(model, train_loader, device)

                if metric > local_best_metric:
                    local_best_metric = metric
                    local_best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if local_best_metric > best_metric:
                best_metric = local_best_metric
                best_state = local_best_state
                best_cfg = (lr, wd)

    best_model = build_torch_model(model_name).to(device)
    best_model.load_state_dict(best_state)

    id_acc = evaluate_torch(best_model, train_loader, device)
    shift_acc = evaluate_torch(best_model, test_loader, device)

    return {
        "model": best_model,
        "best_lr": best_cfg[0],
        "best_wd": best_cfg[1],
        "id_acc": float(id_acc),
        "shift_acc": float(shift_acc),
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
    parser.add_argument("--dataset", type=str, default="mnist", choices=["mnist", "fashion_mnist"])
    parser.add_argument("--data-root", type=str, default="data")
    parser.add_argument("--model", type=str, default="logistic", choices=["logistic", "mlp", "cnn"])
    parser.add_argument("--train-sizes", nargs="+", default=["500", "1000", "2000", "5000", "10000", "20000", "40000", "60000"])
    parser.add_argument("--shift-type", type=str, default="label_remap", choices=["label_remap", "pixel_patch", "hybrid"])
    parser.add_argument("--shift-strength", nargs="+", default=["0.0", "0.1", "0.2", "0.3", "0.4", "0.5"])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--pseudo-val-size", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", nargs="+", default=["1e-3", "3e-4"])
    parser.add_argument("--weight-decay", nargs="+", default=["0.0", "1e-4", "1e-3"])
    parser.add_argument("--c-list", nargs="+", default=["0.01", "0.1", "1.0", "10.0"])
    parser.add_argument("--selection", type=str, default="pseudo_shift", choices=["pseudo_shift", "train"])
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    set_seed(args.seed)
    ensure_dir(args.output_dir)

    train_sizes = parse_int_list(args.train_sizes)
    shift_strengths = parse_float_list(args.shift_strength)
    lr_list = parse_float_list(args.lr)
    wd_list = parse_float_list(args.weight_decay)
    c_list = parse_float_list(args.c_list)
    use_pseudoshift_selection = args.selection == "pseudo_shift"

    train_base, test_base = build_dataset(args.dataset, args.data_root)

    all_results = []

    for train_size in train_sizes:
        train_idxs, pv_idxs = make_train_and_pseudoval_subsets(
            train_base, train_size=train_size, pseudoval_size=args.pseudo_val_size, seed=args.seed
        )

        train_clean = Subset(train_base, train_idxs)
        pv_clean = Subset(train_base, pv_idxs)

        for shift_strength in shift_strengths:
            test_shifted = ShiftedVisionDataset(test_base, args.shift_type, shift_strength, split="test")
            pv_shifted = ShiftedVisionDataset(pv_clean, args.shift_type, shift_strength, split="pseudo_val")

            if args.model == "logistic":
                out = run_logistic(
                    train_ds=train_clean,
                    test_ds=test_shifted,
                    pseudo_val_ds=pv_shifted,
                    c_list=c_list,
                    use_pseudoshift_selection=use_pseudoshift_selection,
                )
            else:
                out = run_torch_model(
                    model_name=args.model,
                    train_ds=train_clean,
                    test_ds=test_shifted,
                    pseudo_val_ds=pv_shifted,
                    lr_list=lr_list,
                    wd_list=wd_list,
                    epochs=args.epochs,
                    batch_size=args.batch_size,
                    device=args.device,
                    use_pseudoshift_selection=use_pseudoshift_selection,
                )

            row = {
                "dataset": args.dataset,
                "model": args.model,
                "shift_type": args.shift_type,
                "shift_strength": float(shift_strength),
                "train_size": int(train_size),
                "selection": args.selection,
                "id_acc": out["id_acc"],
                "shift_acc": out["shift_acc"],
                "gap_id_minus_shift": float(out["id_acc"] - out["shift_acc"]),
            }
            if args.model == "logistic":
                row["best_c"] = out["best_c"]
            else:
                row["best_lr"] = out["best_lr"]
                row["best_wd"] = out["best_wd"]

            all_results.append(row)
            print(json.dumps(row, ensure_ascii=False))

    results_path = os.path.join(args.output_dir, "results.jsonl")
    with open(results_path, "w", encoding="utf-8") as f:
        for row in all_results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    title_prefix = f"{args.dataset} | {args.model} | {args.shift_type} | select={args.selection}"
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

    # Summary stats
    grouped_by_shift = {}
    for row in all_results:
        grouped_by_shift.setdefault(row["shift_strength"], []).append(row)

    summary = {
        "dataset": args.dataset,
        "model": args.model,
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
