# train_mlp.py

import os
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from metrics_utils import masked_mae_torch, compute_metrics_np


class TabularDataset(Dataset):
    def __init__(self, X, Y):
        self.X = torch.from_numpy(X).float()
        self.Y = torch.from_numpy(Y).float()

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=(128, 64), output_dim=1):
        super().__init__()

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(0.2)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x).squeeze(-1)


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = 0.0

    for X, Y in loader:
        X = X.to(device)
        Y = Y.to(device)

        pred = model(X)
        loss = masked_mae_torch(pred, Y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


def evaluate(model, loader, device):
    model.eval()
    preds = []
    trues = []

    with torch.no_grad():
        for X, Y in loader:
            X = X.to(device)
            pred = model(X).cpu().numpy()
            preds.append(pred)
            trues.append(Y.numpy())

    preds = np.concatenate(preds, axis=0)
    trues = np.concatenate(trues, axis=0)
    metrics = compute_metrics_np(trues, preds)
    return metrics, preds


def train_mlp(data_dir, mode, output_dir, device):
    print(f"\n[INFO] Mode: {mode}")

    train_data = np.load(os.path.join(data_dir, f"train_{mode}.npz"))
    val_data = np.load(os.path.join(data_dir, f"val_{mode}.npz"))
    test_data = np.load(os.path.join(data_dir, f"test_{mode}.npz"))

    X_train, Y_train = train_data["X"], train_data["Y"]
    X_val, Y_val = val_data["X"], val_data["Y"]
    X_test, Y_test = test_data["X"], test_data["Y"]

    print(f"[INFO] Train: X={X_train.shape}, Y={Y_train.shape}")
    print(f"[INFO] Val:   X={X_val.shape}, Y={Y_val.shape}")
    print(f"[INFO] Test:  X={X_test.shape}, Y={Y_test.shape}")

    train_loader = DataLoader(
        TabularDataset(X_train, Y_train), batch_size=256, shuffle=True
    )
    val_loader = DataLoader(
        TabularDataset(X_val, Y_val), batch_size=512, shuffle=False
    )
    test_loader = DataLoader(
        TabularDataset(X_test, Y_test), batch_size=512, shuffle=False
    )

    input_dim = X_train.shape[1]
    model = MLP(input_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_mae = float("inf")
    patience = 20
    patience_counter = 0

    os.makedirs(output_dir, exist_ok=True)
    best_model_path = os.path.join(output_dir, f"mlp_best_{mode}.pt")

    for epoch in range(100):
        train_loss = train_one_epoch(model, train_loader, optimizer, device)
        val_metrics, _ = evaluate(model, val_loader, device)
        val_mae = val_metrics["MAE"]

        print(
            f"Epoch {epoch:03d} | Train Loss: {train_loss:.4f} | "
            f"Val MAE: {val_mae:.4f}"
        )

        if val_mae < best_val_mae:
            best_val_mae = val_mae
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            patience_counter += 1

        if patience_counter >= patience:
            print("[INFO] Early stopping triggered")
            break

    model.load_state_dict(torch.load(best_model_path, map_location=device))

    val_metrics, Y_val_pred = evaluate(model, val_loader, device)
    test_metrics, Y_test_pred = evaluate(model, test_loader, device)

    print("\n[RESULT] Validation Metrics:")
    print(val_metrics)

    print("\n[RESULT] Test Metrics:")
    print(test_metrics)

    np.savez_compressed(
        os.path.join(output_dir, f"mlp_pred_{mode}.npz"),
        Y_val=Y_val,
        Y_val_pred=Y_val_pred,
        Y_test=Y_test,
        Y_test_pred=Y_test_pred,
    )

    with open(os.path.join(output_dir, f"mlp_metrics_{mode}.txt"), "w") as f:
        f.write("Validation:\n")
        f.write(str(val_metrics) + "\n\n")
        f.write("Test:\n")
        f.write(str(test_metrics) + "\n")

    print(f"\n[INFO] Results saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument(
        "--mode", type=str, default="full", choices=["full", "gps", "etc"]
    )
    parser.add_argument("--output_dir", type=str, default="results_mlp")
    parser.add_argument("--device", type=str, default="cuda")

    args = parser.parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    train_mlp(
        data_dir=args.data_dir,
        mode=args.mode,
        output_dir=args.output_dir,
        device=device,
    )
