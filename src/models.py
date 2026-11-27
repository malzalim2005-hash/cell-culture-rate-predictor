"""PyTorch multi-output fully connected neural network training."""
from dataclasses import dataclass
import random
import numpy as np
import torch
from torch import nn
from .data import transform_fold, metrics

ACTIVATIONS = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU,
               "leakyrelu": lambda: nn.LeakyReLU(negative_slope=0.01)}


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Single-threaded CPU is often faster/more repeatable for small tabular batches.
    torch.set_num_threads(1)


class RateNetwork(nn.Module):
    """Sequential 7 -> hidden layer widths -> 3 regression network."""
    def __init__(self, hidden_layers, activation, in_features=7, out_features=3):
        super().__init__()
        if activation not in ACTIVATIONS:
            raise ValueError(f"Unknown activation: {activation}")
        layers = []
        prev_width = in_features
        for width in hidden_layers:
            layers.extend([nn.Linear(prev_width, int(width)), ACTIVATIONS[activation]()])
            prev_width = int(width)
        layers.append(nn.Linear(prev_width, out_features))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


@dataclass
class FitResult:
    y_pred: np.ndarray
    history: list
    rmse: np.ndarray
    nrmse: np.ndarray
    converged: bool
    trained_epochs: int


def _plateau(history, *, window=30, relative_tolerance=0.01):
    """Heuristic check: average train loss changes by <1% over two late windows."""
    if len(history) < window * 2:
        return False
    earlier = np.mean([r["loss_train"] for r in history[-2*window:-window]])
    recent = np.mean([r["loss_train"] for r in history[-window:]])
    return bool(abs(earlier - recent) / max(earlier, 1e-12) < relative_tolerance)


def fit_evaluate(x_train, y_train, x_valid, y_valid, params, epochs, seed,
                 *, adaptive=False, max_epochs=None, increment=100):
    """Train on training fold only; evaluate original-unit held-out predictions."""
    set_seed(seed)
    fold = transform_fold(x_train, x_valid, y_train, y_valid)
    model = RateNetwork(tuple(params["hidden_layers"]), params["activation"])
    optimizer = torch.optim.AdamW(model.parameters(), lr=float(params["learning_rate"]),
                                   weight_decay=float(params["weight_decay"]))
    criterion = nn.MSELoss()
    xtr = torch.from_numpy(fold.x_train)
    ytr = torch.from_numpy(fold.y_train)
    xva = torch.from_numpy(fold.x_valid)
    yva = torch.from_numpy(fold.y_valid)
    batch_size = int(params["batch_size"])
    generator = torch.Generator().manual_seed(seed)
    history = []
    limit = (max_epochs or epochs) if adaptive else epochs
    for epoch in range(1, limit + 1):
        model.train()
        order = torch.randperm(len(xtr), generator=generator)
        for idx in order.split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(xtr[idx]), ytr[idx])
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            train_loss = float(criterion(model(xtr), ytr).item())
            valid_loss = float(criterion(model(xva), yva).item())
        history.append({"epoch": epoch, "loss_train": train_loss, "loss_valid": valid_loss})
        if adaptive and epoch >= epochs and (epoch - epochs) % increment == 0 and _plateau(history):
            break
    model.eval()
    with torch.no_grad():
        yhat_standard = model(xva).numpy()
    y_pred = fold.y_scaler.inverse_transform(yhat_standard)
    rmse, nrmse = metrics(y_valid, y_pred)
    return FitResult(y_pred=y_pred, history=history, rmse=rmse, nrmse=nrmse,
                     converged=_plateau(history), trained_epochs=len(history))
