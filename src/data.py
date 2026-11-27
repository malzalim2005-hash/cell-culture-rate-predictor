"""Input validation, leak-free preprocessing, and interpretable error metrics."""
from dataclasses import dataclass
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.error import URLError
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from .config import FEATURES, TARGETS, DATASET_URL


@dataclass
class FoldData:
    x_train: np.ndarray
    y_train: np.ndarray
    x_valid: np.ndarray
    y_valid: np.ndarray
    y_scaler: StandardScaler


def load_dataset(path: Path):
    path = Path(path)
    if not path.is_file() and path.name == "dataset_cell_growth_7factor.csv":
        # Convenience only: shipped repositories should include the official CSV.
        # The evaluator may have no internet connection.
        raw_url = DATASET_URL.replace("github.com/", "raw.githubusercontent.com/")\
            .replace("/blob/", "/")
        print(f"Dataset missing; attempting download from {raw_url}")
        try:
            request = Request(raw_url, headers={"User-Agent": "cell-culture-rate-predictor"})
            with urlopen(request, timeout=25) as response:
                content = response.read()
            if len(content) < 100 or b"Specific Growth Rate" not in content[:2048]:
                raise ValueError("Download did not look like the expected dataset CSV")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
            print(f"Downloaded {len(content):,} bytes of original data")
        except (OSError, URLError, ValueError) as exc:
            raise FileNotFoundError(
                f"Missing original dataset: {path}\n"
                f"Automatic download failed: {exc}\n"
                f"Download the CSV from {DATASET_URL} and save it under datasets/."
            ) from exc
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    df = pd.read_csv(path)
    df.columns = [str(name).strip() for name in df.columns]
    missing = sorted(set(FEATURES + TARGETS) - set(df.columns))
    if missing:
        raise ValueError(f"Unexpected dataset columns; missing: {missing}\nFound: {list(df.columns)}")
    df = df.loc[:, FEATURES + TARGETS].copy()
    for name in df.columns:
        df[name] = pd.to_numeric(df[name], errors="raise")
    df = df.replace([np.inf, -np.inf], np.nan)
    if df[list(TARGETS)].isna().any().any():
        raise ValueError("Missing/nonfinite target values: do not fabricate ground truth.")
    if df[list(FEATURES)].isna().all().any():
        raise ValueError("At least one input feature is entirely missing.")
    if len(df) < 20:
        raise ValueError("Too few examples for the requested 3-fold and 4-fold validations.")
    x = df.loc[:, FEATURES].to_numpy(dtype=np.float64)
    y = df.loc[:, TARGETS].to_numpy(dtype=np.float64)
    return df, x, y


def transform_fold(x_train, x_valid, y_train, y_valid):
    """Fit all imputers/scalers exclusively on training rows to prevent leakage."""
    imputer = SimpleImputer(strategy="median")
    x_train = imputer.fit_transform(x_train)
    x_valid = imputer.transform(x_valid)
    x_scaler = StandardScaler()
    y_scaler = StandardScaler()
    return FoldData(
        x_train=x_scaler.fit_transform(x_train).astype(np.float32),
        y_train=y_scaler.fit_transform(y_train).astype(np.float32),
        x_valid=x_scaler.transform(x_valid).astype(np.float32),
        y_valid=y_scaler.transform(y_valid).astype(np.float32),
        y_scaler=y_scaler,
    )


def metrics(y_true, y_pred):
    """RMSE per target; NRMSE=RMSE/(P75-P25) of held-out true targets (Unit 6)."""
    truth = np.asarray(y_true, dtype=np.float64)
    pred = np.asarray(y_pred, dtype=np.float64)
    if truth.ndim != 2 or truth.shape != pred.shape or truth.shape[1] != len(TARGETS):
        raise ValueError("Expect matching (n_samples, 3) arrays")
    rmse = np.sqrt(np.mean((truth - pred) ** 2, axis=0))
    iqr = np.percentile(truth, 75, axis=0) - np.percentile(truth, 25, axis=0)
    if np.any(iqr <= 1e-12):
        raise ValueError("A held-out target has zero IQR; NRMSE cannot be computed.")
    nrmse = rmse / iqr
    return rmse, nrmse


def metric_rows(y_true, y_pred, **extra):
    rmse, nrmse = metrics(y_true, y_pred)
    return [dict(extra, target=name, rmse=float(a), nrmse=float(b))
            for name, a, b in zip(TARGETS, rmse, nrmse)]
