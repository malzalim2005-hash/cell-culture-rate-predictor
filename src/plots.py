"""Create evidence plots from saved tables, without rerunning model training."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .config import TARGETS


def plot_losses(history_rows, figures, cv_folds):
    df = pd.DataFrame(history_rows)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharey=False)
    for fold, ax in enumerate(axes.flat, 1):
        v = df[df.fold == fold]
        if v.empty:
            ax.axis('off'); continue
        ax.plot(v.epoch, v.loss_train, label='Training loss', lw=1.8)
        ax.plot(v.epoch, v.loss_valid, label='Validation loss', lw=1.8)
        ax.set(title=f'Fold {fold} — {len(v)} epochs', xlabel='Epoch', ylabel='Standardized MSE')
        ax.legend(fontsize=9)
        ax.grid(alpha=0.25)
    fig.suptitle('Optimal neural network: 4-fold training histories', fontsize=14)
    fig.tight_layout()
    fig.savefig(figures / 'optimal_cv_losses.png', dpi=180)
    plt.close(fig)


def plot_sensitivity(all_rows, figures):
    df = pd.DataFrame(all_rows)
    if df.empty: return
    for name, sub in df.groupby('hyperparameter', sort=False):
        fold_mean = (sub.groupby(['variant_index', 'value', 'fold'], as_index=False)
                     .agg(nrmse=('nrmse', 'mean')))
        summary = (fold_mean.groupby(['variant_index', 'value'], sort=True, as_index=False)
                   .agg(mean_nrmse=('nrmse', 'mean'), std_nrmse=('nrmse', 'std')))
        fig, ax = plt.subplots(figsize=(8.5, 4.6))
        x = np.arange(len(summary))
        ax.errorbar(x, summary.mean_nrmse, yerr=summary.std_nrmse,
                    capsize=4, marker='o', lw=1.6)
        ax.set_xticks(x, summary.value, rotation=20, ha='right')
        ax.set(xlabel=name.replace('_', ' ').title(), ylabel='Mean NRMSE across targets (IQR-normalized)',
               title=f'Sensitivity to {name.replace("_", " ")} (3-fold CV)')
        ax.grid(alpha=0.25, axis='y')
        fig.tight_layout()
        fig.savefig(figures / f'sensitivity_{name}.png', dpi=180)
        plt.close(fig)


def plot_comparison(nn_rows, poly_rows, figures):
    combined = pd.DataFrame(nn_rows + poly_rows)
    summary = combined.groupby(['model', 'target'], as_index=False).agg(nrmse=('nrmse', 'mean'), sd=('nrmse', 'std'))
    fig, ax = plt.subplots(figsize=(10, 4.8))
    targets = list(TARGETS)
    x = np.arange(len(targets))
    width = 0.36
    for k, name in enumerate(['neural_network', 'polynomial_regression']):
        rows = summary[summary.model == name].set_index('target').reindex(targets)
        ax.bar(x + (k - 0.5)*width, rows.nrmse, width, yerr=rows.sd, capsize=3,
               label=name.replace('_', ' ').title())
    ax.set_xticks(x, ['Growth rate', 'Death rate', 'Production rate'])
    ax.set(ylabel='NRMSE = RMSE / held-out IQR', title='4-fold held-out performance: FCNN vs polynomial regression')
    ax.legend()
    ax.grid(alpha=0.2, axis='y')
    fig.tight_layout()
    fig.savefig(figures / 'model_comparison.png', dpi=180)
    plt.close(fig)


def plot_prediction_scatter(prediction_rows, figures):
    df = pd.DataFrame(prediction_rows)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    for target, ax in zip(TARGETS, axes):
        v = df[df.target == target]
        ax.scatter(v.actual, v.predicted, s=10, alpha=0.5)
        bounds = [min(v.actual.min(), v.predicted.min()), max(v.actual.max(), v.predicted.max())]
        ax.plot(bounds, bounds, color='black', linestyle='--', lw=1)
        ax.set(title=target.split(' [')[0], xlabel='Measured', ylabel='Predicted')
        ax.grid(alpha=0.15)
    fig.suptitle('Out-of-fold predictions — optimized FCNN')
    fig.tight_layout()
    fig.savefig(figures / 'predicted_vs_actual.png', dpi=180)
    plt.close(fig)
