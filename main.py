"""Single entry point for all experiments and report exports.

Full run:  python main.py
Quick QA:  python main.py --mode smoke
Replot:    python main.py --mode plots
"""
import argparse
from dataclasses import replace
from pathlib import Path
import pandas as pd
from src.config import Settings
from src.data import load_dataset
from src.experiments import pick_best, crossvalidate_optimal, sensitivity, polynomial_baseline
from src.plots import plot_losses, plot_sensitivity, plot_comparison, plot_prediction_scatter
from src.report import generate_readme

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description='Cell culture rate modeling pipeline')
    parser.add_argument('--mode', choices=['full', 'smoke', 'plots', 'validate'], default='full',
                        help='full = complete analysis; smoke = diagnostic; plots = remake figures; validate = readiness audit')
    parser.add_argument('--dataset', type=Path,
                        default=ROOT/'datasets'/'dataset_cell_growth_7factor.csv')
    args = parser.parse_args()
    if args.mode == 'validate':
        from src.readiness import check_submission
        check_submission(ROOT)
        return
    settings = Settings()
    tables = ROOT/'tables'
    figures = ROOT/'figures'
    if args.mode == 'smoke':
        settings = replace(settings, search_trials=2, search_epochs=8,
                           training_epochs=10, max_training_epochs=10,
                           optimal_folds=2, sensitivity_folds=2, polynomial_inner_folds=2)
        tables /= 'smoke'
        figures /= 'smoke'
    tables.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)
    if args.mode == 'plots':
        print('Rebuilding plots only from saved CSV tables...')
        histories = pd.read_csv(tables/'optimal_loss_history.csv').to_dict('records')
        sensitivity_rows = pd.concat(
            [pd.read_csv(tables/f'sensitivity_{name}.csv') for name in
             ('hidden_layers','activation','learning_rate','batch_size','weight_decay')]
        ).to_dict('records')
        nn_rows = pd.read_csv(tables/'optimal_cv_metrics.csv').to_dict('records')
        poly_rows = pd.read_csv(tables/'polynomial_cv_metrics.csv').to_dict('records')
        preds = pd.read_csv(tables/'optimal_cv_predictions.csv').to_dict('records')
        plot_losses(histories, figures, 4)
        plot_sensitivity(sensitivity_rows, figures)
        plot_comparison(nn_rows, poly_rows, figures)
        plot_prediction_scatter(preds, figures)
        return
    df, x, y = load_dataset(args.dataset)
    print(f'Validated {len(df):,} original observations, {x.shape[1]} features, {y.shape[1]} targets')
    print(f'Mode: {args.mode}; outputs in {tables} and {figures}')
    print('1/5 Hyperparameter search')
    best, search_rows = pick_best(x, y, tables, settings)
    print('Selected hyperparameters:', best)
    print('2/5 Final cross-validation')
    nn_rows, histories, preds, cv_info = crossvalidate_optimal(x, y, best, tables, settings)
    print('3/5 One-factor sensitivity studies')
    sensitivity_rows = sensitivity(x, y, best, tables, settings)
    print('4/5 Nested polynomial regression benchmark')
    poly_rows, poly_info = polynomial_baseline(x, y, tables, settings)
    print('5/5 Exporting tables and figures')
    plot_losses(histories, figures, settings.optimal_folds)
    plot_sensitivity(sensitivity_rows, figures)
    plot_comparison(nn_rows, poly_rows, figures)
    plot_prediction_scatter(preds, figures)
    if args.mode == 'full':
        for marker in (tables/'.gitkeep', figures/'.gitkeep', ROOT/'datasets'/'DOWNLOAD_DATASET.md'):
            if marker.exists():
                marker.unlink()
        generate_readme(ROOT/'README.md', dataset_path=args.dataset,
                        dataset_rows=len(df), best=best,
                        search_rows=search_rows, nn_rows=nn_rows, histories=histories,
                        cv_info=cv_info, sensitivity_rows=sensitivity_rows,
                        poly_rows=poly_rows, poly_selection=poly_info)
        from src.readiness import check_submission
        check_submission(ROOT, strict=False)
    print('Completed.', 'README updated with measured results.' if args.mode == 'full'
          else 'Diagnostic output only; not for submission.')


if __name__ == '__main__':
    main()
