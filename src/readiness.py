"""Read-only verification of required project artefacts; not a grading substitute."""
from pathlib import Path
import re
import pandas as pd
from .config import TARGETS

SENSITIVITY = {
    'hidden_layers': 5,
    'activation': 4,
    'learning_rate': 5,
    'batch_size': 5,
    'weight_decay': 5,
}
REQUIRED_TABLES = [
    'hyperparameter_search.csv', 'optimal_hyperparameters.json',
    'optimal_cv_metrics.csv', 'optimal_loss_history.csv',
    'optimal_cv_predictions.csv', 'optimal_convergence.csv',
    'polynomial_cv_metrics.csv', 'polynomial_tuning.csv',
    'sensitivity_summary.csv', 'sensitivity_target_summary.csv',
] + [f'sensitivity_{name}.csv' for name in SENSITIVITY]
REQUIRED_FIGURES = [
    'optimal_cv_losses.png', 'model_comparison.png', 'predicted_vs_actual.png',
] + [f'sensitivity_{name}.png' for name in SENSITIVITY]


def check_submission(root: Path, strict=True):
    """Print an actionable result. Raise only on hard deficiencies when strict=True."""
    root = Path(root)
    errors, warnings = [], []
    dataset = root / 'datasets' / 'dataset_cell_growth_7factor.csv'
    if not dataset.is_file():
        errors.append('Original dataset CSV is missing from datasets/')
    for file in REQUIRED_TABLES:
        path = root / 'tables' / file
        if not path.is_file() or path.stat().st_size == 0:
            errors.append('Missing/empty table: tables/' + file)
    for file in REQUIRED_FIGURES:
        path = root / 'figures' / file
        if not path.is_file() or path.stat().st_size == 0:
            errors.append('Missing/empty plot: figures/' + file)
    if (root/'tables'/'optimal_cv_metrics.csv').is_file():
        df = pd.read_csv(root/'tables'/'optimal_cv_metrics.csv')
        for target in TARGETS:
            part = df[df.target == target]
            if len(part) != 4 or part.fold.nunique() != 4:
                errors.append(f'Four-fold CV incomplete for {target}')
            if len(part) and (part[['rmse', 'nrmse']].isna().any().any()):
                errors.append(f'Missing RMSE / NRMSE metrics for {target}')
    if (root/'tables'/'optimal_convergence.csv').is_file():
        v = pd.read_csv(root/'tables'/'optimal_convergence.csv')
        if len(v) != 4:
            errors.append('Expected four training convergence records')
        elif not v.plateau_heuristic.all():
            warnings.append('At least one training fold lacks a late-loss plateau; examine the curves and increase epochs if needed')
    for name, n_variants in SENSITIVITY.items():
        path = root / 'tables' / f'sensitivity_{name}.csv'
        if not path.is_file():
            continue
        df = pd.read_csv(path)
        if df.variant_index.nunique() != n_variants or df.fold.nunique() != 3:
            errors.append(f'{name} study must have {n_variants} variants and 3 folds')
        if len(df) != n_variants * 3 * 3:
            errors.append(f'{name}: expected {n_variants*9} target × fold measurements, got {len(df)}')
        if not df.groupby('variant_index').is_optimal.any().any():
            errors.append(f'{name} sensitivity has no correctly marked optimal baseline')
    readme = root/'README.md'
    if not readme.is_file():
        errors.append('Missing README.md')
    else:
        md = readme.read_text(encoding='utf-8')
        for header in ('# Cell Culture Kinetics Predictor', '## Highlights', '## Environment',
                       '## Code Design', '## Analysis'):
            if header not in md:
                errors.append(f'Missing README heading: {header}')
        if '## Code Design' in md and '## Analysis' in md:
            code_design = md.split('## Code Design', 1)[1].split('## Analysis', 1)[0]
            analysis = md.split('## Analysis', 1)[1]
            cd_words, a_words = len(code_design.split()), len(analysis.split())
            if not 500 <= cd_words <= 1500:
                warnings.append(f'Code Design length {cd_words}, suggested 500–1500 words')
            if not 1000 <= a_words <= 3000:
                warnings.append(f'Analysis length {a_words}, suggested 1000–3000 words')
            for image in REQUIRED_FIGURES:
                if f'(figures/{image})' not in md:
                    warnings.append(f'Figure not embedded in README: {image}')
        if ('Not yet run on the original dataset.' in md or
                'This is a preparatory README' in md):
            errors.append('README has not been generated using actual experiment results')
        if 'SHA-256 checksum' not in md:
            warnings.append('README is missing the dataset provenance checksum')
    print('\nSUBMISSION READINESS CHECK')
    print('-' * 50)
    for item in errors:
        print('BLOCKER:', item)
    for item in warnings:
        print('REVIEW: ', item)
    if not errors and not warnings:
        print('PASS: required outputs are present and structural checks passed.')
    elif not errors:
        print('PASS WITH REVIEW NOTES: numerical and plotting checks still need human inspection.')
    else:
        print('NOT READY: missing or invalid outputs listed above.')
    if errors and strict:
        raise RuntimeError(f'Submission readiness failed: {len(errors)} blocker(s)')
    return not errors, errors, warnings
