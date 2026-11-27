"""Generate the portfolio README using results actually computed on the dataset."""
import platform
import hashlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import torch, sklearn, matplotlib
from .config import FEATURES, TARGETS, SEARCH_SPACE, DATASET_URL


def env_section():
    import numpy, pandas
    return '\n'.join(f'- {x}' for x in [
        f'Python {platform.python_version()}',
        f'Matplotlib {matplotlib.__version__}',
        f'NumPy {numpy.__version__}',
        f'Pandas {pandas.__version__}',
        f'PyTorch {torch.__version__}',
        f'scikit-learn {sklearn.__version__}',
    ])


def summarize(rows):
    df = pd.DataFrame(rows)
    summary = df.groupby('target', sort=False).agg(
        rmse_mean=('rmse','mean'), rmse_sd=('rmse','std'),
        nrmse_mean=('nrmse','mean'), nrmse_sd=('nrmse','std')
    ).reset_index()
    return summary


def table_metrics(summary):
    result = ['| Target | RMSE (mean ± SD) | NRMSE (mean ± SD) |',
              '|---|---:|---:|']
    for r in summary.itertuples():
        result.append(f'| {r.target} | {r.rmse_mean:.5g} ± {r.rmse_sd:.3g} | '
                      f'{r.nrmse_mean:.4f} ± {r.nrmse_sd:.4f} |')
    return '\n'.join(result)


def analyze_sensitivity(all_rows, best):
    df = pd.DataFrame(all_rows)
    lines = []
    for name in ['hidden_layers','activation','learning_rate','batch_size','weight_decay']:
        subgroup = df[df.hyperparameter == name]
        fold_mean = (subgroup.groupby(['variant_index','value','fold'], as_index=False)
                     .agg(nrmse=('nrmse', 'mean')))
        agg = (fold_mean.groupby(['variant_index','value'], as_index=False)
               .agg(mean=('nrmse','mean'), sd=('nrmse','std'))
               .sort_values('variant_index'))
        best_row = agg.loc[agg['mean'].idxmin()]
        baseline = agg[agg['value'] == str(best[name])]
        # The string representation for a tuple differs between loaded list and tuple.
        if baseline.empty:
            baseline = agg.iloc[[2 if name != 'activation' else min(2, len(agg)-1)]]
        lines.append(f'### {name.replace("_"," ").title()}\n\n'
                     f'For this controlled comparison, all other network parameters remained fixed to the '
                     f'original optimal configuration, and the analysis used 3-fold CV. '
                     f'The observed mean NRMSE across the alternatives ranged from **{agg["mean"].min():.4f}** to **{agg["mean"].max():.4f}**, a spread of **{(agg["mean"].max()-agg["mean"].min()):.4f}**. The lowest observed mean NRMSE was **{best_row["mean"]:.4f}** at '
                     f'`{best_row["value"]}`. This is a local comparison rather than a new '
                     f'joint re-optimization: changing one parameter at a time does not reveal '
                     f'interactions between parameters. Results include variation across folds, '
                     f'which should be considered before claiming that a small performance difference is meaningful.\n\n'
                     f'![{name} sensitivity](figures/sensitivity_{name}.png)\n')
    return '\n'.join(lines)


def generate_readme(path, *, dataset_path, dataset_rows, best, search_rows, nn_rows,
                    histories, cv_info, sensitivity_rows, poly_rows, poly_selection):
    nn_summary = summarize(nn_rows)
    poly_summary = summarize(poly_rows)
    ndf = pd.DataFrame(nn_rows)
    pdf = pd.DataFrame(poly_rows)
    n_avg = ndf.nrmse.mean()
    p_avg = pdf.nrmse.mean()
    direction = ('lower' if n_avg < p_avg else 'higher')
    best_names = ', '.join(f'`{key}={best[key]}`' for key in
                           ('hidden_layers','activation','learning_rate','batch_size','weight_decay'))
    search_df = pd.DataFrame(search_rows)
    info = pd.DataFrame(cv_info)
    polyinfo = pd.DataFrame(poly_selection)
    folds_plateau = int(info.plateau_heuristic.sum())
    dataset_sha256 = hashlib.sha256(Path(dataset_path).read_bytes()).hexdigest()
    code_design = '''## Code Design

### Entry point and experiment settings

The experiment is started by running `python main.py` from the repository root. The main script is intentionally small: it checks paths, loads the input CSV, selects an experiment mode, starts the analysis stages in order, produces evidence files, and finally writes a portfolio README using the calculated results. This gives the evaluator one entry point and keeps implementation details separated into modules under `src/`. The `config.py` module holds the exact input and output column names, random seed, network search space, cross-validation sizes, and epoch budgets. Keeping these values in one location reduces accidental differences between experiments and makes the search policy reviewable. `--mode smoke` is a deliberately reduced diagnostic run, with its own output folders, and is not suitable as a final analysis.

### Data loading and validation

The `data.py` module reads the supplied cell-culture CSV and checks for the seven expected predictors and three rate targets. All ten columns must be numeric. Infinite values are treated as missing, and the program rejects data with missing target values rather than inventing labels. A feature column containing no usable values also produces an explicit error. The predictors are extracted into a matrix with seven columns, while targets become a matrix with three columns. These arrays are later sliced using fold indices so each observation can contribute to a held-out evaluation without accidentally entering the training stage for that fold. The source data are not modified or replaced with synthetic observations.

### Preprocessing inside each fold

Each network training call fits a median imputer, an input StandardScaler, and an output StandardScaler on the training partition only. The imputer provides a conservative response to any missing inputs. Standardizing the seven predictors prevents variables such as viable cell density from overwhelming smaller-scale measurements such as pH. Standardizing the three targets gives the optimization objective a comparable scale for growth, death, and protein production rates. The model is trained to minimize mean squared error on these scaled targets. At prediction time, the output transformation is inverted so that predictions and RMSE are reported in the original biochemical units. Validation observations are never included when fitting any preprocessing step, avoiding a common source of overly optimistic test scores.

### Neural network architecture and optimization

The `models.py` module defines `RateNetwork`, a fully connected feed-forward network with an input width of seven and an output width of three. Each configurable hidden layer contains a linear transformation and the chosen activation function. The output layer is linear because these are continuous regression targets rather than classification probabilities. Training uses PyTorch, mini-batch gradient updates, mean squared error, and the AdamW optimizer. AdamW uses a learning rate that controls update size and a weight decay term that penalizes unnecessarily large weights. The code implements sigmoid, hyperbolic tangent, ReLU, and leaky ReLU options without requiring a different network class for each case.

### Search for an initial preferred configuration

The `experiments.py` module draws a fixed-seed sample of candidate hyperparameter combinations using `ParameterSampler`. Each candidate is fitted on the same 80/20 holdout split and ranked by the average NRMSE across the three outputs. The fixed seed makes the sampled combinations repeatable. A deliberately limited search budget allows broad coverage without evaluating the entire Cartesian grid. All trial-level scores and elapsed times are exported to `tables/hyperparameter_search.csv`; the selected settings are also saved as JSON. The search validation scores are useful for choosing a candidate but are not presented as unbiased final model-performance estimates because the same split was inspected repeatedly. Because the preferred network is selected using examples that also appear in the later four-fold evaluation, its final cross-validation scores may still be mildly optimistic; a fully nested neural-network tuning scheme would require more computation.

### Four-fold final model assessment

The optimized neural network is tested using shuffled, reproducible four-fold cross-validation. At each iteration, three folds supply the training observations and the fourth serves as previously unseen validation data. The code fits fresh imputers, scalers, network weights, and optimizer state independently in each fold. For the final selected network only, training may be extended in fixed blocks until its late training-loss change falls below a documented one-percent heuristic or the maximum epoch limit is reached. This heuristic does not prove theoretical convergence; it is a check for a late plateau and is reported individually for each fold. The code exports individual predictions, per-output RMSE/NRMSE, and training/validation loss after each epoch. A two-by-two training-history plot makes the fold-specific patterns and final epoch counts visible.

### One-factor sensitivity analyses

Starting from the selected network, the program performs five controlled analyses: hidden-layer width, activation, learning rate, batch size, and weight decay. Exactly one setting changes while the other four remain at the selected values. Hidden widths are evaluated at one-quarter, one-half, one, twice, and four times the selected widths, giving two less complex and two more complex models. Learning rates and batch sizes follow symmetric multiplicative comparisons; weight decay uses a logarithmic comparison, including a special set of positive values when the optimum is zero. Four activation types are compared directly. Each alternative is independently trained and scored by three-fold CV. Results are exported to separate CSV files and displayed in figures with fold-to-fold error bars.

### Polynomial benchmark and output management

The baseline uses scikit-learn to compare ridge-regularized polynomial models of degree one, two, and three. Within each outer four-fold training split, a separate three-fold grid search chooses polynomial degree and regularization strength. The outer held-out fold is then predicted using the trained preferred polynomial model. This nested approach keeps the benchmark's model selection separate from its evaluation. All preprocessing, including target scaling, takes place inside the training pipeline. `plots.py` reads the saved experiment records to produce PNG visualizations; `report.py` inserts actual measured results into the README. The outputs are therefore reproducible from the exported tables without rerunning every expensive neural network fit, and the original CSV remains unchanged.
'''
    intro = f'''# Cell Culture Kinetics Predictor

This repository develops a fully connected neural network for predicting three important cell-culture kinetic rates from seven bioprocess measurements. Its inputs are temperature, pH, nutrient and waste-metabolite concentrations, and viable cell density. Its outputs are specific growth, death, and recombinant protein-production rates. The project investigates how architectural choices, activation functions, learning rate, mini-batch size, and weight decay affect predictive error. Four-fold validation assesses the final network, and a separate polynomial regression model provides an interpretable benchmark. The resulting Python workflow exports numerical results, training histories, and comparison charts suitable for reviewing model behaviour and practical tradeoffs.

## Highlights

- Designed a seven-input, three-output PyTorch feed-forward neural network.
- Optimized network hyperparameters with a reproducible randomized search.
- Evaluated held-out predictions using RMSE and IQR-normalized RMSE.
- Compared five hyperparameters through controlled cross-validation studies.
- Benchmarked the neural network against nested-tuned polynomial regression.

## Environment

{env_section()}

To execute: put the original `dataset_cell_growth_7factor.csv` into `datasets/`, activate a compatible Python environment with the libraries listed above, and run `python main.py` from the project directory. A quick end-to-end check uses `python main.py --mode smoke`. The source dataset is available at [its public data repository]({DATASET_URL}). The file used for this run contained **{dataset_rows:,} observations**, and its SHA-256 checksum was `{dataset_sha256}`. This checksum makes the results traceable to the exact data file used.

'''
    analysis = f'''## Analysis

### Experimental objective and metric definition

The task is to estimate specific cell growth rate, specific cell death rate, and specific recombinant protein production rate as continuous outputs from seven process measurements. These responses have different physical units and potentially different magnitudes, so raw RMSE values cannot be compared directly across targets. For each output in each held-out fold, RMSE is the square root of the mean squared original-unit prediction errors. NRMSE is RMSE divided by the interquartile range of **that fold's held-out target values** (75th percentile minus 25th percentile), using the interquartile-range normalization described in the project methodology. The three per-output NRMSE values are then averaged for a single trial score. All reported results are empirical calculations from the stated source CSV, not simulated or manually adjusted performance estimates.

### Hyperparameter search and rationale

The search space considered {len(SEARCH_SPACE['hidden_layers'])} network architectures, {len(SEARCH_SPACE['activation'])} activations, {len(SEARCH_SPACE['learning_rate'])} learning rates, {len(SEARCH_SPACE['batch_size'])} mini-batch sizes, and {len(SEARCH_SPACE['weight_decay'])} weight decays. This corresponds to {np.prod([len(v) for v in SEARCH_SPACE.values()]):,} possible configurations if the full Cartesian product were evaluated. Instead, **{len(search_rows)}** randomly sampled combinations were tested using the same 80/20 development split. The selected combination was: **{best_names}**. Its development-split mean NRMSE was **{search_df.mean_nrmse.min():.4f}**. The full ranked trial record is saved in `tables/hyperparameter_search.csv`.

Architecture choices ranged from one small hidden layer to three larger layers. This assesses representational capacity without immediately adding thousands of unnecessary parameters. Activation choices included saturating nonlinearities (sigmoid and tanh) as well as piecewise-linear nonlinearities (ReLU and leaky ReLU). The four learning rates span more than one order of magnitude, so the search can distinguish slow progress from overshooting. Three mini-batch sizes probe the tradeoff between noisy updates and computational throughput; three weight decays include no regularization, mild regularization, and stronger regularization. The count of actual tests per parameter level can be inspected by grouping the exported trial table, because a sampled grid is not guaranteed to select each option equally often. The number of candidate values need not be identical for each hyperparameter: architectural and activation choices are qualitatively distinct, while batch and regularization effects can be probed initially with fewer coarse levels. The selected settings minimize the common development score within the tested sample, not the unknown global optimum.

This first stage trained each trial for **120** epochs in the default full configuration. A fixed computational budget per trial makes the search manageable and reasonably comparable. The base final-training budget of 300 epochs was chosen to allow substantial training beyond this early screen; additional 100-epoch blocks can extend it to 600 if the last 60 epoch losses have not plateaued. The chosen budget should be checked against the final four loss curves rather than assumed sufficient beforehand. Final models receive longer training because the short search may disadvantage candidates whose optimization converges slowly. The randomized search is not a complete enumeration of the grid, and conclusions about truly optimal settings should be limited accordingly.

### Final four-fold cross-validation

The preferred network was retrained from scratch on each of four separate training folds and assessed on untouched validation observations. Its held-out performance was:

{table_metrics(nn_summary)}

These values are fold means and sample standard deviations, not training-set goodness-of-fit. The mean NRMSE averaged across targets and outer folds was **{n_avg:.4f}**. Reporting the individual responses is important because a low average can conceal weak prediction of one rate. The validation loss in the figures is the mean squared error on standardized outputs and is not directly interchangeable with original-unit RMSE or NRMSE. The 4-fold split was randomized at the row level because the dataset description presents individual process-state observations, not identified independent batch trajectories; if rows actually represent repeated measurements of the same batch, group-separated folds would be required to avoid dependence between train and validation rows.

The final training used at least the base epoch budget, with optional extensions when the later training-loss improvement remained above the plateau threshold. Observed epoch counts were **{', '.join(str(int(v)) for v in info.trained_epochs)}** for folds one through four. **{folds_plateau}/4** folds met the one-percent late-loss plateau heuristic. {'The remaining folds reached the configured maximum without meeting this heuristic; additional training and the late-loss curves should be reviewed.' if folds_plateau < len(info) else 'All folds met the heuristic by their reported stopping point, although a loss plateau alone cannot establish that a global optimum was reached.'} Comparing the training and validation curves helps identify overfitting if the curves separate late in training, or undertraining if both continue to improve sharply near the final epoch.

![Four-fold neural network loss curves](figures/optimal_cv_losses.png)

![Held-out predictions versus actual targets](figures/predicted_vs_actual.png)

### Individual hyperparameter sensitivity

The following experiments use three-fold cross-validation and keep the remaining settings fixed. The error bars represent between-fold variation in NRMSE. The primary summary score averages the three targets, but the complete per-target and per-fold values remain in the CSV files. These one-at-a-time tests provide evidence of local sensitivity and possible overfitting or underfitting, but they do not reveal every interaction among hyperparameters. In particular, the learning rate and batch size may work differently when changed together, and the best amount of weight decay may depend on architecture size.

{analyze_sensitivity(sensitivity_rows, best)}

### Comparison with polynomial regression

An independently optimized polynomial-regression baseline was evaluated with the same outer four-fold partitions as the neural network. Each polynomial model was selected using an inner three-fold grid search over polynomial degrees one through three and ridge penalties 0.01, 0.1, 1, and 10. This is important because reporting only a manually chosen polynomial degree would favour the neural network unfairly. Inner model selection also prevents the outer test fold from influencing which polynomial is chosen.

The polynomial benchmark obtained:

{table_metrics(poly_summary)}

The mean NRMSE across all polynomial outer-fold targets was **{p_avg:.4f}**; the network's corresponding value was **{n_avg:.4f}**. Thus the neural network showed **{direction}** average NRMSE than the polynomial model on this four-fold comparison. The observed difference was **{abs(p_avg-n_avg):.4f}** NRMSE units. This is a descriptive difference; with only four folds, it is not a formal significance test. The polynomial tuning is nested within each outer fold, whereas the neural network hyperparameters were selected once using the full dataset; this difference in selection procedure can favour the network and limits how strongly the two approaches can be ranked. Polynomial degrees chosen in the four outer folds were **{', '.join(str(int(v)) for v in polyinfo.degree)}**. These differences between folds indicate how sensitive the selected polynomial complexity may be to the particular training subset.

![Model comparison](figures/model_comparison.png)

### Computation time and limitations

The {len(search_rows)}-trial initial network search required approximately **{search_df.seconds.sum():.1f} seconds**, measured on the execution machine, excluding final cross-validation and sensitivity analyses. The four final neural-network fits required approximately **{info.seconds.sum():.1f} seconds** in total, while the four polynomial outer folds, **including their inner hyperparameter searches**, required approximately **{polyinfo.seconds.sum():.1f} seconds**. These timings include different amounts of tuning and should not be interpreted as a strictly matched single-fit speed test. They are useful for judging whether further neural-network tuning is computationally reasonable. Actual runtime will also depend on CPU/GPU availability, data size, software versions, and threading.

Other limitations include the use of simulated rather than experimentally measured bioprocess observations, a finite candidate search, a single development split for initial selection, and the possibility that observations are correlated if they come from the same biological runs. This project predicts rates rather than directly controlling a bioreactor; its models should not be treated as validated process-control logic or relied on for safety-related decisions. The network is also less interpretable than a low-degree polynomial when communicating specific relationships among process measurements.

### Next steps with more computation

Additional resources would allow repeated-seed optimization, more exhaustive or Bayesian hyperparameter searches, longer training for slow-converging candidates, and a joint search over interacting settings such as learning rate and batch size. Model widths could be varied independently instead of scaling every hidden layer together. More outer cross-validation repetitions would make comparisons less sensitive to one split. If batch identifiers and operating histories become available, training/testing could be redesigned to hold entire bioreactor batches out and assess whether the relationships transfer to new production runs. Finally, residual analysis by input range could detect systematic errors under extreme pH, temperature, nutrient depletion, or high metabolite loads. These tests would be more meaningful than simply increasing network size without evidence of a performance bottleneck.
'''
    Path(path).write_text(intro + code_design + '\n' + analysis, encoding='utf-8')
