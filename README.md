# Cell Culture Kinetics Predictor

This repository develops a fully connected neural network for predicting three important cell-culture kinetic rates from seven bioprocess measurements. Its inputs are temperature, pH, nutrient and waste-metabolite concentrations, and viable cell density. Its outputs are specific growth, death, and recombinant protein-production rates. The project investigates how architectural choices, activation functions, learning rate, mini-batch size, and weight decay affect predictive error. Four-fold validation assesses the final network, and a separate polynomial regression model provides an interpretable benchmark. The resulting Python workflow exports numerical results, training histories, and comparison charts suitable for reviewing model behaviour and practical tradeoffs.

## Highlights

- Designed a seven-input, three-output PyTorch feed-forward neural network.
- Optimized network hyperparameters with a reproducible randomized search.
- Evaluated held-out predictions using RMSE and IQR-normalized RMSE.
- Compared five hyperparameters through controlled cross-validation studies.
- Benchmarked the neural network against nested-tuned polynomial regression.

## Environment

- Python 3.14.7
- Matplotlib 3.11.0
- NumPy 2.5.2
- Pandas 3.0.5
- PyTorch 2.14.0
- scikit-learn 1.9.0

To execute: put the original `dataset_cell_growth_7factor.csv` into `datasets/`, activate a compatible Python environment with the libraries listed above, and run `python main.py` from the project directory. The source dataset is available at [its public data repository](https://github.com/Shawn-Chahal/ml-appl-biochem-eng/blob/main/assignments/group_project/provided_files/dataset_cell_growth_7factor.csv). The file used for this run contained **25,600 observations**, and its SHA-256 checksum was `46cddc6fcc4256f36fa6af8323d6bf5ce0bc71818a021bfaacd3b67d23798f03`. This checksum makes the results traceable to the exact data file used.

**Reproducibility:** Run `python main.py` from the repository root with the CSV in `datasets/`. The full run rewrites exported tables, figures and the report; `python main.py --mode validate` checks output completeness without retraining. `python main.py --mode plots` rebuilds charts from saved CSV files. The `smoke` mode is for debugging only and should never be cited as final performance.

## Code Design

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

## Analysis

### Experimental objective and metric definition

The task is to estimate specific cell growth rate, specific cell death rate, and specific recombinant protein production rate as continuous outputs from seven process measurements. These responses have different physical units and potentially different magnitudes, so raw RMSE values cannot be compared directly across targets. For each output in each held-out fold, RMSE is the square root of the mean squared original-unit prediction errors. NRMSE is RMSE divided by the interquartile range of **that fold's held-out target values** (75th percentile minus 25th percentile), a normalization that is robust to outliers and makes errors comparable across targets with different units. The three per-output NRMSE values are then averaged for a single trial score. All reported results are empirical calculations from the stated source CSV, not simulated or manually adjusted performance estimates.
### Hyperparameter search and rationale

The search space considered 5 network architectures, 4 activations, 4 learning rates, 3 mini-batch sizes, and 3 weight decays. This corresponds to 720 possible configurations if the full Cartesian product were evaluated. Instead, **24** randomly sampled combinations were tested using the same 80/20 development split. The selected combination was: **`hidden_layers=[64, 64, 32]`, `activation=sigmoid`, `learning_rate=0.001`, `batch_size=32`, `weight_decay=0.0`**. Its development-split mean NRMSE was **0.3856**. The full ranked trial record is saved in `tables/hyperparameter_search.csv`.

The search space is defined in `src/config.py`:

| Hyperparameter | Values searched | Levels | Trials sampled per level |
|---|---|---:|---|
| `hidden_layers` | `(16,)`, `(32, 16)`, `(64, 32)`, `(64, 64, 32)`, `(128, 64, 32)` | 5 | 4, 2, 11, 4, 3 |
| `activation` | `sigmoid`, `tanh`, `relu`, `leakyrelu` | 4 | 8, 7, 6, 3 |
| `learning_rate` | 0.0003, 0.001, 0.003, 0.01 | 4 | 5, 9, 5, 5 |
| `batch_size` | 32, 64, 128 | 3 | 7, 12, 5 |
| `weight_decay` | 0.0, 0.0001, 0.01 | 3 | 9, 9, 6 |

The architectures range from a single 16-unit layer to three layers of up to 128 units. With seven inputs and about 19,000 training rows, this covers networks from roughly 200 to 11,500 trainable parameters, which is enough to detect both underfitting and unnecessary capacity. All four activations required by the study were included because they differ qualitatively (bounded and smooth versus piecewise linear) and cannot be ranked in advance. The learning rates are spaced roughly by factors of three, spanning 0.0003 to 0.01, so that slow convergence at the low end and unstable updates at the high end are both represented. Batch size and weight decay were given only three levels because they were expected to have a smaller effect on error than architecture and learning rate, and because each additional level multiplies the size of the grid. Weight decay includes 0 (no regularization) because 19,000 training rows is large relative to the model sizes, so overfitting was not expected to be the main problem.

The full grid has 720 combinations. Training each for 120 epochs would take more than 2 hours (about 12 s per trial), so 24 combinations (3.3 % of the grid) were sampled with `ParameterSampler` using a fixed seed. Random sampling explores every hyperparameter at once instead of spending the budget on a small sub-grid, but it does not guarantee equal coverage: `(64, 32)` was sampled 11 times and `leakyrelu` only 3 times. The one-factor studies below compensate for this by testing every hyperparameter systematically around the selected configuration.
This first stage trained each trial for **120** epochs in the default full configuration. A fixed computational budget per trial makes the search manageable and reasonably comparable. The base final-training budget of 300 epochs was chosen to allow substantial training beyond this early screen; additional 100-epoch blocks can extend it to 600 if the last 60 epoch losses have not plateaued. The chosen budget should be checked against the final four loss curves rather than assumed sufficient beforehand. Final models receive longer training because the short search may disadvantage candidates whose optimization converges slowly. The randomized search is not a complete enumeration of the grid, and conclusions about truly optimal settings should be limited accordingly.


**Selected network configuration**

| Hyperparameter | Selected value | Role |
|---|---|---|
| Hidden layers | `[64, 64, 32]` | Three-layer network capacity |
| Activation | `sigmoid` | Nonlinearity used after each hidden layer |
| Learning rate | `0.001` | Optimizer update size |
| Batch size | `32` | Observations per gradient update |
| Weight decay | `0.0` | L2-like regularization in AdamW |

The selection comes from 24 evaluated candidates, not an exhaustive search. Only tested candidates can be compared; the minimum on the development split is not a guarantee of the true global optimum.

### Final four-fold cross-validation

The preferred network was retrained from scratch on each of four separate training folds and assessed on untouched validation observations. Its held-out performance was:

| Target | RMSE (mean ± SD) | NRMSE (mean ± SD) |
|---|---:|---:|
| Specific Growth Rate [d^-1] | 0.025965 ± 0.000127 | 0.3916 ± 0.0057 |
| Specific Death Rate [d^-1] | 0.003231 ± 1.44e-05 | 0.2949 ± 0.0214 |
| Specific Production Rate [pg cell^-1 d^-1] | 2.4485 ± 0.0101 | 0.4615 ± 0.0108 |

These values are fold means and sample standard deviations, not training-set goodness-of-fit. The mean NRMSE averaged across targets and outer folds was **0.3827**. Reporting the individual responses is important because a low average can conceal weak prediction of one rate. The validation loss in the figures is the mean squared error on standardized outputs and is not directly interchangeable with original-unit RMSE or NRMSE. The 4-fold split was randomized at the row level because the dataset description presents individual process-state observations, not identified independent batch trajectories; if rows actually represent repeated measurements of the same batch, group-separated folds would be required to avoid dependence between train and validation rows.

The final training used at least the base epoch budget, with optional extensions when the later training-loss improvement remained above the plateau threshold. Observed epoch counts were **300, 300, 300, 300** for folds one through four. **4/4** folds met the one-percent late-loss plateau heuristic. All folds met the heuristic by their reported stopping point, although a loss plateau alone cannot establish that a global optimum was reached. Comparing the training and validation curves helps identify overfitting if the curves separate late in training, or undertraining if both continue to improve sharply near the final epoch.

![Four-fold neural network loss curves](figures/optimal_cv_losses.png)

![Held-out predictions versus actual targets](figures/predicted_vs_actual.png)

The predicted-versus-measured plots show where the remaining error comes from. Death rate is predicted with no visible bias across its full range. For growth rate and production rate, many observations are exactly zero (cells not growing or not producing), and the network predicts small positive values, and occasionally slightly negative ones, for these points. A linear output layer cannot reproduce a hard floor at zero, so these zero-valued observations contribute a large share of the NRMSE for those two targets. Constraining the outputs to be non-negative (for example with a softplus output activation) or modelling "zero versus non-zero" separately are natural next steps.

### Individual hyperparameter sensitivity

The following experiments use three-fold cross-validation and keep the remaining settings fixed. The error bars represent between-fold variation in NRMSE. The primary summary score averages the three targets, but the complete per-target and per-fold values remain in the CSV files. These one-at-a-time tests provide evidence of local sensitivity and possible overfitting or underfitting, but they do not reveal every interaction among hyperparameters. In particular, the learning rate and batch size may work differently when changed together, and the best amount of weight decay may depend on architecture size.


**Summary of one-factor sensitivity results**

| Hyperparameter | Best tested value in 3-fold study | Lowest mean NRMSE | Highest mean NRMSE | Observed spread |
|---|---|---:|---:|---:|
| Hidden Layers | `(32, 32, 16)` | 0.3781 | 0.4454 | 0.0673 |
| Activation | `sigmoid` | 0.3790 | 0.4152 | 0.0363 |
| Learning Rate | `0.0005` | 0.3778 | 0.4101 | 0.0323 |
| Batch Size | `128` | 0.3773 | 0.3896 | 0.0123 |
| Weight Decay | `0.001` | 0.3786 | 0.3790 | 0.0004 |

The best value in an isolated one-factor comparison need not match the hyperparameter combination selected in the original multi-parameter search. Fold-to-fold standard deviations are shown in the associated plots and CSV records.

### Hidden Layers

Starting from `(64, 64, 32)`, the widths were halved twice and doubled twice while the depth stayed at three layers. The two smaller networks performed as well as the selected one: mean NRMSE was **0.3803** for `(16, 16, 8)`, **0.3781** for `(32, 32, 16)` and **0.3790** for `(64, 64, 32)`, and these differences are smaller than the fold-to-fold standard deviation (about 0.004). Error rose clearly for the larger networks: **0.3918** for `(128, 128, 64)` and **0.4454** for `(256, 256, 128)`. The largest network also had the largest fold-to-fold variation (SD 0.014), and its production-rate NRMSE degraded the most (0.463 → 0.566). The relationship between the seven process variables and the three rates is therefore simple enough that a few thousand parameters are sufficient. The larger networks, trained with the same learning rate and 300 epochs, either begin to fit noise or become harder to optimize. Because `(32, 32, 16)` matches the selected network's accuracy with about a quarter of the parameters, it would be a reasonable choice if training cost or inference speed mattered.
![hidden_layers sensitivity](figures/sensitivity_hidden_layers.png)

### Activation

Activation had the second-largest effect of the five hyperparameters. Sigmoid gave the lowest error (**0.3790**), followed by ReLU (**0.4033**), leaky ReLU (**0.4046**) and tanh (**0.4152**). The gap between sigmoid and the other functions (at least 0.024) is about six times the fold-to-fold standard deviation, so the result is consistent across folds. One plausible explanation is that the underlying kinetics are smooth, saturating functions of the inputs (for example, Monod-type dependence on glucose and glutamine, and bell-shaped optima in temperature and pH). A smooth, bounded activation approximates such curves with few units, whereas ReLU-type networks must build them from many linear pieces. Leaky ReLU behaved almost identically to ReLU, which suggests that "dead" ReLU units were not a problem here. Tanh is also smooth, so its weaker result is more likely an interaction with the learning rate that was tuned for sigmoid: tanh has gradients up to four times larger, which effectively makes the step size more aggressive. A full joint search would be needed to confirm this.

![activation sensitivity](figures/sensitivity_activation.png)

### Learning Rate

Learning rates from 0.00025 to 0.004 were tested by halving and doubling the selected value of 0.001. Lowering the rate had almost no effect: **0.3802** at 0.00025, **0.3778** at 0.0005 and **0.3790** at 0.001. Raising it increased error steadily: **0.3896** at 0.002 and **0.4101** at 0.004. With larger steps, AdamW overshoots the minimum and settles in a noisier, less accurate region of the loss surface, which also appears as larger spikes in the loss curves. Smaller steps still converge within 300 epochs because the loss curves already plateau by about epoch 100 at a learning rate of 0.001. The value of 0.0005 is marginally better than 0.001, but the difference (0.0012) is well inside the fold-to-fold variation, so the selected learning rate is effectively at the optimum. The asymmetry suggests that, under a fixed epoch budget, a slightly-too-small learning rate costs little while a slightly-too-large one costs a lot.

![learning_rate sensitivity](figures/sensitivity_learning_rate.png)

### Batch Size

Batch sizes of 8, 16, 32, 64 and 128 were compared. Error decreased as batch size increased, from **0.3896** at 8 to **0.3790** at 32 and **0.3773** at 128, but it levelled off above 32: the gain from 32 to 128 (0.0016) is less than half the fold-to-fold standard deviation. Very small batches produce noisy gradient estimates and therefore noisy weight updates, which, at a fixed learning rate, prevent the network from settling close to the minimum. Larger batches also make each epoch much faster because there are fewer optimizer steps. Since 128 was the largest value tested and the trend had not reversed, batch sizes of 256 or more should be tested, ideally together with a proportionally larger learning rate.

![batch_size sensitivity](figures/sensitivity_batch_size.png)

### Weight Decay

Because the selected weight decay was 0, four larger values were tested: 1e-6, 1e-5, 1e-4 and 1e-3. Weight decay had essentially no effect. The results for 1e-6 and 1e-5 were identical to 0 to six decimal places, and the best value (1e-3, **0.3786**) improved on no regularization by only 0.0004, about one tenth of the fold-to-fold variation. This is consistent with the loss curves, where the training and validation losses stay close together (a gap of about 0.01 in standardized MSE): the selected network is not overfitting, so a penalty on large weights has nothing to correct. With about 19,000 training rows and about 7,000 parameters, the data size itself acts as a regularizer. Weight decay would become relevant for the larger architectures above, where the validation error rose.

![weight_decay sensitivity](figures/sensitivity_weight_decay.png)


### Comparison with polynomial regression

An independently optimized polynomial-regression baseline was evaluated with the same outer four-fold partitions as the neural network. Each polynomial model was selected using an inner three-fold grid search over polynomial degrees one through three and ridge penalties 0.01, 0.1, 1, and 10. This is important because reporting only a manually chosen polynomial degree would favour the neural network unfairly. Inner model selection also prevents the outer test fold from influencing which polynomial is chosen.

The polynomial benchmark obtained:

| Target | RMSE (mean ± SD) | NRMSE (mean ± SD) |
|---|---:|---:|
| Specific Growth Rate [d^-1] | 0.031103 ± 0.000259 | 0.4691 ± 0.0070 |
| Specific Death Rate [d^-1] | 0.0033251 ± 3.62e-05 | 0.3034 ± 0.0199 |
| Specific Production Rate [pg cell^-1 d^-1] | 2.894 ± 0.0395 | 0.5454 ± 0.0123 |

The mean NRMSE across all polynomial outer-fold targets was **0.4393**; the network's corresponding value was **0.3827**. Thus the neural network showed **lower** average NRMSE than the polynomial model on this four-fold comparison. The observed difference was **0.0566** NRMSE units. This is a descriptive difference; with only four folds, it is not a formal significance test. The polynomial tuning is nested within each outer fold, whereas the neural network hyperparameters were selected once using the full dataset; this difference in selection procedure can favour the network and limits how strongly the two approaches can be ranked. Polynomial degrees chosen in the four outer folds were **3, 3, 3, 3**. All four outer folds selected degree 3 and the ridge penalty alpha = 10, which are both the largest values in the polynomial grid (see `tables/polynomial_tuning.csv`). Because the optimum lies on the edge of the search space, a degree-4 model or a stronger penalty might have reduced the polynomial error somewhat, so the 0.057 NRMSE advantage of the neural network should be viewed as an upper bound. Even so, the gap is largest for growth rate and production rate (about 0.08 NRMSE each), while for death rate the two models are within one standard deviation of each other. This suggests that death rate depends on the inputs in a way a cubic polynomial already captures, whereas growth and production involve sharper nonlinear behaviour that the network models better.


**Per-target comparison on the same four outer folds**

| Target | Neural network NRMSE (mean ± SD) | Polynomial NRMSE (mean ± SD) | Difference (NN − polynomial) |
|---|---:|---:|---:|
| Specific Growth Rate [d^-1] | 0.3916 ± 0.0057 | 0.4691 ± 0.0070 | -0.0775 |
| Specific Death Rate [d^-1] | 0.2949 ± 0.0214 | 0.3034 ± 0.0199 | -0.0085 |
| Specific Production Rate [pg cell^-1 d^-1] | 0.4615 ± 0.0108 | 0.5454 ± 0.0123 | -0.0839 |

Negative differences favor the neural network; positive differences favor polynomial regression. These are descriptive cross-validation differences, not confidence intervals or statistical significance tests. The initial neural-network hyperparameter search uses the full dataset before four-fold evaluation, whereas the polynomial model is re-tuned within each outer training fold; this limits claims of a completely fair head-to-head comparison.

![Model comparison](figures/model_comparison.png)

### Computation time and limitations

The 24-trial initial network search required approximately **278.8 seconds**, measured on the execution machine, excluding final cross-validation and sensitivity analyses. The four final neural-network fits required approximately **206.2 seconds** in total, while the four polynomial outer folds, **including their inner hyperparameter searches**, required approximately **3.0 seconds**. These timings include different amounts of tuning and should not be interpreted as a strictly matched single-fit speed test. They are useful for judging whether further neural-network tuning is computationally reasonable. Actual runtime will also depend on CPU/GPU availability, data size, software versions, and threading.

Other limitations include the use of simulated rather than experimentally measured bioprocess observations, a finite candidate search, a single development split for initial selection, and the possibility that observations are correlated if they come from the same biological runs. This project predicts rates rather than directly controlling a bioreactor; its models should not be treated as validated process-control logic or relied on for safety-related decisions. The network is also less interpretable than a low-degree polynomial when communicating specific relationships among process measurements.

### Next steps with more computation

The sensitivity results point to specific next steps rather than a blind increase in network size. (1) Batch size was still improving at 128, so batch sizes of 256 to 1024 should be tested together with proportionally scaled learning rates. (2) Activation had a large effect and tanh may have been penalized by a learning rate tuned for sigmoid, so a joint grid over activation and learning rate is worth the extra compute. (3) Since `(32, 32, 16)` matched `(64, 64, 32)` and larger networks were worse, depth (two versus four layers) should be explored at small widths instead of adding width. (4) Weight decay can be dropped from future searches, since it had no measurable effect, which frees budget for the more influential hyperparameters. (5) The polynomial grid should be extended to degree 4 and larger penalties to make the benchmark comparison fully fair. (6) The neural-network search should be nested inside the outer cross-validation, as the polynomial search already is, so that the reported NRMSE is not slightly optimistic. Finally, if batch identifiers become available, whole bioreactor runs should be held out together to check that the model generalizes to new production runs.
