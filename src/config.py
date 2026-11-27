"""Auditable experiment settings for a 7-input, 3-output cell-culture model."""
from dataclasses import dataclass

FEATURES = (
    "Temperature [C]", "pH", "Glucose [mM]", "Glutamine [mM]",
    "Lactate [mM]", "Ammonia [mM]", "Viable Cell Density [cells/mL]",
)
TARGETS = (
    "Specific Growth Rate [d^-1]", "Specific Death Rate [d^-1]",
    "Specific Production Rate [pg cell^-1 d^-1]",
)
DATASET_URL = (
    "https://github.com/Shawn-Chahal/ml-appl-biochem-eng/blob/main/"
    "assignments/group_project/provided_files/dataset_cell_growth_7factor.csv"
)
SEED = 42


@dataclass(frozen=True)
class Settings:
    search_trials: int = 24
    search_epochs: int = 120
    training_epochs: int = 300
    max_training_epochs: int = 600
    additional_epochs: int = 100
    sensitivity_folds: int = 3
    optimal_folds: int = 4
    polynomial_inner_folds: int = 3
    verbose: bool = True


# Search candidates deliberately span order-of-magnitude and structural changes.
# A sample of 24 configurations avoids an expensive exhaustive 720-grid search.
SEARCH_SPACE = {
    "hidden_layers": [(16,), (32, 16), (64, 32), (64, 64, 32), (128, 64, 32)],
    "activation": ["sigmoid", "tanh", "relu", "leakyrelu"],
    "learning_rate": [0.0003, 0.001, 0.003, 0.01],
    "batch_size": [32, 64, 128],
    "weight_decay": [0.0, 0.0001, 0.01],
}
