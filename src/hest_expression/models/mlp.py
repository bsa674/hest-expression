from itertools import product

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from hest_expression.data.splits import patient_folds
from hest_expression.metrics import per_gene_pearson

# Fixed before any result was seen. scikit-learn divides alpha by the batch size.
HIDDEN = 256
BATCH = 256
MAX_EPOCHS = 20
LEARNING_RATES = (1e-4, 1e-3)
ALPHAS = (1.0, 10.0, 100.0)


def _network(learning_rate: float, alpha: float, seed: int) -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=(HIDDEN,),
        batch_size=BATCH,
        learning_rate_init=learning_rate,
        alpha=alpha,
        random_state=seed,
    )


def choose_settings(
    features: np.ndarray, targets: np.ndarray, patients: np.ndarray, seed: int
) -> tuple[float, float, int]:
    """Leave-one-patient-out choice of learning rate, alpha and epoch count."""
    grid = list(product(LEARNING_RATES, ALPHAS))
    folds = patient_folds(patients, patients, len(set(patients)))
    scores = np.zeros((len(folds), len(grid), MAX_EPOCHS))
    for i, (train, held_out) in enumerate(folds):
        scaler = StandardScaler().fit(features[train])
        x, x_held_out = (scaler.transform(features[s]) for s in (train, held_out))
        y = StandardScaler().fit_transform(targets[train])
        for j, settings in enumerate(grid):
            network = _network(*settings, seed)
            for epoch in range(MAX_EPOCHS):
                network.partial_fit(x, y)
                pearson = per_gene_pearson(
                    targets[held_out], network.predict(x_held_out)
                )
                scores[i, j, epoch] = np.nanmean(pearson)
    mean = scores.mean(axis=0)
    best, epoch = np.unravel_index(np.nanargmax(mean), mean.shape)
    return *grid[best], int(epoch) + 1


def fit_mlp(
    features: np.ndarray, targets: np.ndarray, patients: np.ndarray, seed: int = 0
) -> Pipeline:
    """Choose settings, then fit scaler plus MLP. Pass training patients only."""
    learning_rate, alpha, epochs = choose_settings(features, targets, patients, seed)
    scaler = StandardScaler().fit(features)
    # Standardised so that high-variance genes do not dominate the shared layer.
    target_scaler = StandardScaler().fit(targets)
    x, y = scaler.transform(features), target_scaler.transform(targets)
    network = _network(learning_rate, alpha, seed)
    for _ in range(epochs):
        network.partial_fit(x, y)
    # The output layer is linear, so it can absorb the way back to log1p counts.
    network.coefs_[-1] = network.coefs_[-1] * target_scaler.scale_
    network.intercepts_[-1] = (
        network.intercepts_[-1] * target_scaler.scale_ + target_scaler.mean_
    )
    return make_pipeline(scaler, network)
