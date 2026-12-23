import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from hest_expression.data.splits import patient_folds
from hest_expression.metrics import per_gene_pearson

# Half-decade steps. The penalty competes with the eigenvalues of X'X, which for
# standardised features average n_spots (about 1e4), so this spans weak to heavy.
ALPHAS = np.logspace(0, 7, 15)


def choose_alpha(
    features: np.ndarray, targets: np.ndarray, patients: np.ndarray
) -> float:
    """Leave-one-patient-out choice of alpha, each patient weighted equally."""
    scores = []
    # patient_folds wants a slide per spot; the patient ID is a valid stand-in.
    for train, held_out in patient_folds(patients, patients, len(set(patients))):
        scaler = StandardScaler().fit(features[train])
        x = scaler.transform(features[train])
        mean = targets[train].mean(axis=0)
        # One eigendecomposition of X'X gives the ridge solution at every alpha.
        eigenvalues, vectors = np.linalg.eigh(x.T @ x)
        projected = vectors.T @ (x.T @ (targets[train] - mean))
        x_held_out = scaler.transform(features[held_out]) @ vectors
        fold_scores = []
        for alpha in ALPHAS:
            predicted = mean + x_held_out @ (projected / (eigenvalues + alpha)[:, None])
            pearson = per_gene_pearson(targets[held_out], predicted)
            # A gene constant in either set is NaN at every alpha, so skipping it
            # here cannot favour one alpha. Reported test metrics keep their NaNs.
            fold_scores.append(np.nanmean(pearson))
        scores.append(fold_scores)
    return float(ALPHAS[np.nanargmax(np.mean(scores, axis=0))])


def fit_ridge(
    features: np.ndarray, targets: np.ndarray, patients: np.ndarray
) -> Pipeline:
    """Choose alpha and fit scaler plus ridge. Pass training patients only."""
    features = features.astype(np.float64)  # near-collinear features at small alpha
    targets = targets.astype(np.float64)
    alpha = choose_alpha(features, targets, patients)
    return make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(features, targets)
