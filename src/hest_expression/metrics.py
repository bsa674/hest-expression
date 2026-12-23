import numpy as np


def per_gene_pearson(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pearson per column. NaN where either column is constant."""
    if a.shape != b.shape:
        raise ValueError(f"shapes differ: {a.shape} and {b.shape}")
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a_centred, b_centred = a - a.mean(axis=0), b - b.mean(axis=0)
    a_norm = np.linalg.norm(a_centred, axis=0)
    b_norm = np.linalg.norm(b_centred, axis=0)
    # Relative, not == 0: rounding leaves a constant column with a tiny spread.
    constant = (a_norm <= 1e-10 * np.linalg.norm(a, axis=0)) | (
        b_norm <= 1e-10 * np.linalg.norm(b, axis=0)
    )
    denominator = np.where(constant, np.nan, a_norm * b_norm)
    return (a_centred * b_centred).sum(axis=0) / denominator
