import numpy as np

def center_data(X):
    mean = np.mean(X, axis=0)
    return X - mean, mean


def compute_covariance(X_centered):
    n = X_centered.shape[0]
    return (X_centered.T @ X_centered) / n


def compute_pca(cov_matrix, k):
    eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
    idx = np.argsort(eigenvals)[::-1]
    return eigenvecs[:, idx[:k]]


def project_data(X_centered, components):
    return X_centered @ components


def reconstruct_data(Z, components, mean):
    return Z @ components.T + mean


