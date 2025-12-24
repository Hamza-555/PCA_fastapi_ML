
import pickle
from src.ml.pca import (
    center_data,
    compute_covariance,
    compute_pca,
    project_data
)
from src.ml.image_loader import load_images

IMAGE_SHAPE = (64, 64)
K = 50

X= load_images("./data/images", size=IMAGE_SHAPE)
X_centered, mean = center_data(X)
cov = compute_covariance(X_centered)
components = compute_pca(cov, k=K)
Z = project_data(X_centered, components)

artifacts = {
    "mean": mean,
    "components": components,
    "Z": Z,
    "image_shape": IMAGE_SHAPE,
    "X_original": X,
}

with open("model/pca.pkl", "wb") as f:
    pickle.dump(artifacts, f)

print("PCA model saved to model/pca.pkl")
