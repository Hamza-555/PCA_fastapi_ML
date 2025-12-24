import pickle
import numpy as np
import matplotlib.pyplot as plt
import io
from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from sklearn.metrics.pairwise import cosine_distances

router = APIRouter()

with open("model/pca.pkl", "rb") as f:
    pca = pickle.load(f)

mean = pca["mean"]
components = pca["components"]
Z = pca["Z"]
X = pca["X_original"]
shape = pca["image_shape"]

def get_similar_and_different(idx, k=5):
    #distances = np.linalg.norm(Z - Z[idx], axis=1)
    #distances = cosine_distances(Z, Z[idx].reshape(1, -1)).flatten()
    distances = np.linalg.norm(Z[:, :2] - Z[idx, :2], axis=1)

    sorted_idx = np.argsort(distances)

    similar = sorted_idx[1:k+1]      # skip itself
    different = sorted_idx[-k:]

    return similar, different

@router.get("/")
def root():
    return {"status": "PCA API running"}


@router.get("/pca/plot")
def pca_plot():
    plt.figure(figsize=(8, 6))
    plt.scatter(Z[:, 0], Z[:, 1], s=10)

    # add index labels
    for i, (x, y) in enumerate(Z[:, :2]):
        plt.text(x, y, str(i), fontsize=6)

    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("PCA Projection (Image Index Shown)")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    plt.close()

    return StreamingResponse(buf, media_type="image/png")

@router.get("/images/{idx}")
def show_image(idx: int):
    # bounds check
    if idx < 0 or idx >= len(X):
        return {"error": "Index out of range"}

    img = X[idx].reshape(shape)

    plt.imshow(img, cmap="gray")
    plt.title(f"Original Image {idx}")
    plt.axis("off")

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    plt.close()

    return StreamingResponse(buf, media_type="image/png")




@router.get("/pca/reconstruct/{idx}")
def reconstruct(idx: int):
    x_hat = Z[idx] @ components.T + mean
    img = x_hat.reshape(shape)

    plt.imshow(img, cmap="gray")
    plt.axis("off")

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()

    return StreamingResponse(buf, media_type="image/png")

@router.get("/pca/similarity/{idx}")
def similarity(idx: int):
    similar, different = get_similar_and_different(idx)

    fig, axes = plt.subplots(2, len(similar)+1, figsize=(15, 5))

    # Query image
    query_img = (Z[idx] @ components.T + mean).reshape(shape)
    axes[0, 0].imshow(query_img, cmap="gray")
    axes[0, 0].set_title(f"Query\n{idx}")
    axes[0, 0].axis("off")

    # Similar images
    for i, s_idx in enumerate(similar):
        img = (Z[s_idx] @ components.T + mean).reshape(shape)
        axes[0, i+1].imshow(img, cmap="gray")
        axes[0, i+1].set_title(f"Similar\n{s_idx}")
        axes[0, i+1].axis("off")

    # Different images
    axes[1, 0].axis("off")
    for i, d_idx in enumerate(different):
        img = (Z[d_idx] @ components.T + mean).reshape(shape)
        axes[1, i+1].imshow(img, cmap="gray")
        axes[1, i+1].set_title(f"Different\n{d_idx}")
        axes[1, i+1].axis("off")

    plt.tight_layout()
    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=150)
    buf.seek(0)
    plt.close()

    return StreamingResponse(buf, media_type="image/png")
