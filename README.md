# PCA_fastapi_ML
# 🐱 Interactive PCA Image Explorer (FastAPI + Docker)

An end-to-end **machine learning system** that demonstrates **Principal Component Analysis (PCA)** on images, with:

- dimensionality-reduction visualization
- interactive latent-space exploration
- image reconstruction
- pixel-level error analysis
- a minimal frontend
- full Dockerized deployment

This project goes beyond a notebook-only PCA assignment and turns it into a **production-style ML application**.

---

## 🐳 Run from Docker Hub (No Build Required)

The entire application is published on Docker Hub and can be run without cloning the repository.

### ▶️ Pull & Run
```bash
docker run -p 8000:8000 hamza1201/pca-fastapi-project-pca-app
 ```

## 🚀 Features

### 🔬 Machine Learning
- PCA implemented from scratch (no sklearn PCA)
- Dimensionality reduction on image data
- Reconstruction from PCA latent space
- Pixel-wise reconstruction error (heatmap)
- Optional cosine similarity in PCA space

### 🖼 Visualization & Interpretability
- Interactive PCA scatter plot (PC1 vs PC2)
- Clickable points mapped to image indices
- Original vs reconstructed comparison
- Pixel-difference heatmap with MSE
- Image resolution displayed (original vs PCA size)

### 🌐 Backend
- FastAPI-based REST API
- Efficient model loading (loaded once at startup)
- Clean separation: training / ML logic / API
- JSON + image responses

### 🧑‍💻 Frontend
- Minimal HTML + JavaScript (no frameworks)
- Canvas-based interactive PCA plot
- Pointer cursor on selectable points
- Index labels for interpretability

### 📦 DevOps
- Fully Dockerized
- Reproducible environment
- Volume-mounted data and models
- One-command startup with Docker Compose

---


---

## 🧠 How PCA Is Used Here

1. Images are loaded and converted to grayscale
2. Images are resized to a fixed resolution (e.g. `64×64`)
3. Each image is flattened into a vector
4. PCA is computed using covariance + eigen decomposition
5. Images are projected into PCA space
6. Reconstruction is performed using inverse projection
7. Pixel-wise reconstruction error is visualized

⚠️ **Important:**  
Reconstructed images are at PCA resolution, not original image resolution.  
This is intentional and reflects how PCA actually works.

---

## 🧪 API Endpoints

| Endpoint | Description |
|-------|-------------|
| `/` | Web frontend |
| `/docs` | Swagger API docs |
| `/pca/points` | PCA coordinates (PC1, PC2) |
| `/pca/plot` | PCA scatter plot |
| `/images/{idx}` | Original image |
| `/pca/reconstruct/{idx}` | Reconstructed image |
| `/difference/{idx}` | Original + reconstructed + error |
| `/compare/{idx}` | Side-by-side comparison |
| `/pca/similarity/{idx}` | Similar & different images |

---

## 🖥 Frontend Usage

1. Open the UI:


2. Click a point in the PCA plot
3. The system will automatically:
- identify the nearest PCA embedding
- load the corresponding image
- show reconstruction + difference heatmap
- display reconstruction error (MSE)

This provides **direct visual intuition** for PCA behavior.

---

## 🐳 Running with Docker (Recommended)

### 1️⃣ Build the image
```bash
docker compose build
docker compose run --rm pca-app python -m src.training.train_pca
docker compose up
```
### 📜 License

This project is for educational and portfolio purposes.
You are free to adapt and extend it.

### 🙌 Acknowledgements

Inspired by classical PCA assignments, extended into a full ML system with modern tooling.


⭐ If you find this useful, feel free to star the repository


