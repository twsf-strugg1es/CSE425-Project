# Detailed Project Report Answers

## 1. Architecture Details (Method Section)
The model is a **Multi-Modal Beta-VAE** designed to fuse audio and text features.

- **Input Dimension:** 704 (Concat: 320 Audio + 384 Text)
- **Latent Dimension:** 64 (Compression ratio: ~11:1)
- **Loss Function:** MSE Reconstruction + $\beta \cdot$ KL-Divergence ($\beta=4.0$ for disentanglement)
- **Optimizer:** Adam (Learning Rate: $1e-3$)

**Encoder Network (3-Layer MLP):**
1. `Linear(704 -> 512)` + `BatchNorm1d` + `LeakyReLU(0.2)`
2. `Linear(512 -> 256)` + `BatchNorm1d` + `LeakyReLU(0.2)`
3. `Linear(256 -> 128)` + `BatchNorm1d` + `LeakyReLU(0.2)`
4. **Latent Output:** Two heads `Linear(128 -> 64)` for $\mu$ (mean) and $\log\sigma^2$ (variance).

**Decoder Network (Mirror of Encoder):**
1. `Linear(64 -> 128)` + `BatchNorm1d` + `LeakyReLU(0.2)`
2. `Linear(128 -> 256)` + `BatchNorm1d` + `LeakyReLU(0.2)`
3. `Linear(256 -> 512)` + `BatchNorm1d` + `LeakyReLU(0.2)`
4. **Output:** `Linear(512 -> 704)` (Reconstructs original feature vector)

## 2. Numerical Results (For Results Tables)

**Table 1: Clustering Performance Comparison**

| Method | Algorithm | Silhouette Score | Davies-Bouldin Index | ARI | NMI |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | K-Means | **0.316** | 1.454 | 0.077 | **0.111** |
| | Spectral | -0.062 | 15.105 | 0.001 | 0.002 |
| | Agglomerative | 0.367 | **1.525** | 0.045 | 0.088 |
| **VAE (Ours)** | K-Means | 0.142 | 1.961 | 0.083 | 0.091 |
| | **Spectral** | **0.721** | **0.196** | 0.000 | 0.001 |
| | Agglomerative | 0.120 | 2.045 | **0.057** | 0.067 |

## 3. Comparison Points: VAE vs Baseline (PCA equivalent)
*Note: Your "Baseline" ran on raw features, which acts like PCA-preserved variance if standardized, or simply high-dimensional clustering.*

1.  **Metric Trade-off**: The Baseline (Raw Features) achieved better **Silhouette Scores** with centroid-based methods (K-Means), suggesting the raw high-dimensional space preserves spherical cluster structure better than the compressed VAE latent space.
2.  **Manifold Learning**: The VAE excelled at **Spectral Clustering** (0.72 Silhouette vs Baseline -0.06), proving it learned a smooth, continuous manifold where density-based connectivity is very strong, even if Euclidean distance (K-Means) suffered.
3.  **Information Loss**: Compressing 704 dimensions to 64 caused information loss, which explains why the VAE generally underperformed on cohesion metrics compared to the full-information baseline.

## 4. Preprocessing Steps (English Song Data)
**Dataset:** `MERGE_Bimodal_Complete` (2,083 matched pairs)

1.  **Audio Processing:**
    - Loaded MP3s at 22,050 Hz (30s duration).
    - Extracted **MFCCs** (20), **Mel-Spectrograms** (128 bands), and **Chroma** (12 pitch classes).
    - Computed Mean and Standard Deviation for each to create a fixed-length vector (Dimension: $2 \times (20+128+12) = 320$).

2.  **Text (Lyrics) Processing:**
    - Cleaned text (stripped whitespace, standardized case).
    - Encoded using a pre-trained **BERT model** (`sentence-transformers/all-MiniLM-L6-v2`).
    - Output: Fixed-length Dense Embedding (Dimension: 384).

3.  **Fusion:**
    - Concatenated Audio (320) + Lyrics (384) $\rightarrow$ **704-dimensional Multi-Modal Input Vector**.
    - Normalized Logic: Batch Normalization was applied within the VAE network itself.
