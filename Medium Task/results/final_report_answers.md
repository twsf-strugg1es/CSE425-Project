# Project Report Answers

## 1. Which task did you complete?
**Medium Task** (Multi-Modal VAE for Music Clustering)

## 2. What were your final metric scores?
I evaluated both the **Vatiational Autoencoder (VAE)** and a **Baseline (Raw Features)** approach. Unexpectedly, the baseline often performed better for standard clustering, while VAE excelled at density-based separation.

| Method | Algorithm | Silhouette Score | Davies-Bouldin Index | ARI |
| :--- | :--- | :--- | :--- | :--- |
| **Baseline (Best Cohesion)** | **K-Means** | **0.316** | 1.454 | 0.077 |
| **VAE (Best Separation)** | **Spectral** | **0.721** | **0.196** | 0.000 |
| VAE | K-Means | 0.142 | 1.961 | 0.083 |

*Note: Silhouette (higher is better), Davies-Bouldin (lower is better).*

## 3. What dataset did you use?
**MERGE_Bimodal_Complete**
- **Size:** 2,083 matched audio-lyrics pairs.
- **Features:** 704 dimensions (MFCC, Mel-Spectrogram, Chroma, BERT Embeddings).

## 4. Please describe your VAE architecture
**Multi-Layer Perceptron (MLP) VAE**
- **Input Dimension:** 704 (Concatenated Audio + Text features)
- **Encoder:** 3-layer MLP with BatchNorm and ReLu activations.
    - Layers: `[Linear(704->512), Linear(512->256), Linear(256->64)]`
- **Latent Space:** 64 dimensions (Beta-VAE with beta=4.0)
- **Decoder:** 3-layer MLP mirroring the encoder.
    - Layers: `[Linear(64->256), Linear(256->512), Linear(512->704)]`

*(Note: A Convolutional VAE was also implemented but replaced due to numerical instability during training).*

## 5. What you got from this task doing, and what did you understand?
**Key Insight:** Complexity does not always equal performance. Dimensionality reduction (compressing 704 features to 64) caused information loss that hurt K-Means clustering compared to using raw features. However, the VAE created a very smooth latent manifold that allowed **Spectral Clustering** to perform exceptionally well (Silhouette 0.72), demonstrating that VAEs are powerful for specific types of structure discovery even if they fail standard spherical clustering assumptions.

**Generated Files (CSV & Images):**
- **Metrics CSV:** `clustering_metrics.csv` (VAE results), `clustering_metrics_baseline.csv` (Baseline results)
- **Analysis:** `comparative_analysis.md` (Full explanation of why Baseline won)
- **Result Images:**
    - `results/latent_visualization/latent_kmeans.png` (VAE clustering visual)
    - `results/latent_visualization/latent_spectral.png` (Best performing VAE visual)
    - `results/latent_visualization/baseline_kmeans.png` (Best performing Baseline visual)
    - `results/training_history.png` (Loss curves)
