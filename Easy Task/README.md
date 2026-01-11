# Music Clustering with Variational Autoencoder

## Easy Task: VAE-based Music Clustering with Hybrid Language Dataset

This project implements a **Variational Autoencoder (VAE)** for feature extraction from music data, followed by clustering analysis using K-Means. The implementation uses a hybrid language music dataset (English + Bangla songs) and compares VAE-based clustering with a PCA baseline.

---

##  Task Requirements

1. **Implement a basic VAE** for feature extraction from music data
2. **Use a hybrid language music dataset** (English + Bangla songs)
3. **Perform clustering** using K-Means on latent features
4. **Visualize clusters** using t-SNE and UMAP
5. **Compare with baseline** (PCA + K-Means) using:
   - Silhouette Score
   - Calinski-Harabasz Index
   - Davies-Bouldin Index

---

## Quick Start

### Prerequisites

- Python 3.8+
- CUDA-capable GPU (optional, but recommended)

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Run the Complete Pipeline

Open and run the Jupyter notebook:

```bash
jupyter notebook notebooks/exploratory.ipynb
```

The notebook contains two parts:
- **Part 1 (Sections 1-12)**: Exploratory Data Analysis
- **Part 2 (Sections 13-20)**: VAE Training & Clustering Pipeline

Run all cells sequentially to:
1. Explore the hybrid music dataset
2. Train the VAE model
3. Extract latent features
4. Perform K-Means clustering on VAE features
5. Run PCA + K-Means baseline
6. Evaluate both methods (Silhouette Score, Calinski-Harabasz Index)
7. Generate visualizations (t-SNE and UMAP)
8. Save results to `results/` directory

---

##  Dataset

### Hybrid Music Dataset

The dataset combines:
- **English songs**: 1,000 samples from FMA (Free Music Archive)
- **Bangla songs**: 1,742 samples from BanglaBeats

**Features**: 20 MFCC (Mel-Frequency Cepstral Coefficients) per sample

**Labels**:
- Language (English/Bangla)
- Genre (15 unique genres total)

Dataset location: `data/hybrid_music_dataset.csv`

---

##  Project Structure

```
project/
├── data/
│   ├── hybrid_music_dataset.csv    # Hybrid language dataset
│   ├── audio/                       # Audio files (if available)
│   └── lyrics/                      # Lyrics data (if available)
├── src/
│   ├── dataset.py                   # Dataset processing utilities
│   ├── vae.py                       # VAE model implementation
│   ├── clustering.py                # K-Means clustering & visualization
│   └── evaluation.py                # Evaluation metrics
├── notebooks/
│   └── exploratory.ipynb            # EDA + VAE training pipeline
├── results/
│   ├── vae_model.pth               # Trained VAE model
│   ├── latent_features.npy         # Extracted latent features
│   ├── clustering_metrics.csv      # Evaluation metrics
│   ├── metrics_comparison.png      # Metrics comparison plot
│   └── latent_visualization/       # t-SNE and UMAP plots
├── requirements.txt                 # Python dependencies
└── README.md                        # This file
```

---

## Model Architecture

### Variational Autoencoder (VAE)

**Encoder**:
```
Input (20) → Linear(128) → ReLU → Linear(64) → ReLU → [μ, log σ²] (10)
```

**Latent Space**: 10 dimensions

**Decoder**:
```
Latent (10) → Linear(64) → ReLU → Linear(128) → ReLU → Linear(20) → Output
```

**Loss Function**: 
```
Loss = Reconstruction Loss (MSE) + β * KL Divergence
```

### Baseline: PCA + K-Means

- PCA: Reduce original 20 MFCC features to 10 components
- K-Means: Cluster the reduced features

---

##  Evaluation Metrics

### Internal Clustering Metrics

1. **Silhouette Score** (range: [-1, 1], higher is better)
   - Measures how similar an object is to its own cluster compared to other clusters
   
2. **Calinski-Harabasz Index** (higher is better)
   - Ratio of between-cluster dispersion to within-cluster dispersion
   
3. **Davies-Bouldin Index** (lower is better)
   - Average similarity between each cluster and its most similar cluster

### External Validation (Optional)

- **Adjusted Rand Index (ARI)**: Agreement with ground truth genre labels
- **Normalized Mutual Information (NMI)**: Shared information with ground truth

---

##  Visualizations

The pipeline generates multiple visualizations in `results/latent_visualization/`:

1. **VAE Clustering**:
   - `vae_tsne.png`: t-SNE projection with cluster labels and ground truth genres
   - `vae_umap.png`: UMAP projection with cluster labels and ground truth genres
   - `vae_umap_language.png`: UMAP projection colored by language

2. **PCA Baseline**:
   - `pca_tsne.png`: t-SNE projection of PCA baseline
   - `pca_umap.png`: UMAP projection of PCA baseline

3. **Comparison**:
   - `comparison_tsne.png`: Side-by-side t-SNE comparison
   - `comparison_umap.png`: Side-by-side UMAP comparison

4. **Metrics**:
   - `metrics_comparison.png`: Bar chart comparing evaluation metrics

---

## Configuration

Key hyperparameters in `main.py`:

```python
CONFIG = {
    'latent_dim': 10,        # VAE latent space dimension
    'n_clusters': 8,         # Number of K-Means clusters
    'batch_size': 64,        # Training batch size
    'n_epochs': 50,          # Training epochs
    'learning_rate': 0.001,  # Adam optimizer learning rate
    'beta': 1.0,             # KL divergence weight
}
```

---

##  Results

After running the pipeline, check:

1. **Metrics**: `results/clustering_metrics.csv`
   - Detailed evaluation metrics for both methods

2. **Visualizations**: `results/latent_visualization/`
   - All t-SNE and UMAP plots

3. **Model**: `results/vae_model.pth`
   - Trained VAE weights (can be loaded for inference)

---

##  Usage Examples

### Run Individual Components

All components are in the notebook. You can run cells individually:

```python
# Example: Load dataset only
from src.vae import MusicDataset
dataset = MusicDataset('../data/hybrid_music_dataset.csv')

# Example: Load pretrained model
import torch
from src.vae import VAE
model = VAE(input_dim=20, latent_dim=10)
model.load_state_dict(torch.load('../results/vae_model.pth'))
model.eval()
```

---

##  Dependencies

Core libraries:
- `torch>=2.0.0`: Deep learning framework for VAE
- `scikit-learn>=1.3.0`: K-Means, PCA, evaluation metrics
- `numpy>=1.24.0`, `pandas>=2.0.0`: Data manipulation
- `matplotlib>=3.7.0`, `seaborn>=0.12.0`: Visualization
- `umap-learn>=0.5.3`: UMAP dimensionality reduction
- `tqdm>=4.65.0`: Progress bars

See `requirements.txt` for complete list.

---

##  Expected Outcomes

### Performance Expectations

Based on the hybrid music dataset:

1. **VAE typically outperforms PCA** on complex, non-linear patterns
2. **Silhouette scores** typically range from 0.2 to 0.5
3. **Calinski-Harabasz** higher values indicate better separation
4. **t-SNE/UMAP** should show distinct cluster formations

### Insights

- VAE learns non-linear latent representations
- Language differences (English vs Bangla) may be captured in latent space
- Genre patterns should be visible in visualizations
- Hybrid dataset provides diverse musical characteristics

---

##  Troubleshooting

### Common Issues

1. **CUDA out of memory**:
   - Reduce `batch_size` in CONFIG
   - Use CPU by setting device to 'cpu'

2. **Poor clustering results**:
   - Increase `n_epochs` for better VAE training
   - Adjust `latent_dim` or `n_clusters`
   - Try different `beta` values for KL weight

3. **Import errors**:
   - Ensure all dependencies are installed: `pip install -r requirements.txt`
   - Check Python version (3.8+ required)

---

##  References

- **VAE Paper**: Kingma & Welling (2013) - "Auto-Encoding Variational Bayes"
- **UMAP**: McInnes et al. (2018) - "UMAP: Uniform Manifold Approximation and Projection"
- **t-SNE**: van der Maaten & Hinton (2008) - "Visualizing Data using t-SNE"

---

## License

This project is for educational purposes as part of a Neural Networks course assignment.

---

##  Author

Neural Networks Course - Easy Task Implementation

---

##  Acknowledgments

- FMA (Free Music Archive) for English music dataset
- BanglaBeats for Bangla music dataset
- PyTorch team for the deep learning framework
- scikit-learn team for machine learning tools
