# Unsupervised Music Clustering with Multi-Modal VAEs (Medium Task)

This project implements an unsupervised learning pipeline for clustering music tracks using joint latent representations of Audio and Lyrics features.

## 🚀 Features
- **Multi-Modal Feature Fusion**: Combines MFCC, Mel-Spectrogram, and Chroma (Audio) with BERT-based embeddings (Lyrics).
- **VAE Architectures**: Implementation of standard VAE and Beta-VAE with deep MLP structures.
- **Advanced Clustering**: K-Means, Spectral, and Agglomerative clustering on the learned latent space.
- **Comprehensive Metrics**: Silhouette Score, Davies-Bouldin, ARI, and NMI.
- **Visualizations**: UMAP latent space projections and training history plots.

## 📊 Dataset Details
This project utilizes the **MERGE_Bimodal_Complete** dataset, which provides synchronized audio and lyrics data.

- **Total Samples**: 2,216 matched Audio-Lyric pairs.
- **Audio**: 30s clips sampled at 22,050Hz, features extracted include MFCC, Mel-Spectrogram, and Chroma.
- **Lyrics**: Raw text processed via `all-MiniLM-L6-v2` Sentence Transformer into 384-dimensional embeddings.
- **External Loading**: Raw audio and lyrics files are loaded from the project root's `MERGE_Bimodal_Complete/` directory via absolute paths configured in `src/config.py`.

## 📁 Project Structure
```
project/
├── data/               # Metadata and Category labels.
│   └── categories.txt  # Quadrant labels (Q1-Q4)
├── notebooks/
│   └── exploratory.ipynb
├── src/
│   ├── config.py       # Configuration & Hyperparameters
│   ├── dataset.py      # Multi-modal loading & feature extraction
│   ├── vae.py          # Model architecture
│   ├── clustering.py   # Clustering algorithms
│   ├── evaluation.py   # Metric calculation
│   ├── visualize.py    # Plotting utilities
│   └── train.py        # Main pipeline execution
├── results/            # Outputs (Plots, Metrics)
└── requirements.txt    # Dependencies
```

## 🛠️ Setup
1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Pipeline**:
   ```bash
   cd src
   python train.py
   ```

## 📊 Outputs
- `results/latent_visualization/`: Latent space plots for each clustering method.
- `results/training_history.png`: Loss curves.
- `results/clustering_metrics.csv`: Performance metrics summary.
- `models/vae_model.pth`: Trained model weights.
