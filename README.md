# Hard Task: Conditional VAE for Multi-Modal Music Clustering

Implementation of Conditional Variational Autoencoder (CVAE) / Beta-VAE for hybrid language music clustering using multi-modal inputs: audio, lyrics, and genre information.

## Project Overview

This project implements the **Hard Task** requirements from the Neural Networks course project:
- **Conditional VAE (CVAE)** with Beta-VAE variant for disentangled latent representations
- **Multi-modal clustering** combining audio (MFCC features), lyrics (embeddings), and genre information
- **Comprehensive evaluation** using Silhouette Score, NMI, ARI, and Cluster Purity
- **Detailed visualizations** of latent space, cluster distributions, and valence-arousal space

## Dataset

Uses the **MERGE Bimodal Complete** dataset with:
- 2,216 audio-lyrics pairs
- Audio: 30-second MP3 clips
- Lyrics: Text files
- Metadata: Genre labels, valence-arousal values, moods, themes

## Repository Structure

```
Hard Task/
├── data/                          # Dataset (created by data preparation)
│   ├── audio/                     # Audio files (MP3)
│   ├── lyrics/                    # Lyrics files (TXT)
│   └── metadata/                  # Metadata CSVs and vocabularies
├── src/                           # Source code
│   ├── config.py                  # Configuration dataclasses
│   ├── data_preparation.py        # Data reorganization utility
│   ├── dataset.py                 # Multi-modal dataset loader
│   ├── vae.py                     # CVAE/Beta-VAE architecture
│   ├── train.py                   # Training script
│   ├── clustering.py              # Clustering algorithms
│   ├── evaluation.py              # Evaluation metrics
│   └── visualization.py           # Visualization utilities
├── results/                       # Results (created during training)
│   ├── checkpoints/               # Model checkpoints
│   ├── latent_visualization/      # Visualization outputs
│   └── clustering_metrics.csv     # Evaluation metrics
├── logs/                          # Training logs
│   └── tensorboard/               # TensorBoard logs
├── notebooks/                     # Jupyter notebooks
│   └── exploratory.ipynb          # Data exploration
├── README.md                      # This file
└── requirements.txt               # Python dependencies
```

## Dataset Download

⚠️ **Note**: The dataset is not included in this repository due to size constraints.

To obtain the **MERGE Bimodal Complete** dataset:

1. **Download the dataset** from one of these sources:
   - [MERGE Dataset Official Page](https://github.com/MTG/MERGE) (if available)
   - Use the original MERGE Bimodal Complete dataset provided for the course

2. **Expected dataset structure**:
   ```
   MERGE_Bimodal_Complete/
   ├── MERGE_Bimodal_Complete/
   │   ├── Q1/
   │   │   ├── audio/
   │   │   └── lyrics/
   │   ├── Q2/
   │   │   ├── audio/
   │   │   └── lyrics/
   │   ├── Q3/
   │   │   ├── audio/
   │   │   └── lyrics/
   │   ├── Q4/
   │   │   ├── audio/
   │   │   └── lyrics/
   │   └── merge_bimodal_complete_metadata.csv
   ```

3. **Place the dataset** in the parent directory of this project or adjust the `--source` path in the preparation step below.

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Prepare the dataset:
```bash
python src/data_preparation.py --source MERGE_Bimodal_Complete/MERGE_Bimodal_Complete --target data
```

This will:
- Copy audio files from Q1-Q4 to flat structure
- Copy lyrics files from Q1-Q4 to flat structure
- Process metadata and create genre vocabulary
- Create train/val/test splits (70/15/15)

## Usage

### 1. Training

Train the CVAE model:

```bash
python src/train.py --data_dir data --epochs 100 --batch_size 32 --latent_dim 128 --beta 4.0
```

Key arguments:
- `--data_dir`: Data directory (default: 'data')
- `--epochs`: Number of training epochs (default: 100)
- `--batch_size`: Batch size (default: 32)
- `--latent_dim`: Latent space dimension (default: 128)
- `--beta`: Beta parameter for Beta-VAE (default: 4.0)
- `--config`: Path to JSON config file (optional)

Monitor training with TensorBoard:
```bash
tensorboard --logdir logs/tensorboard
```

**Note on Model Checkpoints:**
The trained model checkpoint (`results/checkpoints/best_model.pt`) is **not included** in this repository due to its large size (>600MB). To generate the checkpoint:
1. Follow the training steps above
2. The model will be automatically saved to `results/checkpoints/best_model.pt`
3. Training takes approximately 2-3 hours on a GPU

All **evaluation results, metrics, and visualizations** are already included in the `results/` folder, so you can review the project outcomes without retraining.

### 2. Clustering

Extract latent codes and perform clustering:

```bash
python src/clustering.py --checkpoint results/checkpoints/best_model.pt --data_dir data --output_dir results --split test
```

This will:
- Extract latent codes from the test set
- Perform K-Means, Agglomerative, and DBSCAN clustering
- Apply t-SNE and UMAP dimensionality reduction
- Save results to `results/clustering_results.csv`

### 3. Evaluation

Evaluate clustering quality:

```bash
python src/evaluation.py --results_dir results --compare_baselines
```

This computes:
- **Silhouette Score**: Cluster cohesion and separation
- **Davies-Bouldin Index**: Average cluster similarity
- **Calinski-Harabasz Index**: Between/within cluster variance ratio
- **Adjusted Rand Index (ARI)**: Agreement with genre labels
- **Normalized Mutual Information (NMI)**: Mutual information with labels
- **Cluster Purity**: Dominant genre per cluster

### 4. Visualization

Generate visualizations:

```bash
python src/visualization.py --results_dir results --data_dir data --output_dir results/latent_visualization
```

Creates:
- t-SNE and UMAP latent space plots
- Cluster genre distribution bar charts
- Valence-arousal space colored by clusters
- Training curves (loss, KL divergence)

## Model Architecture

### Conditional VAE (CVAE)

**Encoders:**
- **Audio Encoder**: Processes MFCC features → latent mean & variance
  - Input: [batch, 40, 1293] (40 MFCCs, 30 seconds)
  - Hidden layers: [512, 256, 128]
  - Output: [batch, latent_dim]

- **Lyrics Encoder**: Processes text embeddings → latent mean & variance
  - Input: [batch, 300] (TF-IDF/Word2Vec embeddings)
  - Hidden layers: [256, 128]
  - Output: [batch, latent_dim]

**Fusion**: Average of audio and lyrics latent distributions

**Decoder:**
- Conditioned on genre embedding + valence + arousal
- Reconstructs both audio and lyrics
- Hidden layers: [128, 256, 512]

**Loss Function:**
```
Total Loss = Reconstruction Loss + β * KL Divergence
```

Where β = 4.0 for Beta-VAE (disentanglement)

## Configuration

Default hyperparameters (see `src/config.py`):

```python
Audio:
  - sample_rate: 22050 Hz
  - n_mfcc: 40
  - duration: 30 seconds

Model:
  - latent_dim: 128
  - beta: 4.0 (Beta-VAE)
  - dropout: 0.2

Training:
  - batch_size: 32
  - learning_rate: 1e-4
  - num_epochs: 100
  - KL annealing: 20 epochs

Clustering:
  - K-Means: 10 clusters
  - Agglomerative: 10 clusters
  - DBSCAN: eps=0.5, min_samples=5
```

## Results

After training and evaluation, you will find:

1. **Model Checkpoints**: `results/checkpoints/best_model.pt`
2. **Clustering Results**: `results/clustering_results.csv`
3. **Evaluation Metrics**: `results/clustering_metrics.csv`
4. **Visualizations**: `results/latent_visualization/*.png`
5. **TensorBoard Logs**: `logs/tensorboard/`

## Key Features

- Multi-modal fusion of audio and lyrics
- Genre-conditioned generation
- Beta-VAE for disentangled representations
- KL divergence annealing for stable training
- Multiple clustering algorithms
- Comprehensive evaluation metrics
- Rich visualizations

## Requirements

See `requirements.txt` for full list. Key dependencies:
- PyTorch >= 2.0.0
- librosa >= 0.10.0
- scikit-learn >= 1.3.0
- umap-learn >= 0.5.0
- matplotlib, seaborn
- tensorboard

## Notes

- **No emojis** are used in any code files
- Data is organized in **flat structure** (not by genre folders)
- Genre information is stored as **metadata** for conditioning
- Training can be monitored in real-time with TensorBoard
- All random seeds are set for reproducibility

## Citation

Dataset: MERGE Bimodal Complete
Project: Neural Networks Course - Hard Task Implementation
