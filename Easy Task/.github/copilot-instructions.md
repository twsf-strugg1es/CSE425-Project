# AI Agent Instructions for VAE Music Clustering Project

## Project Overview
This is a **research/academic project** implementing a Variational Autoencoder (VAE) for music clustering on a hybrid language dataset (English + Bangla songs). The project compares VAE-based clustering against a PCA baseline using standard clustering metrics.

## Architecture & Data Flow

### Core Pipeline (Notebook-Driven)
All execution happens in [notebooks/exploratory.ipynb](notebooks/exploratory.ipynb):
1. **Cells 1-12**: EDA on `data/hybrid_music_dataset.csv` (2,742 samples, 20 MFCC features)
2. **Cells 13-20**: VAE training → latent extraction → clustering → evaluation → visualization

### Module Responsibilities
- **[src/vae.py](src/vae.py)**: Contains `MusicDataset` (with z-score normalization) and `VAE` model (20→128→64→10 latent dims)
- **[src/clustering.py](src/clustering.py)**: `MusicClustering` class handles K-Means on VAE/PCA features, t-SNE/UMAP visualization
- **[src/evaluation.py](src/evaluation.py)**: Computes Silhouette Score, Calinski-Harabasz, Davies-Bouldin indices
- **[src/dataset.py](src/dataset.py)**: One-time preprocessing script (already executed, dataset exists)

### Key Design Decisions
- **Latent dimension is 10** to match PCA baseline (fair comparison)
- **VAE loss = MSE reconstruction + β×KL divergence** (β=1.0 default)
- **Dataset features are z-score normalized** in `MusicDataset.__init__`
- **No audio processing**: Works directly with pre-extracted MFCC features in CSV

## Critical Development Workflows

### Running the Pipeline
```powershell
# Install dependencies (first time only)
& F:/.venv/Scripts/python.exe -m pip install -r requirements.txt

# Launch Jupyter
& F:/.venv/Scripts/jupyter notebook notebooks/exploratory.ipynb
```
Then run cells 13-20 sequentially. Training takes ~10-15 min on CPU.

### Results Output
After running, check `results/` for:
- `vae_model.pth`: Trained model checkpoint
- `latent_features.npy`: Extracted 10D features for all samples
- `clustering_metrics.csv`: Comparison table (VAE vs PCA)
- `latent_visualization/*.png`: t-SNE and UMAP cluster plots

### Debugging Training Issues
- **Model not learning**: Check β parameter in cell 15 (try 0.5 for stronger reconstruction focus)
- **Memory errors**: Reduce batch size in cell 14 (default is 32)
- **Poor clustering**: Verify features normalized in `MusicDataset` (mean=0, std=1)

## Project-Specific Conventions

### File Modifications
- **Never edit [src/dataset.py](src/dataset.py)**: Dataset preprocessing is complete (hybrid_music_dataset.csv exists)
- **Modular functions**: VAE training uses `train_vae()` function, not class methods
- **Device handling**: Check `device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')` in notebook cells

### Code Patterns
- **Latent extraction**: Use `model.encode(x)` not `model.forward()` (returns mean only, no sampling)
- **Cluster count**: Default k=8 chosen based on genre distribution (15 genres → reasonable merge)
- **Metric interpretation**: 
  - Silhouette > 0.3 = acceptable clustering
  - Davies-Bouldin < 1.0 = good cluster separation

### Naming Conventions
- Feature columns: `mfcc1` to `mfcc20` (1-indexed, not 0-indexed)
- Labels: `language` (english/bangla), `genre` (15 unique values)
- Model files: `vae_model.pth` (not `model.pth` or `checkpoint.pth`)

## Integration Points

### External Dependencies
- **PyTorch**: Core VAE implementation
- **scikit-learn**: K-Means, PCA, and all evaluation metrics
- **umap-learn**: UMAP dimensionality reduction (not sklearn's UMAP)

### Cross-Module Communication
- `MusicDataset` in [src/vae.py](src/vae.py) is used by both notebook and could be imported by other modules
- Clustering expects features as numpy arrays (convert PyTorch tensors with `.cpu().numpy()`)
- All visualization functions in [src/clustering.py](src/clustering.py) save to `results/latent_visualization/`

### Data Format Contracts
- CSV structure: 20 MFCC columns + `language` + `genre`
- VAE latent features: `(n_samples, 10)` numpy array
- Cluster labels: 1D numpy array with values 0 to k-1

## Common Pitfalls
- **Don't train VAE outside notebook**: Loss tracking and device handling are notebook-specific
- **Clustering before extraction**: Must run cell 16 (latent extraction) before cell 17 (clustering)
- **Results directory**: Created automatically by `os.makedirs(exist_ok=True)` in notebook
- **Random seeds**: Set to 42 everywhere for reproducibility (VAE, K-Means, PCA, splits)

## Quick Reference
- **Modify VAE architecture**: Edit [src/vae.py](src/vae.py) lines 90-105 (encoder/decoder)
- **Change cluster count**: Update `n_clusters=8` in notebook cell 17
- **Add evaluation metrics**: Extend `evaluate_clustering()` in [src/evaluation.py](src/evaluation.py)
- **New visualizations**: Add methods to `MusicClustering` class in [src/clustering.py](src/clustering.py)
