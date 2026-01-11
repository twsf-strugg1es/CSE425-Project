# Music Clustering with Variational Autoencoders

This project explores music clustering using Variational Autoencoder (VAE) architectures. The repository is divided into three distinct tasks of increasing complexity, focusing on feature extraction and unsupervised organization of music data.

## Project Tasks

### Easy Task: Hybrid Language Clustering
Focuses on a standard VAE implementation for a hybrid dataset of English and Bangla music. It uses MFCC features for input and performs K-Means clustering on the learned latent space, comparing results against a PCA baseline.

### Medium Task: Multi-Modal Feature Fusion
Implements Multi-Modal VAEs and Beta-VAEs to fuse audio features (MFCC, Mel-Spectrogram, Chroma) with lyrics embeddings. This task utilizes the MERGE Bimodal dataset and applies various clustering algorithms like Spectral and Agglomerative clustering.

### Hard Task: Conditional Multi-Modal VAE
Introduces Conditional VAE (CVAE) and Beta-VAE variants for disentangled latent representations. The model is conditioned on genre, valence, and arousal metadata to perform sophisticated multi-modal clustering on the MERGE Bimodal dataset.

## Repository Structure

The project is organized into three main folders, each containing its own source code, results, and specific documentation:
- **Easy Task**: VAE for English and Bangla music.
- **Medium Task**: Multi-modal fusion on audio and lyrics.
- **Hard Task**: Conditional and disentangled multi-modal representations.

Each folder contains a detailed README and a requirements.txt file for setup.
