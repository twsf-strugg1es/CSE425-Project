import matplotlib.pyplot as plt
import seaborn as sns
import umap
from sklearn.manifold import TSNE
import numpy as np
from config import config

def plot_latent_space(latent_features, labels, save_path, method='umap'):
    plt.figure(figsize=(10, 8))
    if method == 'umap':
        reducer = umap.UMAP(random_state=42)
    else:
        reducer = TSNE(random_state=42)
        
    projections = reducer.fit_transform(latent_features)
    
    sns.scatterplot(
        x=projections[:, 0], y=projections[:, 1],
        hue=labels, palette='viridis', legend='full'
    )
    plt.title(f'Latent Space Visualization ({method.upper()})')
    plt.savefig(save_path)
    plt.close()

def plot_training_history(losses, save_path):
    plt.figure(figsize=(10, 6))
    plt.plot(losses['recon'], label='Reconstruction Loss')
    plt.plot(losses['kl'], label='KL Divergence')
    plt.plot(losses['total'], label='Total Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.legend()
    plt.title('VAE Training History')
    plt.savefig(save_path)
    plt.close()
