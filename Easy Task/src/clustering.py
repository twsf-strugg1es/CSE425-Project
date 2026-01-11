"""
Clustering Module for Music Feature Analysis
Implements K-Means clustering on VAE latent features and PCA baseline comparison.
Includes visualization using t-SNE and UMAP.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import umap
import matplotlib.pyplot as plt
import seaborn as sns


class MusicClustering:
    """
    Music clustering using K-Means on VAE latent features or PCA baseline.
    """
    
    def __init__(self, n_clusters=8, random_state=42):
        """
        Initialize clustering.
        
        Args:
            n_clusters: Number of clusters for K-Means
            random_state: Random seed for reproducibility
        """
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.kmeans_vae = None
        self.kmeans_pca = None
        self.pca = None
        self.vae_labels = None
        self.pca_labels = None
        self.vae_features = None
        self.pca_features = None
    
    def fit_kmeans_vae(self, latent_features):
        """
        Perform K-Means clustering on VAE latent features.
        
        Args:
            latent_features: VAE latent features (n_samples, latent_dim)
        
        Returns:
            Cluster labels
        """
        print(f"Performing K-Means clustering (k={self.n_clusters}) on VAE latent features...")
        
        self.vae_features = latent_features
        self.kmeans_vae = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        self.vae_labels = self.kmeans_vae.fit_predict(latent_features)
        
        print(f"Clustering complete. Found {self.n_clusters} clusters.")
        print(f"Cluster distribution: {np.bincount(self.vae_labels)}")
        
        return self.vae_labels
    
    def fit_pca_baseline(self, original_features, n_components=10):
        """
        Baseline: PCA + K-Means on original features.
        
        Args:
            original_features: Original MFCC features (n_samples, n_features)
            n_components: Number of PCA components (should match VAE latent_dim)
        
        Returns:
            Cluster labels
        """
        print(f"Performing PCA (n_components={n_components}) + K-Means baseline...")
        
        # Apply PCA
        self.pca = PCA(n_components=n_components, random_state=self.random_state)
        self.pca_features = self.pca.fit_transform(original_features)
        
        print(f"PCA explained variance ratio: {self.pca.explained_variance_ratio_.sum():.4f}")
        
        # Apply K-Means
        self.kmeans_pca = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=10
        )
        self.pca_labels = self.kmeans_pca.fit_predict(self.pca_features)
        
        print(f"Clustering complete. Found {self.n_clusters} clusters.")
        print(f"Cluster distribution: {np.bincount(self.pca_labels)}")
        
        return self.pca_labels
    
    def get_vae_cluster_labels(self):
        """Return VAE cluster labels."""
        return self.vae_labels
    
    def get_pca_cluster_labels(self):
        """Return PCA cluster labels."""
        return self.pca_labels


def visualize_tsne(features, labels, title="t-SNE Visualization", save_path=None,
                   true_labels=None, true_label_name="Genre"):
    """
    Visualize clusters using t-SNE dimensionality reduction.
    
    Args:
        features: Feature vectors (n_samples, n_features)
        labels: Cluster labels
        title: Plot title
        save_path: Path to save the plot
        true_labels: Optional ground truth labels for comparison
        true_label_name: Name for true labels (e.g., "Genre", "Language")
    """
    print("Performing t-SNE dimensionality reduction...")
    
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    features_2d = tsne.fit_transform(features)
    
    # Determine number of subplots
    n_plots = 2 if true_labels is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 6))
    
    if n_plots == 1:
        axes = [axes]
    
    # Plot cluster assignments
    scatter = axes[0].scatter(
        features_2d[:, 0], 
        features_2d[:, 1],
        c=labels,
        cmap='tab10',
        s=20,
        alpha=0.6
    )
    axes[0].set_title(f"{title} - Clusters")
    axes[0].set_xlabel("t-SNE Component 1")
    axes[0].set_ylabel("t-SNE Component 2")
    plt.colorbar(scatter, ax=axes[0], label="Cluster")
    
    # Plot true labels if provided
    if true_labels is not None:
        # Convert string labels to numeric if needed
        if isinstance(true_labels[0], str):
            unique_labels = sorted(list(set(true_labels)))
            label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
            numeric_labels = np.array([label_to_idx[label] for label in true_labels])
        else:
            numeric_labels = true_labels
        
        scatter2 = axes[1].scatter(
            features_2d[:, 0],
            features_2d[:, 1],
            c=numeric_labels,
            cmap='tab10',
            s=20,
            alpha=0.6
        )
        axes[1].set_title(f"{title} - True {true_label_name}")
        axes[1].set_xlabel("t-SNE Component 1")
        axes[1].set_ylabel("t-SNE Component 2")
        plt.colorbar(scatter2, ax=axes[1], label=true_label_name)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"t-SNE visualization saved to {save_path}")
    
    plt.close()
    
    return features_2d


def visualize_umap(features, labels, title="UMAP Visualization", save_path=None,
                   true_labels=None, true_label_name="Genre"):
    """
    Visualize clusters using UMAP dimensionality reduction.
    
    Args:
        features: Feature vectors (n_samples, n_features)
        labels: Cluster labels
        title: Plot title
        save_path: Path to save the plot
        true_labels: Optional ground truth labels for comparison
        true_label_name: Name for true labels (e.g., "Genre", "Language")
    """
    print("Performing UMAP dimensionality reduction...")
    
    reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
    features_2d = reducer.fit_transform(features)
    
    # Determine number of subplots
    n_plots = 2 if true_labels is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 6))
    
    if n_plots == 1:
        axes = [axes]
    
    # Plot cluster assignments
    scatter = axes[0].scatter(
        features_2d[:, 0],
        features_2d[:, 1],
        c=labels,
        cmap='tab10',
        s=20,
        alpha=0.6
    )
    axes[0].set_title(f"{title} - Clusters")
    axes[0].set_xlabel("UMAP Component 1")
    axes[0].set_ylabel("UMAP Component 2")
    plt.colorbar(scatter, ax=axes[0], label="Cluster")
    
    # Plot true labels if provided
    if true_labels is not None:
        # Convert string labels to numeric if needed
        if isinstance(true_labels[0], str):
            unique_labels = sorted(list(set(true_labels)))
            label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
            numeric_labels = np.array([label_to_idx[label] for label in true_labels])
        else:
            numeric_labels = true_labels
        
        scatter2 = axes[1].scatter(
            features_2d[:, 0],
            features_2d[:, 1],
            c=numeric_labels,
            cmap='tab10',
            s=20,
            alpha=0.6
        )
        axes[1].set_title(f"{title} - True {true_label_name}")
        axes[1].set_xlabel("UMAP Component 1")
        axes[1].set_ylabel("UMAP Component 2")
        plt.colorbar(scatter2, ax=axes[1], label=true_label_name)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"UMAP visualization saved to {save_path}")
    
    plt.close()
    
    return features_2d


def compare_visualizations(vae_features, vae_labels, pca_features, pca_labels,
                          method='umap', save_path=None):
    """
    Compare VAE and PCA clustering visualizations side by side.
    
    Args:
        vae_features: VAE latent features
        vae_labels: VAE cluster labels
        pca_features: PCA features
        pca_labels: PCA cluster labels
        method: Visualization method ('tsne' or 'umap')
        save_path: Path to save the plot
    """
    print(f"Creating comparison visualization using {method.upper()}...")
    
    # Reduce dimensions
    if method == 'tsne':
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        vae_2d = tsne.fit_transform(vae_features)
        pca_2d = tsne.fit_transform(pca_features)
    else:  # umap
        reducer = umap.UMAP(n_components=2, random_state=42, n_neighbors=15, min_dist=0.1)
        vae_2d = reducer.fit_transform(vae_features)
        pca_2d = reducer.fit_transform(pca_features)
    
    # Create side-by-side plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Plot VAE clustering
    scatter1 = axes[0].scatter(
        vae_2d[:, 0],
        vae_2d[:, 1],
        c=vae_labels,
        cmap='tab10',
        s=20,
        alpha=0.6
    )
    axes[0].set_title(f"VAE + K-Means ({method.upper()})")
    axes[0].set_xlabel(f"{method.upper()} Component 1")
    axes[0].set_ylabel(f"{method.upper()} Component 2")
    plt.colorbar(scatter1, ax=axes[0], label="Cluster")
    
    # Plot PCA clustering
    scatter2 = axes[1].scatter(
        pca_2d[:, 0],
        pca_2d[:, 1],
        c=pca_labels,
        cmap='tab10',
        s=20,
        alpha=0.6
    )
    axes[1].set_title(f"PCA + K-Means ({method.upper()})")
    axes[1].set_xlabel(f"{method.upper()} Component 1")
    axes[1].set_ylabel(f"{method.upper()} Component 2")
    plt.colorbar(scatter2, ax=axes[1], label="Cluster")
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison visualization saved to {save_path}")
    
    plt.close()


if __name__ == "__main__":
    # Test clustering module
    print("Testing clustering module...")
    
    # Create dummy data
    np.random.seed(42)
    vae_features = np.random.randn(200, 10)
    pca_features = np.random.randn(200, 10)
    
    # Initialize clustering
    clustering = MusicClustering(n_clusters=4)
    
    # Test VAE clustering
    vae_labels = clustering.fit_kmeans_vae(vae_features)
    print(f"VAE cluster labels shape: {vae_labels.shape}")
    
    # Test PCA baseline
    original_features = np.random.randn(200, 20)
    pca_labels = clustering.fit_pca_baseline(original_features, n_components=10)
    print(f"PCA cluster labels shape: {pca_labels.shape}")
    
    # Test visualizations
    print("\nTesting visualization functions...")
    visualize_tsne(vae_features, vae_labels, title="Test t-SNE")
    visualize_umap(vae_features, vae_labels, title="Test UMAP")
    compare_visualizations(vae_features, vae_labels, pca_features, pca_labels, method='umap')
    
    print("\nClustering module test completed successfully!")
