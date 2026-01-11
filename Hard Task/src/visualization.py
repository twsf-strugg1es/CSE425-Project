"""
Visualization utilities for latent space and clustering results.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Optional, List, Tuple
import json


class Visualizer:
    """Visualization utilities for VAE and clustering results."""
    
    def __init__(self, output_dir: str = 'results/latent_visualization'):
        """
        Initialize visualizer.
        
        Args:
            output_dir: Directory to save visualizations
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Set style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (12, 8)
        plt.rcParams['font.size'] = 10
        
    def plot_latent_space_2d(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray,
        title: str = 'Latent Space Visualization',
        label_names: Optional[List[str]] = None,
        filename: str = 'latent_space_2d.png'
    ):
        """
        Plot 2D latent space with color-coded labels.
        
        Args:
            embeddings: 2D embeddings [n_samples, 2]
            labels: Labels for coloring [n_samples]
            title: Plot title
            label_names: Optional names for labels
            filename: Output filename
        """
        plt.figure(figsize=(12, 10))
        
        unique_labels = np.unique(labels)
        n_labels = len(unique_labels)
        
        # Create color map
        colors = plt.cm.tab20(np.linspace(0, 1, n_labels))
        
        for i, label in enumerate(unique_labels):
            mask = labels == label
            label_name = label_names[label] if label_names else f'Cluster {label}'
            
            plt.scatter(
                embeddings[mask, 0],
                embeddings[mask, 1],
                c=[colors[i]],
                label=label_name,
                alpha=0.6,
                s=50
            )
            
        plt.xlabel('Dimension 1')
        plt.ylabel('Dimension 2')
        plt.title(title)
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', ncol=2)
        plt.tight_layout()
        
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visualization to {output_path}")
        
    def plot_cluster_distribution(
        self,
        cluster_labels: np.ndarray,
        genre_labels: np.ndarray,
        genre_vocab: dict,
        filename: str = 'cluster_genre_distribution.png'
    ):
        """
        Plot genre distribution within each cluster.
        
        Args:
            cluster_labels: Cluster assignments [n_samples]
            genre_labels: Multi-hot genre labels [n_samples, n_genres]
            genre_vocab: Dictionary mapping genre names to indices
            filename: Output filename
        """
        # Reverse genre vocabulary
        idx_to_genre = {v: k for k, v in genre_vocab.items()}
        
        unique_clusters = np.unique(cluster_labels)
        n_clusters = len(unique_clusters)
        
        # Create subplots
        fig, axes = plt.subplots(
            (n_clusters + 2) // 3, 3,
            figsize=(18, 6 * ((n_clusters + 2) // 3))
        )
        axes = axes.flatten() if isinstance(axes, np.ndarray) else np.array([axes])
        
        for i, cluster in enumerate(unique_clusters):
            if i >= len(axes):
                break
                
            # Get samples in this cluster
            cluster_mask = cluster_labels == cluster
            cluster_genres = genre_labels[cluster_mask]
            
            # Count genres
            genre_counts = cluster_genres.sum(axis=0)
            
            # Get top 10 genres
            top_indices = np.argsort(genre_counts)[-10:][::-1]
            top_genres = [idx_to_genre.get(idx, f'Genre {idx}') for idx in top_indices]
            top_counts = genre_counts[top_indices]
            
            # Plot
            axes[i].barh(range(len(top_genres)), top_counts)
            axes[i].set_yticks(range(len(top_genres)))
            axes[i].set_yticklabels(top_genres)
            axes[i].set_xlabel('Count')
            axes[i].set_title(f'Cluster {cluster} (n={cluster_mask.sum()})')
            axes[i].invert_yaxis()
            
        # Hide unused subplots
        for i in range(n_clusters, len(axes)):
            axes[i].axis('off')
            
        plt.tight_layout()
        
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved cluster distribution to {output_path}")
        
    def plot_valence_arousal_distribution(
        self,
        valence: np.ndarray,
        arousal: np.ndarray,
        cluster_labels: np.ndarray,
        filename: str = 'valence_arousal_clusters.png'
    ):
        """
        Plot valence-arousal space colored by clusters.
        
        Args:
            valence: Valence values [n_samples]
            arousal: Arousal values [n_samples]
            cluster_labels: Cluster assignments [n_samples]
            filename: Output filename
        """
        plt.figure(figsize=(12, 10))
        
        unique_clusters = np.unique(cluster_labels)
        colors = plt.cm.tab20(np.linspace(0, 1, len(unique_clusters)))
        
        for i, cluster in enumerate(unique_clusters):
            mask = cluster_labels == cluster
            plt.scatter(
                valence[mask],
                arousal[mask],
                c=[colors[i]],
                label=f'Cluster {cluster}',
                alpha=0.6,
                s=50
            )
            
        plt.xlabel('Valence')
        plt.ylabel('Arousal')
        plt.title('Valence-Arousal Space by Cluster')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved valence-arousal plot to {output_path}")
        
    def plot_confusion_matrix(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray,
        label_names: Optional[List[str]] = None,
        filename: str = 'confusion_matrix.png'
    ):
        """
        Plot confusion matrix between true and predicted labels.
        
        Args:
            true_labels: Ground truth labels [n_samples]
            pred_labels: Predicted cluster labels [n_samples]
            label_names: Optional names for labels
            filename: Output filename
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(true_labels, pred_labels)
        
        plt.figure(figsize=(14, 12))
        sns.heatmap(
            cm,
            annot=True,
            fmt='d',
            cmap='Blues',
            xticklabels=label_names if label_names else range(cm.shape[1]),
            yticklabels=label_names if label_names else range(cm.shape[0])
        )
        plt.xlabel('Predicted Cluster')
        plt.ylabel('True Genre')
        plt.title('Confusion Matrix: Genre vs Cluster')
        plt.tight_layout()
        
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved confusion matrix to {output_path}")
        
    def plot_training_curves(
        self,
        log_dir: str,
        filename: str = 'training_curves.png'
    ):
        """
        Plot training curves from TensorBoard logs.
        
        Args:
            log_dir: TensorBoard log directory
            filename: Output filename
        """
        from tensorboard.backend.event_processing import event_accumulator
        
        log_dir = Path(log_dir)
        
        # Find event files
        event_files = list(log_dir.glob('events.out.tfevents.*'))
        
        if not event_files:
            print(f"No TensorBoard event files found in {log_dir}")
            return
            
        # Load events
        ea = event_accumulator.EventAccumulator(str(event_files[0]))
        ea.Reload()
        
        # Get available tags
        tags = ea.Tags()['scalars']
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 12))
        axes = axes.flatten()
        
        plot_tags = [
            ('train/loss', 'Training Loss'),
            ('val/loss', 'Validation Loss'),
            ('train/recon_loss', 'Reconstruction Loss'),
            ('train/kl_loss', 'KL Divergence')
        ]
        
        for i, (tag, title) in enumerate(plot_tags):
            if tag in tags and i < len(axes):
                events = ea.Scalars(tag)
                steps = [e.step for e in events]
                values = [e.value for e in events]
                
                axes[i].plot(steps, values)
                axes[i].set_xlabel('Step')
                axes[i].set_ylabel('Value')
                axes[i].set_title(title)
                axes[i].grid(True, alpha=0.3)
                
        plt.tight_layout()
        
        output_path = self.output_dir / filename
        plt.savefig(output_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Saved training curves to {output_path}")
        
    def create_all_visualizations(
        self,
        results_dir: str,
        data_dir: str
    ):
        """
        Create all standard visualizations.
        
        Args:
            results_dir: Directory with clustering results
            data_dir: Data directory
        """
        results_dir = Path(results_dir)
        data_dir = Path(data_dir)
        
        print("Creating visualizations...")
        
        # Load data
        latent_codes = np.load(results_dir / 'latent_codes.npy')
        genre_labels = np.load(results_dir / 'genre_labels.npy')
        clustering_results = pd.read_csv(results_dir / 'clustering_results.csv')
        
        # Load genre vocabulary
        with open(data_dir / 'metadata' / 'genre_vocabulary.json', 'r') as f:
            genre_vocab = json.load(f)
            
        # Load embeddings if available
        if (results_dir / 'tsne_embeddings.npy').exists():
            tsne_embeddings = np.load(results_dir / 'tsne_embeddings.npy')
            
            # Plot t-SNE for each clustering algorithm
            for col in clustering_results.columns:
                if col.startswith('cluster_'):
                    algo_name = col.replace('cluster_', '')
                    labels = clustering_results[col].values
                    
                    self.plot_latent_space_2d(
                        tsne_embeddings,
                        labels,
                        f't-SNE Visualization - {algo_name}',
                        filename=f'tsne_{algo_name}.png'
                    )
                    
        if (results_dir / 'umap_embeddings.npy').exists():
            umap_embeddings = np.load(results_dir / 'umap_embeddings.npy')
            
            # Plot UMAP for each clustering algorithm
            for col in clustering_results.columns:
                if col.startswith('cluster_'):
                    algo_name = col.replace('cluster_', '')
                    labels = clustering_results[col].values
                    
                    self.plot_latent_space_2d(
                        umap_embeddings,
                        labels,
                        f'UMAP Visualization - {algo_name}',
                        filename=f'umap_{algo_name}.png'
                    )
                    
        # Plot cluster distributions
        for col in clustering_results.columns:
            if col.startswith('cluster_'):
                algo_name = col.replace('cluster_', '')
                labels = clustering_results[col].values
                
                self.plot_cluster_distribution(
                    labels,
                    genre_labels,
                    genre_vocab,
                    filename=f'cluster_distribution_{algo_name}.png'
                )
                
        # Plot valence-arousal
        if 'valence' in clustering_results.columns:
            for col in clustering_results.columns:
                if col.startswith('cluster_'):
                    algo_name = col.replace('cluster_', '')
                    labels = clustering_results[col].values
                    
                    self.plot_valence_arousal_distribution(
                        clustering_results['valence'].values,
                        clustering_results['arousal'].values,
                        labels,
                        filename=f'valence_arousal_{algo_name}.png'
                    )
                    
        print("All visualizations created!")


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Create visualizations')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory with clustering results')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Data directory')
    parser.add_argument('--output_dir', type=str, default='results/latent_visualization',
                       help='Output directory for visualizations')
    
    args = parser.parse_args()
    
    visualizer = Visualizer(args.output_dir)
    visualizer.create_all_visualizations(args.results_dir, args.data_dir)


if __name__ == '__main__':
    main()
