"""
Clustering algorithms for latent space analysis.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.manifold import TSNE
from umap import UMAP
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm

from vae import CVAE
from dataset import create_dataloaders
from config import Config


class LatentSpaceClusterer:
    """Clustering in VAE latent space."""
    
    def __init__(
        self,
        model: CVAE,
        device: torch.device,
        config: Config
    ):
        """
        Initialize clusterer.
        
        Args:
            model: Trained CVAE model
            device: Device to run on
            config: Configuration
        """
        self.model = model
        self.device = device
        self.config = config
        self.model.eval()
        
    def extract_latent_codes(
        self,
        dataloader: torch.utils.data.DataLoader
    ) -> Tuple[np.ndarray, List[str], np.ndarray, np.ndarray]:
        """
        Extract latent codes from dataset.
        
        Args:
            dataloader: DataLoader
            
        Returns:
            Tuple of (latent_codes, sample_ids, genre_labels, va_values)
        """
        latent_codes = []
        sample_ids = []
        genre_labels = []
        va_values = []
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Extracting latent codes'):
                audio = batch['audio'].to(self.device)
                lyrics = batch['lyrics'].to(self.device)
                
                # Encode to latent space
                mu, _ = self.model.encode(audio, lyrics)
                
                latent_codes.append(mu.cpu().numpy())
                sample_ids.extend(batch['audio_ids'])
                genre_labels.append(batch['genre'].cpu().numpy())
                
                # Store valence-arousal
                va = torch.cat([batch['valence'], batch['arousal']], dim=1)
                va_values.append(va.cpu().numpy())
                
        # Concatenate all batches
        latent_codes = np.concatenate(latent_codes, axis=0)
        genre_labels = np.concatenate(genre_labels, axis=0)
        va_values = np.concatenate(va_values, axis=0)
        
        return latent_codes, sample_ids, genre_labels, va_values
        
    def kmeans_clustering(
        self,
        latent_codes: np.ndarray,
        n_clusters: int = 10
    ) -> np.ndarray:
        """
        Perform K-Means clustering.
        
        Args:
            latent_codes: Latent codes [n_samples, latent_dim]
            n_clusters: Number of clusters
            
        Returns:
            Cluster assignments [n_samples]
        """
        print(f"Running K-Means with {n_clusters} clusters...")
        
        kmeans = KMeans(
            n_clusters=n_clusters,
            init=self.config.clustering.kmeans_init,
            n_init=self.config.clustering.kmeans_n_init,
            random_state=self.config.seed
        )
        
        labels = kmeans.fit_predict(latent_codes)
        
        return labels
        
    def agglomerative_clustering(
        self,
        latent_codes: np.ndarray,
        n_clusters: int = 10
    ) -> np.ndarray:
        """
        Perform Agglomerative clustering.
        
        Args:
            latent_codes: Latent codes [n_samples, latent_dim]
            n_clusters: Number of clusters
            
        Returns:
            Cluster assignments [n_samples]
        """
        print(f"Running Agglomerative clustering with {n_clusters} clusters...")
        
        agg = AgglomerativeClustering(
            n_clusters=n_clusters,
            linkage=self.config.clustering.linkage
        )
        
        labels = agg.fit_predict(latent_codes)
        
        return labels
        
    def dbscan_clustering(
        self,
        latent_codes: np.ndarray
    ) -> np.ndarray:
        """
        Perform DBSCAN clustering.
        
        Args:
            latent_codes: Latent codes [n_samples, latent_dim]
            
        Returns:
            Cluster assignments [n_samples]
        """
        print("Running DBSCAN clustering...")
        
        dbscan = DBSCAN(
            eps=self.config.clustering.eps,
            min_samples=self.config.clustering.min_samples
        )
        
        labels = dbscan.fit_predict(latent_codes)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        print(f"DBSCAN found {n_clusters} clusters and {n_noise} noise points")
        
        return labels
        
    def reduce_dimensions_tsne(
        self,
        latent_codes: np.ndarray
    ) -> np.ndarray:
        """
        Reduce dimensions using t-SNE.
        
        Args:
            latent_codes: Latent codes [n_samples, latent_dim]
            
        Returns:
            2D embeddings [n_samples, 2]
        """
        print("Running t-SNE dimensionality reduction...")
        
        tsne = TSNE(
            n_components=2,
            perplexity=self.config.clustering.tsne_perplexity,
            random_state=self.config.seed
        )
        
        embeddings = tsne.fit_transform(latent_codes)
        
        return embeddings
        
    def reduce_dimensions_umap(
        self,
        latent_codes: np.ndarray
    ) -> np.ndarray:
        """
        Reduce dimensions using UMAP.
        
        Args:
            latent_codes: Latent codes [n_samples, latent_dim]
            
        Returns:
            2D embeddings [n_samples, 2]
        """
        print("Running UMAP dimensionality reduction...")
        
        umap = UMAP(
            n_components=2,
            n_neighbors=self.config.clustering.umap_n_neighbors,
            random_state=self.config.seed
        )
        
        embeddings = umap.fit_transform(latent_codes)
        
        return embeddings
        
    def cluster_and_save(
        self,
        dataloader: torch.utils.data.DataLoader,
        output_dir: str
    ) -> Dict[str, np.ndarray]:
        """
        Extract latent codes, perform clustering, and save results.
        
        Args:
            dataloader: DataLoader
            output_dir: Output directory
            
        Returns:
            Dictionary of clustering results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract latent codes
        latent_codes, sample_ids, genre_labels, va_values = self.extract_latent_codes(dataloader)
        
        print(f"Extracted {len(latent_codes)} latent codes of dimension {latent_codes.shape[1]}")
        
        # Save latent codes
        np.save(output_dir / 'latent_codes.npy', latent_codes)
        
        # Perform clustering with different algorithms
        results = {}
        
        if 'kmeans' in self.config.clustering.algorithms:
            kmeans_labels = self.kmeans_clustering(
                latent_codes,
                self.config.clustering.n_clusters_kmeans
            )
            results['kmeans'] = kmeans_labels
            
        if 'agglomerative' in self.config.clustering.algorithms:
            agg_labels = self.agglomerative_clustering(
                latent_codes,
                self.config.clustering.n_clusters_agglomerative
            )
            results['agglomerative'] = agg_labels
            
        if 'dbscan' in self.config.clustering.algorithms:
            dbscan_labels = self.dbscan_clustering(latent_codes)
            results['dbscan'] = dbscan_labels
            
        # Dimensionality reduction
        if self.config.clustering.use_tsne:
            tsne_embeddings = self.reduce_dimensions_tsne(latent_codes)
            np.save(output_dir / 'tsne_embeddings.npy', tsne_embeddings)
            
        if self.config.clustering.use_umap:
            umap_embeddings = self.reduce_dimensions_umap(latent_codes)
            np.save(output_dir / 'umap_embeddings.npy', umap_embeddings)
            
        # Create results DataFrame
        df = pd.DataFrame({
            'sample_id': sample_ids,
            'valence': va_values[:, 0],
            'arousal': va_values[:, 1]
        })
        
        # Add cluster labels
        for algo_name, labels in results.items():
            df[f'cluster_{algo_name}'] = labels
            
        # Save results
        df.to_csv(output_dir / 'clustering_results.csv', index=False)
        
        # Save genre labels separately
        np.save(output_dir / 'genre_labels.npy', genre_labels)
        
        print(f"Clustering results saved to {output_dir}")
        
        return results


def load_model_from_checkpoint(checkpoint_path: str, device: torch.device) -> CVAE:
    """
    Load model from checkpoint.
    
    Args:
        checkpoint_path: Path to checkpoint
        device: Device to load on
        
    Returns:
        Loaded CVAE model
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Recreate model from config
    from config import Config
    config_dict = checkpoint['config']
    
    # This is a simplified version - in practice, properly reconstruct config
    from vae import create_cvae
    
    # You'll need to extract these from the checkpoint config
    # For now, using placeholder values
    audio_config = config_dict['audio'].__dict__ if hasattr(config_dict['audio'], '__dict__') else config_dict['audio']
    lyrics_config = config_dict['lyrics'].__dict__ if hasattr(config_dict['lyrics'], '__dict__') else config_dict['lyrics']
    model_config = config_dict['model'].__dict__ if hasattr(config_dict['model'], '__dict__') else config_dict['model']
    
    # Load genre vocabulary to get num_genres
    import json
    vocab_file = 'data/metadata/genre_vocabulary.json'
    with open(vocab_file, 'r') as f:
        genre_vocab = json.load(f)
    num_genres = len(genre_vocab)
    
    model = create_cvae(audio_config, lyrics_config, model_config, num_genres)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    return model


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Cluster latent space')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--data_dir', type=str, default='data',
                       help='Data directory')
    parser.add_argument('--output_dir', type=str, default='results',
                       help='Output directory')
    parser.add_argument('--split', type=str, default='test',
                       choices=['train', 'val', 'test'],
                       help='Dataset split to cluster')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use')
    
    args = parser.parse_args()
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    
    # Load model
    print(f"Loading model from {args.checkpoint}...")
    model = load_model_from_checkpoint(args.checkpoint, device)
    
    # Load config
    from config import get_default_config
    config = get_default_config()
    config.paths.data_dir = args.data_dir
    
    # Create dataloader
    from dataset import MERGEBimodalDataset
    import torch.utils.data as data_utils
    from dataset import collate_fn
    
    dataset = MERGEBimodalDataset(
        args.data_dir,
        args.split,
        config.audio.__dict__,
        config.lyrics.__dict__
    )
    
    dataloader = data_utils.DataLoader(
        dataset,
        batch_size=32,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_fn
    )
    
    # Perform clustering
    clusterer = LatentSpaceClusterer(model, device, config)
    results = clusterer.cluster_and_save(dataloader, args.output_dir)
    
    print("Clustering complete!")


if __name__ == '__main__':
    main()
