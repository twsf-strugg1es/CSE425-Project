"""
Evaluation metrics for clustering quality.
Implements all required metrics from the Hard Task specification.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
from typing import Dict, List, Optional, Tuple
from pathlib import Path


class ClusteringEvaluator:
    """Evaluator for clustering quality metrics."""
    
    def __init__(self):
        """Initialize evaluator."""
        pass
        
    def compute_silhouette_score(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        Compute Silhouette Score.
        Measures how similar an object is to its own cluster compared to other clusters.
        Range: [-1, 1], higher is better.
        
        Args:
            features: Feature vectors [n_samples, n_features]
            labels: Cluster labels [n_samples]
            
        Returns:
            Silhouette score
        """
        if len(np.unique(labels)) < 2:
            return 0.0
            
        return silhouette_score(features, labels)
        
    def compute_davies_bouldin_score(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        Compute Davies-Bouldin Index.
        Average similarity between each cluster and its most similar cluster.
        Lower is better.
        
        Args:
            features: Feature vectors [n_samples, n_features]
            labels: Cluster labels [n_samples]
            
        Returns:
            Davies-Bouldin score
        """
        if len(np.unique(labels)) < 2:
            return float('inf')
            
        return davies_bouldin_score(features, labels)
        
    def compute_calinski_harabasz_score(
        self,
        features: np.ndarray,
        labels: np.ndarray
    ) -> float:
        """
        Compute Calinski-Harabasz Index.
        Ratio of between-cluster variance to within-cluster variance.
        Higher is better.
        
        Args:
            features: Feature vectors [n_samples, n_features]
            labels: Cluster labels [n_samples]
            
        Returns:
            Calinski-Harabasz score
        """
        if len(np.unique(labels)) < 2:
            return 0.0
            
        return calinski_harabasz_score(features, labels)
        
    def compute_adjusted_rand_index(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray
    ) -> float:
        """
        Compute Adjusted Rand Index (ARI).
        Measures agreement of clustering with ground truth labels.
        Range: [-1, 1], higher is better, 1 = perfect match.
        
        Args:
            true_labels: Ground truth labels [n_samples]
            pred_labels: Predicted cluster labels [n_samples]
            
        Returns:
            ARI score
        """
        return adjusted_rand_score(true_labels, pred_labels)
        
    def compute_normalized_mutual_information(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray
    ) -> float:
        """
        Compute Normalized Mutual Information (NMI).
        Measures mutual information between clusters and true labels.
        Range: [0, 1], higher is better.
        
        Args:
            true_labels: Ground truth labels [n_samples]
            pred_labels: Predicted cluster labels [n_samples]
            
        Returns:
            NMI score
        """
        return normalized_mutual_info_score(true_labels, pred_labels)
        
    def compute_cluster_purity(
        self,
        true_labels: np.ndarray,
        pred_labels: np.ndarray
    ) -> float:
        """
        Compute Cluster Purity.
        Fraction of the dominant class in each cluster.
        Range: [0, 1], higher is better.
        
        Formula: Purity = (1/n) * sum_k max_j |c_k ∩ t_j|
        
        Args:
            true_labels: Ground truth labels [n_samples]
            pred_labels: Predicted cluster labels [n_samples]
            
        Returns:
            Purity score
        """
        n = len(true_labels)
        
        # Get unique clusters
        clusters = np.unique(pred_labels)
        
        total_correct = 0
        
        for cluster in clusters:
            # Get samples in this cluster
            cluster_mask = pred_labels == cluster
            cluster_true_labels = true_labels[cluster_mask]
            
            if len(cluster_true_labels) == 0:
                continue
                
            # Find most common true label in this cluster
            unique, counts = np.unique(cluster_true_labels, return_counts=True)
            max_count = counts.max()
            
            total_correct += max_count
            
        purity = total_correct / n
        
        return purity
        
    def genre_to_single_label(self, genre_multihot: np.ndarray) -> np.ndarray:
        """
        Convert multi-hot genre encoding to single label.
        Takes the first genre as the primary label.
        
        Args:
            genre_multihot: Multi-hot genre encoding [n_samples, n_genres]
            
        Returns:
            Single label per sample [n_samples]
        """
        labels = []
        
        for row in genre_multihot:
            # Get indices of active genres
            active_genres = np.where(row > 0)[0]
            
            if len(active_genres) > 0:
                # Use first genre as primary label
                labels.append(active_genres[0])
            else:
                # No genre assigned
                labels.append(-1)
                
        return np.array(labels)
        
    def evaluate_clustering(
        self,
        features: np.ndarray,
        cluster_labels: np.ndarray,
        genre_labels: Optional[np.ndarray] = None,
        algorithm_name: str = 'clustering'
    ) -> Dict[str, float]:
        """
        Compute all evaluation metrics for a clustering result.
        
        Args:
            features: Feature vectors [n_samples, n_features]
            cluster_labels: Cluster assignments [n_samples]
            genre_labels: Ground truth genre labels [n_samples, n_genres] (multi-hot)
            algorithm_name: Name of clustering algorithm
            
        Returns:
            Dictionary of metric scores
        """
        metrics = {}
        
        # Unsupervised metrics (don't need ground truth)
        metrics['silhouette'] = self.compute_silhouette_score(features, cluster_labels)
        metrics['davies_bouldin'] = self.compute_davies_bouldin_score(features, cluster_labels)
        metrics['calinski_harabasz'] = self.compute_calinski_harabasz_score(features, cluster_labels)
        
        # Supervised metrics (need ground truth)
        if genre_labels is not None:
            # Convert multi-hot to single labels
            true_labels = self.genre_to_single_label(genre_labels)
            
            # Filter out samples with no genre
            valid_mask = true_labels >= 0
            
            if valid_mask.sum() > 0:
                valid_true = true_labels[valid_mask]
                valid_pred = cluster_labels[valid_mask]
                
                metrics['ari'] = self.compute_adjusted_rand_index(valid_true, valid_pred)
                metrics['nmi'] = self.compute_normalized_mutual_information(valid_true, valid_pred)
                metrics['purity'] = self.compute_cluster_purity(valid_true, valid_pred)
            else:
                metrics['ari'] = 0.0
                metrics['nmi'] = 0.0
                metrics['purity'] = 0.0
        else:
            metrics['ari'] = None
            metrics['nmi'] = None
            metrics['purity'] = None
            
        # Add metadata
        metrics['algorithm'] = algorithm_name
        metrics['n_clusters'] = len(np.unique(cluster_labels))
        metrics['n_samples'] = len(cluster_labels)
        
        return metrics
        
    def evaluate_all_algorithms(
        self,
        results_dir: str
    ) -> pd.DataFrame:
        """
        Evaluate all clustering algorithms from saved results.
        
        Args:
            results_dir: Directory containing clustering results
            
        Returns:
            DataFrame with all metrics
        """
        results_dir = Path(results_dir)
        
        # Load data
        latent_codes = np.load(results_dir / 'latent_codes.npy')
        genre_labels = np.load(results_dir / 'genre_labels.npy')
        clustering_results = pd.read_csv(results_dir / 'clustering_results.csv')
        
        # Evaluate each algorithm
        all_metrics = []
        
        for col in clustering_results.columns:
            if col.startswith('cluster_'):
                algo_name = col.replace('cluster_', '')
                cluster_labels = clustering_results[col].values
                
                print(f"Evaluating {algo_name}...")
                
                metrics = self.evaluate_clustering(
                    latent_codes,
                    cluster_labels,
                    genre_labels,
                    algo_name
                )
                
                all_metrics.append(metrics)
                
        # Create DataFrame
        metrics_df = pd.DataFrame(all_metrics)
        
        # Save metrics
        metrics_file = results_dir / 'clustering_metrics.csv'
        metrics_df.to_csv(metrics_file, index=False)
        
        print(f"\nMetrics saved to {metrics_file}")
        
        return metrics_df
        
    def print_metrics_summary(self, metrics_df: pd.DataFrame):
        """
        Print a formatted summary of metrics.
        
        Args:
            metrics_df: DataFrame with metrics
        """
        print("\n" + "="*80)
        print("CLUSTERING EVALUATION METRICS SUMMARY")
        print("="*80)
        
        for _, row in metrics_df.iterrows():
            print(f"\nAlgorithm: {row['algorithm']}")
            print(f"  Number of clusters: {row['n_clusters']}")
            print(f"  Number of samples: {row['n_samples']}")
            print(f"\n  Unsupervised Metrics:")
            print(f"    Silhouette Score:        {row['silhouette']:.4f}  (higher is better)")
            print(f"    Davies-Bouldin Index:    {row['davies_bouldin']:.4f}  (lower is better)")
            print(f"    Calinski-Harabasz Index: {row['calinski_harabasz']:.2f}  (higher is better)")
            
            if row['ari'] is not None:
                print(f"\n  Supervised Metrics (with genre labels):")
                print(f"    Adjusted Rand Index (ARI):  {row['ari']:.4f}  (higher is better)")
                print(f"    Normalized Mutual Info (NMI): {row['nmi']:.4f}  (higher is better)")
                print(f"    Cluster Purity:              {row['purity']:.4f}  (higher is better)")
                
        print("\n" + "="*80)


def compare_with_baselines(
    latent_codes: np.ndarray,
    cluster_labels: np.ndarray,
    genre_labels: np.ndarray
) -> pd.DataFrame:
    """
    Compare VAE-based clustering with baseline methods.
    
    Args:
        latent_codes: VAE latent codes
        cluster_labels: VAE-based cluster labels
        genre_labels: Ground truth genre labels
        
    Returns:
        DataFrame comparing VAE with baselines
    """
    from sklearn.decomposition import PCA
    from sklearn.cluster import KMeans
    
    evaluator = ClusteringEvaluator()
    results = []
    
    # VAE-based clustering
    print("Evaluating VAE-based clustering...")
    vae_metrics = evaluator.evaluate_clustering(
        latent_codes, cluster_labels, genre_labels, 'VAE + K-Means'
    )
    results.append(vae_metrics)
    
    # PCA + K-Means baseline
    print("Evaluating PCA + K-Means baseline...")
    n_clusters = len(np.unique(cluster_labels))
    pca = PCA(n_components=min(50, latent_codes.shape[1]))
    pca_features = pca.fit_transform(latent_codes)
    
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    pca_labels = kmeans.fit_predict(pca_features)
    
    pca_metrics = evaluator.evaluate_clustering(
        pca_features, pca_labels, genre_labels, 'PCA + K-Means'
    )
    results.append(pca_metrics)
    
    # Direct feature clustering (no dimensionality reduction)
    print("Evaluating direct feature clustering...")
    direct_labels = kmeans.fit_predict(latent_codes)
    direct_metrics = evaluator.evaluate_clustering(
        latent_codes, direct_labels, genre_labels, 'Direct K-Means'
    )
    results.append(direct_metrics)
    
    return pd.DataFrame(results)


def main():
    """Main function."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Evaluate clustering results')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory containing clustering results')
    parser.add_argument('--compare_baselines', action='store_true',
                       help='Compare with baseline methods')
    
    args = parser.parse_args()
    
    evaluator = ClusteringEvaluator()
    
    # Evaluate all algorithms
    metrics_df = evaluator.evaluate_all_algorithms(args.results_dir)
    
    # Print summary
    evaluator.print_metrics_summary(metrics_df)
    
    # Compare with baselines if requested
    if args.compare_baselines:
        print("\nComparing with baseline methods...")
        
        results_dir = Path(args.results_dir)
        latent_codes = np.load(results_dir / 'latent_codes.npy')
        genre_labels = np.load(results_dir / 'genre_labels.npy')
        clustering_results = pd.read_csv(results_dir / 'clustering_results.csv')
        
        # Use K-Means clustering for comparison
        kmeans_labels = clustering_results['cluster_kmeans'].values
        
        comparison_df = compare_with_baselines(latent_codes, kmeans_labels, genre_labels)
        
        comparison_file = results_dir / 'baseline_comparison.csv'
        comparison_df.to_csv(comparison_file, index=False)
        
        print(f"\nBaseline comparison saved to {comparison_file}")
        evaluator.print_metrics_summary(comparison_df)


if __name__ == '__main__':
    main()
