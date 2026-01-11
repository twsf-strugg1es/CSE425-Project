"""
Evaluation Module for Clustering Performance
Implements Silhouette Score, Calinski-Harabasz Index, and Davies-Bouldin Index.
Compares VAE-based clustering with PCA baseline.
"""

import numpy as np
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
    normalized_mutual_info_score
)
import pandas as pd
import matplotlib.pyplot as plt


def evaluate_clustering(features, labels, method_name="Clustering"):
    """
    Evaluate clustering performance using multiple metrics.
    
    Args:
        features: Feature vectors used for clustering
        labels: Cluster assignments
        method_name: Name of the clustering method (for display)
    
    Returns:
        Dictionary containing evaluation metrics
    """
    print(f"\nEvaluating {method_name}...")
    
    # Silhouette Score (range: [-1, 1], higher is better)
    silhouette = silhouette_score(features, labels)
    
    # Calinski-Harabasz Index (higher is better)
    calinski = calinski_harabasz_score(features, labels)
    
    # Davies-Bouldin Index (lower is better)
    davies_bouldin = davies_bouldin_score(features, labels)
    
    metrics = {
        'method': method_name,
        'silhouette_score': silhouette,
        'calinski_harabasz_index': calinski,
        'davies_bouldin_index': davies_bouldin,
        'n_clusters': len(np.unique(labels)),
        'n_samples': len(labels)
    }
    
    # Print results
    print(f"  Silhouette Score: {silhouette:.4f}")
    print(f"  Calinski-Harabasz Index: {calinski:.4f}")
    print(f"  Davies-Bouldin Index: {davies_bouldin:.4f}")
    print(f"  Number of clusters: {metrics['n_clusters']}")
    print(f"  Number of samples: {metrics['n_samples']}")
    
    return metrics


def compare_methods(vae_metrics, pca_metrics):
    """
    Compare VAE and PCA clustering methods.
    
    Args:
        vae_metrics: Evaluation metrics for VAE clustering
        pca_metrics: Evaluation metrics for PCA clustering
    
    Returns:
        Comparison summary
    """
    print("\n" + "=" * 60)
    print("CLUSTERING METHOD COMPARISON")
    print("=" * 60)
    
    comparison = {
        'metric': ['Silhouette Score', 'Calinski-Harabasz Index', 'Davies-Bouldin Index'],
        'VAE': [
            vae_metrics['silhouette_score'],
            vae_metrics['calinski_harabasz_index'],
            vae_metrics['davies_bouldin_index']
        ],
        'PCA': [
            pca_metrics['silhouette_score'],
            pca_metrics['calinski_harabasz_index'],
            pca_metrics['davies_bouldin_index']
        ],
        'better_method': [],
        'improvement': []
    }
    
    # Compare Silhouette Score (higher is better)
    if vae_metrics['silhouette_score'] > pca_metrics['silhouette_score']:
        comparison['better_method'].append('VAE')
        improvement = ((vae_metrics['silhouette_score'] - pca_metrics['silhouette_score']) / 
                      abs(pca_metrics['silhouette_score']) * 100)
    else:
        comparison['better_method'].append('PCA')
        improvement = ((pca_metrics['silhouette_score'] - vae_metrics['silhouette_score']) / 
                      abs(vae_metrics['silhouette_score']) * 100)
    comparison['improvement'].append(f"{improvement:.2f}%")
    
    # Compare Calinski-Harabasz Index (higher is better)
    if vae_metrics['calinski_harabasz_index'] > pca_metrics['calinski_harabasz_index']:
        comparison['better_method'].append('VAE')
        improvement = ((vae_metrics['calinski_harabasz_index'] - pca_metrics['calinski_harabasz_index']) / 
                      pca_metrics['calinski_harabasz_index'] * 100)
    else:
        comparison['better_method'].append('PCA')
        improvement = ((pca_metrics['calinski_harabasz_index'] - vae_metrics['calinski_harabasz_index']) / 
                      vae_metrics['calinski_harabasz_index'] * 100)
    comparison['improvement'].append(f"{improvement:.2f}%")
    
    # Compare Davies-Bouldin Index (lower is better)
    if vae_metrics['davies_bouldin_index'] < pca_metrics['davies_bouldin_index']:
        comparison['better_method'].append('VAE')
        improvement = ((pca_metrics['davies_bouldin_index'] - vae_metrics['davies_bouldin_index']) / 
                      pca_metrics['davies_bouldin_index'] * 100)
    else:
        comparison['better_method'].append('PCA')
        improvement = ((vae_metrics['davies_bouldin_index'] - pca_metrics['davies_bouldin_index']) / 
                      vae_metrics['davies_bouldin_index'] * 100)
    comparison['improvement'].append(f"{improvement:.2f}%")
    
    # Create comparison DataFrame
    df_comparison = pd.DataFrame(comparison)
    
    print("\nMetric Comparison:")
    print(df_comparison.to_string(index=False))
    
    # Determine overall winner
    vae_wins = sum(1 for method in comparison['better_method'] if method == 'VAE')
    pca_wins = sum(1 for method in comparison['better_method'] if method == 'PCA')
    
    print("\n" + "-" * 60)
    if vae_wins > pca_wins:
        print(f"Overall Winner: VAE ({vae_wins}/{len(comparison['metric'])} metrics)")
    elif pca_wins > vae_wins:
        print(f"Overall Winner: PCA ({pca_wins}/{len(comparison['metric'])} metrics)")
    else:
        print("Overall Result: TIE")
    print("=" * 60)
    
    return df_comparison


def save_results_to_csv(vae_metrics, pca_metrics, comparison_df, output_path):
    """
    Save evaluation results to CSV file.
    
    Args:
        vae_metrics: VAE evaluation metrics
        pca_metrics: PCA evaluation metrics
        comparison_df: Comparison DataFrame
        output_path: Path to save CSV file
    """
    # Create results DataFrame
    results = {
        'Method': ['VAE + K-Means', 'PCA + K-Means'],
        'Silhouette Score': [vae_metrics['silhouette_score'], pca_metrics['silhouette_score']],
        'Calinski-Harabasz Index': [vae_metrics['calinski_harabasz_index'], 
                                     pca_metrics['calinski_harabasz_index']],
        'Davies-Bouldin Index': [vae_metrics['davies_bouldin_index'], 
                                 pca_metrics['davies_bouldin_index']],
        'Number of Clusters': [vae_metrics['n_clusters'], pca_metrics['n_clusters']],
        'Number of Samples': [vae_metrics['n_samples'], pca_metrics['n_samples']]
    }
    
    df_results = pd.DataFrame(results)
    df_results.to_csv(output_path, index=False)
    print(f"\nResults saved to: {output_path}")


def plot_metrics_comparison(vae_metrics, pca_metrics, save_path=None):
    """
    Create a bar chart comparing metrics between VAE and PCA methods.
    
    Args:
        vae_metrics: VAE evaluation metrics
        pca_metrics: PCA evaluation metrics
        save_path: Path to save the plot
    """
    # Prepare data
    metrics_names = ['Silhouette\nScore', 'Calinski-Harabasz\nIndex', 'Davies-Bouldin\nIndex']
    vae_values = [
        vae_metrics['silhouette_score'],
        vae_metrics['calinski_harabasz_index'] / 100,  # Scale down for visualization
        vae_metrics['davies_bouldin_index']
    ]
    pca_values = [
        pca_metrics['silhouette_score'],
        pca_metrics['calinski_harabasz_index'] / 100,  # Scale down for visualization
        pca_metrics['davies_bouldin_index']
    ]
    
    # Create plot
    x = np.arange(len(metrics_names))
    width = 0.35
    
    fig, ax = plt.subplots(figsize=(10, 6))
    bars1 = ax.bar(x - width/2, vae_values, width, label='VAE + K-Means', color='#3498db')
    bars2 = ax.bar(x + width/2, pca_values, width, label='PCA + K-Means', color='#e74c3c')
    
    ax.set_xlabel('Metrics')
    ax.set_ylabel('Score')
    ax.set_title('Clustering Performance Comparison\n(Note: Calinski-Harabasz scaled by 1/100)')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    def autolabel(bars):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width() / 2, height),
                       xytext=(0, 3),
                       textcoords="offset points",
                       ha='center', va='bottom',
                       fontsize=9)
    
    autolabel(bars1)
    autolabel(bars2)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Metrics comparison plot saved to {save_path}")
    
    plt.close()


def evaluate_against_ground_truth(cluster_labels, true_labels):
    """
    Evaluate clustering against ground truth labels (if available).
    
    Args:
        cluster_labels: Predicted cluster labels
        true_labels: Ground truth labels (e.g., genres)
    
    Returns:
        Dictionary with ARI and NMI scores
    """
    # Convert string labels to numeric if needed
    if isinstance(true_labels[0], str):
        unique_labels = sorted(list(set(true_labels)))
        label_to_idx = {label: idx for idx, label in enumerate(unique_labels)}
        true_labels_numeric = np.array([label_to_idx[label] for label in true_labels])
    else:
        true_labels_numeric = true_labels
    
    # Adjusted Rand Index (range: [-1, 1], higher is better)
    ari = adjusted_rand_score(true_labels_numeric, cluster_labels)
    
    # Normalized Mutual Information (range: [0, 1], higher is better)
    nmi = normalized_mutual_info_score(true_labels_numeric, cluster_labels)
    
    metrics = {
        'adjusted_rand_index': ari,
        'normalized_mutual_info': nmi
    }
    
    print(f"\nGround Truth Evaluation:")
    print(f"  Adjusted Rand Index (ARI): {ari:.4f}")
    print(f"  Normalized Mutual Information (NMI): {nmi:.4f}")
    
    return metrics


if __name__ == "__main__":
    # Test evaluation module
    print("Testing evaluation module...")
    
    # Create dummy data
    np.random.seed(42)
    features = np.random.randn(200, 10)
    labels = np.random.randint(0, 4, 200)
    
    # Test evaluation
    metrics = evaluate_clustering(features, labels, method_name="Test Method")
    print(f"\nTest metrics: {metrics}")
    
    # Test comparison
    vae_metrics = {
        'method': 'VAE',
        'silhouette_score': 0.45,
        'calinski_harabasz_index': 150.0,
        'davies_bouldin_index': 0.85,
        'n_clusters': 4,
        'n_samples': 200
    }
    
    pca_metrics = {
        'method': 'PCA',
        'silhouette_score': 0.40,
        'calinski_harabasz_index': 140.0,
        'davies_bouldin_index': 0.90,
        'n_clusters': 4,
        'n_samples': 200
    }
    
    comparison = compare_methods(vae_metrics, pca_metrics)
    
    # Test plotting
    plot_metrics_comparison(vae_metrics, pca_metrics)
    
    # Test ground truth evaluation
    true_labels = np.random.randint(0, 4, 200)
    gt_metrics = evaluate_against_ground_truth(labels, true_labels)
    
    print("\nEvaluation module test completed successfully!")
