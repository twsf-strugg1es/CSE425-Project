import numpy as np
from config import config
from dataset import get_dataloader
from clustering import ClusteringPipeline
from evaluation import evaluate_clustering, save_metrics
from visualize import plot_latent_space

def run_baseline():
    print("Running baseline clustering (no VAE)...")
    loader = get_dataloader(use_2d=False)
    
    raw_features = []
    true_labels = []
    for feat, label in loader:
        raw_features.append(feat.numpy())
        true_labels.append(label.numpy())
        
    raw_features = np.concatenate(raw_features)
    true_labels = np.concatenate(true_labels)
    
    print(f"Raw feature shape: {raw_features.shape}")
    
    print("Running clustering on raw features...")
    clustering = ClusteringPipeline(n_clusters=config.n_clusters)
    results = clustering.run_all(raw_features)
    
    print("Evaluating baseline results...")
    all_metrics = {}
    for name, preds in results.items():
        all_metrics[name] = evaluate_clustering(raw_features, preds, true_labels)
        plot_latent_space(raw_features, preds, config.viz_dir / f"baseline_{name}.png")
        
    save_metrics(all_metrics, config.results_dir / "clustering_metrics_baseline.csv")
    print("Baseline pipeline complete!")

if __name__ == "__main__":
    run_baseline()
