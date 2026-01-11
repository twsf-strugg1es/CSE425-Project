from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score, davies_bouldin_score
import pandas as pd
from config import config

def evaluate_clustering(latent_features, predictions, true_labels=None):
    metrics = {
        'silhouette': silhouette_score(latent_features, predictions),
        'davies_bouldin': davies_bouldin_score(latent_features, predictions)
    }
    
    if true_labels is not None:
        metrics['ari'] = adjusted_rand_score(true_labels, predictions)
        metrics['nmi'] = normalized_mutual_info_score(true_labels, predictions)
        
    return metrics

def save_metrics(all_metrics, path):
    df = pd.DataFrame(all_metrics).T
    df.to_csv(path)
    return df
