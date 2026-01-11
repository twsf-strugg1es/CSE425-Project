import numpy as np
from sklearn.cluster import KMeans, SpectralClustering, AgglomerativeClustering
from config import config

class ClusteringPipeline:
    def __init__(self, n_clusters=config.n_clusters):
        self.n_clusters = n_clusters
        self.kmeans = KMeans(n_clusters=n_clusters, random_state=42)
        self.spectral = SpectralClustering(n_clusters=n_clusters, random_state=42)
        self.agglomerative = AgglomerativeClustering(n_clusters=n_clusters)

    def run_all(self, latent_features):
        results = {}
        results['kmeans'] = self.kmeans.fit_predict(latent_features)
        results['spectral'] = self.spectral.fit_predict(latent_features)
        results['agglomerative'] = self.agglomerative.fit_predict(latent_features)
        return results
