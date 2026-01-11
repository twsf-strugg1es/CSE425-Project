"""
Configuration file for VAE training and evaluation.
"""

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class AudioConfig:
    """Configuration for audio processing."""
    sample_rate: int = 22050
    n_mfcc: int = 40
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    duration: float = 30.0  # seconds
    
    
@dataclass
class LyricsConfig:
    """Configuration for lyrics processing."""
    max_length: int = 512
    embedding_dim: int = 300
    use_pretrained: bool = False  # Use Word2Vec or TF-IDF
    pretrained_model: str = 'word2vec'  # 'word2vec', 'glove', or 'bert'
    
    
@dataclass
class ModelConfig:
    """Configuration for VAE model architecture."""
    # Latent space
    latent_dim: int = 128
    
    # Encoder architecture
    audio_encoder_dims: List[int] = field(default_factory=lambda: [512, 256, 128])
    lyrics_encoder_dims: List[int] = field(default_factory=lambda: [256, 128])
    
    # Decoder architecture
    decoder_dims: List[int] = field(default_factory=lambda: [128, 256, 512])
    
    # VAE variant
    use_conditional: bool = True  # Use CVAE
    use_beta_vae: bool = True  # Use Beta-VAE
    beta: float = 4.0  # Beta parameter for Beta-VAE
    
    # Conditioning
    condition_on_genre: bool = True
    condition_on_valence_arousal: bool = True
    genre_embedding_dim: int = 64
    
    # Dropout
    dropout: float = 0.2
    
    
@dataclass
class TrainingConfig:
    """Configuration for training."""
    # Optimization
    batch_size: int = 32
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    num_epochs: int = 100
    
    # Learning rate scheduling
    use_scheduler: bool = True
    scheduler_patience: int = 10
    scheduler_factor: float = 0.5
    
    # Early stopping
    early_stopping_patience: int = 20
    
    # Loss weights
    reconstruction_weight: float = 1.0
    kl_weight: float = 1.0
    kl_annealing: bool = True
    kl_annealing_epochs: int = 20
    
    # Checkpointing
    save_every: int = 5  # Save checkpoint every N epochs
    
    # Logging
    log_every: int = 10  # Log every N batches
    
    # Device
    device: str = 'cuda'  # 'cuda' or 'cpu'
    num_workers: int = 4
    
    
@dataclass
class ClusteringConfig:
    """Configuration for clustering."""
    # Algorithms
    algorithms: List[str] = field(default_factory=lambda: ['kmeans', 'agglomerative', 'dbscan'])
    
    # K-Means
    n_clusters_kmeans: int = 10
    kmeans_init: str = 'k-means++'
    kmeans_n_init: int = 10
    
    # Agglomerative
    n_clusters_agglomerative: int = 10
    linkage: str = 'ward'
    
    # DBSCAN
    eps: float = 0.5
    min_samples: int = 5
    
    # Dimensionality reduction for visualization
    use_tsne: bool = True
    use_umap: bool = True
    tsne_perplexity: int = 30
    umap_n_neighbors: int = 15
    
    
@dataclass
class PathConfig:
    """Configuration for file paths."""
    # Data paths
    data_dir: str = 'data'
    audio_dir: str = 'data/audio'
    lyrics_dir: str = 'data/lyrics'
    metadata_dir: str = 'data/metadata'
    
    # Output paths
    results_dir: str = 'results'
    checkpoint_dir: str = 'results/checkpoints'
    visualization_dir: str = 'results/latent_visualization'
    metrics_file: str = 'results/clustering_metrics.csv'
    
    # Logs
    log_dir: str = 'logs'
    tensorboard_dir: str = 'logs/tensorboard'
    

@dataclass
class Config:
    """Main configuration class combining all configs."""
    audio: AudioConfig = field(default_factory=AudioConfig)
    lyrics: LyricsConfig = field(default_factory=LyricsConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    paths: PathConfig = field(default_factory=PathConfig)
    
    # Random seed
    seed: int = 42
    
    def __post_init__(self):
        """Validate configuration."""
        assert self.model.latent_dim > 0, "Latent dimension must be positive"
        assert 0 < self.training.learning_rate < 1, "Learning rate must be in (0, 1)"
        assert self.training.batch_size > 0, "Batch size must be positive"
        assert self.model.beta > 0, "Beta must be positive"
        

def get_default_config() -> Config:
    """Get default configuration."""
    return Config()


def load_config_from_file(config_path: str) -> Config:
    """
    Load configuration from JSON file.
    
    Args:
        config_path: Path to JSON configuration file
        
    Returns:
        Config object
    """
    import json
    
    with open(config_path, 'r') as f:
        config_dict = json.load(f)
        
    # Create config objects
    audio_config = AudioConfig(**config_dict.get('audio', {}))
    lyrics_config = LyricsConfig(**config_dict.get('lyrics', {}))
    model_config = ModelConfig(**config_dict.get('model', {}))
    training_config = TrainingConfig(**config_dict.get('training', {}))
    clustering_config = ClusteringConfig(**config_dict.get('clustering', {}))
    paths_config = PathConfig(**config_dict.get('paths', {}))
    
    return Config(
        audio=audio_config,
        lyrics=lyrics_config,
        model=model_config,
        training=training_config,
        clustering=clustering_config,
        paths=paths_config,
        seed=config_dict.get('seed', 42)
    )


def save_config_to_file(config: Config, config_path: str):
    """
    Save configuration to JSON file.
    
    Args:
        config: Config object
        config_path: Path to save JSON configuration
    """
    import json
    from dataclasses import asdict
    
    config_dict = asdict(config)
    
    with open(config_path, 'w') as f:
        json.dump(config_dict, f, indent=2)
