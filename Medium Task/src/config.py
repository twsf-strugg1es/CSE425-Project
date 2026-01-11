import torch
import os
from pathlib import Path

class Config:
    def __init__(self):
        # Auto-detect GPU (CUDA) or fallback to CPU
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"--- Device Detection: Using {self.device} for training ---")
        
        self.project_root = Path(__file__).parent.parent
        self.data_dir = self.project_root / "data"
        # Direct paths as symlinks are not supported on this drive
        self.audio_dir = Path("F:/CSE425 project/MERGE_Bimodal_Complete/audio")
        self.lyrics_dir = Path("F:/CSE425 project/MERGE_Bimodal_Complete/lyrics")
        self.results_dir = self.project_root / "results"
        self.viz_dir = self.results_dir / "latent_visualization"
        self.model_dir = self.project_root / "models"
        self.metadata_csv = Path("F:/CSE425 project/MERGE_Bimodal_Complete/merge_bimodal_complete_metadata.csv")
        
        self.viz_dir.mkdir(parents=True, exist_ok=True)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        
        # Audio feature parameters
        self.sample_rate = 22050
        self.duration = 30
        self.n_mfcc = 20
        self.n_mels = 128
        self.n_chroma = 12
        
        # VAE hyperparameters
        self.latent_dim = 64
        self.hidden_dims = [512, 256, 128]
        self.beta = 4.0
        self.lr = 1e-3
        self.batch_size = 32
        self.epochs = 30
        
        # Clustering & Text model
        self.n_clusters = 4
        self.text_model_name = "all-MiniLM-L6-v2"

config = Config()
