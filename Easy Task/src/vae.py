"""
Variational Autoencoder (VAE) for Music Feature Extraction
Implements a basic VAE to learn latent representations of music MFCC features.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import numpy as np
import pandas as pd
from tqdm import tqdm


class MusicDataset(Dataset):
    """PyTorch Dataset for music MFCC features."""
    
    def __init__(self, csv_path, feature_cols=None):
        """
        Initialize the dataset.
        
        Args:
            csv_path: Path to the hybrid dataset CSV
            feature_cols: List of feature column names (default: mfcc1-mfcc20)
        """
        self.df = pd.read_csv(csv_path)
        
        if feature_cols is None:
            # Use MFCC features (mfcc1 to mfcc20)
            feature_cols = [f'mfcc{i}' for i in range(1, 21)]
        
        self.feature_cols = feature_cols
        self.features = self.df[feature_cols].values.astype(np.float32)
        
        # Normalize features (z-score normalization)
        self.mean = self.features.mean(axis=0)
        self.std = self.features.std(axis=0) + 1e-8  # Add small epsilon to avoid division by zero
        self.features = (self.features - self.mean) / self.std
        
        # Store labels if available
        if 'genre' in self.df.columns:
            self.labels = self.df['genre'].values
        else:
            self.labels = None
            
        if 'language' in self.df.columns:
            self.languages = self.df['language'].values
        else:
            self.languages = None
    
    def __len__(self):
        return len(self.features)
    
    def __getitem__(self, idx):
        return torch.FloatTensor(self.features[idx])
    
    def get_labels(self):
        """Return genre labels if available."""
        return self.labels
    
    def get_languages(self):
        """Return language labels if available."""
        return self.languages
    
    def get_feature_dim(self):
        """Return the dimension of features."""
        return len(self.feature_cols)


class VAE(nn.Module):
    """
    Basic Variational Autoencoder for music feature extraction.
    
    Architecture:
        Encoder: input_dim -> 128 -> 64 -> latent_dim (mean, logvar)
        Decoder: latent_dim -> 64 -> 128 -> input_dim
    """
    
    def __init__(self, input_dim=20, latent_dim=10):
        """
        Initialize VAE.
        
        Args:
            input_dim: Dimension of input features (20 for MFCC)
            latent_dim: Dimension of latent space
        """
        super(VAE, self).__init__()
        
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU()
        )
        
        # Latent space parameters
        self.fc_mu = nn.Linear(64, latent_dim)
        self.fc_logvar = nn.Linear(64, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, input_dim)
        )
    
    def encode(self, x):
        """Encode input to latent distribution parameters."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar
    
    def reparameterize(self, mu, logvar):
        """Reparameterization trick: sample from N(mu, var) using N(0,1)."""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def decode(self, z):
        """Decode latent vector to reconstruction."""
        return self.decoder(z)
    
    def forward(self, x):
        """Forward pass through VAE."""
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar
    
    def get_latent(self, x):
        """Get latent representation (mean) for input."""
        with torch.no_grad():
            mu, _ = self.encode(x)
        return mu


def vae_loss(recon_x, x, mu, logvar, beta=1.0):
    """
    VAE loss function: Reconstruction loss + KL divergence.
    
    Args:
        recon_x: Reconstructed input
        x: Original input
        mu: Mean of latent distribution
        logvar: Log variance of latent distribution
        beta: Weight for KL divergence term (default: 1.0)
    
    Returns:
        Total loss, reconstruction loss, KL divergence
    """
    # Reconstruction loss (MSE)
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='mean')
    
    # KL divergence: -0.5 * sum(1 + log(sigma^2) - mu^2 - sigma^2)
    kl_div = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    kl_div = kl_div / x.size(0)  # Normalize by batch size
    
    # Total loss
    total_loss = recon_loss + beta * kl_div
    
    return total_loss, recon_loss, kl_div


def train_vae(model, dataloader, optimizer, device, n_epochs=50, beta=1.0):
    """
    Train the VAE model.
    
    Args:
        model: VAE model
        dataloader: PyTorch DataLoader
        optimizer: Optimizer
        device: Device to train on
        n_epochs: Number of training epochs
        beta: Weight for KL divergence term
    
    Returns:
        Training history (losses per epoch)
    """
    model.train()
    history = {
        'total_loss': [],
        'recon_loss': [],
        'kl_div': []
    }
    
    print(f"Training VAE for {n_epochs} epochs...")
    
    for epoch in range(n_epochs):
        epoch_total_loss = 0
        epoch_recon_loss = 0
        epoch_kl_div = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{n_epochs}")
        
        for batch in pbar:
            batch = batch.to(device)
            
            # Forward pass
            recon_batch, mu, logvar = model(batch)
            
            # Compute loss
            loss, recon_loss, kl_div = vae_loss(recon_batch, batch, mu, logvar, beta)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            # Accumulate losses
            epoch_total_loss += loss.item()
            epoch_recon_loss += recon_loss.item()
            epoch_kl_div += kl_div.item()
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'recon': f'{recon_loss.item():.4f}',
                'kl': f'{kl_div.item():.4f}'
            })
        
        # Average losses for epoch
        n_batches = len(dataloader)
        avg_total_loss = epoch_total_loss / n_batches
        avg_recon_loss = epoch_recon_loss / n_batches
        avg_kl_div = epoch_kl_div / n_batches
        
        history['total_loss'].append(avg_total_loss)
        history['recon_loss'].append(avg_recon_loss)
        history['kl_div'].append(avg_kl_div)
        
        print(f"Epoch {epoch+1}/{n_epochs} - "
              f"Loss: {avg_total_loss:.4f}, "
              f"Recon: {avg_recon_loss:.4f}, "
              f"KL: {avg_kl_div:.4f}")
    
    return history


def extract_latent_features(model, dataloader, device):
    """
    Extract latent features from trained VAE.
    
    Args:
        model: Trained VAE model
        dataloader: PyTorch DataLoader
        device: Device to run on
    
    Returns:
        Latent features as numpy array
    """
    model.eval()
    latent_features = []
    
    print("Extracting latent features...")
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting features"):
            batch = batch.to(device)
            mu, _ = model.encode(batch)
            latent_features.append(mu.cpu().numpy())
    
    latent_features = np.concatenate(latent_features, axis=0)
    print(f"Extracted latent features shape: {latent_features.shape}")
    
    return latent_features


if __name__ == "__main__":
    # Test VAE implementation
    print("Testing VAE implementation...")
    
    # Create dummy dataset
    dummy_data = torch.randn(100, 20)
    
    # Initialize model
    model = VAE(input_dim=20, latent_dim=10)
    print(f"Model initialized: {model}")
    
    # Forward pass
    recon, mu, logvar = model(dummy_data)
    print(f"Input shape: {dummy_data.shape}")
    print(f"Reconstruction shape: {recon.shape}")
    print(f"Latent mean shape: {mu.shape}")
    print(f"Latent logvar shape: {logvar.shape}")
    
    # Test loss
    loss, recon_loss, kl_div = vae_loss(recon, dummy_data, mu, logvar)
    print(f"Loss: {loss.item():.4f}, Recon: {recon_loss.item():.4f}, KL: {kl_div.item():.4f}")
    
    print("\nVAE module test completed successfully!")
