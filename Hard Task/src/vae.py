"""
Conditional Variational Autoencoder (CVAE) / Beta-VAE implementation.
Multi-modal architecture for audio, lyrics, and genre conditioning.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Tuple, Optional


class AudioEncoder(nn.Module):
    """Encoder for audio features (MFCC)."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        dropout: float = 0.2
    ):
        """
        Initialize audio encoder.
        
        Args:
            input_dim: Input feature dimension (n_mfcc * time_steps)
            hidden_dims: List of hidden layer dimensions
            latent_dim: Latent space dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
            
        self.encoder = nn.Sequential(*layers)
        
        # Mean and log variance for reparameterization
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input audio features [batch, n_mfcc, time_steps]
            
        Returns:
            Tuple of (mu, logvar)
        """
        # Flatten audio features
        batch_size = x.size(0)
        x = x.view(batch_size, -1)
        
        # Encode
        h = self.encoder(x)
        
        # Get mu and logvar
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar


class LyricsEncoder(nn.Module):
    """Encoder for lyrics embeddings."""
    
    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        latent_dim: int,
        dropout: float = 0.2
    ):
        """
        Initialize lyrics encoder.
        
        Args:
            input_dim: Input embedding dimension
            hidden_dims: List of hidden layer dimensions
            latent_dim: Latent space dimension
            dropout: Dropout probability
        """
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
            
        self.encoder = nn.Sequential(*layers)
        
        # Mean and log variance
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input lyrics embedding [batch, embedding_dim]
            
        Returns:
            Tuple of (mu, logvar)
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        
        return mu, logvar


class GenreEmbedding(nn.Module):
    """Embedding layer for genre conditioning."""
    
    def __init__(self, num_genres: int, embedding_dim: int):
        """
        Initialize genre embedding.
        
        Args:
            num_genres: Number of unique genres
            embedding_dim: Embedding dimension
        """
        super().__init__()
        
        # Use linear layer for multi-hot encoding
        self.embedding = nn.Linear(num_genres, embedding_dim)
        
    def forward(self, genre: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            genre: Multi-hot genre encoding [batch, num_genres]
            
        Returns:
            Genre embedding [batch, embedding_dim]
        """
        return self.embedding(genre)


class Decoder(nn.Module):
    """Decoder for reconstructing audio and lyrics."""
    
    def __init__(
        self,
        latent_dim: int,
        hidden_dims: List[int],
        audio_output_dim: int,
        lyrics_output_dim: int,
        condition_dim: int = 0,
        dropout: float = 0.2
    ):
        """
        Initialize decoder.
        
        Args:
            latent_dim: Latent space dimension
            hidden_dims: List of hidden layer dimensions
            audio_output_dim: Audio output dimension
            lyrics_output_dim: Lyrics output dimension
            condition_dim: Conditioning dimension (genre + valence-arousal)
            dropout: Dropout probability
        """
        super().__init__()
        
        input_dim = latent_dim + condition_dim
        
        layers = []
        prev_dim = input_dim
        
        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim
            
        self.decoder = nn.Sequential(*layers)
        
        # Separate output heads for audio and lyrics
        self.audio_head = nn.Linear(prev_dim, audio_output_dim)
        self.lyrics_head = nn.Linear(prev_dim, lyrics_output_dim)
        
    def forward(
        self,
        z: torch.Tensor,
        condition: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            z: Latent code [batch, latent_dim]
            condition: Conditioning vector [batch, condition_dim]
            
        Returns:
            Tuple of (audio_reconstruction, lyrics_reconstruction)
        """
        # Concatenate latent code with condition if provided
        if condition is not None:
            z = torch.cat([z, condition], dim=1)
            
        # Decode
        h = self.decoder(z)
        
        # Reconstruct audio and lyrics
        audio_recon = self.audio_head(h)
        lyrics_recon = self.lyrics_head(h)
        
        return audio_recon, lyrics_recon


class CVAE(nn.Module):
    """
    Conditional Variational Autoencoder for multi-modal music data.
    Supports Beta-VAE for disentangled representations.
    """
    
    def __init__(
        self,
        audio_input_dim: int,
        lyrics_input_dim: int,
        num_genres: int,
        latent_dim: int = 128,
        audio_encoder_dims: List[int] = [512, 256, 128],
        lyrics_encoder_dims: List[int] = [256, 128],
        decoder_dims: List[int] = [128, 256, 512],
        genre_embedding_dim: int = 64,
        use_conditional: bool = True,
        beta: float = 1.0,
        dropout: float = 0.2
    ):
        """
        Initialize CVAE.
        
        Args:
            audio_input_dim: Audio input dimension (n_mfcc * time_steps)
            lyrics_input_dim: Lyrics input dimension
            num_genres: Number of unique genres
            latent_dim: Latent space dimension
            audio_encoder_dims: Audio encoder hidden dimensions
            lyrics_encoder_dims: Lyrics encoder hidden dimensions
            decoder_dims: Decoder hidden dimensions
            genre_embedding_dim: Genre embedding dimension
            use_conditional: Whether to use conditioning
            beta: Beta parameter for Beta-VAE (1.0 for standard VAE)
            dropout: Dropout probability
        """
        super().__init__()
        
        self.latent_dim = latent_dim
        self.use_conditional = use_conditional
        self.beta = beta
        
        # Encoders
        self.audio_encoder = AudioEncoder(
            audio_input_dim, audio_encoder_dims, latent_dim, dropout
        )
        self.lyrics_encoder = LyricsEncoder(
            lyrics_input_dim, lyrics_encoder_dims, latent_dim, dropout
        )
        
        # Genre embedding
        self.genre_embedding = GenreEmbedding(num_genres, genre_embedding_dim)
        
        # Conditioning dimension (genre + valence + arousal)
        condition_dim = genre_embedding_dim + 2 if use_conditional else 0
        
        # Decoder
        self.decoder = Decoder(
            latent_dim,
            decoder_dims,
            audio_input_dim,
            lyrics_input_dim,
            condition_dim,
            dropout
        )
        
    def encode(
        self,
        audio: torch.Tensor,
        lyrics: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode inputs to latent space.
        
        Args:
            audio: Audio features [batch, n_mfcc, time_steps]
            lyrics: Lyrics embeddings [batch, embedding_dim]
            
        Returns:
            Tuple of (mu, logvar)
        """
        # Encode audio and lyrics separately
        audio_mu, audio_logvar = self.audio_encoder(audio)
        lyrics_mu, lyrics_logvar = self.lyrics_encoder(lyrics)
        
        # Combine using weighted average
        # You can also concatenate or use other fusion strategies
        mu = (audio_mu + lyrics_mu) / 2.0
        logvar = (audio_logvar + lyrics_logvar) / 2.0
        
        return mu, logvar
        
    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick.
        
        Args:
            mu: Mean [batch, latent_dim]
            logvar: Log variance [batch, latent_dim]
            
        Returns:
            Sampled latent code [batch, latent_dim]
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def decode(
        self,
        z: torch.Tensor,
        genre: Optional[torch.Tensor] = None,
        valence: Optional[torch.Tensor] = None,
        arousal: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode latent code to reconstructions.
        
        Args:
            z: Latent code [batch, latent_dim]
            genre: Genre encoding [batch, num_genres]
            valence: Valence values [batch, 1]
            arousal: Arousal values [batch, 1]
            
        Returns:
            Tuple of (audio_reconstruction, lyrics_reconstruction)
        """
        condition = None
        
        if self.use_conditional and genre is not None:
            # Create conditioning vector
            genre_emb = self.genre_embedding(genre)
            
            if valence is not None and arousal is not None:
                condition = torch.cat([genre_emb, valence, arousal], dim=1)
            else:
                condition = genre_emb
                
        return self.decoder(z, condition)
        
    def forward(
        self,
        audio: torch.Tensor,
        lyrics: torch.Tensor,
        genre: Optional[torch.Tensor] = None,
        valence: Optional[torch.Tensor] = None,
        arousal: Optional[torch.Tensor] = None
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            audio: Audio features [batch, n_mfcc, time_steps]
            lyrics: Lyrics embeddings [batch, embedding_dim]
            genre: Genre encoding [batch, num_genres]
            valence: Valence values [batch, 1]
            arousal: Arousal values [batch, 1]
            
        Returns:
            Dictionary containing:
                - audio_recon: Reconstructed audio
                - lyrics_recon: Reconstructed lyrics
                - mu: Latent mean
                - logvar: Latent log variance
                - z: Sampled latent code
        """
        # Encode
        mu, logvar = self.encode(audio, lyrics)
        
        # Reparameterize
        z = self.reparameterize(mu, logvar)
        
        # Decode
        audio_recon, lyrics_recon = self.decode(z, genre, valence, arousal)
        
        # Reshape audio reconstruction
        batch_size = audio.size(0)
        audio_shape = audio.shape[1:]
        audio_recon = audio_recon.view(batch_size, *audio_shape)
        
        return {
            'audio_recon': audio_recon,
            'lyrics_recon': lyrics_recon,
            'mu': mu,
            'logvar': logvar,
            'z': z
        }
        
    def loss_function(
        self,
        audio: torch.Tensor,
        lyrics: torch.Tensor,
        audio_recon: torch.Tensor,
        lyrics_recon: torch.Tensor,
        mu: torch.Tensor,
        logvar: torch.Tensor,
        kl_weight: float = 1.0
    ) -> Dict[str, torch.Tensor]:
        """
        Compute VAE loss (reconstruction + KL divergence).
        
        Args:
            audio: Original audio [batch, n_mfcc, time_steps]
            lyrics: Original lyrics [batch, embedding_dim]
            audio_recon: Reconstructed audio
            lyrics_recon: Reconstructed lyrics
            mu: Latent mean
            logvar: Latent log variance
            kl_weight: Weight for KL divergence term
            
        Returns:
            Dictionary containing loss components
        """
        # Reconstruction loss (MSE)
        audio_recon_loss = F.mse_loss(
            audio_recon.view(audio.size(0), -1),
            audio.view(audio.size(0), -1),
            reduction='mean'
        )
        
        lyrics_recon_loss = F.mse_loss(
            lyrics_recon, lyrics, reduction='mean'
        )
        
        recon_loss = audio_recon_loss + lyrics_recon_loss
        
        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
        kl_loss = kl_loss / audio.size(0)  # Average over batch
        
        # Total loss with Beta-VAE weighting
        total_loss = recon_loss + self.beta * kl_weight * kl_loss
        
        return {
            'loss': total_loss,
            'recon_loss': recon_loss,
            'audio_recon_loss': audio_recon_loss,
            'lyrics_recon_loss': lyrics_recon_loss,
            'kl_loss': kl_loss
        }
        
    def sample(
        self,
        num_samples: int,
        device: torch.device,
        genre: Optional[torch.Tensor] = None,
        valence: Optional[torch.Tensor] = None,
        arousal: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Sample from the latent space.
        
        Args:
            num_samples: Number of samples to generate
            device: Device to generate samples on
            genre: Optional genre conditioning
            valence: Optional valence conditioning
            arousal: Optional arousal conditioning
            
        Returns:
            Tuple of (audio_samples, lyrics_samples)
        """
        # Sample from standard normal
        z = torch.randn(num_samples, self.latent_dim).to(device)
        
        # Decode
        audio_samples, lyrics_samples = self.decode(z, genre, valence, arousal)
        
        return audio_samples, lyrics_samples


def create_cvae(
    audio_config: Dict,
    lyrics_config: Dict,
    model_config: Dict,
    num_genres: int
) -> CVAE:
    """
    Factory function to create CVAE model.
    
    Args:
        audio_config: Audio configuration
        lyrics_config: Lyrics configuration
        model_config: Model configuration
        num_genres: Number of unique genres
        
    Returns:
        CVAE model
    """
    # Calculate input dimensions
    audio_input_dim = audio_config['n_mfcc'] * int(
        audio_config['duration'] * audio_config['sample_rate'] / audio_config['hop_length']
    )
    lyrics_input_dim = lyrics_config['embedding_dim']
    
    # Create model
    model = CVAE(
        audio_input_dim=audio_input_dim,
        lyrics_input_dim=lyrics_input_dim,
        num_genres=num_genres,
        latent_dim=model_config['latent_dim'],
        audio_encoder_dims=model_config['audio_encoder_dims'],
        lyrics_encoder_dims=model_config['lyrics_encoder_dims'],
        decoder_dims=model_config['decoder_dims'],
        genre_embedding_dim=model_config['genre_embedding_dim'],
        use_conditional=model_config['use_conditional'],
        beta=model_config['beta'],
        dropout=model_config['dropout']
    )
    
    return model
