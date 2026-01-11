"""
Dataset implementation for MERGE Bimodal Complete.
Handles multi-modal data loading: audio, lyrics, and metadata.
"""

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
import librosa
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')


class MERGEBimodalDataset(Dataset):
    """
    Multi-modal dataset for MERGE Bimodal Complete.
    Loads audio (MFCC), lyrics (embeddings), and metadata (genre, valence-arousal).
    """
    
    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        audio_config: Optional[Dict] = None,
        lyrics_config: Optional[Dict] = None,
        transform: Optional[callable] = None
    ):
        """
        Initialize dataset.
        
        Args:
            data_dir: Root data directory
            split: 'train', 'val', or 'test'
            audio_config: Audio processing configuration
            lyrics_config: Lyrics processing configuration
            transform: Optional transform to apply
        """
        self.data_dir = Path(data_dir)
        self.split = split
        self.transform = transform
        
        # Set default configs
        self.audio_config = audio_config or {
            'sample_rate': 22050,
            'n_mfcc': 40,
            'n_fft': 2048,
            'hop_length': 512,
            'duration': 30.0
        }
        
        self.lyrics_config = lyrics_config or {
            'max_length': 512,
            'embedding_dim': 300
        }
        
        # Load metadata
        self.metadata_df = self._load_metadata()
        
        # Load genre vocabulary
        self.genre_vocab = self._load_genre_vocabulary()
        self.num_genres = len(self.genre_vocab)
        
        # Load valence-arousal data
        self.va_df = self._load_valence_arousal()
        
        # Build lyrics vocabulary (for TF-IDF or Word2Vec)
        self.lyrics_vocab = self._build_lyrics_vocabulary()
        
        print(f"Loaded {split} dataset: {len(self)} samples")
        
    def _load_metadata(self) -> pd.DataFrame:
        """Load metadata for the specified split."""
        metadata_file = self.data_dir / 'metadata' / f'{self.split}_split.csv'
        
        if not metadata_file.exists():
            raise FileNotFoundError(f"Metadata file not found: {metadata_file}")
            
        df = pd.read_csv(metadata_file)
        return df
        
    def _load_genre_vocabulary(self) -> Dict[str, int]:
        """Load genre vocabulary."""
        vocab_file = self.data_dir / 'metadata' / 'genre_vocabulary.json'
        
        if not vocab_file.exists():
            raise FileNotFoundError(f"Genre vocabulary not found: {vocab_file}")
            
        with open(vocab_file, 'r') as f:
            vocab = json.load(f)
            
        return vocab
        
    def _load_valence_arousal(self) -> pd.DataFrame:
        """Load valence-arousal values."""
        va_file = self.data_dir / 'metadata' / 'valence_arousal.csv'
        
        if va_file.exists():
            return pd.read_csv(va_file)
        else:
            print("Warning: Valence-arousal file not found")
            return pd.DataFrame()
            
    def _build_lyrics_vocabulary(self) -> Dict[str, int]:
        """Build vocabulary from lyrics (simple word-to-index mapping)."""
        # This is a placeholder - in practice, you'd use Word2Vec or BERT
        # For now, we'll use TF-IDF which doesn't need a vocabulary
        return {}
        
    def __len__(self) -> int:
        """Return dataset size."""
        return len(self.metadata_df)
        
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a single sample.
        
        Args:
            idx: Sample index
            
        Returns:
            Dictionary containing:
                - audio: Audio features (MFCC) [n_mfcc, time_steps]
                - lyrics: Lyrics embedding [embedding_dim]
                - genre: Multi-hot genre encoding [num_genres]
                - valence: Valence value [1]
                - arousal: Arousal value [1]
                - audio_id: Audio file ID (string)
                - lyrics_id: Lyrics file ID (string)
        """
        row = self.metadata_df.iloc[idx]
        
        audio_id = row['Audio_Song']
        lyrics_id = row['Lyric_Song']
        
        # Load audio features
        audio_features = self._load_audio(audio_id)
        
        # Load lyrics features
        lyrics_features = self._load_lyrics(lyrics_id)
        
        # Encode genre
        genre_encoding = self._encode_genre(row['Genres'])
        
        # Get valence-arousal
        valence, arousal = self._get_valence_arousal(audio_id, lyrics_id)
        
        sample = {
            'audio': audio_features,
            'lyrics': lyrics_features,
            'genre': genre_encoding,
            'valence': torch.tensor([valence], dtype=torch.float32),
            'arousal': torch.tensor([arousal], dtype=torch.float32),
            'audio_id': audio_id,
            'lyrics_id': lyrics_id
        }
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample
        
    def _load_audio(self, audio_id: str) -> torch.Tensor:
        """
        Load and process audio file.
        
        Args:
            audio_id: Audio file ID
            
        Returns:
            MFCC features as tensor [n_mfcc, time_steps]
        """
        audio_path = self.data_dir / 'audio' / f'{audio_id}.mp3'
        
        if not audio_path.exists():
            # Return zero tensor if file not found
            print(f"Warning: Audio file not found: {audio_path}")
            n_frames = int(self.audio_config['duration'] * 
                          self.audio_config['sample_rate'] / 
                          self.audio_config['hop_length'])
            return torch.zeros(self.audio_config['n_mfcc'], n_frames)
            
        try:
            # Load audio
            y, sr = librosa.load(
                audio_path,
                sr=self.audio_config['sample_rate'],
                duration=self.audio_config['duration']
            )
            
            # Extract MFCC
            mfcc = librosa.feature.mfcc(
                y=y,
                sr=sr,
                n_mfcc=self.audio_config['n_mfcc'],
                n_fft=self.audio_config['n_fft'],
                hop_length=self.audio_config['hop_length']
            )
            
            # Normalize
            mfcc = (mfcc - mfcc.mean()) / (mfcc.std() + 1e-8)
            
            # Pad or truncate to fixed length
            target_frames = int(self.audio_config['duration'] * 
                               self.audio_config['sample_rate'] / 
                               self.audio_config['hop_length'])
            
            if mfcc.shape[1] < target_frames:
                # Pad
                pad_width = target_frames - mfcc.shape[1]
                mfcc = np.pad(mfcc, ((0, 0), (0, pad_width)), mode='constant')
            else:
                # Truncate
                mfcc = mfcc[:, :target_frames]
                
            return torch.from_numpy(mfcc).float()
            
        except Exception as e:
            print(f"Error loading audio {audio_id}: {e}")
            n_frames = int(self.audio_config['duration'] * 
                          self.audio_config['sample_rate'] / 
                          self.audio_config['hop_length'])
            return torch.zeros(self.audio_config['n_mfcc'], n_frames)
            
    def _load_lyrics(self, lyrics_id: str) -> torch.Tensor:
        """
        Load and process lyrics file.
        
        Args:
            lyrics_id: Lyrics file ID
            
        Returns:
            Lyrics embedding as tensor [embedding_dim]
        """
        lyrics_path = self.data_dir / 'lyrics' / f'{lyrics_id}.txt'
        
        if not lyrics_path.exists():
            print(f"Warning: Lyrics file not found: {lyrics_path}")
            return torch.zeros(self.lyrics_config['embedding_dim'])
            
        try:
            # Read lyrics
            with open(lyrics_path, 'r', encoding='utf-8', errors='ignore') as f:
                lyrics_text = f.read()
                
            # Simple TF-IDF-like embedding (placeholder)
            # In practice, use Word2Vec, GloVe, or BERT
            embedding = self._simple_text_embedding(lyrics_text)
            
            return torch.from_numpy(embedding).float()
            
        except Exception as e:
            print(f"Error loading lyrics {lyrics_id}: {e}")
            return torch.zeros(self.lyrics_config['embedding_dim'])
            
    def _simple_text_embedding(self, text: str) -> np.ndarray:
        """
        Create simple text embedding (placeholder).
        In production, use Word2Vec, GloVe, or BERT.
        
        Args:
            text: Input text
            
        Returns:
            Embedding vector
        """
        # Tokenize
        words = text.lower().split()
        
        # Create simple bag-of-words embedding
        # This is a placeholder - use proper embeddings in practice
        embedding = np.zeros(self.lyrics_config['embedding_dim'])
        
        # Simple hash-based embedding
        for word in words[:self.lyrics_config['max_length']]:
            hash_val = hash(word) % self.lyrics_config['embedding_dim']
            embedding[hash_val] += 1.0
            
        # Normalize
        if embedding.sum() > 0:
            embedding = embedding / (embedding.sum() + 1e-8)
            
        return embedding
        
    def _encode_genre(self, genres_str: str) -> torch.Tensor:
        """
        Encode genre string as multi-hot vector.
        
        Args:
            genres_str: Comma-separated genre string
            
        Returns:
            Multi-hot genre encoding [num_genres]
        """
        encoding = torch.zeros(self.num_genres)
        
        if pd.isna(genres_str):
            return encoding
            
        # Split genres
        genres = [g.strip() for g in str(genres_str).split(',')]
        
        # Set corresponding indices to 1
        for genre in genres:
            if genre in self.genre_vocab:
                idx = self.genre_vocab[genre]
                encoding[idx] = 1.0
                
        return encoding
        
    def _get_valence_arousal(self, audio_id: str, lyrics_id: str) -> Tuple[float, float]:
        """
        Get valence and arousal values.
        
        Args:
            audio_id: Audio file ID
            lyrics_id: Lyrics file ID
            
        Returns:
            Tuple of (valence, arousal)
        """
        if self.va_df.empty:
            return 0.5, 0.5  # Default neutral values
            
        # Try to find by audio_id or lyrics_id
        row = self.va_df[
            (self.va_df['Audio_Song'] == audio_id) | 
            (self.va_df['Lyric_Song'] == lyrics_id)
        ]
        
        if len(row) > 0:
            valence = row.iloc[0]['Valence']
            arousal = row.iloc[0]['Arousal']
            return float(valence), float(arousal)
        else:
            return 0.5, 0.5  # Default neutral values


def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
    """
    Custom collate function for DataLoader.
    
    Args:
        batch: List of samples
        
    Returns:
        Batched dictionary
    """
    # Stack tensors
    audio = torch.stack([item['audio'] for item in batch])
    lyrics = torch.stack([item['lyrics'] for item in batch])
    genre = torch.stack([item['genre'] for item in batch])
    valence = torch.stack([item['valence'] for item in batch])
    arousal = torch.stack([item['arousal'] for item in batch])
    
    # Keep IDs as lists
    audio_ids = [item['audio_id'] for item in batch]
    lyrics_ids = [item['lyrics_id'] for item in batch]
    
    return {
        'audio': audio,
        'lyrics': lyrics,
        'genre': genre,
        'valence': valence,
        'arousal': arousal,
        'audio_ids': audio_ids,
        'lyrics_ids': lyrics_ids
    }


def create_dataloaders(
    data_dir: str,
    batch_size: int = 32,
    num_workers: int = 4,
    audio_config: Optional[Dict] = None,
    lyrics_config: Optional[Dict] = None
) -> Tuple[torch.utils.data.DataLoader, ...]:
    """
    Create train, validation, and test dataloaders.
    
    Args:
        data_dir: Root data directory
        batch_size: Batch size
        num_workers: Number of worker processes
        audio_config: Audio configuration
        lyrics_config: Lyrics configuration
        
    Returns:
        Tuple of (train_loader, val_loader, test_loader)
    """
    # Create datasets
    train_dataset = MERGEBimodalDataset(
        data_dir, 'train', audio_config, lyrics_config
    )
    val_dataset = MERGEBimodalDataset(
        data_dir, 'val', audio_config, lyrics_config
    )
    test_dataset = MERGEBimodalDataset(
        data_dir, 'test', audio_config, lyrics_config
    )
    
    # Create dataloaders
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True
    )
    
    return train_loader, val_loader, test_loader
