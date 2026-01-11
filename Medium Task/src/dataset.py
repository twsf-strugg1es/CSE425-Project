import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Optional, Tuple, List
import librosa
from sentence_transformers import SentenceTransformer
from config import config
from tqdm import tqdm

class MusicDataset(Dataset):
    def __init__(self, mode='multimodal', use_2d_spectrograms=False):
        self.mode = mode
        self.use_2d_spectrograms = use_2d_spectrograms
        print(f"Loading text embedding model ({config.text_model_name}) on {config.device}...")
        self.text_model = SentenceTransformer(config.text_model_name, device=str(config.device))
        
        print(f"Reading metadata from {config.metadata_csv}...")
        self.metadata = pd.read_csv(config.metadata_csv)
        self.samples = []
        self._prepare_samples()
        
        self.cached_features = []
        self._pre_extract_all()
        
    def _prepare_samples(self):
        print(f"Scanning audio in: {config.audio_dir}")
        audio_files = {f.stem.strip().upper(): f for f in config.audio_dir.glob("**/*.mp3")}
        
        print(f"Scanning lyrics in: {config.lyrics_dir}")
        lyrics_files = {f.stem.strip().upper(): f for f in config.lyrics_dir.glob("**/*.txt")}
        
        print(f"Found {len(audio_files)} audio files and {len(lyrics_files)} lyrics files.")
        
        matched_count = 0
        for idx, row in self.metadata.iterrows():
            aid = str(row['Audio_Song']).strip().upper()
            lid = str(row['AllMusic Id']).strip().upper() 
            quadrant = row['Quadrant']
            
            if aid in audio_files and lid in lyrics_files:
                self.samples.append({
                    'audio': audio_files[aid],
                    'lyrics': lyrics_files[lid],
                    'label': quadrant
                })
                matched_count += 1
            
        self.labels = [s['label'] for s in self.samples]
        self.unique_labels = sorted(list(set(self.labels))) if self.labels else []
        self.label_map = {l: i for i, l in enumerate(self.unique_labels)}
        print(f"Successfully matched {matched_count} Audio-Lyric pairs.")

    def _pre_extract_all(self):
        print(f"Pre-extracting features for {len(self.samples)} samples...")
        for i in tqdm(range(len(self.samples))):
            sample = self.samples[i]
            
            if self.mode == 'audio' or self.mode == 'multimodal':
                if self.use_2d_spectrograms:
                    a_feat = self._extract_audio_2d(sample['audio'])
                else:
                    a_feat = self._extract_audio(sample['audio'])
            if self.mode == 'lyrics' or self.mode == 'multimodal':
                l_feat = self._extract_lyrics(sample['lyrics'])
                
            if self.mode == 'audio':
                feat = a_feat
            elif self.mode == 'lyrics':
                feat = l_feat
            else:
                if self.use_2d_spectrograms:
                    feat = {'audio_2d': a_feat, 'lyrics': l_feat}
                else:
                    feat = np.concatenate([a_feat, l_feat])
                
            if isinstance(feat, dict):
                self.cached_features.append(feat)
            else:
                self.cached_features.append(torch.FloatTensor(feat))
        print("Pre-extraction complete.")

    def _extract_audio(self, path):
        y, sr = librosa.load(path, sr=config.sample_rate, duration=config.duration)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=config.n_mfcc)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=config.n_mels)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr, n_chroma=config.n_chroma)
        return np.concatenate([
            np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
            np.mean(mel, axis=1), np.std(mel, axis=1),
            np.mean(chroma, axis=1), np.std(chroma, axis=1)
        ])

    def _extract_audio_2d(self, path):
        y, sr = librosa.load(path, sr=config.sample_rate, duration=config.duration)
        mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=config.n_mels, hop_length=512)
        mel_db = librosa.power_to_db(mel, ref=np.max)
        if mel_db.shape[1] < 128:
            mel_db = np.pad(mel_db, ((0, 0), (0, 128 - mel_db.shape[1])), mode='constant')
        else:
            mel_db = mel_db[:, :128]
        return torch.FloatTensor(mel_db).unsqueeze(0)

    def _extract_lyrics(self, path):
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            text = f.read().strip()
        return self.text_model.encode(text, convert_to_numpy=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        feat = self.cached_features[idx]
        label = self.label_map[self.labels[idx]]
        
        if isinstance(feat, dict):
            return feat, label
        else:
            return feat, label

def get_dataloader(mode='multimodal', batch_size=config.batch_size, use_2d=False):
    ds = MusicDataset(mode=mode, use_2d_spectrograms=use_2d)
    return DataLoader(ds, batch_size=batch_size, shuffle=True)
