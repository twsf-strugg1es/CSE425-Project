"""
Data preparation utility for MERGE Bimodal Complete dataset.
Reorganizes data from quadrant structure to flat structure.
"""

import os
import shutil
import pandas as pd
from pathlib import Path
from typing import Dict, List, Tuple
import json


class DataPreparation:
    """Handles data reorganization and metadata processing."""
    
    def __init__(self, source_dir: str, target_dir: str):
        """
        Initialize data preparation.
        
        Args:
            source_dir: Path to MERGE_Bimodal_Complete directory
            target_dir: Path to target data directory (e.g., 'data/')
        """
        self.source_dir = Path(source_dir)
        self.target_dir = Path(target_dir)
        
        # Create target directories
        self.audio_dir = self.target_dir / 'audio'
        self.lyrics_dir = self.target_dir / 'lyrics'
        self.metadata_dir = self.target_dir / 'metadata'
        
    def create_directory_structure(self):
        """Create the target directory structure."""
        print("Creating directory structure...")
        self.audio_dir.mkdir(parents=True, exist_ok=True)
        self.lyrics_dir.mkdir(parents=True, exist_ok=True)
        self.metadata_dir.mkdir(parents=True, exist_ok=True)
        print(f"Created directories at {self.target_dir}")
        
    def copy_audio_files(self):
        """Copy audio files from Q1-Q4 to flat structure."""
        print("\nCopying audio files...")
        audio_source = self.source_dir / 'audio'
        
        total_files = 0
        for quadrant in ['Q1', 'Q2', 'Q3', 'Q4']:
            quadrant_dir = audio_source / quadrant
            if not quadrant_dir.exists():
                print(f"Warning: {quadrant_dir} does not exist")
                continue
                
            files = list(quadrant_dir.glob('*.mp3'))
            print(f"Copying {len(files)} files from {quadrant}...")
            
            for audio_file in files:
                target_file = self.audio_dir / audio_file.name
                if not target_file.exists():
                    shutil.copy2(audio_file, target_file)
                    total_files += 1
                    
        print(f"Total audio files copied: {total_files}")
        
    def copy_lyrics_files(self):
        """Copy lyrics files from Q1-Q4 to flat structure."""
        print("\nCopying lyrics files...")
        lyrics_source = self.source_dir / 'lyrics'
        
        total_files = 0
        for quadrant in ['Q1', 'Q2', 'Q3', 'Q4']:
            quadrant_dir = lyrics_source / quadrant
            if not quadrant_dir.exists():
                print(f"Warning: {quadrant_dir} does not exist")
                continue
                
            files = list(quadrant_dir.glob('*.txt'))
            print(f"Copying {len(files)} files from {quadrant}...")
            
            for lyrics_file in files:
                target_file = self.lyrics_dir / lyrics_file.name
                if not target_file.exists():
                    shutil.copy2(lyrics_file, target_file)
                    total_files += 1
                    
        print(f"Total lyrics files copied: {total_files}")
        
    def process_metadata(self):
        """Process and copy metadata files."""
        print("\nProcessing metadata...")
        
        # Copy main metadata CSV
        metadata_csv = self.source_dir / 'merge_bimodal_complete_metadata.csv'
        if metadata_csv.exists():
            target_csv = self.metadata_dir / 'metadata.csv'
            shutil.copy2(metadata_csv, target_csv)
            print(f"Copied metadata CSV to {target_csv}")
            
            # Load and analyze metadata
            df = pd.read_csv(metadata_csv)
            print(f"\nMetadata statistics:")
            print(f"  Total entries: {len(df)}")
            print(f"  Columns: {list(df.columns)}")
            
        # Copy valence-arousal values
        av_csv = self.source_dir / 'merge_bimodal_complete_av_values.csv'
        if av_csv.exists():
            target_av = self.metadata_dir / 'valence_arousal.csv'
            shutil.copy2(av_csv, target_av)
            print(f"Copied valence-arousal CSV to {target_av}")
            
    def create_genre_vocabulary(self) -> Dict[str, int]:
        """
        Create genre vocabulary from metadata.
        
        Returns:
            Dictionary mapping genre names to indices
        """
        print("\nCreating genre vocabulary...")
        metadata_csv = self.metadata_dir / 'metadata.csv'
        
        if not metadata_csv.exists():
            print("Error: metadata.csv not found")
            return {}
            
        df = pd.read_csv(metadata_csv)
        
        # Extract all unique genres
        all_genres = set()
        for genres_str in df['Genres'].dropna():
            genres = [g.strip() for g in str(genres_str).split(',')]
            all_genres.update(genres)
            
        # Create vocabulary
        genre_vocab = {genre: idx for idx, genre in enumerate(sorted(all_genres))}
        
        # Save vocabulary
        vocab_file = self.metadata_dir / 'genre_vocabulary.json'
        with open(vocab_file, 'w') as f:
            json.dump(genre_vocab, f, indent=2)
            
        print(f"Created genre vocabulary with {len(genre_vocab)} unique genres")
        print(f"Saved to {vocab_file}")
        
        return genre_vocab
        
    def create_data_splits(self, train_ratio: float = 0.7, 
                          val_ratio: float = 0.15,
                          test_ratio: float = 0.15,
                          random_seed: int = 42):
        """
        Create train/validation/test splits.
        
        Args:
            train_ratio: Proportion of data for training
            val_ratio: Proportion of data for validation
            test_ratio: Proportion of data for testing
            random_seed: Random seed for reproducibility
        """
        print("\nCreating data splits...")
        
        metadata_csv = self.metadata_dir / 'metadata.csv'
        df = pd.read_csv(metadata_csv)
        
        # Shuffle data
        df = df.sample(frac=1, random_state=random_seed).reset_index(drop=True)
        
        # Calculate split indices
        n = len(df)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)
        
        # Split data
        train_df = df[:train_end]
        val_df = df[train_end:val_end]
        test_df = df[val_end:]
        
        # Save splits
        train_df.to_csv(self.metadata_dir / 'train_split.csv', index=False)
        val_df.to_csv(self.metadata_dir / 'val_split.csv', index=False)
        test_df.to_csv(self.metadata_dir / 'test_split.csv', index=False)
        
        print(f"Train set: {len(train_df)} samples")
        print(f"Validation set: {len(val_df)} samples")
        print(f"Test set: {len(test_df)} samples")
        
    def verify_data_integrity(self) -> Tuple[int, int, int]:
        """
        Verify that audio and lyrics files match metadata.
        
        Returns:
            Tuple of (matched_pairs, missing_audio, missing_lyrics)
        """
        print("\nVerifying data integrity...")
        
        metadata_csv = self.metadata_dir / 'metadata.csv'
        df = pd.read_csv(metadata_csv)
        
        matched = 0
        missing_audio = 0
        missing_lyrics = 0
        
        for _, row in df.iterrows():
            audio_id = row['Audio_Song']
            lyrics_id = row['Lyric_Song']
            
            audio_file = self.audio_dir / f"{audio_id}.mp3"
            lyrics_file = self.lyrics_dir / f"{lyrics_id}.txt"
            
            has_audio = audio_file.exists()
            has_lyrics = lyrics_file.exists()
            
            if has_audio and has_lyrics:
                matched += 1
            if not has_audio:
                missing_audio += 1
            if not has_lyrics:
                missing_lyrics += 1
                
        print(f"Matched pairs: {matched}")
        print(f"Missing audio files: {missing_audio}")
        print(f"Missing lyrics files: {missing_lyrics}")
        
        return matched, missing_audio, missing_lyrics
        
    def run_full_preparation(self):
        """Run the complete data preparation pipeline."""
        print("="*60)
        print("MERGE Bimodal Complete - Data Preparation")
        print("="*60)
        
        self.create_directory_structure()
        self.copy_audio_files()
        self.copy_lyrics_files()
        self.process_metadata()
        self.create_genre_vocabulary()
        self.create_data_splits()
        self.verify_data_integrity()
        
        print("\n" + "="*60)
        print("Data preparation complete!")
        print("="*60)


def main():
    """Main function to run data preparation."""
    import argparse
    
    parser = argparse.ArgumentParser(description='Prepare MERGE Bimodal Complete dataset')
    parser.add_argument('--source', type=str, 
                       default='MERGE_Bimodal_Complete/MERGE_Bimodal_Complete',
                       help='Source directory containing the dataset')
    parser.add_argument('--target', type=str, 
                       default='data',
                       help='Target directory for organized data')
    
    args = parser.parse_args()
    
    prep = DataPreparation(args.source, args.target)
    prep.run_full_preparation()


if __name__ == '__main__':
    main()
