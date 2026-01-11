"""
Dataset Processing Script for Hybrid Language Music Dataset
Extracts MFCC features from English and Bangla datasets and combines them.
"""

import pandas as pd
import os

def create_hybrid_dataset(
    english_csv_path,
    bangla_csv_path,
    output_path,
    n_mfcc=20
):
    """
    Extract MFCC features from both datasets and combine into hybrid dataset.
    
    Args:
        english_csv_path: Path to features_30_sec (1).csv (English songs)
        bangla_csv_path: Path to dataset.csv (Bangla songs)
        output_path: Path to save the combined dataset
        n_mfcc: Number of MFCC coefficients to extract (default: 20)
    """
    print("Loading datasets...")
    
    # Load English dataset (features_30_sec)
    df_english = pd.read_csv(english_csv_path)
    print(f"English dataset: {len(df_english)} samples")
    
    # Load Bangla dataset (dataset.csv)
    df_bangla = pd.read_csv(bangla_csv_path)
    print(f"Bangla dataset: {len(df_bangla)} samples")
    
    # Extract MFCC features from English dataset (mfcc1_mean to mfcc20_mean)
    mfcc_cols_english = [f'mfcc{i}_mean' for i in range(1, n_mfcc + 1)]
    df_english_mfcc = df_english[mfcc_cols_english + ['label']].copy()
    
    # Rename columns to standard format (mfcc1, mfcc2, ...)
    rename_dict_english = {f'mfcc{i}_mean': f'mfcc{i}' for i in range(1, n_mfcc + 1)}
    df_english_mfcc.rename(columns=rename_dict_english, inplace=True)
    
    # Add language and source labels
    df_english_mfcc['language'] = 'english'
    df_english_mfcc['genre'] = df_english_mfcc['label']
    df_english_mfcc.drop('label', axis=1, inplace=True)
    
    print(f"Extracted {len(mfcc_cols_english)} MFCC features from English dataset")
    
    # Extract MFCC features from Bangla dataset (mfcc0 to mfcc19)
    mfcc_cols_bangla = [f'mfcc{i}' for i in range(0, n_mfcc)]
    df_bangla_mfcc = df_bangla[mfcc_cols_bangla + ['label']].copy()
    
    # Rename mfcc0->mfcc1, mfcc1->mfcc2, ..., mfcc19->mfcc20 for alignment
    rename_dict_bangla = {f'mfcc{i}': f'mfcc{i+1}' for i in range(0, n_mfcc)}
    df_bangla_mfcc.rename(columns=rename_dict_bangla, inplace=True)
    
    # Add language and source labels
    df_bangla_mfcc['language'] = 'bangla'
    df_bangla_mfcc['genre'] = df_bangla_mfcc['label']
    df_bangla_mfcc.drop('label', axis=1, inplace=True)
    
    print(f"Extracted {len(mfcc_cols_bangla)} MFCC features from Bangla dataset")
    
    # Combine both datasets
    df_combined = pd.concat([df_english_mfcc, df_bangla_mfcc], ignore_index=True)
    
    print(f"\nCombined dataset: {len(df_combined)} samples")
    print(f"  - English: {len(df_english_mfcc)} samples")
    print(f"  - Bangla: {len(df_bangla_mfcc)} samples")
    
    # Display language and genre distribution
    print("\nLanguage distribution:")
    print(df_combined['language'].value_counts())
    
    print("\nGenre distribution:")
    print(df_combined['genre'].value_counts())
    
    # Save combined dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_combined.to_csv(output_path, index=False)
    print(f"\nHybrid dataset saved to: {output_path}")
    
    return df_combined


if __name__ == "__main__":
    # Define paths
    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    english_csv = "F:\\features_30_sec (1).csv"
    bangla_csv = "F:\\dataset.csv"
    output_csv = os.path.join(project_root, "data", "hybrid_music_dataset.csv")
    
    # Create hybrid dataset
    df = create_hybrid_dataset(english_csv, bangla_csv, output_csv)
    
    print("\n" + "="*50)
    print("Dataset processing complete!")
    print("="*50)
    print(f"\nDataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    print(f"\nFirst few rows:")
    print(df.head())
