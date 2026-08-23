import pandas as pd
import os

def process_track_features(file_path):
    print(f"Loading track data from {file_path}...")
    
    # Load the CSV
    df_tracks = pd.read_csv(file_path)
    print(f"Original shape: {df_tracks.shape}")
    
    # 1. Drop the first unnamed index column if it exists (usually "Unnamed: 0" or just "")
    if 'Unnamed: 0' in df_tracks.columns:
        df_tracks = df_tracks.drop(columns=['Unnamed: 0'])
    elif df_tracks.columns[0] == '0' or "Unnamed" in str(df_tracks.columns[0]):
         df_tracks = df_tracks.drop(df_tracks.columns[0], axis=1)

    # 2. Drop any rows where track_id is missing (we can't use them)
    df_tracks = df_tracks.dropna(subset=['track_id'])
    
    # 3. Keep only unique tracks (drop duplicates based on track_id)
    df_tracks = df_tracks.drop_duplicates(subset=['track_id']).copy()
    
    # 4. Select the columns we actually care about for the Recommender System
    core_columns = [
        'track_id', 'artist_name', 'track_name', 'year', 'genre', 'popularity',
        'danceability', 'energy', 'key', 'loudness', 'speechiness', 
        'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
    ]
    
    # Filter only columns that exist
    final_cols = [col for col in core_columns if col in df_tracks.columns]
    df_tracks = df_tracks[final_cols]
    
    return df_tracks

if __name__ == "__main__":
    # Pointing to your exact file name
    CSV_PATH = "data/raw/spotify_data.csv" 
    
    # Create the interim folder where we will store the processed data
    os.makedirs("data/interim", exist_ok=True)
    
    try:
        df_tracks = process_track_features(CSV_PATH)
        
        print("\n--- Track Data Cleaned ---")
        print(f"Total Unique Tracks: {len(df_tracks)}")
        print("Columns ready for Feature Store:")
        print(df_tracks.columns.tolist())
        
        # Save as Parquet (much faster and smaller than CSV for ML models)
        out_path = "data/interim/track_features.parquet"
        df_tracks.to_parquet(out_path, index=False)
        print(f"\n[SUCCESS] Saved successfully to {out_path}")
        
    except FileNotFoundError:
        print(f"\n[ERROR] Could not find '{CSV_PATH}' in the current folder.")