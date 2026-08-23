import pandas as pd
import numpy as np
import pandera as pa
import os
import uuid

# ==========================================
# 1. MLOps: Define Strict Data Contracts
# ==========================================
# In production, these schemas prevent bad data from crashing the model.
# We ensure danceability is between 0 and 1, and no IDs are null.

playlist_schema = pa.DataFrameSchema({
    "playlist_id": pa.Column(str, nullable=False),
    "genre_theme": pa.Column(str, nullable=False),
    "num_tracks": pa.Column(int, pa.Check.greater_than(0)),
    "mean_danceability": pa.Column(float, pa.Check.in_range(0.0, 1.0)),
    "mean_energy": pa.Column(float, pa.Check.in_range(0.0, 1.0))
})

interaction_schema = pa.DataFrameSchema({
    "playlist_id": pa.Column(str, nullable=False),
    "track_id": pa.Column(str, nullable=False),
    "pos": pa.Column(int, pa.Check.greater_than_or_equal_to(1)) # Track position
})


# ==========================================
# 2. Pipeline: Generate & Aggregate Data
# ==========================================
def simulate_playlists(df_tracks, num_playlists=1000, tracks_per_playlist=50):
    print(f"Simulating {num_playlists} playlists...")
    
    # We will sample 50,000 tracks to build our interaction matrix rapidly
    sample_size = num_playlists * tracks_per_playlist
    if sample_size > len(df_tracks):
        sample_size = len(df_tracks)
        
    df_sample = df_tracks.sample(n=sample_size, random_state=42).copy()
    
    interactions_data = []
    
    # Group tracks by genre to make the synthetic playlists realistic
    genres = df_sample['genre'].dropna().unique()
    
    # Efficiently build the interaction list
    for _ in range(num_playlists):
        # Pick a random genre for the playlist theme
        theme = np.random.choice(genres)
        
        # Pull tracks matching that genre
        pool = df_sample[df_sample['genre'] == theme]
        if len(pool) < tracks_per_playlist:
            # Fallback to random tracks if not enough genre matches
            pool = df_sample 
            
        selected_tracks = pool.sample(n=tracks_per_playlist, replace=False)
        p_id = f"PL_{uuid.uuid4().hex[:8]}" # Generate a unique ID
        
        for pos, (index, row) in enumerate(selected_tracks.iterrows(), start=1):
            interactions_data.append({
                "playlist_id": p_id,
                "genre_theme": theme,
                "track_id": row['track_id'],
                "danceability": row['danceability'],
                "energy": row['energy'],
                "pos": pos
            })

    # Create the raw dataframe
    df_raw = pd.DataFrame(interactions_data)
    
    # ==========================================
    # 3. Vectorized Aggregation (Pandas Optimization)
    # ==========================================
    # Instead of looping, we use Pandas groupby to calculate playlist features instantly
    print("Calculating aggregate user features...")
    df_playlists = df_raw.groupby(['playlist_id', 'genre_theme']).agg(
        num_tracks=('track_id', 'count'),
        mean_danceability=('danceability', 'mean'),
        mean_energy=('energy', 'mean')
    ).reset_index()

    # Extract clean interactions table
    df_interactions = df_raw[['playlist_id', 'track_id', 'pos']].copy()
    
    return df_playlists, df_interactions


if __name__ == "__main__":
    TRACKS_PATH = "data/interim/track_features.parquet"
    
    try:
        df_tracks = pd.read_parquet(TRACKS_PATH)
        
        # 1. Generate Data
        df_playlists, df_interactions = simulate_playlists(df_tracks)
        
        # 2. Validate Data (MLOps Guardrail)
        print("Validating schemas with Pandera...")
        df_playlists = playlist_schema.validate(df_playlists)
        df_interactions = interaction_schema.validate(df_interactions)
        print("[SUCCESS] Data validation passed! No anomalies found.")
        
        # 3. Save to Interim Storage
        df_playlists.to_parquet("data/interim/playlists.parquet", index=False)
        df_interactions.to_parquet("data/interim/interactions.parquet", index=False)
        
        print("\n--- Phase 2 Complete ---")
        print(f"Playlists Created: {len(df_playlists)}")
        print(f"Total Interactions: {len(df_interactions)}")
        print("Saved to data/interim/")
        
    except FileNotFoundError:
        print(f"[ERROR] Could not find '{TRACKS_PATH}'. Run 01_parse_data.py first.")
    except pa.errors.SchemaError as e:
        print(f"[VALIDATION ERROR] The data does not match the strict schema requirements.")
        print(e)