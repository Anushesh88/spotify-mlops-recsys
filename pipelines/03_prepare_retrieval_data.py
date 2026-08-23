import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

def create_retrieval_dataset(num_negatives=4):
    print("Loading interim features...")
    df_tracks = pd.read_parquet("data/interim/track_features.parquet")
    df_playlists = pd.read_parquet("data/interim/playlists.parquet")
    df_interactions = pd.read_parquet("data/interim/interactions.parquet")

    # 1. Feature normalization for numerical audio features
    audio_features = [
        'danceability', 'energy', 'loudness', 'speechiness',
        'acousticness', 'instrumentalness', 'liveness', 'valence', 'tempo'
    ]
    scaler = StandardScaler()
    df_tracks[audio_features] = scaler.fit_transform(df_tracks[audio_features])

    playlist_features = ['mean_danceability', 'mean_energy']
    p_scaler = StandardScaler()
    df_playlists[playlist_features] = p_scaler.fit_transform(df_playlists[playlist_features])

    # 2. Map IDs to contiguous integer indices for embedding layers
    all_track_ids = df_tracks['track_id'].unique()
    all_playlist_ids = df_playlists['playlist_id'].unique()

    track2idx = {tid: idx for idx, tid in enumerate(all_track_ids)}
    playlist2idx = {pid: idx for idx, pid in enumerate(all_playlist_ids)}

    df_interactions['playlist_idx'] = df_interactions['playlist_id'].map(playlist2idx)
    df_interactions['track_idx'] = df_interactions['track_id'].map(track2idx)

    # Drop any interactions that don't match tracked IDs
    df_interactions = df_interactions.dropna(subset=['playlist_idx', 'track_idx']).copy()
    df_interactions['playlist_idx'] = df_interactions['playlist_idx'].astype(int)
    df_interactions['track_idx'] = df_interactions['track_idx'].astype(int)

    # 3. Fast Negative Sampling
    print(f"Generating {num_negatives} negative samples per positive interaction...")
    pos_pairs = list(zip(df_interactions['playlist_idx'], df_interactions['track_idx']))
    pos_set = set(pos_pairs)

    total_tracks = len(all_track_ids)
    neg_interactions = []

    for p_idx, _ in pos_pairs:
        sampled_neg = 0
        while sampled_neg < num_negatives:
            random_track_idx = np.random.randint(0, total_tracks)
            if (p_idx, random_track_idx) not in pos_set:
                neg_interactions.append((p_idx, random_track_idx, 0))
                sampled_neg += 1

    df_pos = pd.DataFrame([(p, t, 1) for p, t in pos_pairs], columns=['playlist_idx', 'track_idx', 'label'])
    df_neg = pd.DataFrame(neg_interactions, columns=['playlist_idx', 'track_idx', 'label'])

    df_dataset = pd.concat([df_pos, df_neg], ignore_index=True)
    df_dataset = df_dataset.sample(frac=1.0, random_state=42).reset_index(drop=True)

    # 4. Train / Test Split
    train_df, test_df = train_test_split(df_dataset, test_size=0.2, random_state=42, stratify=df_dataset['label'])

    os.makedirs("data/processed", exist_ok=True)
    train_df.to_parquet("data/processed/retrieval_train.parquet", index=False)
    test_df.to_parquet("data/processed/retrieval_test.parquet", index=False)
    df_tracks.to_parquet("data/processed/tracks_normalized.parquet", index=False)
    df_playlists.to_parquet("data/processed/playlists_normalized.parquet", index=False)

    print("\n--- Retrieval Dataset Prepared ---")
    print(f"Total training samples: {len(train_df)}")
    print(f"Total test samples: {len(test_df)}")
    print("Files saved to data/processed/")

if __name__ == "__main__":
    create_retrieval_dataset()