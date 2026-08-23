import pandas as pd
import xgboost as xgb
from sklearn.metrics import accuracy_score, roc_auc_score, classification_report
import os

def train_ranking_model():
    print("Loading data for Stage 2 (Ranking)...")
    
    # 1. Load the train/test sets from Stage 1
    train_df = pd.read_parquet("data/processed/retrieval_train.parquet")
    test_df = pd.read_parquet("data/processed/retrieval_test.parquet")

    # 2. Load the original tabular features
    df_tracks = pd.read_parquet("data/interim/track_features.parquet")
    df_playlists = pd.read_parquet("data/interim/playlists.parquet")

    # Recreate the exact mappings used in Stage 1 to map indices back to string IDs
    track_ids = df_tracks['track_id'].unique()
    playlist_ids = df_playlists['playlist_id'].unique()

    idx2track = {idx: tid for idx, tid in enumerate(track_ids)}
    idx2playlist = {idx: pid for idx, pid in enumerate(playlist_ids)}

    train_df['track_id'] = train_df['track_idx'].map(idx2track)
    train_df['playlist_id'] = train_df['playlist_idx'].map(idx2playlist)

    test_df['track_id'] = test_df['track_idx'].map(idx2track)
    test_df['playlist_id'] = test_df['playlist_idx'].map(idx2playlist)

    # 3. Merge features to create the final tabular dataset
    print("Merging explicit features for XGBoost...")
    track_cols = ['track_id', 'danceability', 'energy', 'tempo', 'popularity']
    playlist_cols = ['playlist_id', 'mean_danceability', 'mean_energy', 'num_tracks']

    train_merged = train_df.merge(df_tracks[track_cols], on='track_id', how='left')
    train_merged = train_merged.merge(df_playlists[playlist_cols], on='playlist_id', how='left')

    test_merged = test_df.merge(df_tracks[track_cols], on='track_id', how='left')
    test_merged = test_merged.merge(df_playlists[playlist_cols], on='playlist_id', how='left')

    # 4. Define our Feature Matrix (X) and Target (y)
    feature_cols = ['danceability', 'energy', 'tempo', 'popularity', 'mean_danceability', 'mean_energy', 'num_tracks']
    
    X_train = train_merged[feature_cols]
    y_train = train_merged['label']

    X_test = test_merged[feature_cols]
    y_test = test_merged['label']

    # 5. Train the MLOps Ranker
    print("Training XGBoost Ranker (this might take a few seconds)...")
    # We use scale_pos_weight=4 because we generated 4 negatives for every 1 positive interaction
    ranker = xgb.XGBClassifier(
        n_estimators=150,
        learning_rate=0.1,
        max_depth=6,
        scale_pos_weight=4.0, 
        random_state=42,
        eval_metric='auc'
    )

    ranker.fit(X_train, y_train)

    # 6. Evaluation
    print("\n--- Model Evaluation ---")
    preds = ranker.predict(X_test)
    proba = ranker.predict_proba(X_test)[:, 1]

    print(f"Accuracy: {accuracy_score(y_test, preds):.4f}")
    print(f"ROC-AUC Score: {roc_auc_score(y_test, proba):.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, preds))

    # 7. Save model artifact for the API
    os.makedirs("models", exist_ok=True)
    model_path = "models/xgboost_ranker.json"
    ranker.save_model(model_path)
    print(f"\n[SUCCESS] XGBoost Ranking Model saved to {model_path}")

if __name__ == "__main__":
    train_ranking_model()