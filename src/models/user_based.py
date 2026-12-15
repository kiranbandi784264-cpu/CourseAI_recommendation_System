import os
import math
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

def train_user_based(cleaned_dir='data/cleaned', out_dir='data/score_matrices', top_k_neighbors=30):
    os.makedirs(out_dir, exist_ok=True)
    print("--- Step 2: Training User-Based Collaborative Filtering (UBCF) ---")
    
    train_df = pd.read_csv(os.path.join(cleaned_dir, 'train.csv'))
    full_df = pd.read_csv(os.path.join(cleaned_dir, 'final_users_courses.csv'))
    
    analyzer = SentimentIntensityAnalyzer()
    
    # Calculate sentiment compound score for reviews
    def get_sentiment(text):
        if pd.isna(text):
            return 0.0
        return analyzer.polarity_scores(str(text))['compound']

    train_df['Sentiment'] = train_df['Review'].apply(get_sentiment)
    
    # Interaction weight combining rating and sentiment
    train_df['Weight'] = train_df['Individual Rating'] * (1.0 + 0.2 * train_df['Sentiment'])
    
    # Pivot user-course matrix
    user_course_matrix = train_df.pivot_table(
        index='Reviewer', 
        columns='Course Name', 
        values='Weight', 
        aggfunc='mean'
    ).fillna(0)
    
    all_users = full_df['Reviewer'].unique()
    all_courses = full_df['Course Name'].unique()
    
    user_course_matrix = user_course_matrix.reindex(index=all_users, columns=all_courses, fill_value=0)
    
    # Compute User Similarity and retain the top-K most similar learners per user
    user_sim = cosine_similarity(user_course_matrix)
    sim_masked = user_sim.copy()
    np.fill_diagonal(sim_masked, -np.inf)
    k_neighbors = min(top_k_neighbors, sim_masked.shape[1] - 1)
    top_k_idx = np.argpartition(sim_masked, -k_neighbors, axis=1)[:, -k_neighbors:]
    neighbor_sim = np.zeros_like(user_sim)
    rows = np.arange(user_sim.shape[0])[:, None]
    neighbor_sim[rows, top_k_idx] = np.maximum(0.0, user_sim[rows, top_k_idx])
    
    # Score Prediction Matrix over top-K similar learners
    sim_sum = np.abs(neighbor_sim).sum(axis=1, keepdims=True) + 1e-9
    pred_matrix = np.dot(neighbor_sim, user_course_matrix.values) / sim_sum
    
    score_df = pd.DataFrame(pred_matrix, index=all_users, columns=all_courses)
    
    out_path = os.path.join(out_dir, 'scoring_matrix_ubcf.csv')
    score_df.to_csv(out_path)
    print(f"UBCF scoring matrix saved to {out_path} (Shape: {score_df.shape})")

    # --- Evaluate on held-out test set ---
    test_path = os.path.join(cleaned_dir, 'test.csv')
    eval_path = os.path.join(cleaned_dir, 'eval.csv')
    metrics = {}
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        eval_df = pd.read_csv(eval_path) if os.path.exists(eval_path) else None
        metrics = _evaluate_top_k(score_df, test_df, train_df, eval_df=eval_df, k=10)
        print(f"  [UBCF]       Precision@10: {metrics['Precision@10']:.4f} | Recall@10: {metrics['Recall@10']:.4f} | NDCG@10: {metrics['NDCG@10']:.4f}")
    return score_df, metrics


def _evaluate_top_k(score_df, test_df, train_df=None, eval_df=None, k=10):
    """Shared Top-K evaluation used by all models (masks train and validation)."""
    actuals = test_df.groupby('Reviewer')['Course Name'].agg(set).to_dict()
    seen = train_df.groupby('Reviewer')['Course Name'].agg(set).to_dict() if train_df is not None else {}
    if eval_df is not None:
        for u, courses in eval_df.groupby('Reviewer')['Course Name'].agg(set).items():
            seen.setdefault(u, set()).update(courses)
    precisions, recalls, ndcgs = [], [], []
    for user, actual_set in actuals.items():
        if user not in score_df.index or not actual_set:
            continue
        scores = score_df.loc[user].copy()
        for c in seen.get(user, set()):
            if c in scores.index:
                scores[c] = -1e9
        recs = scores.sort_values(ascending=False).index[:k].tolist()
        hits = len(set(recs) & actual_set)
        precisions.append(hits / float(k))
        recalls.append(hits / float(len(actual_set)))
        dcg = sum(1.0 / math.log2(i + 2) for i, item in enumerate(recs) if item in actual_set)
        idcg = sum(1.0 / math.log2(i + 2) for i in range(min(k, len(actual_set))))
        ndcgs.append(dcg / (idcg + 1e-9) if idcg > 0 else 0.0)
    return {
        'Precision@10': float(np.mean(precisions)) if precisions else 0.0,
        'Recall@10':    float(np.mean(recalls))    if recalls    else 0.0,
        'NDCG@10':      float(np.mean(ndcgs))      if ndcgs      else 0.0,
    }


if __name__ == '__main__':
    train_user_based()
