import os
import math
import pandas as pd
import numpy as np

def train_item_based(cleaned_dir='data/cleaned', out_dir='data/score_matrices'):
    os.makedirs(out_dir, exist_ok=True)
    print("--- Step 6: Training Item-Based Collaborative Filtering ---")
    
    train_df = pd.read_csv(os.path.join(cleaned_dir, 'train.csv'))
    full_df = pd.read_csv(os.path.join(cleaned_dir, 'final_users_courses.csv'))
    
    all_users = full_df['Reviewer'].unique().tolist()
    all_courses = full_df['Course Name'].unique().tolist()
    
    # Binary User-Item co-enrollment matrix
    user_course = train_df.pivot_table(
        index='Reviewer', 
        columns='Course Name', 
        values='Individual Rating',
        aggfunc=lambda x: 1.0
    ).fillna(0)
    
    user_course = user_course.reindex(index=all_users, columns=all_courses, fill_value=0)
    binary_mat = (user_course.values > 0).astype(np.float64)
    
    # Jaccard similarity between items over co-enrollment patterns
    intersection = np.dot(binary_mat.T, binary_mat)
    item_counts = binary_mat.sum(axis=0)
    union = item_counts[:, None] + item_counts[None, :] - intersection
    item_sim = np.where(union > 0, intersection / union, 0.0)
    np.fill_diagonal(item_sim, 0.0)
    
    # Predict user scores
    sim_sum = np.abs(item_sim).sum(axis=1, keepdims=True).T + 1e-9
    pred_scores = np.dot(binary_mat, item_sim) / sim_sum
    
    score_df = pd.DataFrame(pred_scores, index=all_users, columns=all_courses)
    out_path = os.path.join(out_dir, 'scoring_matrix_item_based_cf.csv')
    score_df.to_csv(out_path)
    print(f"Item-Based CF scoring matrix saved to {out_path} (Shape: {score_df.shape})")

    # --- Evaluate on held-out test set ---
    test_path = os.path.join(cleaned_dir, 'test.csv')
    eval_path = os.path.join(cleaned_dir, 'eval.csv')
    metrics = {}
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        eval_df = pd.read_csv(eval_path) if os.path.exists(eval_path) else None
        metrics = _evaluate_top_k(score_df, test_df, train_df, eval_df=eval_df, k=10)
        print(f"  [Item-Based CF] Precision@10: {metrics['Precision@10']:.4f} | Recall@10: {metrics['Recall@10']:.4f} | NDCG@10: {metrics['NDCG@10']:.4f}")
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
    train_item_based()
