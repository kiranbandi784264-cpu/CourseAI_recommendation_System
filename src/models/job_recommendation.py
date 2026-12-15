import os
import math
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def train_job_recommendation(cleaned_dir='data/cleaned', out_dir='data/score_matrices'):
    os.makedirs(out_dir, exist_ok=True)
    print("--- Step 7: Training Job-Skills Gap Recommendation Model ---")
    
    train_df = pd.read_csv(os.path.join(cleaned_dir, 'train.csv'))
    full_df = pd.read_csv(os.path.join(cleaned_dir, 'final_users_courses.csv'))
    jobs_df = pd.read_csv(os.path.join(cleaned_dir, 'final_jobs.csv'))
    
    all_users = full_df['Reviewer'].unique().tolist()
    
    courses_info = full_df[['Course Name', 'Course Skills', 'Description']].drop_duplicates(subset=['Course Name'])
    courses_info['Text'] = courses_info['Course Skills'].fillna('') + ' ' + courses_info['Description'].fillna('')
    all_courses = courses_info['Course Name'].tolist()
    
    # Build the TF-IDF vocabulary over ALL course texts + ALL job skill strings.
    # This shared vocabulary is used for every per-job scoring later.
    all_job_texts = jobs_df['Job Skills'].dropna().tolist()
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf.fit(courses_info['Text'].tolist() + all_job_texts)
    
    course_vectors = tfidf.transform(courses_info['Text'])  # shape: (num_courses, vocab)

    # ----------------------------------------------------------------
    # Build ONE scoring matrix per unique job title so that each
    # user is scored against the job they actually selected in the UI.
    # For the pre-computed default matrix we use ALL jobs combined
    # (backward-compatible fallback for old pipeline runs).
    # ----------------------------------------------------------------
    job_titles = jobs_df['Job Title'].unique().tolist() if 'Job Title' in jobs_df.columns else []

    def _score_users_for_job_text(job_text):
        """Return a (users x courses) numpy array scored against one job description."""
        job_vec = tfidf.transform([job_text])  # shape: (1, vocab)
        matrix = np.zeros((len(all_users), len(all_courses)))
        for u_idx, user in enumerate(all_users):
            user_history = train_df[train_df['Reviewer'] == user]
            completed = user_history['Course Name'].values
            if len(completed) > 0:
                comp_idx = [all_courses.index(c) for c in completed if c in all_courses]
                if comp_idx:
                    user_skill_vec = np.mean(course_vectors[comp_idx].toarray(), axis=0, keepdims=True)
                    gap_vec = np.maximum(0, job_vec.toarray() - user_skill_vec)  # ReLU skill gap
                else:
                    gap_vec = job_vec.toarray()
            else:
                gap_vec = job_vec.toarray()
            matrix[u_idx] = cosine_similarity(course_vectors, gap_vec).flatten()
        return matrix

    # --- Default matrix: all jobs combined (used when no specific job is selected) ---
    all_jobs_text = " ".join(all_job_texts)
    default_matrix = _score_users_for_job_text(all_jobs_text)
    score_df = pd.DataFrame(default_matrix, index=all_users, columns=all_courses)

    out_path = os.path.join(out_dir, 'scoring_matrix_jobs.csv')
    score_df.to_csv(out_path)
    print(f"Job-Skill Gap scoring matrix saved to {out_path} (Shape: {score_df.shape})")

    # --- Per-job matrices (one file per unique job title for real-time use) ---
    per_job_dir = os.path.join(out_dir, 'per_job')
    os.makedirs(per_job_dir, exist_ok=True)
    for title in job_titles:
        job_rows = jobs_df[jobs_df['Job Title'] == title]
        job_text = " ".join(job_rows['Job Skills'].dropna().tolist())
        if not job_text.strip():
            continue
        mat = _score_users_for_job_text(job_text)
        df_j = pd.DataFrame(mat, index=all_users, columns=all_courses)
        safe_name = title.replace('/', '_').replace(' ', '_').lower()
        df_j.to_csv(os.path.join(per_job_dir, f'scoring_matrix_jobs_{safe_name}.csv'))
    print(f"  Per-job matrices saved to {per_job_dir}/ ({len(job_titles)} job titles)")

    # --- Evaluate on held-out test set ---
    test_path = os.path.join(cleaned_dir, 'test.csv')
    eval_path = os.path.join(cleaned_dir, 'eval.csv')
    metrics = {}
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        eval_df = pd.read_csv(eval_path) if os.path.exists(eval_path) else None
        metrics = _evaluate_top_k(score_df, test_df, train_df, eval_df=eval_df, k=10)
        print(f"  [Job-Skills] Precision@10: {metrics['Precision@10']:.4f} | Recall@10: {metrics['Recall@10']:.4f} | NDCG@10: {metrics['NDCG@10']:.4f}")
    return score_df, metrics


def get_job_scores(user, selected_job, cleaned_dir='data/cleaned', score_dir='data/score_matrices'):
    """
    Real-time per-job scoring for the Flask /api/recommend endpoint.
    Loads the pre-computed per-job matrix for `selected_job` if available,
    otherwise falls back to the default all-jobs matrix.
    Returns a pandas Series of scores for the given user, indexed by course name.
    """
    safe_name = selected_job.replace('/', '_').replace(' ', '_').lower()
    per_job_path = os.path.join(score_dir, 'per_job', f'scoring_matrix_jobs_{safe_name}.csv')
    fallback_path = os.path.join(score_dir, 'scoring_matrix_jobs.csv')

    target_path = per_job_path if os.path.exists(per_job_path) else fallback_path
    if not os.path.exists(target_path):
        return None

    score_df = pd.read_csv(target_path, index_col=0)
    if user not in score_df.index:
        user = score_df.index[0]
    return score_df.loc[user].sort_values(ascending=False)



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
    train_job_recommendation()
