import os
import sys
import time

from src.generate_synthetic_data import generate_datasets
from src.data_preprocessing import preprocess_data
from src.models.user_based import train_user_based
from src.models.content_based import train_content_based
from src.models.lightgcn import train_lightgcn
from src.models.ncf import train_ncf
from src.models.item_based import train_item_based
from src.models.job_recommendation import train_job_recommendation
from src.models.implicit_lightfm import train_implicit_lightfm
from src.models.hybrid_recommendation import train_hybrid_recommendation
from src.evaluation import evaluate_all_models

def run_full_pipeline(seed=42):
    start_time = time.time()
    print("=" * 70)
    print("      COURSE RECOMMENDATION SYSTEM - FULL PIPELINE RUNNER      ")
    print("=" * 70)
    print()
    print(f"[DATA SOURCE]  This pipeline uses SYNTHETIC data generated from")
    print(f"               domain templates (250 courses, 150 users, seed={seed}).")
    print("               The raw CSVs in data/raw/ are regenerated each run.")
    print("               Train/Eval/Test split: 80% / 10% / 10% per-user (chronological).")
    print()

    # 1. Dataset generation (synthetic)
    generate_datasets(raw_dir='data/raw', seed=seed)

    # 2. Preprocessing & chronological train/test split
    preprocess_data(raw_dir='data/raw', cleaned_dir='data/cleaned')

    # 3. Model training & per-model evaluation (Precision@10, Recall@10, NDCG@10)
    all_model_metrics = {}

    _, m = train_user_based(cleaned_dir='data/cleaned', out_dir='data/score_matrices')
    all_model_metrics['User-Based CF'] = m

    _, m = train_content_based(cleaned_dir='data/cleaned', out_dir='data/score_matrices')
    all_model_metrics['Content-Based'] = m

    _, m = train_lightgcn(cleaned_dir='data/cleaned', out_dir='data/score_matrices', epochs=10, seed=seed)
    all_model_metrics['LightGCN'] = m

    _, m = train_ncf(cleaned_dir='data/cleaned', out_dir='data/score_matrices', epochs=30, neg_ratio=4, seed=seed)
    all_model_metrics['NCF'] = m

    _, m = train_item_based(cleaned_dir='data/cleaned', out_dir='data/score_matrices')
    all_model_metrics['Item-Based CF'] = m

    _, m = train_job_recommendation(cleaned_dir='data/cleaned', out_dir='data/score_matrices')
    all_model_metrics['Job-Skills'] = m

    _, m = train_implicit_lightfm(cleaned_dir='data/cleaned', out_dir='data/score_matrices', seed=seed)
    all_model_metrics['Implicit (SVD)'] = m

    # 4. Hybrid ensemble (uses all 7 scoring matrices)
    hybrid_mat, hybrid_metrics = train_hybrid_recommendation(
        cleaned_dir='data/cleaned', score_dir='data/score_matrices'
    )
    all_model_metrics['Hybrid (Ensemble)'] = hybrid_metrics

    # 5. Consolidated benchmark table (all 8 models)
    print()
    print("=" * 70)
    print("   FINAL CONSOLIDATED EVALUATION — ALL 8 MODELS (Top-10 Metrics)  ")
    print("=" * 70)
    print(f"{'Model':<22} | {'Precision@10':>12} | {'Recall@10':>10} | {'NDCG@10':>8}")
    print("-" * 63)
    for model_name, metrics in all_model_metrics.items():
        p   = metrics.get('Precision@10', 0.0)
        r   = metrics.get('Recall@10',    0.0)
        ndcg = metrics.get('NDCG@10',     0.0)
        print(f"{model_name:<22} | {p:12.4f} | {r:10.4f} | {ndcg:8.4f}")
    print("-" * 63)

    # 6. Full comprehensive evaluation (saves CSV + JSON + charts)
    all_metrics_df = evaluate_all_models(cleaned_dir='data/cleaned', score_dir='data/score_matrices', seed=seed)

    elapsed = time.time() - start_time
    print("=" * 70)
    print(f"PIPELINE COMPLETED SUCCESSFULLY IN {elapsed:.2f} SECONDS!")
    print("=" * 70)
    return all_model_metrics

if __name__ == '__main__':
    run_full_pipeline()
