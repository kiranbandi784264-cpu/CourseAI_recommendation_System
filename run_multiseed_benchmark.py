"""Multi-seed (seeds 0-4) benchmark and statistical hypothesis tests for CourseAI."""

import json
import os
import tempfile
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

from src.generate_synthetic_data import generate_datasets
from src.data_preprocessing import preprocess_data
from src.models.user_based import train_user_based
from src.models.content_based import train_content_based
from src.models.lightgcn import train_lightgcn
from src.models.ncf import train_ncf
from src.models.item_based import train_item_based
from src.models.job_recommendation import train_job_recommendation, get_job_scores
from src.models.implicit_lightfm import train_implicit_lightfm
from src.models.hybrid_recommendation import train_hybrid_recommendation, min_max_normalize
from src.evaluation import evaluate_single_model, build_reference_score_dfs


COURSEAI_MODELS = [
    ("Content-Based", "scoring_matrix_content_based.csv"),
    ("User-Based CF", "scoring_matrix_ubcf.csv"),
    ("Item-Based CF", "scoring_matrix_item_based_cf.csv"),
    ("LightGCN", "scoring_matrix_lightgcn.csv"),
    ("NCF", "scoring_matrix_ncf.csv"),
    ("Implicit (SVD)", "scoring_matrix_implicit.csv"),
    ("Job-Skills", "scoring_matrix_jobs.csv"),
    ("Hybrid (Ensemble)", "scoring_matrix_hybrid.csv"),
]

METRICS = ["Precision@10", "Recall@10", "HitRate@10", "NDCG@10", "MRR", "F1@10"]


def _bootstrap_ci_diff(a, b, n_boot=2000, seed=42):
    """Compute 95% percentile bootstrap CI and two-sided p-value for mean(a - b)."""
    rng = np.random.default_rng(seed)
    diff = np.asarray(a) - np.asarray(b)
    n = len(diff)
    boot_means = np.empty(n_boot, dtype=float)
    for idx in range(n_boot):
        sample = rng.choice(diff, size=n, replace=True)
        boot_means[idx] = np.mean(sample)
    ci_low, ci_high = np.percentile(boot_means, [2.5, 97.5])
    p_two_sided = 2.0 * min(np.mean(boot_means >= 0), np.mean(boot_means <= 0))
    return float(ci_low), float(ci_high), float(min(1.0, p_two_sided))


def _career_sensitivity(cleaned_dir, score_dir):
    """Measure missing-skill coverage and Top-10 overlap when target role changes (H3)."""
    full_df = pd.read_csv(os.path.join(cleaned_dir, "final_users_courses.csv"))
    train_df = pd.read_csv(os.path.join(cleaned_dir, "train.csv"))
    eval_df = pd.read_csv(os.path.join(cleaned_dir, "eval.csv"))
    jobs_df = pd.read_csv(os.path.join(cleaned_dir, "final_jobs.csv"))

    course_skills_map = (
        full_df.drop_duplicates("Course Name")
        .set_index("Course Name")["Course Skills"]
        .fillna("")
        .to_dict()
    )
    job_titles = jobs_df["Job Title"].unique().tolist()
    if len(job_titles) < 2:
        return {}

    role_a, role_b = job_titles[0], job_titles[1]
    role_a_skills = {
        s.strip().lower()
        for s in str(jobs_df[jobs_df["Job Title"] == role_a]["Job Skills"].iloc[0]).split(",")
        if s.strip()
    }

    # Preload base matrices for Hybrid role-specific scoring
    base_files = {
        "ubcf": ("scoring_matrix_ubcf.csv", 0.15),
        "content": ("scoring_matrix_content_based.csv", 0.15),
        "lightgcn": ("scoring_matrix_lightgcn.csv", 0.15),
        "ncf": ("scoring_matrix_ncf.csv", 0.15),
        "item": ("scoring_matrix_item_based_cf.csv", 0.10),
        "implicit": ("scoring_matrix_implicit.csv", 0.15),
    }
    non_job_hybrid = None
    for _, (fname, w) in base_files.items():
        mat = min_max_normalize(pd.read_csv(os.path.join(score_dir, fname), index_col=0))
        non_job_hybrid = mat * w if non_job_hybrid is None else non_job_hybrid + mat * w

    safe_a = role_a.replace("/", "_").replace(" ", "_").lower()
    safe_b = role_b.replace("/", "_").replace(" ", "_").lower()
    job_mat_a = min_max_normalize(
        pd.read_csv(os.path.join(score_dir, "per_job", f"scoring_matrix_jobs_{safe_a}.csv"), index_col=0)
    )
    job_mat_b = min_max_normalize(
        pd.read_csv(os.path.join(score_dir, "per_job", f"scoring_matrix_jobs_{safe_b}.csv"), index_col=0)
    )
    hyb_a = non_job_hybrid + job_mat_a.reindex_like(non_job_hybrid).fillna(0) * 0.15
    hyb_b = non_job_hybrid + job_mat_b.reindex_like(non_job_hybrid).fillna(0) * 0.15

    seen = train_df.groupby("Reviewer")["Course Name"].agg(set).to_dict()
    for u, courses in eval_df.groupby("Reviewer")["Course Name"].agg(set).items():
        seen.setdefault(u, set()).update(courses)

    job_overlaps, hyb_overlaps, job_cov = [], [], []
    for user in non_job_hybrid.index:
        user_seen = seen.get(user, set())
        user_train = set(train_df[train_df["Reviewer"] == user]["Course Name"])
        learned = set()
        for c in user_train:
            learned.update(s.strip().lower() for s in str(course_skills_map.get(c, "")).split(",") if s.strip())
        missing = role_a_skills - learned

        s_ja = get_job_scores(user, role_a, cleaned_dir=cleaned_dir, score_dir=score_dir).drop(labels=list(user_seen), errors="ignore")
        s_jb = get_job_scores(user, role_b, cleaned_dir=cleaned_dir, score_dir=score_dir).drop(labels=list(user_seen), errors="ignore")
        top_ja = set(s_ja.head(10).index)
        top_jb = set(s_jb.head(10).index)
        job_overlaps.append(len(top_ja & top_jb) / 10.0)

        hits_missing = 0
        for c in top_ja:
            c_skills = {s.strip().lower() for s in str(course_skills_map.get(c, "")).split(",") if s.strip()}
            if c_skills & missing:
                hits_missing += 1
        job_cov.append(hits_missing / 10.0)

        s_ha = hyb_a.loc[user].drop(labels=list(user_seen), errors="ignore").sort_values(ascending=False)
        s_hb = hyb_b.loc[user].drop(labels=list(user_seen), errors="ignore").sort_values(ascending=False)
        hyb_overlaps.append(len(set(s_ha.head(10).index) & set(s_hb.head(10).index)) / 10.0)

    return {
        "job_skills_missing_skill_coverage": float(np.mean(job_cov)),
        "job_skills_role_change_top10_overlap": float(np.mean(job_overlaps)),
        "hybrid_role_change_top10_overlap": float(np.mean(hyb_overlaps)),
    }


def run_multiseed_benchmark(seeds=(0, 1, 2, 3, 4), out_json="data/multiseed_benchmark_results.json"):
    """Run full data generation, training, and evaluation across multiple seeds."""
    per_model_runs = {name: [] for name, _ in COURSEAI_MODELS}
    per_model_runs["Random (reference)"] = []
    per_model_runs["Popularity (reference)"] = []
    pooled_ndcg = {name: [] for name, _ in COURSEAI_MODELS}
    dataset_stats = []
    career_stats = []

    with tempfile.TemporaryDirectory() as tmp_root:
        for seed in seeds:
            raw_dir = os.path.join(tmp_root, f"seed_{seed}", "raw")
            cleaned_dir = os.path.join(tmp_root, f"seed_{seed}", "cleaned")
            score_dir = os.path.join(tmp_root, f"seed_{seed}", "score_matrices")

            generate_datasets(raw_dir=raw_dir, num_courses=250, seed=seed)
            preprocess_data(raw_dir=raw_dir, cleaned_dir=cleaned_dir)

            train_user_based(cleaned_dir=cleaned_dir, out_dir=score_dir)
            train_content_based(cleaned_dir=cleaned_dir, out_dir=score_dir)
            train_lightgcn(cleaned_dir=cleaned_dir, out_dir=score_dir, epochs=10, seed=seed)
            train_ncf(cleaned_dir=cleaned_dir, out_dir=score_dir, epochs=30, neg_ratio=4, seed=seed)
            train_item_based(cleaned_dir=cleaned_dir, out_dir=score_dir)
            train_job_recommendation(cleaned_dir=cleaned_dir, out_dir=score_dir)
            train_implicit_lightfm(cleaned_dir=cleaned_dir, out_dir=score_dir, seed=seed)
            train_hybrid_recommendation(cleaned_dir=cleaned_dir, score_dir=score_dir)

            full_df = pd.read_csv(os.path.join(cleaned_dir, "final_users_courses.csv"))
            train_df = pd.read_csv(os.path.join(cleaned_dir, "train.csv"))
            eval_df = pd.read_csv(os.path.join(cleaned_dir, "eval.csv"))
            test_df = pd.read_csv(os.path.join(cleaned_dir, "test.csv"))

            dataset_stats.append({
                "seed": seed,
                "courses": int(full_df["Course Name"].nunique()),
                "learners": int(full_df["Reviewer"].nunique()),
                "interactions": int(len(full_df)),
                "train": int(len(train_df)),
                "eval": int(len(eval_df)),
                "test": int(len(test_df)),
            })

            users_sorted = sorted(test_df["Reviewer"].unique())
            for name, fname in COURSEAI_MODELS:
                sdf = pd.read_csv(os.path.join(score_dir, fname), index_col=0)
                res = evaluate_single_model(
                    sdf, test_df, train_df=train_df, eval_df=eval_df, k=10, mask_train=True, return_per_user=True
                )
                per_model_runs[name].append({m: res[m] for m in METRICS})
                pooled_ndcg[name].extend([res["per_user_ndcg"][u] for u in users_sorted if u in res["per_user_ndcg"]])

            rand_df, pop_df = build_reference_score_dfs(full_df, train_df, seed=seed)
            for ref_name, rdf in [("Random (reference)", rand_df), ("Popularity (reference)", pop_df)]:
                res = evaluate_single_model(rdf, test_df, train_df=train_df, eval_df=eval_df, k=10, mask_train=True)
                per_model_runs[ref_name].append({m: res[m] for m in METRICS})

            career_stats.append(_career_sensitivity(cleaned_dir, score_dir))

    summary_rows = []
    for name in list(per_model_runs.keys()):
        runs = per_model_runs[name]
        row = {"Model": name}
        for m in METRICS:
            vals = [r[m] for r in runs]
            row[m] = float(np.mean(vals))
            row[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        summary_rows.append(row)

    # Hypothesis tests on pooled learner-run NDCG@10 pairs
    friedman_stat, friedman_p = friedmanchisquare(*(pooled_ndcg[m] for m, _ in COURSEAI_MODELS))
    wilcoxon_vs_hybrid = {}
    hyb_vals = np.array(pooled_ndcg["Hybrid (Ensemble)"])
    for name, _ in COURSEAI_MODELS:
        if name == "Hybrid (Ensemble)":
            continue
        other_vals = np.array(pooled_ndcg[name])
        diff = hyb_vals - other_vals
        if np.all(diff == 0):
            wilcoxon_vs_hybrid[name] = {"statistic": 0.0, "p_value": 1.0}
        else:
            stat, p_val = wilcoxon(hyb_vals, other_vals)
            wilcoxon_vs_hybrid[name] = {"statistic": float(stat), "p_value": float(p_val)}

    # Best non-hybrid individual model by mean NDCG@10
    best_indiv = max(
        [r for r in summary_rows if r["Model"] in [m for m, _ in COURSEAI_MODELS if m != "Hybrid (Ensemble)"]],
        key=lambda r: r["NDCG@10"],
    )["Model"]
    ci_low, ci_high, boot_p = _bootstrap_ci_diff(pooled_ndcg["Hybrid (Ensemble)"], pooled_ndcg[best_indiv])

    payload = {
        "seeds": list(seeds),
        "n_pooled_pairs": len(hyb_vals),
        "dataset_summary_mean": {
            k: float(np.mean([d[k] for d in dataset_stats]))
            for k in ["courses", "learners", "interactions", "train", "eval", "test"]
        },
        "models": summary_rows,
        "statistical_tests": {
            "friedman_chi2": float(friedman_stat),
            "friedman_p": float(friedman_p),
            "wilcoxon_hybrid_vs_others": wilcoxon_vs_hybrid,
            "best_individual_model": best_indiv,
            "hybrid_minus_best_individual_ndcg_ci95": [ci_low, ci_high],
            "hybrid_minus_best_individual_bootstrap_p": boot_p,
        },
        "career_sensitivity_mean": {
            k: float(np.mean([c[k] for c in career_stats]))
            for k in career_stats[0].keys()
        } if career_stats else {},
    }

    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print("\n" + "=" * 86)
    print(f"   5-SEED BENCHMARK SUMMARY (Seeds {list(seeds)}, {len(hyb_vals)} pooled learner-run pairs)")
    print("=" * 86)
    print(f"{'Model':24} | {'P@10':>7} | {'R@10':>7} | {'HR@10':>7} | {'NDCG@10':>8} | {'MRR':>7} | {'F1@10':>7}")
    print("-" * 86)
    for r in summary_rows:
        print(
            f"{r['Model']:24} | {r['Precision@10']:7.3f} | {r['Recall@10']:7.3f} | "
            f"{r['HitRate@10']:7.3f} | {r['NDCG@10']:8.3f} | {r['MRR']:7.3f} | {r['F1@10']:7.3f}"
        )
    print("-" * 86)
    print(f"Friedman test: chi2={friedman_stat:.3f}, p={friedman_p:.3e}")
    print(f"Best individual: {best_indiv}; Hybrid - {best_indiv} 95% CI=[{ci_low:.4f}, {ci_high:.4f}], p={boot_p:.4f}")
    print(f"Saved multi-seed benchmark to {out_json}")
    return payload


if __name__ == "__main__":
    run_multiseed_benchmark()
