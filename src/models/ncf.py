import os
import math
import torch
import torch.nn as nn
import pandas as pd
import numpy as np

class NeuMF(nn.Module):
    def __init__(self, num_users, num_items, latent_dim_mf=16, latent_dim_mlp=16, mlp_hidden_dims=[32, 16]):
        super(NeuMF, self).__init__()
        self.user_embed_mf = nn.Embedding(num_users, latent_dim_mf)
        self.item_embed_mf = nn.Embedding(num_items, latent_dim_mf)
        
        self.user_embed_mlp = nn.Embedding(num_users, latent_dim_mlp)
        self.item_embed_mlp = nn.Embedding(num_items, latent_dim_mlp)
        
        mlp_layers = []
        input_dim = latent_dim_mlp * 2
        for h_dim in mlp_hidden_dims:
            mlp_layers.append(nn.Linear(input_dim, h_dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(0.2))
            input_dim = h_dim
        self.mlp = nn.Sequential(*mlp_layers)
        
        final_dim = latent_dim_mf + mlp_hidden_dims[-1]
        self.prediction_layer = nn.Linear(final_dim, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, user_indices, item_indices):
        user_mf = self.user_embed_mf(user_indices)
        item_mf = self.item_embed_mf(item_indices)
        mf_vector = user_mf * item_mf
        
        user_mlp = self.user_embed_mlp(user_indices)
        item_mlp = self.item_embed_mlp(item_indices)
        mlp_input = torch.cat([user_mlp, item_mlp], dim=-1)
        mlp_vector = self.mlp(mlp_input)
        
        combined = torch.cat([mf_vector, mlp_vector], dim=-1)
        logits = self.prediction_layer(combined)
        return self.sigmoid(logits)

def train_ncf(cleaned_dir='data/cleaned', out_dir='data/score_matrices', epochs=30, neg_ratio=4, seed=42):
    os.makedirs(out_dir, exist_ok=True)
    print("--- Step 5: Training Neural Collaborative Filtering (NCF) ---")
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    
    train_df = pd.read_csv(os.path.join(cleaned_dir, 'train.csv'))
    full_df = pd.read_csv(os.path.join(cleaned_dir, 'final_users_courses.csv'))
    
    all_users = full_df['Reviewer'].unique().tolist()
    all_courses = full_df['Course Name'].unique().tolist()
    
    user2id = {u: i for i, u in enumerate(all_users)}
    item2id = {c: i for i, c in enumerate(all_courses)}
    
    n_users = len(all_users)
    n_items = len(all_courses)
    
    valid_train = train_df[train_df['Reviewer'].isin(user2id) & train_df['Course Name'].isin(item2id)]
    pos_u = [user2id[u] for u in valid_train['Reviewer']]
    pos_i = [item2id[c] for c in valid_train['Course Name']]
    pos_r = (valid_train['Individual Rating'].values / 5.0).astype(np.float32)

    user_pos_items = {}
    for u, i in zip(pos_u, pos_i):
        user_pos_items.setdefault(u, set()).add(i)
    
    model = NeuMF(n_users, n_items, latent_dim_mf=16, latent_dim_mlp=16, mlp_hidden_dims=[32, 16])
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    
    model.train()
    for epoch in range(1, epochs + 1):
        # Sample negative (unobserved) courses: neg_ratio per observed interaction with target 0.0
        neg_u, neg_i = [], []
        for u in pos_u:
            seen_items = user_pos_items[u]
            sampled = 0
            while sampled < neg_ratio:
                cand = int(rng.integers(0, n_items))
                if cand not in seen_items:
                    neg_u.append(u)
                    neg_i.append(cand)
                    sampled += 1
        u_idx = torch.tensor(pos_u + neg_u, dtype=torch.long)
        i_idx = torch.tensor(pos_i + neg_i, dtype=torch.long)
        targets = torch.tensor(
            np.concatenate([pos_r, np.zeros(len(neg_u), dtype=np.float32)]),
            dtype=torch.float32,
        ).unsqueeze(1)

        optimizer.zero_grad()
        preds = model(u_idx, i_idx)
        loss = criterion(preds, targets)
        loss.backward()
        optimizer.step()
        
        if epoch % 5 == 0 or epoch == epochs:
            print(f"  NCF Epoch {epoch}/{epochs} - MSE Loss: {loss.item():.4f}")
            
    # Full prediction matrix
    model.eval()
    score_matrix = np.zeros((n_users, n_items))
    with torch.no_grad():
        for u in range(n_users):
            u_t = torch.tensor([u] * n_items, dtype=torch.long)
            i_t = torch.arange(n_items, dtype=torch.long)
            p = model(u_t, i_t).squeeze().numpy()
            score_matrix[u] = p
            
    score_df = pd.DataFrame(score_matrix, index=all_users, columns=all_courses)
    out_path = os.path.join(out_dir, 'scoring_matrix_ncf.csv')
    score_df.to_csv(out_path)
    print(f"NCF scoring matrix saved to {out_path} (Shape: {score_df.shape})")

    # --- Evaluate on held-out test set ---
    test_path = os.path.join(cleaned_dir, 'test.csv')
    eval_path = os.path.join(cleaned_dir, 'eval.csv')
    metrics = {}
    if os.path.exists(test_path):
        test_df = pd.read_csv(test_path)
        eval_df = pd.read_csv(eval_path) if os.path.exists(eval_path) else None
        metrics = _evaluate_top_k(score_df, test_df, train_df, eval_df=eval_df, k=10)
        print(f"  [NCF]        Precision@10: {metrics['Precision@10']:.4f} | Recall@10: {metrics['Recall@10']:.4f} | NDCG@10: {metrics['NDCG@10']:.4f}")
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
    train_ncf()
