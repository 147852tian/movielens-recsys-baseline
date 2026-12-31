import os
import zipfile
import urllib.request
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.model_selection import train_test_split
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.preprocessing import OneHotEncoder


# ==========================================
# 1. 自动下载并加载 MovieLens-100K
# ==========================================
def load_movielens_100k(data_dir="./data"):
    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "ml-100k.zip")
    extract_path = os.path.join(data_dir, "ml-100k")

    if not os.path.exists(extract_path):
        url = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"
        print(f"正在下载 MovieLens-100K 数据集: {url} ...")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)
        print("下载并解压完成！")

    ratings_file = os.path.join(extract_path, "u.data")
    df = pd.read_csv(
        ratings_file,
        sep="\t",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    # 将 ID 映射为从 0 开始的连续索引
    df["user_idx"] = df["user_id"].astype("category").cat.codes
    df["item_idx"] = df["item_id"].astype("category").cat.codes
    return df


# ==========================================
# 2. Top-K 推荐评估指标 (Precision / Recall / NDCG)
# ==========================================
def evaluate_top_k(pred_scores, train_df, test_df, n_users, n_items, k=10, threshold=4.0):
    """
    pred_scores: shape (n_users, n_items) 预测得分矩阵
    threshold: 评分 >= 4.0 视为正样本 (用户真正喜欢的电影)
    """
    # 记录训练集已交互过的物品，推荐时过滤掉
    train_interacted = train_df.groupby("user_idx")["item_idx"].apply(set).to_dict()
    # 测试集中的正样本集合
    test_pos = (
        test_df[test_df["rating"] >= threshold]
        .groupby("user_idx")["item_idx"]
        .apply(set)
        .to_dict()
    )

    precisions, recalls, ndcgs = [], [], []

    for u in range(n_users):
        if u not in test_pos or len(test_pos[u]) == 0:
            continue

        scores = pred_scores[u].copy()
        # 屏蔽训练集中已看过的电影
        seen_items = list(train_interacted.get(u, []))
        scores[seen_items] = -np.inf

        # 取 Top-K 推荐列表
        top_k_items = np.argsort(scores)[::-1][:k]
        ground_truth = test_pos[u]

        # 命中数
        hits = [1 if item in ground_truth else 0 for item in top_k_items]
        n_hits = sum(hits)

        # Precision@K & Recall@K
        precisions.append(n_hits / k)
        recalls.append(n_hits / len(ground_truth))

        # NDCG@K
        dcg = sum(hit / np.log2(idx + 2) for idx, hit in enumerate(hits))
        ideal_hits = [1] * min(len(ground_truth), k)
        idcg = sum(hit / np.log2(idx + 2) for idx, hit in enumerate(ideal_hits))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)

    return {
        f"Precision@{k}": np.mean(precisions),
        f"Recall@{k}": np.mean(recalls),
        f"NDCG@{k}": np.mean(ndcgs),
    }


# ==========================================
# 3. 运行 Sklearn Baselines
# ==========================================
def run_baselines():
    df = load_movielens_100k()
    n_users = df["user_idx"].nunique()
    n_items = df["item_idx"].nunique()
    print(f"数据集规模: {n_users} 用户, {n_items} 电影, {len(df)} 条评分")

    # 按 80/20 划分训练集与测试集
    train_df, test_df = train_test_split(df, test_size=0.2, random_state=42)

    # ------------------------------------------
    # Baseline A: sklearn TruncatedSVD (隐语义矩阵分解)
    # ------------------------------------------
    R_train = csr_matrix(
        (train_df["rating"], (train_df["user_idx"], train_df["item_idx"])),
        shape=(n_users, n_items),
    )
    svd = TruncatedSVD(n_components=20, random_state=42)
    user_factors = svd.fit_transform(R_train)
    item_factors = svd.components_
    pred_svd = np.dot(user_factors, item_factors)

    metrics_svd = evaluate_top_k(pred_svd, train_df, test_df, n_users, n_items, k=10)
    print("\n[Baseline 1: Sklearn TruncatedSVD (k=20)]")
    for name, val in metrics_svd.items():
        print(f"  {name}: {val:.4f}")

    # ------------------------------------------
    # Baseline B: sklearn Ridge Regression (One-Hot 特征模型)
    # ------------------------------------------
    encoder = OneHotEncoder(categories=[range(n_users), range(n_items)])
    X_train = encoder.fit_transform(train_df[["user_idx", "item_idx"]])
    y_train = train_df["rating"].values

    ridge = Ridge(alpha=10.0, random_state=42)
    ridge.fit(X_train, y_train)

    # 提取用户权重与物品权重重构全量评分矩阵 (避免构建百万级笛卡尔积)
    user_weights = ridge.coef_[:n_users]
    item_weights = ridge.coef_[n_users:]
    pred_ridge = (
        ridge.intercept_
        + user_weights[:, np.newaxis]
        + item_weights[np.newaxis, :]
    )

    metrics_ridge = evaluate_top_k(pred_ridge, train_df, test_df, n_users, n_items, k=10)
    print("\n[Baseline 2: Sklearn Ridge Regression]")
    for name, val in metrics_ridge.items():
        print(f"  {name}: {val:.4f}")


if __name__ == "__main__":
    run_baselines()