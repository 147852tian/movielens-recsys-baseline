import numpy as np


class HandcraftedRecSys:
    def __init__(self, n_users, n_items, n_factors=10, lr=0.01, reg=0.05, n_epochs=20):
        self.n_users = n_users
        self.n_items = n_items
        self.n_factors = n_factors
        self.lr = lr
        self.reg = reg
        self.n_epochs = n_epochs

    # ==========================================
    # 1. 协同过滤 (User-Based & Item-Based CF)
    # ==========================================
    @staticmethod
    def cosine_similarity_matrix(matrix, axis=0):
        """计算用户(axis=0)或物品(axis=1)之间的余弦相似度矩阵"""
        if axis == 1:
            matrix = matrix.T
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1e-8  # 防止除零
        normalized = matrix / norms
        sim = np.dot(normalized, normalized.T)
        np.fill_diagonal(sim, 0)  # 排除自身相似度
        return sim

    def predict_cf(self, R, k=5, mode="user"):
        """基于 Top-K 相似邻域预测缺失评分"""
        if mode == "user":
            sim = self.cosine_similarity_matrix(R, axis=0)
            target_matrix = R
        else:
            sim = self.cosine_similarity_matrix(R, axis=1)
            target_matrix = R.T

        pred = np.zeros_like(target_matrix, dtype=float)
        for i in range(target_matrix.shape[0]):
            # 取相似度最高的 Top-K 邻居
            top_k_idx = np.argsort(sim[i])[::-1][:k]
            top_k_sims = sim[i][top_k_idx]
            ratings = target_matrix[top_k_idx]

            # 仅对有评分的邻居加权
            mask = (ratings > 0).astype(float)
            weighted_sum = np.dot(top_k_sims, ratings)
            sim_sum = np.dot(np.abs(top_k_sims), mask) + 1e-8
            pred[i] = weighted_sum / sim_sum

        return pred if mode == "user" else pred.T

    # ==========================================
    # 2. FunkSVD (SGD 求解带偏置的矩阵分解)
    # ==========================================
    def fit_svd(self, R):
        """使用随机梯度下降训练 Biased-SVD"""
        self.P = np.random.normal(0, 0.1, (self.n_users, self.n_factors))
        self.Q = np.random.normal(0, 0.1, (self.n_items, self.n_factors))
        self.b_u = np.zeros(self.n_users)
        self.b_i = np.zeros(self.n_items)
        self.mu = np.mean(R[R > 0])

        # 提取所有非零评分的坐标
        user_idx, item_idx = np.nonzero(R)
        samples = list(zip(user_idx, item_idx))

        for epoch in range(self.n_epochs):
            np.random.shuffle(samples)
            total_loss = 0.0
            for u, i in samples:
                r_ui = R[u, i]
                pred = self.mu + self.b_u[u] + self.b_i[i] + np.dot(self.P[u], self.Q[i])
                err = r_ui - pred

                # 梯度更新
                self.b_u[u] += self.lr * (err - self.reg * self.b_u[u])
                self.b_i[i] += self.lr * (err - self.reg * self.b_i[i])
                p_u_old = self.P[u].copy()
                self.P[u] += self.lr * (err * self.Q[i] - self.reg * self.P[u])
                self.Q[i] += self.lr * (err * p_u_old - self.reg * self.Q[i])

                total_loss += err**2

            if (epoch + 1) % 5 == 0:
                rmse = np.sqrt(total_loss / len(samples))
                print(f"[SVD] Epoch {epoch+1:02d}/{self.n_epochs} - Train RMSE: {rmse:.4f}")

    def predict_svd(self):
        return (
            self.mu
            + self.b_u[:, np.newaxis]
            + self.b_i[np.newaxis, :]
            + np.dot(self.P, self.Q.T)
        )

    # ==========================================
    # 3. ALS (交替最小二乘法闭式解)
    # ==========================================
    def fit_als(self, R):
        """交替固定 P 和 Q 求解最小二乘闭式解"""
        self.P = np.random.normal(0, 0.1, (self.n_users, self.n_factors))
        self.Q = np.random.normal(0, 0.1, (self.n_items, self.n_factors))
        I_k = np.eye(self.n_factors)

        for epoch in range(self.n_epochs):
            # 固定 Q，更新每个用户向量 P[u]
            for u in range(self.n_users):
                rated_items = np.where(R[u] > 0)[0]
                if len(rated_items) == 0:
                    continue
                Q_sub = self.Q[rated_items]
                R_sub = R[u, rated_items]
                A = np.dot(Q_sub.T, Q_sub) + self.reg * len(rated_items) * I_k
                b = np.dot(Q_sub.T, R_sub)
                self.P[u] = np.linalg.solve(A, b)

            # 固定 P，更新每个物品向量 Q[i]
            for i in range(self.n_items):
                rated_users = np.where(R[:, i] > 0)[0]
                if len(rated_users) == 0:
                    continue
                P_sub = self.P[rated_users]
                R_sub = R[rated_users, i]
                A = np.dot(P_sub.T, P_sub) + self.reg * len(rated_users) * I_k
                b = np.dot(P_sub.T, R_sub)
                self.Q[i] = np.linalg.solve(A, b)

            # 计算观测集 RMSE
            mask = R > 0
            pred = np.dot(self.P, self.Q.T)
            rmse = np.sqrt(np.mean((R[mask] - pred[mask]) ** 2))
            if (epoch + 1) % 5 == 0:
                print(f"[ALS] Epoch {epoch+1:02d}/{self.n_epochs} - Train RMSE: {rmse:.4f}")

    def predict_als(self):
        return np.dot(self.P, self.Q.T)


if __name__ == "__main__":
    # 构造模拟评分矩阵 (6个用户 x 8部电影, 0表示未评分)
    np.random.seed(42)
    R_mock = np.array([
        [5, 4, 0, 0, 1, 0, 2, 0],
        [4, 5, 4, 0, 0, 1, 0, 1],
        [0, 4, 5, 4, 0, 0, 2, 0],
        [1, 0, 0, 2, 5, 4, 0, 5],
        [0, 1, 1, 0, 4, 5, 4, 0],
        [1, 0, 2, 0, 5, 0, 5, 4],
    ], dtype=float)

    model = HandcraftedRecSys(n_users=6, n_items=8, n_factors=3, lr=0.02, reg=0.05, n_epochs=20)

    print("--- 1. User-Based CF 预测 ---")
    cf_pred = model.predict_cf(R_mock, k=2, mode="user")
    print(np.round(cf_pred, 2))

    print("\n--- 2. Biased-SVD 训练 ---")
    model.fit_svd(R_mock)
    print(np.round(model.predict_svd(), 2))

    print("\n--- 3. ALS 训练 ---")
    model.fit_als(R_mock)
    print(np.round(model.predict_als(), 2))