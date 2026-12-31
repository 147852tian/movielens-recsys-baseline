# 🎬 MovieLens-100K Recommendation System Baseline

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![NumPy](https://img.shields.io/badge/NumPy-1.24%2B-013243)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.3%2B-F7931E)

本项目聚焦经典推荐系统算法的底层实现与工程评估，包含**纯 NumPy 从零手写算法**以及基于 **Scikit-Learn 在 MovieLens-100K 数据集上的 Top-K 排序评估基准**。

## 📂 项目文件结构

```text
movielens-recsys-baseline/
├── 手写矩阵分解.py      # 纯 NumPy 手写 User/Item-CF、Biased-SVD 与 ALS
├── 基线复现.py          # MovieLens-100K 自动下载、特征建模与 Top-K 指标评估
├── requirements.txt    # 项目依赖清单
└── README.md           # 项目说明文档
