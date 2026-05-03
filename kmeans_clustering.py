import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)
from typing import Tuple, Optional, Dict, List
import warnings

warnings.filterwarnings("ignore")

from config import config


class KMeansClusterer:
    """K-means聚类分析类"""

    def __init__(
        self,
        n_clusters: Optional[int] = None,
        min_clusters: int = None,
        max_clusters: int = None,
        random_state: int = None,
        n_init: int = None,
        max_iter: int = None
    ):
        """
        初始化K-means聚类器
        
        Args:
            n_clusters: 聚类数量（如果指定则自动确定）
            min_clusters: 最小聚类数（用于自动确定）
            max_clusters: 最大聚类数（用于自动确定）
            random_state: 随机种子
            n_init: 初始化次数
            max_iter: 最大迭代次数
        """
        self.n_clusters = n_clusters
        self.min_clusters = min_clusters or config.KMEANS_MIN_CLUSTERS
        self.max_clusters = max_clusters or config.KMEANS_MAX_CLUSTERS
        self.random_state = random_state or config.RANDOM_STATE
        self.n_init = n_init or config.KMEANS_N_INIT
        self.max_iter = max_iter or config.KMEANS_MAX_ITER
        
        self.kmeans_model = None
        self.labels_ = None
        self.cluster_centers_ = None
        self.inertia_ = None
        self.optimal_n_clusters_ = None
        self.cluster_evaluation_ = {}
        self.cluster_confidence_ = {}

    def _compute_cluster_metrics(self, data: pd.DataFrame, n_clusters: int) -> Dict:
        """
        计算特定聚类数的评估指标
        
        Args:
            data: 输入数据
            n_clusters: 聚类数量
        
        Returns:
            评估指标字典
        """
        kmeans = KMeans(
            n_clusters=n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
            max_iter=self.max_iter
        )
        
        labels = kmeans.fit_predict(data)
        
        metrics = {
            "n_clusters": n_clusters,
            "inertia": kmeans.inertia_,
        }
        
        if n_clusters >= 2 and len(np.unique(labels)) == n_clusters:
            metrics["silhouette_score"] = silhouette_score(data, labels)
            metrics["calinski_harabasz_score"] = calinski_harabasz_score(data, labels)
            metrics["davies_bouldin_score"] = davies_bouldin_score(data, labels)
        else:
            metrics["silhouette_score"] = np.nan
            metrics["calinski_harabasz_score"] = np.nan
            metrics["davies_bouldin_score"] = np.nan
        
        return metrics

    def find_optimal_clusters(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        寻找最优聚类数
        
        Args:
            data: 输入数据
        
        Returns:
            包含各聚类数评估指标的数据框
        """
        print(f"正在分析最优聚类数 (k={self.min_clusters} 到 {self.max_clusters})...")
        
        all_metrics = []
        
        for k in range(self.min_clusters, self.max_clusters + 1):
            metrics = self._compute_cluster_metrics(data, k)
            all_metrics.append(metrics)
            print(f"  k={k}: 轮廓系数={metrics.get('silhouette_score', 'N/A'):.4f}, "
                  f"CH指数={metrics.get('calinski_harabasz_score', 'N/A'):.2f}, "
                  f"DB指数={metrics.get('davies_bouldin_score', 'N/A'):.4f}")
        
        metrics_df = pd.DataFrame(all_metrics)
        
        valid_metrics = metrics_df.dropna()
        
        if len(valid_metrics) > 0:
            silhouette_scores = valid_metrics["silhouette_score"].values
            ch_scores = valid_metrics["calinski_harabasz_score"].values
            db_scores = valid_metrics["davies_bouldin_score"].values
            
            best_silhouette_idx = np.argmax(silhouette_scores)
            best_ch_idx = np.argmax(ch_scores)
            best_db_idx = np.argmin(db_scores)
            
            print("\n各指标最优聚类数:")
            print(f"  轮廓系数最大: k={valid_metrics.iloc[best_silhouette_idx]['n_clusters']}")
            print(f"  CH指数最大: k={valid_metrics.iloc[best_ch_idx]['n_clusters']}")
            print(f"  DB指数最小: k={valid_metrics.iloc[best_db_idx]['n_clusters']}")
            
            votes = {}
            for idx in [best_silhouette_idx, best_ch_idx, best_db_idx]:
                k = int(valid_metrics.iloc[idx]["n_clusters"])
                votes[k] = votes.get(k, 0) + 1
            
            self.optimal_n_clusters_ = max(votes.keys(), key=lambda k: (votes[k], -k))
            print(f"\n投票确定最优聚类数: k={self.optimal_n_clusters_}")
        else:
            self.optimal_n_clusters_ = 4
            print(f"\n使用默认聚类数: k={self.optimal_n_clusters_}")
        
        self.cluster_evaluation_ = metrics_df
        
        return metrics_df

    def fit(self, data: pd.DataFrame, n_clusters: Optional[int] = None) -> "KMeansClusterer":
        """
        拟合K-means模型
        
        Args:
            data: 输入数据
            n_clusters: 聚类数量（覆盖初始化时的设置）
        
        Returns:
            自身实例
        """
        if n_clusters is not None:
            self.n_clusters = n_clusters
        
        if self.n_clusters is None:
            if self.optimal_n_clusters_ is None:
                self.find_optimal_clusters(data)
            self.n_clusters = self.optimal_n_clusters_
        
        print(f"\n开始K-means聚类 (k={self.n_clusters})...")
        
        self.kmeans_model = KMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            n_init=self.n_init,
            max_iter=self.max_iter
        )
        
        self.labels_ = self.kmeans_model.fit_predict(data)
        self.cluster_centers_ = self.kmeans_model.cluster_centers_
        self.inertia_ = self.kmeans_model.inertia_
        
        unique, counts = np.unique(self.labels_, return_counts=True)
        cluster_counts = dict(zip(unique, counts))
        
        print(f"聚类完成!")
        print(f"各类别站点数量: {cluster_counts}")
        print(f"惯性值 (Inertia): {self.inertia_:.2f}")
        
        return self

    def fit_predict(
        self, 
        data: pd.DataFrame, 
        n_clusters: Optional[int] = None
    ) -> np.ndarray:
        """
        拟合模型并返回聚类标签
        
        Args:
            data: 输入数据
            n_clusters: 聚类数量
        
        Returns:
            聚类标签数组
        """
        self.fit(data, n_clusters)
        return self.labels_

    def predict(self, data: pd.DataFrame) -> np.ndarray:
        """
        预测新数据的聚类标签
        
        Args:
            data: 输入数据
        
        Returns:
            聚类标签数组
        """
        if self.kmeans_model is None:
            raise ValueError("K-means模型未拟合，请先调用 fit()")
        
        return self.kmeans_model.predict(data)

    def get_cluster_centers(
        self, 
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        获取聚类中心
        
        Args:
            feature_names: 特征名称列表
        
        Returns:
            聚类中心数据框
        """
        if self.cluster_centers_ is None:
            raise ValueError("K-means模型未拟合")
        
        if feature_names is None:
            feature_names = [f"feature_{i}" for i in range(self.cluster_centers_.shape[1])]
        
        centers_df = pd.DataFrame(
            self.cluster_centers_,
            columns=feature_names,
            index=[f"cluster_{i}" for i in range(self.n_clusters)]
        )
        
        centers_df["cluster"] = range(self.n_clusters)
        
        return centers_df

    def get_cluster_statistics(
        self, 
        data: pd.DataFrame, 
        labels: Optional[np.ndarray] = None
    ) -> pd.DataFrame:
        """
        获取各聚类的统计信息（包含变异系数）
        
        Args:
            data: 原始特征数据
            labels: 聚类标签（默认使用拟合时的标签）
        
        Returns:
            聚类统计数据框
        """
        if labels is None:
            if self.labels_ is None:
                raise ValueError("聚类标签不存在，请先调用 fit() 或提供 labels")
            labels = self.labels_
        
        df = data.copy()
        df["cluster"] = labels
        
        cluster_stats = []
        
        for cluster in sorted(df["cluster"].unique()):
            cluster_data = df[df["cluster"] == cluster]
            
            stats = {
                "cluster": cluster,
                "count": len(cluster_data),
                "percentage": len(cluster_data) / len(df) * 100,
            }
            
            for col in data.columns:
                mean_val = cluster_data[col].mean()
                std_val = cluster_data[col].std()
                
                stats[f"{col}_mean"] = mean_val
                stats[f"{col}_std"] = std_val
                
                stats[f"{col}_cv"] = std_val / abs(mean_val) if abs(mean_val) > 1e-8 else np.inf
                
                cv = stats[f"{col}_cv"]
                if cv > config.CONFIDENCE_CONFIG["cv_threshold_high"]:
                    stats[f"{col}_confidence"] = "低"
                elif cv > config.CONFIDENCE_CONFIG["cv_threshold_medium"]:
                    stats[f"{col}_confidence"] = "中"
                else:
                    stats[f"{col}_confidence"] = "高"
            
            cluster_stats.append(stats)
        
        return pd.DataFrame(cluster_stats)

    def calculate_cluster_confidence(
        self,
        data: pd.DataFrame,
        labels: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None
    ) -> Dict[int, Dict]:
        """
        计算每个聚类的置信度评估
        
        Args:
            data: 原始特征数据
            labels: 聚类标签
            feature_names: 特征名称列表
        
        Returns:
            每个聚类的置信度评估字典
        """
        if feature_names is None:
            feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
        
        stats_df = self.get_cluster_statistics(data, labels)
        
        cluster_confidence = {}
        
        for _, row in stats_df.iterrows():
            cluster = int(row["cluster"])
            
            low_confidence_features = []
            medium_confidence_features = []
            high_confidence_features = []
            
            cv_values = []
            
            for feature in feature_names:
                confidence_col = f"{feature}_confidence"
                cv_col = f"{feature}_cv"
                
                if confidence_col in row.index and cv_col in row.index:
                    confidence = row[confidence_col]
                    cv = row[cv_col]
                    cv_values.append(cv)
                    
                    if confidence == "低":
                        low_confidence_features.append(feature)
                    elif confidence == "中":
                        medium_confidence_features.append(feature)
                    else:
                        high_confidence_features.append(feature)
            
            mean_cv = np.mean(cv_values) if cv_values else 0
            
            if mean_cv > config.CONFIDENCE_CONFIG["cv_threshold_high"]:
                overall_confidence = "低"
            elif mean_cv > config.CONFIDENCE_CONFIG["cv_threshold_medium"]:
                overall_confidence = "中"
            else:
                overall_confidence = "高"
            
            cluster_confidence[cluster] = {
                "cluster": cluster,
                "overall_confidence": overall_confidence,
                "mean_cv": mean_cv,
                "low_confidence_features": low_confidence_features,
                "medium_confidence_features": medium_confidence_features,
                "high_confidence_features": high_confidence_features,
                "low_confidence_count": len(low_confidence_features),
                "medium_confidence_count": len(medium_confidence_features),
                "high_confidence_count": len(high_confidence_features),
            }
        
        self.cluster_confidence_ = cluster_confidence
        
        return cluster_confidence

    def get_clustering_summary(self) -> Dict:
        """
        获取聚类摘要信息
        
        Returns:
            聚类摘要字典
        """
        summary = {
            "n_clusters": self.n_clusters,
            "optimal_n_clusters": self.optimal_n_clusters_,
            "inertia": self.inertia_,
            "random_state": self.random_state,
        }
        
        if self.labels_ is not None:
            unique, counts = np.unique(self.labels_, return_counts=True)
            summary["cluster_counts"] = dict(zip([int(u) for u in unique], [int(c) for c in counts]))
        
        if self.cluster_confidence_:
            summary["cluster_confidence"] = self.cluster_confidence_
        
        return summary


def perform_kmeans(
    data: pd.DataFrame,
    n_clusters: Optional[int] = None,
    find_optimal: bool = True
) -> Tuple[np.ndarray, KMeansClusterer]:
    """
    便捷函数：执行K-means聚类
    
    Args:
        data: 输入数据
        n_clusters: 聚类数量
        find_optimal: 是否自动寻找最优聚类数
    
    Returns:
        (聚类标签数组, KMeansClusterer实例)
    """
    clusterer = KMeansClusterer(n_clusters=n_clusters)
    
    if find_optimal and n_clusters is None:
        clusterer.find_optimal_clusters(data)
    
    labels = clusterer.fit_predict(data)
    
    return labels, clusterer


if __name__ == "__main__":
    from data_loader import load_and_preprocess
    from feature_engineering import engineer_features
    from pca_analysis import perform_pca
    
    loader, features, stations = load_and_preprocess()
    engineered_features, engineer = engineer_features(features)
    pca_data, analyzer = perform_pca(engineered_features)
    
    labels, clusterer = perform_kmeans(pca_data, find_optimal=True)
    
    print("\n聚类标签前10个:")
    print(labels[:10])
    
    print("\n聚类中心:")
    centers = clusterer.get_cluster_centers(pca_data.columns.tolist())
    print(centers)
