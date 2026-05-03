import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from typing import Tuple, Optional, Dict
import warnings

warnings.filterwarnings("ignore")

from config import config


class PCAAnalyzer:
    """主成分分析类：用于特征降维"""

    def __init__(
        self, 
        variance_threshold: float = None,
        n_components: Optional[int] = None,
        random_state: int = None
    ):
        """
        初始化PCA分析器
        
        Args:
            variance_threshold: 方差解释率阈值（0-1之间）
            n_components: 指定主成分数量（如果指定则忽略variance_threshold）
            random_state: 随机种子
        """
        self.variance_threshold = variance_threshold or config.PCA_VARIANCE_THRESHOLD
        self.n_components = n_components
        self.random_state = random_state or config.RANDOM_STATE
        
        self.pca_model = None
        self.explained_variance_ratio_ = None
        self.cumulative_variance_ratio_ = None
        self.optimal_n_components_ = None
        self.components_ = None
        self.transformed_data_ = None

    def fit(self, data: pd.DataFrame) -> "PCAAnalyzer":
        """
        拟合PCA模型
        
        Args:
            data: 输入特征数据框
        
        Returns:
            自身实例
        """
        print("开始PCA分析...")
        print(f"输入数据形状: {data.shape}")
        
        if self.n_components is None:
            self.pca_model = PCA(random_state=self.random_state)
            self.pca_model.fit(data)
            
            self.explained_variance_ratio_ = self.pca_model.explained_variance_ratio_
            self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
            
            self.optimal_n_components_ = np.argmax(
                self.cumulative_variance_ratio_ >= self.variance_threshold
            ) + 1
            
            if self.optimal_n_components_ == 1 and self.cumulative_variance_ratio_[0] < self.variance_threshold:
                self.optimal_n_components_ = len(self.explained_variance_ratio_)
            
            self.pca_model = PCA(
                n_components=self.optimal_n_components_,
                random_state=self.random_state
            )
            self.pca_model.fit(data)
        else:
            self.pca_model = PCA(
                n_components=self.n_components,
                random_state=self.random_state
            )
            self.pca_model.fit(data)
            
            self.explained_variance_ratio_ = self.pca_model.explained_variance_ratio_
            self.cumulative_variance_ratio_ = np.cumsum(self.explained_variance_ratio_)
            self.optimal_n_components_ = self.n_components
        
        self.components_ = self.pca_model.components_
        
        print(f"最优主成分数量: {self.optimal_n_components_}")
        print(f"累计方差解释率: {self.cumulative_variance_ratio_[-1]:.2%}")
        
        return self

    def transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        转换数据到主成分空间
        
        Args:
            data: 输入特征数据框
        
        Returns:
            转换后的数据框（主成分）
        """
        if self.pca_model is None:
            raise ValueError("PCA模型未拟合，请先调用 fit()")
        
        transformed = self.pca_model.transform(data)
        
        columns = [f"PC{i+1}" for i in range(transformed.shape[1])]
        self.transformed_data_ = pd.DataFrame(transformed, columns=columns, index=data.index)
        
        return self.transformed_data_

    def fit_transform(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        拟合模型并转换数据
        
        Args:
            data: 输入特征数据框
        
        Returns:
            转换后的数据框
        """
        self.fit(data)
        return self.transform(data)

    def get_variance_analysis(self) -> pd.DataFrame:
        """
        获取方差分析结果
        
        Returns:
            包含各主成分方差信息的数据框
        """
        if self.explained_variance_ratio_ is None:
            raise ValueError("PCA模型未拟合")
        
        n_components = len(self.explained_variance_ratio_)
        
        variance_df = pd.DataFrame({
            "component": [f"PC{i+1}" for i in range(n_components)],
            "variance_ratio": self.explained_variance_ratio_,
            "cumulative_variance_ratio": self.cumulative_variance_ratio_,
        })
        
        variance_df["variance_ratio_percent"] = variance_df["variance_ratio"].apply(lambda x: f"{x:.2%}")
        variance_df["cumulative_variance_percent"] = variance_df["cumulative_variance_ratio"].apply(lambda x: f"{x:.2%}")
        
        return variance_df

    def get_component_loadings(self, feature_names: list) -> pd.DataFrame:
        """
        获取主成分载荷（特征与主成分的相关性）
        
        Args:
            feature_names: 原始特征名称列表
        
        Returns:
            主成分载荷数据框
        """
        if self.components_ is None:
            raise ValueError("PCA模型未拟合")
        
        loadings = pd.DataFrame(
            self.components_.T,
            index=feature_names,
            columns=[f"PC{i+1}" for i in range(self.components_.shape[0])]
        )
        
        return loadings

    def get_feature_contribution(self, feature_names: list) -> pd.DataFrame:
        """
        计算每个特征对各主成分的贡献度（绝对值）
        
        Args:
            feature_names: 原始特征名称列表
        
        Returns:
            特征贡献度数据框
        """
        loadings = self.get_component_loadings(feature_names)
        
        contribution = loadings.abs()
        
        contribution = contribution.div(contribution.sum(axis=0), axis=1)
        
        return contribution

    def get_analysis_summary(self) -> Dict:
        """
        获取PCA分析摘要
        
        Returns:
            分析摘要字典
        """
        summary = {
            "optimal_n_components": self.optimal_n_components_,
            "total_variance_explained": float(self.cumulative_variance_ratio_[-1]) if self.cumulative_variance_ratio_ is not None else None,
            "variance_threshold": self.variance_threshold,
            "n_components_specified": self.n_components,
        }
        
        if self.explained_variance_ratio_ is not None:
            summary["individual_variances"] = [float(v) for v in self.explained_variance_ratio_]
            summary["cumulative_variances"] = [float(v) for v in self.cumulative_variance_ratio_]
        
        return summary


def perform_pca(
    data: pd.DataFrame,
    variance_threshold: float = None,
    n_components: Optional[int] = None
) -> Tuple[pd.DataFrame, PCAAnalyzer]:
    """
    便捷函数：执行PCA分析
    
    Args:
        data: 输入特征数据框
        variance_threshold: 方差解释率阈值
        n_components: 指定主成分数量
    
    Returns:
        (转换后的数据框, PCA分析器实例)
    """
    analyzer = PCAAnalyzer(
        variance_threshold=variance_threshold,
        n_components=n_components
    )
    
    transformed_data = analyzer.fit_transform(data)
    
    return transformed_data, analyzer


if __name__ == "__main__":
    from data_loader import load_and_preprocess
    from feature_engineering import engineer_features
    
    loader, features, stations = load_and_preprocess()
    engineered_features, engineer = engineer_features(features)
    
    pca_data, analyzer = perform_pca(engineered_features)
    
    print("\nPCA转换后的数据前5行:")
    print(pca_data.head())
    
    print("\n方差分析:")
    variance_df = analyzer.get_variance_analysis()
    print(variance_df[["component", "variance_ratio_percent", "cumulative_variance_percent"]])
    
    print("\n主成分载荷:")
    loadings = analyzer.get_component_loadings(engineered_features.columns.tolist())
    print(loadings)
