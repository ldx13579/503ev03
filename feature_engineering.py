import pandas as pd
import numpy as np
from typing import List, Optional, Tuple, Dict
import warnings

warnings.filterwarnings("ignore")

from config import config
from utils import (
    calculate_entropy,
    calculate_flow_imbalance,
    calculate_job_housing_balance,
    standardize_data,
    min_max_scale,
)


class FeatureEngineer:
    """特征工程类：用于构建和处理轨道交通站点特征"""

    def __init__(self):
        """初始化特征工程器"""
        self.original_features = None
        self.engineered_features = None
        self.all_features = None
        self.scaler_info = {}
        self.feature_importance = None
        self.business_weights = {}

    def build_derived_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """
        构建衍生特征
        
        Args:
            data: 原始特征数据框
        
        Returns:
            包含衍生特征的数据框
        """
        print("开始构建衍生特征...")
        
        df = data.copy()
        self.original_features = list(df.columns)
        
        if "morning_peak_in" in df.columns and "morning_peak_out" in df.columns:
            df["morning_flow_ratio"] = df.apply(
                lambda row: row["morning_peak_in"] / (row["morning_peak_in"] + row["morning_peak_out"])
                if (row["morning_peak_in"] + row["morning_peak_out"]) > 0 else 0.5,
                axis=1
            )
        
        if "evening_peak_in" in df.columns and "evening_peak_out" in df.columns:
            df["evening_flow_ratio"] = df.apply(
                lambda row: row["evening_peak_in"] / (row["evening_peak_in"] + row["evening_peak_out"])
                if (row["evening_peak_in"] + row["evening_peak_out"]) > 0 else 0.5,
                axis=1
            )
        
        flow_cols = ["morning_peak_in", "morning_peak_out", 
                     "evening_peak_in", "evening_peak_out"]
        available_flow_cols = [col for col in flow_cols if col in df.columns]
        if available_flow_cols:
            df["total_flow"] = df[available_flow_cols].sum(axis=1)
        
        required_flow_cols = ["morning_peak_in", "morning_peak_out", 
                              "evening_peak_in", "evening_peak_out"]
        if all(col in df.columns for col in required_flow_cols):
            df["flow_imbalance"] = df.apply(
                lambda row: calculate_flow_imbalance(
                    row["morning_peak_in"], row["morning_peak_out"],
                    row["evening_peak_in"], row["evening_peak_out"]
                ),
                axis=1
            )
        
        poi_cols = ["poi_residential", "poi_commercial", "poi_office", 
                    "poi_transport", "poi_others"]
        available_poi_cols = [col for col in poi_cols if col in df.columns]
        if available_poi_cols:
            df["poi_entropy"] = df[available_poi_cols].apply(
                lambda row: calculate_entropy(row.values),
                axis=1
            )
        
        if "poi_office" in df.columns and "poi_residential" in df.columns:
            df["job_housing_balance"] = df.apply(
                lambda row: calculate_job_housing_balance(
                    row["poi_office"], row["poi_residential"]
                ),
                axis=1
            )
        
        if "late_night_out" in df.columns and "total_flow" in df.columns:
            df["late_night_ratio"] = df.apply(
                lambda row: row["late_night_out"] / row["total_flow"]
                if row["total_flow"] > 0 else 0.0,
                axis=1
            )
        elif "late_night_out" in df.columns and "evening_peak_out" in df.columns:
            df["late_night_ratio"] = df.apply(
                lambda row: row["late_night_out"] / (row["evening_peak_out"] + row["late_night_out"])
                if (row["evening_peak_out"] + row["late_night_out"]) > 0 else 0.0,
                axis=1
            )
        
        self.engineered_features = [
            col for col in df.columns if col not in self.original_features
        ]
        self.all_features = list(df.columns)
        
        print(f"构建了 {len(self.engineered_features)} 个衍生特征")
        print(f"总特征数: {len(self.all_features)}")
        
        return df

    def calculate_business_weights(self, feature_names: List[str]) -> Dict[str, float]:
        """
        计算每个特征的业务权重
        
        Args:
            feature_names: 特征名称列表
        
        Returns:
            特征业务权重组
        """
        weights = {}
        for feature in feature_names:
            weights[feature] = config.get_feature_weight(feature)
        
        self.business_weights = weights
        return weights

    def calculate_composite_importance(
        self,
        data: pd.DataFrame,
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        计算综合重要性分数：方差 × 业务权重
        
        Args:
            data: 输入数据框
            feature_names: 特征名称列表
        
        Returns:
            包含综合重要性分数的数据框
        """
        if feature_names is None:
            feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
        
        print("计算综合重要性分数（方差 × 业务权重）...")
        
        weights = self.calculate_business_weights(feature_names)
        
        importance_data = []
        
        for feature in feature_names:
            if feature in data.columns:
                variance = data[feature].var()
                std = data[feature].std()
                mean = data[feature].mean()
                cv = std / abs(mean) if abs(mean) > 1e-8 else np.inf
                business_weight = weights.get(feature, 1.0)
                
                composite_score = variance * business_weight
                
                importance_data.append({
                    "feature": feature,
                    "variance": variance,
                    "std": std,
                    "mean": mean,
                    "coefficient_of_variation": cv,
                    "business_weight": business_weight,
                    "composite_importance": composite_score,
                })
        
        importance_df = pd.DataFrame(importance_data)
        importance_df = importance_df.sort_values("composite_importance", ascending=False)
        importance_df["rank"] = range(1, len(importance_df) + 1)
        
        total_importance = importance_df["composite_importance"].sum()
        importance_df["importance_ratio"] = importance_df["composite_importance"] / total_importance
        
        self.feature_importance = importance_df
        
        print("\n特征综合重要性排名（前10）:")
        for _, row in importance_df.head(10).iterrows():
            print(f"  {row['rank']}. {row['feature']}: "
                  f"综合重要性={row['composite_importance']:.4f}, "
                  f"业务权重={row['business_weight']}, "
                  f"变异系数={row['coefficient_of_variation']:.4f}")
        
        return importance_df

    def calculate_confidence_metrics(
        self,
        data: pd.DataFrame,
        feature_names: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        计算置信度指标（标准差和变异系数）
        
        Args:
            data: 输入数据框
            feature_names: 特征名称列表
        
        Returns:
            包含置信度指标的数据框
        """
        if feature_names is None:
            feature_names = data.select_dtypes(include=[np.number]).columns.tolist()
        
        print("计算置信度指标...")
        
        confidence_data = []
        
        for feature in feature_names:
            if feature in data.columns:
                mean = data[feature].mean()
                std = data[feature].std()
                cv = std / abs(mean) if abs(mean) > 1e-8 else np.inf
                
                if cv > config.CONFIDENCE_CONFIG["cv_threshold_high"]:
                    confidence_level = "低"
                elif cv > config.CONFIDENCE_CONFIG["cv_threshold_medium"]:
                    confidence_level = "中"
                else:
                    confidence_level = "高"
                
                confidence_data.append({
                    "feature": feature,
                    "mean": mean,
                    "std": std,
                    "coefficient_of_variation": cv,
                    "confidence_level": confidence_level,
                })
        
        confidence_df = pd.DataFrame(confidence_data)
        
        low_confidence = confidence_df[confidence_df["confidence_level"] == "低"]
        if len(low_confidence) > 0:
            print(f"\n警告: 发现 {len(low_confidence)} 个特征置信度较低（变异系数 > {config.CONFIDENCE_CONFIG['cv_threshold_high']}）:")
            for _, row in low_confidence.iterrows():
                print(f"  - {row['feature']}: 变异系数={row['coefficient_of_variation']:.4f}")
        
        return confidence_df

    def standardize_features(
        self, 
        data: pd.DataFrame, 
        columns: Optional[List[str]] = None,
        method: str = "zscore"
    ) -> pd.DataFrame:
        """
        标准化特征
        
        Args:
            data: 输入数据框
            columns: 需要标准化的列名列表，默认使用所有数值列
            method: 标准化方法 ('zscore' 或 'minmax')
        
        Returns:
            标准化后的数据框
        """
        df = data.copy()
        
        if columns is None:
            columns = df.select_dtypes(include=[np.number]).columns.tolist()
        
        print(f"使用 {method} 方法标准化 {len(columns)} 个特征...")
        
        if method == "zscore":
            result = standardize_data(df, columns)
            for col in columns:
                if col in df.columns:
                    self.scaler_info[col] = {
                        "method": "zscore",
                        "mean": df[col].mean(),
                        "std": df[col].std()
                    }
        elif method == "minmax":
            result = min_max_scale(df, columns)
            for col in columns:
                if col in df.columns:
                    self.scaler_info[col] = {
                        "method": "minmax",
                        "min": df[col].min(),
                        "max": df[col].max()
                    }
        else:
            raise ValueError(f"不支持的标准化方法: {method}")
        
        return result

    def select_features(
        self, 
        data: pd.DataFrame,
        method: str = "correlation",
        threshold: float = 0.95
    ) -> pd.DataFrame:
        """
        特征选择（去除高度相关的特征）
        
        Args:
            data: 输入数据框
            method: 特征选择方法 ('correlation' 或 'variance')
            threshold: 阈值
        
        Returns:
            选择后的数据框
        """
        df = data.copy()
        numeric_df = df.select_dtypes(include=[np.number])
        
        print(f"开始特征选择，方法: {method}...")
        print(f"原始特征数: {len(numeric_df.columns)}")
        
        if method == "correlation":
            corr_matrix = numeric_df.corr().abs()
            upper = corr_matrix.where(
                np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
            )
            to_drop = [
                column for column in upper.columns 
                if any(upper[column] > threshold)
            ]
            
            if to_drop:
                print(f"移除高度相关特征: {to_drop}")
                df = df.drop(columns=to_drop)
        
        elif method == "variance":
            variances = numeric_df.var()
            to_drop = variances[variances < threshold].index.tolist()
            
            if to_drop:
                print(f"移除低方差特征: {to_drop}")
                df = df.drop(columns=to_drop)
        
        print(f"选择后特征数: {len(df.columns)}")
        
        return df

    def get_feature_importance(
        self, 
        data: pd.DataFrame,
        target: Optional[pd.Series] = None
    ) -> pd.DataFrame:
        """
        计算特征重要性（基于方差或相关性）
        
        Args:
            data: 输入数据框
            target: 可选的目标变量
        
        Returns:
            特征重要性数据框
        """
        numeric_df = data.select_dtypes(include=[np.number])
        
        importance_df = pd.DataFrame({
            "feature": numeric_df.columns,
            "variance": numeric_df.var().values,
            "std": numeric_df.std().values,
            "mean": numeric_df.mean().values,
        })
        
        if target is not None:
            correlations = []
            for col in numeric_df.columns:
                corr = numeric_df[col].corr(target)
                correlations.append(abs(corr) if not pd.isna(corr) else 0)
            importance_df["correlation_with_target"] = correlations
            importance_df = importance_df.sort_values(
                "correlation_with_target", ascending=False
            )
        else:
            importance_df = importance_df.sort_values("variance", ascending=False)
        
        importance_df["rank"] = range(1, len(importance_df) + 1)
        
        return importance_df

    def transform(
        self,
        data: pd.DataFrame,
        build_derived: bool = True,
        standardize: bool = True,
        standardize_method: str = "zscore",
        select_features: bool = False,
        calculate_importance: bool = True
    ) -> Tuple[pd.DataFrame, dict]:
        """
        完整的特征转换流程
        
        Args:
            data: 原始数据
            build_derived: 是否构建衍生特征
            standardize: 是否标准化
            standardize_method: 标准化方法
            select_features: 是否进行特征选择
            calculate_importance: 是否计算综合重要性
        
        Returns:
            (转换后的数据框, 处理信息字典)
        """
        df = data.copy()
        processing_info = {
            "original_features": list(df.columns),
            "original_shape": df.shape,
        }
        
        if build_derived:
            df = self.build_derived_features(df)
            processing_info["engineered_features"] = self.engineered_features
        
        if standardize:
            df = self.standardize_features(df, method=standardize_method)
            processing_info["standardize_method"] = standardize_method
        
        if select_features:
            df = self.select_features(df)
        
        if calculate_importance:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            self.calculate_composite_importance(df, numeric_cols)
            processing_info["feature_importance"] = self.feature_importance
        
        processing_info["final_features"] = list(df.columns)
        processing_info["final_shape"] = df.shape
        
        return df, processing_info


def engineer_features(
    data: pd.DataFrame,
    build_derived: bool = True,
    standardize: bool = True,
    method: str = "zscore"
) -> Tuple[pd.DataFrame, FeatureEngineer]:
    """
    便捷函数：执行特征工程
    
    Args:
        data: 输入数据框
        build_derived: 是否构建衍生特征
        standardize: 是否标准化
        method: 标准化方法
    
    Returns:
        (处理后的数据框, 特征工程器实例)
    """
    engineer = FeatureEngineer()
    
    result, info = engineer.transform(
        data,
        build_derived=build_derived,
        standardize=standardize,
        standardize_method=method
    )
    
    return result, engineer


if __name__ == "__main__":
    from data_loader import load_and_preprocess
    
    loader, features, stations = load_and_preprocess()
    engineered_features, engineer = engineer_features(features)
    
    print("\n特征工程结果前5行:")
    print(engineered_features.head())
    print(f"\n所有特征: {engineer.all_features}")
