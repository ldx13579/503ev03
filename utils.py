import numpy as np
import pandas as pd
from datetime import datetime
from typing import List, Dict, Tuple, Optional
import warnings

warnings.filterwarnings("ignore")


def calculate_entropy(values: np.ndarray) -> float:
    """
    计算熵值
    
    Args:
        values: 输入数组（概率分布）
    
    Returns:
        熵值
    """
    values = np.array(values)
    values = values[values > 0]
    if len(values) == 0:
        return 0.0
    probs = values / values.sum()
    entropy = -np.sum(probs * np.log(probs))
    return entropy


def standardize_data(data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    标准化数据（Z-score标准化）
    
    Args:
        data: 输入数据框
        columns: 需要标准化的列名列表
    
    Returns:
        标准化后的数据框
    """
    result = data.copy()
    for col in columns:
        if col in result.columns:
            mean_val = result[col].mean()
            std_val = result[col].std()
            if std_val > 0:
                result[col] = (result[col] - mean_val) / std_val
            else:
                result[col] = 0.0
    return result


def min_max_scale(data: pd.DataFrame, columns: List[str]) -> pd.DataFrame:
    """
    最小-最大归一化
    
    Args:
        data: 输入数据框
        columns: 需要归一化的列名列表
    
    Returns:
        归一化后的数据框
    """
    result = data.copy()
    for col in columns:
        if col in result.columns:
            min_val = result[col].min()
            max_val = result[col].max()
            if max_val > min_val:
                result[col] = (result[col] - min_val) / (max_val - min_val)
            else:
                result[col] = 0.5
    return result


def calculate_flow_imbalance(
    morning_in: float, morning_out: float, 
    evening_in: float, evening_out: float
) -> float:
    """
    计算客流不平衡指数
    
    Args:
        morning_in: 早高峰进站量
        morning_out: 早高峰出站量
        evening_in: 晚高峰进站量
        evening_out: 晚高峰出站量
    
    Returns:
        客流不平衡指数（0-1之间，越接近1越不平衡）
    """
    morning_total = morning_in + morning_out
    evening_total = evening_in + evening_out
    
    if morning_total > 0 and evening_total > 0:
        morning_ratio = abs(morning_in - morning_out) / morning_total
        evening_ratio = abs(evening_in - evening_out) / evening_total
        imbalance = (morning_ratio + evening_ratio) / 2
    else:
        imbalance = 0.0
    
    return imbalance


def calculate_job_housing_balance(
    poi_office: float, poi_residential: float
) -> float:
    """
    计算职住平衡指数
    
    Args:
        poi_office: 办公类POI占比
        poi_residential: 居住类POI占比
    
    Returns:
        职住平衡指数（0-1之间，越接近1越平衡）
    """
    total = poi_office + poi_residential
    if total > 0:
        ratio = min(poi_office, poi_residential) / max(poi_office, poi_residential)
    else:
        ratio = 1.0
    
    return ratio


def get_current_timestamp() -> str:
    """
    获取当前时间戳字符串
    
    Returns:
        格式化的时间戳
    """
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def save_to_csv(data: pd.DataFrame, filepath: str, index: bool = False) -> None:
    """
    保存数据到CSV文件
    
    Args:
        data: 要保存的数据框
        filepath: 输出文件路径
        index: 是否保存索引
    """
    data.to_csv(filepath, index=index, encoding="utf-8-sig")


def load_from_csv(filepath: str) -> pd.DataFrame:
    """
    从CSV文件加载数据
    
    Args:
        filepath: 输入文件路径
    
    Returns:
        加载的数据框
    """
    return pd.read_csv(filepath, encoding="utf-8-sig")


def calculate_cluster_statistics(
    data: pd.DataFrame, 
    cluster_labels: np.ndarray, 
    feature_columns: List[str]
) -> pd.DataFrame:
    """
    计算每个聚类的统计特征
    
    Args:
        data: 原始数据
        cluster_labels: 聚类标签
        feature_columns: 用于统计的特征列
    
    Returns:
        包含各聚类统计信息的数据框
    """
    df = data.copy()
    df["cluster"] = cluster_labels
    
    cluster_stats = []
    
    for cluster in sorted(df["cluster"].unique()):
        cluster_data = df[df["cluster"] == cluster]
        
        stats = {"cluster": cluster, "count": len(cluster_data)}
        
        for col in feature_columns:
            if col in cluster_data.columns:
                stats[f"{col}_mean"] = cluster_data[col].mean()
                stats[f"{col}_std"] = cluster_data[col].std()
                stats[f"{col}_median"] = cluster_data[col].median()
        
        cluster_stats.append(stats)
    
    return pd.DataFrame(cluster_stats)


def detect_outliers(
    data: pd.DataFrame, 
    columns: List[str], 
    method: str = "iqr"
) -> Tuple[pd.DataFrame, np.ndarray]:
    """
    检测异常值
    
    Args:
        data: 输入数据框
        columns: 需要检测的列名列表
        method: 检测方法 ('iqr' 或 'zscore')
    
    Returns:
        清理后的数据框和异常值索引
    """
    outlier_indices = []
    
    for col in columns:
        if col not in data.columns:
            continue
            
        if method == "iqr":
            Q1 = data[col].quantile(0.25)
            Q3 = data[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = data[
                (data[col] < lower_bound) | (data[col] > upper_bound)
            ].index
            outlier_indices.extend(outliers)
            
        elif method == "zscore":
            mean = data[col].mean()
            std = data[col].std()
            if std > 0:
                z_scores = np.abs((data[col] - mean) / std)
                outliers = data[z_scores > 3].index
                outlier_indices.extend(outliers)
    
    outlier_indices = list(set(outlier_indices))
    cleaned_data = data.drop(index=outlier_indices)
    
    return cleaned_data, np.array(outlier_indices)
