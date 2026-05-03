import pandas as pd
import numpy as np
from typing import Tuple, Optional
import warnings

warnings.filterwarnings("ignore")

from config import config
from utils import detect_outliers, load_from_csv


class DataLoader:
    """轨道交通站点数据加载和预处理类"""

    def __init__(self, data_path: Optional[str] = None):
        """
        初始化数据加载器
        
        Args:
            data_path: 数据文件路径，默认使用配置中的路径
        """
        self.data_path = data_path or config.DATA_FILE
        self.raw_data = None
        self.cleaned_data = None
        self.metadata = {}

    def load_data(self) -> pd.DataFrame:
        """
        加载原始数据
        
        Returns:
            原始数据框
        """
        print(f"正在加载数据: {self.data_path}")
        self.raw_data = load_from_csv(str(self.data_path))
        print(f"成功加载 {len(self.raw_data)} 条站点数据")
        
        self.metadata["total_rows"] = len(self.raw_data)
        self.metadata["total_columns"] = len(self.raw_data.columns)
        self.metadata["columns"] = list(self.raw_data.columns)
        
        return self.raw_data

    def validate_data(self) -> Tuple[bool, list]:
        """
        验证数据完整性
        
        Returns:
            (是否通过验证, 问题列表)
        """
        if self.raw_data is None:
            return False, ["数据未加载"]
        
        issues = []
        
        required_columns = [
            "station_id", "station_name", "station_type",
            "morning_peak_in", "morning_peak_out",
            "evening_peak_in", "evening_peak_out",
            "transfer_intensity",
            "poi_residential", "poi_commercial", "poi_office",
            "poi_transport", "poi_others"
        ]
        
        for col in required_columns:
            if col not in self.raw_data.columns:
                issues.append(f"缺少必要列: {col}")
        
        missing_values = self.raw_data.isnull().sum()
        for col, count in missing_values.items():
            if count > 0:
                issues.append(f"列 {col} 存在 {count} 个缺失值")
        
        numeric_columns = [
            "morning_peak_in", "morning_peak_out",
            "evening_peak_in", "evening_peak_out",
            "transfer_intensity",
            "poi_residential", "poi_commercial", "poi_office",
            "poi_transport", "poi_others"
        ]
        
        for col in numeric_columns:
            if col in self.raw_data.columns:
                if (self.raw_data[col] < 0).any():
                    issues.append(f"列 {col} 存在负值")
        
        if "transfer_intensity" in self.raw_data.columns:
            if (self.raw_data["transfer_intensity"] > 1).any():
                issues.append("transfer_intensity 存在大于1的值")
        
        poi_columns = ["poi_residential", "poi_commercial", "poi_office", 
                       "poi_transport", "poi_others"]
        if all(col in self.raw_data.columns for col in poi_columns):
            poi_sum = self.raw_data[poi_columns].sum(axis=1)
            if ((poi_sum < 90) | (poi_sum > 110)).any():
                issues.append("部分站点POI占比总和异常（应接近100）")
        
        return len(issues) == 0, issues

    def clean_data(
        self, 
        handle_missing: bool = True,
        remove_outliers: bool = True,
        outlier_method: str = "iqr"
    ) -> pd.DataFrame:
        """
        数据清洗
        
        Args:
            handle_missing: 是否处理缺失值
            remove_outliers: 是否移除异常值
            outlier_method: 异常值检测方法
        
        Returns:
            清洗后的数据框
        """
        if self.raw_data is None:
            raise ValueError("数据未加载，请先调用 load_data()")
        
        self.cleaned_data = self.raw_data.copy()
        print("开始数据清洗...")
        
        if handle_missing:
            missing_before = self.cleaned_data.isnull().sum().sum()
            if missing_before > 0:
                numeric_cols = self.cleaned_data.select_dtypes(include=[np.number]).columns
                self.cleaned_data[numeric_cols] = self.cleaned_data[numeric_cols].fillna(
                    self.cleaned_data[numeric_cols].median()
                )
                missing_after = self.cleaned_data.isnull().sum().sum()
                print(f"处理缺失值: {missing_before} -> {missing_after}")
        
        if remove_outliers:
            numeric_features = [
                "morning_peak_in", "morning_peak_out",
                "evening_peak_in", "evening_peak_out",
                "transfer_intensity",
                "poi_residential", "poi_commercial", "poi_office",
                "poi_transport", "poi_others"
            ]
            
            available_features = [f for f in numeric_features if f in self.cleaned_data.columns]
            
            rows_before = len(self.cleaned_data)
            self.cleaned_data, outlier_indices = detect_outliers(
                self.cleaned_data, available_features, method=outlier_method
            )
            rows_after = len(self.cleaned_data)
            
            if rows_before > rows_after:
                print(f"移除异常值: {rows_before} -> {rows_after} (移除 {rows_before - rows_after} 条)")
        
        self.metadata["cleaned_rows"] = len(self.cleaned_data)
        print(f"数据清洗完成，剩余 {len(self.cleaned_data)} 条数据")
        
        return self.cleaned_data

    def get_feature_matrix(
        self, 
        feature_columns: Optional[list] = None
    ) -> pd.DataFrame:
        """
        获取特征矩阵（仅包含数值特征）
        
        Args:
            feature_columns: 指定的特征列名列表
        
        Returns:
            特征矩阵
        """
        data = self.cleaned_data if self.cleaned_data is not None else self.raw_data
        
        if data is None:
            raise ValueError("数据未加载或清洗")
        
        if feature_columns is None:
            feature_columns = [
                "morning_peak_in", "morning_peak_out",
                "evening_peak_in", "evening_peak_out",
                "transfer_intensity",
                "poi_residential", "poi_commercial", "poi_office",
                "poi_transport", "poi_others"
            ]
        
        available_columns = [col for col in feature_columns if col in data.columns]
        return data[available_columns].copy()

    def get_station_info(self) -> pd.DataFrame:
        """
        获取站点基本信息（非特征列）
        
        Returns:
            站点信息数据框
        """
        data = self.cleaned_data if self.cleaned_data is not None else self.raw_data
        
        if data is None:
            raise ValueError("数据未加载或清洗")
        
        info_columns = ["station_id", "station_name", "station_type"]
        available_columns = [col for col in info_columns if col in data.columns]
        
        return data[available_columns].copy()

    def get_data_summary(self) -> dict:
        """
        获取数据摘要信息
        
        Returns:
            数据摘要字典
        """
        summary = {
            "metadata": self.metadata.copy(),
        }
        
        if self.raw_data is not None:
            summary["raw_data_info"] = {
                "rows": len(self.raw_data),
                "columns": len(self.raw_data.columns),
                "column_names": list(self.raw_data.columns),
            }
            
            numeric_cols = self.raw_data.select_dtypes(include=[np.number]).columns
            summary["numeric_statistics"] = self.raw_data[numeric_cols].describe().to_dict()
        
        if self.cleaned_data is not None:
            summary["cleaned_data_info"] = {
                "rows": len(self.cleaned_data),
                "columns": len(self.cleaned_data.columns),
            }
        
        return summary


def load_and_preprocess(
    data_path: Optional[str] = None,
    clean: bool = True,
    remove_outliers: bool = True
) -> Tuple[DataLoader, pd.DataFrame, pd.DataFrame]:
    """
    便捷函数：加载并预处理数据
    
    Args:
        data_path: 数据文件路径
        clean: 是否进行数据清洗
        remove_outliers: 是否移除异常值
    
    Returns:
        (数据加载器实例, 特征矩阵, 站点信息)
    """
    loader = DataLoader(data_path)
    loader.load_data()
    
    is_valid, issues = loader.validate_data()
    if not is_valid:
        print("数据验证发现问题:")
        for issue in issues:
            print(f"  - {issue}")
    
    if clean:
        loader.clean_data(remove_outliers=remove_outliers)
    
    feature_matrix = loader.get_feature_matrix()
    station_info = loader.get_station_info()
    
    return loader, feature_matrix, station_info


if __name__ == "__main__":
    loader, features, stations = load_and_preprocess()
    print("\n特征矩阵前5行:")
    print(features.head())
    print("\n站点信息前5行:")
    print(stations.head())
