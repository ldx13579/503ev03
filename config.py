import os
from pathlib import Path


class Config:
    """轨道交通站点客流画像分析系统配置类"""

    BASE_DIR = Path(__file__).parent.absolute()

    DATA_DIR = BASE_DIR / "data"
    OUTPUT_DIR = BASE_DIR / "outputs"

    DATA_FILE = DATA_DIR / "mock_subway_data.csv"

    PCA_VARIANCE_THRESHOLD = 0.85
    RANDOM_STATE = 42

    KMEANS_MIN_CLUSTERS = 2
    KMEANS_MAX_CLUSTERS = 10
    KMEANS_N_INIT = 50
    KMEANS_MAX_ITER = 1000

    FEATURES_CONFIG = {
        "flow_features": [
            "morning_peak_in",
            "morning_peak_out",
            "evening_peak_in",
            "evening_peak_out",
            "transfer_intensity",
            "late_night_out",
        ],
        "poi_features": [
            "poi_residential",
            "poi_commercial",
            "poi_office",
            "poi_transport",
            "poi_others",
        ],
        "derived_features": [
            "morning_flow_ratio",
            "evening_flow_ratio",
            "total_flow",
            "flow_imbalance",
            "poi_entropy",
            "job_housing_balance",
            "late_night_ratio",
        ],
    }

    FEATURE_BUSINESS_WEIGHTS = {
        "morning_peak_in": 2.0,
        "morning_peak_out": 2.0,
        "evening_peak_in": 2.5,
        "evening_peak_out": 2.5,
        "transfer_intensity": 1.8,
        "late_night_out": 3.0,
        "poi_residential": 1.2,
        "poi_commercial": 1.5,
        "poi_office": 1.3,
        "poi_transport": 1.4,
        "poi_others": 1.0,
        "morning_flow_ratio": 1.5,
        "evening_flow_ratio": 1.5,
        "total_flow": 2.0,
        "flow_imbalance": 1.8,
        "poi_entropy": 1.0,
        "job_housing_balance": 1.2,
        "late_night_ratio": 3.0,
    }

    CONFIDENCE_CONFIG = {
        "cv_threshold_high": 0.3,
        "cv_threshold_medium": 0.2,
        "std_threshold_high": 1.5,
        "std_threshold_medium": 1.0,
    }

    LATE_NIGHT_CONFIG = {
        "extension_threshold_ratio": 0.15,
        "extension_threshold_absolute": 200,
        "high_demand_ratio": 0.25,
        "high_demand_absolute": 400,
    }

    CLUSTER_NAMES = {
        0: "办公集中区",
        1: "居住区内站点",
        2: "交通枢纽",
        3: "商业导向型站点",
    }

    CLUSTER_COLORS = {
        0: "#FF6B6B",
        1: "#4ECDC4",
        2: "#45B7D1",
        3: "#FFA07A",
    }

    VISUALIZATION_CONFIG = {
        "figure_size": (12, 8),
        "dpi": 150,
        "font_family": "SimHei",
        "style": "seaborn-v0_8",
    }

    RADAR_FEATURES = [
        "morning_peak_in",
        "morning_peak_out",
        "evening_peak_in",
        "evening_peak_out",
        "transfer_intensity",
        "late_night_out",
        "poi_residential",
        "poi_commercial",
        "poi_office",
    ]

    @classmethod
    def ensure_dirs(cls):
        """确保必要的目录存在"""
        cls.DATA_DIR.mkdir(parents=True, exist_ok=True)
        cls.OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    @classmethod
    def get_output_path(cls, filename):
        """获取输出文件的完整路径"""
        return cls.OUTPUT_DIR / filename

    @classmethod
    def get_feature_weight(cls, feature_name: str) -> float:
        """获取特征的业务权重"""
        return cls.FEATURE_BUSINESS_WEIGHTS.get(feature_name, 1.0)


config = Config()
