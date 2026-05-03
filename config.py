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
        ],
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


config = Config()
