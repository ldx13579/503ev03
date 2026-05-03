import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")

from config import config


class ClusterInterpreter:
    """聚类结果解释类：用于分析和命名聚类"""

    def __init__(
        self,
        cluster_names: Optional[Dict[int, str]] = None,
        feature_config: Optional[Dict] = None
    ):
        """
        初始化聚类解释器
        
        Args:
            cluster_names: 聚类名称映射
            feature_config: 特征配置
        """
        self.cluster_names = cluster_names or config.CLUSTER_NAMES
        self.feature_config = feature_config or config.FEATURES_CONFIG
        
        self.cluster_profiles = {}
        self.business_insights = {}

    def analyze_cluster_centers(
        self,
        cluster_centers: pd.DataFrame,
        feature_names: List[str],
        original_data: Optional[pd.DataFrame] = None
    ) -> Dict[int, Dict]:
        """
        分析聚类中心特征
        
        Args:
            cluster_centers: 聚类中心数据框
            feature_names: 特征名称列表
            original_data: 原始数据（用于计算相对值）
        
        Returns:
            每个聚类的特征分析字典
        """
        print("开始分析聚类中心特征...")
        
        centers = cluster_centers[feature_names].copy()
        
        if original_data is not None:
            data_means = original_data[feature_names].mean()
            data_stds = original_data[feature_names].std()
            relative_centers = (centers - data_means) / (data_stds + 1e-8)
        else:
            relative_centers = centers
        
        for cluster in range(len(centers)):
            profile = {
                "cluster": cluster,
                "cluster_name": self.cluster_names.get(cluster, f"Cluster {cluster}"),
                "raw_values": {},
                "relative_values": {},
                "key_features": [],
                "dominant_features": [],
            }
            
            for feature in feature_names:
                raw_val = centers.iloc[cluster][feature]
                rel_val = relative_centers.iloc[cluster][feature]
                
                profile["raw_values"][feature] = float(raw_val)
                profile["relative_values"][feature] = float(rel_val)
                
                if abs(rel_val) > 0.5:
                    direction = "高" if rel_val > 0 else "低"
                    profile["key_features"].append({
                        "feature": feature,
                        "direction": direction,
                        "relative_value": float(rel_val)
                    })
            
            sorted_features = sorted(
                profile["key_features"],
                key=lambda x: abs(x["relative_value"]),
                reverse=True
            )
            profile["dominant_features"] = sorted_features[:5]
            
            self.cluster_profiles[cluster] = profile
            
            print(f"\n聚类 {cluster} ({profile['cluster_name']}):")
            print(f"  主要特征:")
            for feat in profile["dominant_features"]:
                print(f"    - {feat['feature']}: {feat['direction']} (相对值: {feat['relative_value']:.2f})")
        
        return self.cluster_profiles

    def interpret_cluster_type(
        self,
        cluster_profile: Dict,
        station_info: Optional[pd.DataFrame] = None,
        cluster_labels: Optional[np.ndarray] = None
    ) -> Dict:
        """
        解释聚类类型
        
        Args:
            cluster_profile: 聚类特征分析结果
            station_info: 站点信息
            cluster_labels: 聚类标签
        
        Returns:
            聚类类型解释
        """
        cluster = cluster_profile["cluster"]
        interpretation = {
            "cluster": cluster,
            "name": cluster_profile["cluster_name"],
            "type": "未知类型",
            "characteristics": [],
            "typical_pattern": "",
            "priority": "中",
        }
        
        features = cluster_profile["key_features"]
        feature_dict = {f["feature"]: f for f in features}
        
        flow_features = ["morning_peak_in", "morning_peak_out", 
                         "evening_peak_in", "evening_peak_out", "transfer_intensity"]
        poi_features = ["poi_residential", "poi_commercial", "poi_office", 
                       "poi_transport", "poi_others"]
        
        flow_in_features = [f for f in flow_features if f in feature_dict]
        poi_in_features = [f for f in poi_features if f in feature_dict]
        
        has_high_morning_in = any(
            f["feature"] == "morning_peak_in" and f["direction"] == "高"
            for f in features
        )
        has_high_morning_out = any(
            f["feature"] == "morning_peak_out" and f["direction"] == "高"
            for f in features
        )
        has_high_evening_in = any(
            f["feature"] == "evening_peak_in" and f["direction"] == "高"
            for f in features
        )
        has_high_evening_out = any(
            f["feature"] == "evening_peak_out" and f["direction"] == "高"
            for f in features
        )
        
        has_high_transfer = any(
            f["feature"] == "transfer_intensity" and f["direction"] == "高"
            for f in features
        )
        
        has_high_residential = any(
            f["feature"] == "poi_residential" and f["direction"] == "高"
            for f in features
        )
        has_high_commercial = any(
            f["feature"] == "poi_commercial" and f["direction"] == "高"
            for f in features
        )
        has_high_office = any(
            f["feature"] == "poi_office" and f["direction"] == "高"
            for f in features
        )
        has_high_transport = any(
            f["feature"] == "poi_transport" and f["direction"] == "高"
            for f in features
        )
        
        if has_high_office and has_high_morning_in and has_high_evening_out:
            interpretation["type"] = "办公集中区"
            interpretation["priority"] = "高"
            interpretation["typical_pattern"] = "早高峰进站为主（居住→办公），晚高峰出站为主（办公→居住）"
            interpretation["characteristics"].extend([
                "工作日客流高峰明显",
                "周边办公类POI占比高",
                "客流潮汐现象显著"
            ])
        
        elif has_high_residential and has_high_morning_out and has_high_evening_in:
            interpretation["type"] = "居住区内站点"
            interpretation["priority"] = "高"
            interpretation["typical_pattern"] = "早高峰出站为主（居住→工作地），晚高峰进站为主（工作地→居住）"
            interpretation["characteristics"].extend([
                "周边居住类POI占比极高",
                "早晚高峰潮汐现象明显",
                "以通勤客流为主"
            ])
        
        elif has_high_transfer and has_high_transport:
            interpretation["type"] = "交通枢纽"
            interpretation["priority"] = "高"
            interpretation["typical_pattern"] = "换乘客流强度高，周边交通设施密集"
            interpretation["characteristics"].extend([
                "换乘功能突出",
                "周边交通类POI（火车站、汽车站等）占比高",
                "客流集散功能显著",
                "客流高峰时间分布较为分散"
            ])
        
        elif has_high_commercial:
            interpretation["type"] = "商业导向型站点"
            interpretation["priority"] = "中高"
            interpretation["typical_pattern"] = "早晚高峰客流相对均衡，周末和节假日客流显著增加"
            interpretation["characteristics"].extend([
                "周边商业类POI密集",
                "客流高峰时段与商业活动时间重叠",
                "周末和节假日客流较高"
            ])
        
        else:
            interpretation["type"] = "综合型站点"
            interpretation["priority"] = "中"
            interpretation["typical_pattern"] = "客流模式较为均衡"
            interpretation["characteristics"].append("特征较为综合，无明显单一特征主导")
        
        return interpretation

    def generate_business_recommendations(
        self,
        cluster_interpretation: Dict
    ) -> Dict:
        """
        生成业务建议
        
        Args:
            cluster_interpretation: 聚类解释结果
        
        Returns:
            业务建议字典
        """
        cluster_type = cluster_interpretation["type"]
        recommendations = {
            "cluster": cluster_interpretation["cluster"],
            "cluster_type": cluster_type,
            "bus_connection": [],
            "last_train": [],
            "priority_level": cluster_interpretation["priority"],
        }
        
        if cluster_type == "办公集中区":
            recommendations["bus_connection"] = [
                "增加早高峰7:00-9:00从居住区直达该站点的接驳线路",
                "优化晚高峰17:30-19:30从该站点发往居住区的线路",
                "考虑在大型写字楼集中区域设置接驳专线",
                "早高峰接驳车班次间隔建议不超过5分钟"
            ]
            recommendations["last_train"] = [
                "建议延长工作日晚高峰末班车时间至23:00以后",
                "考虑设置加班专线，满足加班人群需求",
                "周五可适当延长末班车时间30-60分钟",
                "节假日末班车时间可适当提前"
            ]
        
        elif cluster_type == "居住区内站点":
            recommendations["bus_connection"] = [
                "增加早高峰6:30-8:30从社区到站点的接驳线路",
                "优化晚高峰18:00-20:00从站点返回社区的线路",
                "在大型居住区设置多个接驳点",
                "考虑开设社区微循环公交线路"
            ]
            recommendations["last_train"] = [
                "建议末班车时间不早于22:30",
                "周末和节假日可适当延长末班车时间",
                "关注晚高峰后1-2小时的客流情况",
                "考虑在节假日增加夜间班次"
            ]
        
        elif cluster_type == "交通枢纽":
            recommendations["bus_connection"] = [
                "优化各种交通方式的衔接换乘",
                "增加长途客运、火车站与地铁站的接驳",
                "设置出租车专用候客区",
                "考虑开设机场专线或长途接驳线"
            ]
            recommendations["last_train"] = [
                "末班车时间应与主要交通枢纽运营时间匹配",
                "建议末班车时间不早于23:00",
                "考虑设置夜间换乘保障线路",
                "在春运、节假日等高峰期增加运力"
            ]
        
        elif cluster_type == "商业导向型站点":
            recommendations["bus_connection"] = [
                "优化周末和节假日的公交接驳线路",
                "增加商圈周边的夜间接驳线路",
                "考虑设置商业专线，连接主要商圈",
                "节假日接驳车班次加密"
            ]
            recommendations["last_train"] = [
                "强烈建议延长末班车时间至23:30或更晚",
                "周末和节假日末班车时间延长至00:00",
                "考虑在促销活动期间临时延长运营时间",
                "设置夜间换乘优惠政策"
            ]
        
        else:
            recommendations["bus_connection"] = [
                "根据实际客流情况优化接驳线路",
                "保持现有服务水平，监控客流变化"
            ]
            recommendations["last_train"] = [
                "保持现有末班车时间，根据客流变化调整"
            ]
        
        return recommendations

    def get_all_interpretations(
        self,
        cluster_centers: pd.DataFrame,
        feature_names: List[str],
        original_data: Optional[pd.DataFrame] = None
    ) -> Dict[int, Dict]:
        """
        获取所有聚类的完整解释
        
        Args:
            cluster_centers: 聚类中心
            feature_names: 特征名称
            original_data: 原始数据
        
        Returns:
            所有聚类的解释字典
        """
        profiles = self.analyze_cluster_centers(
            cluster_centers, feature_names, original_data
        )
        
        all_interpretations = {}
        
        for cluster, profile in profiles.items():
            interpretation = self.interpret_cluster_type(profile)
            recommendations = self.generate_business_recommendations(interpretation)
            
            all_interpretations[cluster] = {
                "profile": profile,
                "interpretation": interpretation,
                "recommendations": recommendations
            }
        
        return all_interpretations


def interpret_clusters(
    cluster_centers: pd.DataFrame,
    feature_names: List[str],
    original_data: Optional[pd.DataFrame] = None
) -> Tuple[Dict[int, Dict], ClusterInterpreter]:
    """
    便捷函数：解释聚类结果
    
    Args:
        cluster_centers: 聚类中心
        feature_names: 特征名称
        original_data: 原始数据
    
    Returns:
        (聚类解释字典, 解释器实例)
    """
    interpreter = ClusterInterpreter()
    
    interpretations = interpreter.get_all_interpretations(
        cluster_centers, feature_names, original_data
    )
    
    return interpretations, interpreter


if __name__ == "__main__":
    print("ClusterInterpreter 模块已加载")
