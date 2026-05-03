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
        self.late_night_analysis = {}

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

    def analyze_late_night_demand(
        self,
        cluster_centers: pd.DataFrame,
        feature_names: List[str],
        original_data: Optional[pd.DataFrame] = None,
        labels: Optional[np.ndarray] = None
    ) -> Dict[int, Dict]:
        """
        分析末班车后客流需求，判断是否需要延长末班车
        
        Args:
            cluster_centers: 聚类中心数据框
            feature_names: 特征名称列表
            original_data: 原始数据
            labels: 聚类标签
        
        Returns:
            每个聚类的末班车需求分析字典
        """
        print("\n分析末班车后客流需求...")
        
        late_night_config = config.LATE_NIGHT_CONFIG
        
        analysis = {}
        
        for cluster in range(len(cluster_centers)):
            cluster_name = self.cluster_names.get(cluster, f"Cluster {cluster}")
            
            late_night_out = 0.0
            late_night_ratio = 0.0
            evening_peak_out = 0.0
            total_flow = 0.0
            
            if "late_night_out" in cluster_centers.columns:
                late_night_out = cluster_centers.iloc[cluster]["late_night_out"]
            
            if "late_night_ratio" in cluster_centers.columns:
                late_night_ratio = cluster_centers.iloc[cluster]["late_night_ratio"]
            
            if "evening_peak_out" in cluster_centers.columns:
                evening_peak_out = cluster_centers.iloc[cluster]["evening_peak_out"]
            
            if "total_flow" in cluster_centers.columns:
                total_flow = cluster_centers.iloc[cluster]["total_flow"]
            
            if original_data is not None and labels is not None:
                cluster_mask = labels == cluster
                cluster_data = original_data[cluster_mask]
                
                if "late_night_out" in cluster_data.columns:
                    late_night_out = cluster_data["late_night_out"].mean()
                    late_night_out_std = cluster_data["late_night_out"].std()
                else:
                    late_night_out_std = 0.0
                
                if "evening_peak_out" in cluster_data.columns:
                    evening_peak_out = cluster_data["evening_peak_out"].mean()
                
                if "total_flow" in cluster_data.columns:
                    total_flow = cluster_data["total_flow"].mean()
                
                if evening_peak_out > 0 and late_night_out > 0:
                    late_night_ratio = late_night_out / evening_peak_out
                
                cv_late_night = late_night_out_std / abs(late_night_out) if abs(late_night_out) > 1e-8 else np.inf
            else:
                late_night_out_std = 0.0
                cv_late_night = 0.0
            
            need_extension = False
            extension_reason = []
            demand_level = "低"
            
            if late_night_ratio >= late_night_config["high_demand_ratio"]:
                need_extension = True
                demand_level = "高"
                extension_reason.append(
                    f"末班车后客流占晚高峰出站比例较高 ({late_night_ratio*100:.1f}% >= {late_night_config['high_demand_ratio']*100}%)"
                )
            elif late_night_ratio >= late_night_config["extension_threshold_ratio"]:
                need_extension = True
                demand_level = "中"
                extension_reason.append(
                    f"末班车后客流占晚高峰出站比例达到阈值 ({late_night_ratio*100:.1f}% >= {late_night_config['extension_threshold_ratio']*100}%)"
                )
            
            if late_night_out >= late_night_config["high_demand_absolute"]:
                need_extension = True
                demand_level = "高"
                extension_reason.append(
                    f"末班车后客流绝对量较高 ({late_night_out:.0f} >= {late_night_config['high_demand_absolute']})"
                )
            elif late_night_out >= late_night_config["extension_threshold_absolute"]:
                need_extension = True
                if demand_level != "高":
                    demand_level = "中"
                extension_reason.append(
                    f"末班车后客流绝对量达到阈值 ({late_night_out:.0f} >= {late_night_config['extension_threshold_absolute']})"
                )
            
            if cv_late_night > config.CONFIDENCE_CONFIG["cv_threshold_high"]:
                confidence = "低"
            elif cv_late_night > config.CONFIDENCE_CONFIG["cv_threshold_medium"]:
                confidence = "中"
            else:
                confidence = "高"
            
            extension_suggestions = []
            if need_extension:
                extension_suggestions.extend([
                    f"建议延长末班车时间，当前客流需求等级: {demand_level}",
                    f"末班车后平均出站量: {late_night_out:.0f} 人次",
                    f"末班车后客流占晚高峰比例: {late_night_ratio*100:.1f}%",
                ])
                
                if cluster_name == "商业导向型站点":
                    extension_suggestions.append(
                        "建议周五、周六及节假日末班车延长至00:00以后"
                    )
                elif cluster_name == "办公集中区":
                    extension_suggestions.append(
                        "建议工作日末班车延长至23:30，满足加班人群需求"
                    )
                elif cluster_name == "交通枢纽":
                    extension_suggestions.append(
                        "建议末班车时间与主要交通枢纽运营时间匹配"
                    )
            else:
                extension_suggestions.extend([
                    "当前末班车后客流需求较低，可保持现有末班车时间",
                    f"末班车后平均出站量: {late_night_out:.0f} 人次",
                    f"末班车后客流占晚高峰比例: {late_night_ratio*100:.1f}%",
                ])
            
            analysis[cluster] = {
                "cluster": cluster,
                "cluster_name": cluster_name,
                "late_night_out": float(late_night_out),
                "late_night_out_std": float(late_night_out_std),
                "late_night_ratio": float(late_night_ratio),
                "evening_peak_out": float(evening_peak_out),
                "total_flow": float(total_flow),
                "need_extension": need_extension,
                "demand_level": demand_level,
                "confidence": confidence,
                "cv_late_night": float(cv_late_night),
                "extension_reason": extension_reason,
                "extension_suggestions": extension_suggestions,
            }
            
            print(f"\n聚类 {cluster} ({cluster_name}):")
            print(f"  末班车后平均出站量: {late_night_out:.0f} 人次")
            print(f"  末班车后客流占晚高峰比例: {late_night_ratio*100:.1f}%")
            print(f"  需求等级: {demand_level}")
            print(f"  建议延长末班车: {'是' if need_extension else '否'}")
            print(f"  置信度: {confidence}")
        
        self.late_night_analysis = analysis
        
        return analysis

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
        cluster_interpretation: Dict,
        late_night_analysis: Optional[Dict] = None
    ) -> Dict:
        """
        生成业务建议（包含末班车延长决策）
        
        Args:
            cluster_interpretation: 聚类解释结果
            late_night_analysis: 末班车需求分析结果
        
        Returns:
            业务建议字典
        """
        cluster_type = cluster_interpretation["type"]
        cluster = cluster_interpretation["cluster"]
        
        recommendations = {
            "cluster": cluster,
            "cluster_type": cluster_type,
            "bus_connection": [],
            "last_train": [],
            "last_train_extension_decision": {},
            "priority_level": cluster_interpretation["priority"],
        }
        
        if late_night_analysis and cluster in late_night_analysis:
            analysis = late_night_analysis[cluster]
            recommendations["last_train_extension_decision"] = {
                "need_extension": analysis["need_extension"],
                "demand_level": analysis["demand_level"],
                "confidence": analysis["confidence"],
                "late_night_out": analysis["late_night_out"],
                "late_night_ratio": analysis["late_night_ratio"],
                "reasons": analysis["extension_reason"],
                "suggestions": analysis["extension_suggestions"],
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
        original_data: Optional[pd.DataFrame] = None,
        labels: Optional[np.ndarray] = None
    ) -> Dict[int, Dict]:
        """
        获取所有聚类的完整解释
        
        Args:
            cluster_centers: 聚类中心
            feature_names: 特征名称
            original_data: 原始数据
            labels: 聚类标签
        
        Returns:
            所有聚类的解释字典
        """
        profiles = self.analyze_cluster_centers(
            cluster_centers, feature_names, original_data
        )
        
        late_night_analysis = self.analyze_late_night_demand(
            cluster_centers, feature_names, original_data, labels
        )
        
        all_interpretations = {}
        
        for cluster, profile in profiles.items():
            interpretation = self.interpret_cluster_type(profile)
            recommendations = self.generate_business_recommendations(
                interpretation, late_night_analysis
            )
            
            all_interpretations[cluster] = {
                "profile": profile,
                "interpretation": interpretation,
                "recommendations": recommendations,
                "late_night_analysis": late_night_analysis.get(cluster, {}),
            }
        
        return all_interpretations


def interpret_clusters(
    cluster_centers: pd.DataFrame,
    feature_names: List[str],
    original_data: Optional[pd.DataFrame] = None,
    labels: Optional[np.ndarray] = None
) -> Tuple[Dict[int, Dict], ClusterInterpreter]:
    """
    便捷函数：解释聚类结果
    
    Args:
        cluster_centers: 聚类中心
        feature_names: 特征名称
        original_data: 原始数据
        labels: 聚类标签
    
    Returns:
        (聚类解释字典, 解释器实例)
    """
    interpreter = ClusterInterpreter()
    
    interpretations = interpreter.get_all_interpretations(
        cluster_centers, feature_names, original_data, labels
    )
    
    return interpretations, interpreter


if __name__ == "__main__":
    print("ClusterInterpreter 模块已加载")
