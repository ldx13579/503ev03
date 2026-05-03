import pandas as pd
import numpy as np
from datetime import datetime
from typing import Dict, List, Optional, Tuple
import warnings

warnings.filterwarnings("ignore")

from config import config
from utils import get_current_timestamp, save_to_csv


class ReportGenerator:
    """分析报告生成类"""

    def __init__(self):
        """初始化报告生成器"""
        self.report_sections = []
        self.timestamp = get_current_timestamp()

    def add_section(
        self,
        title: str,
        content: str,
        level: int = 1
    ):
        """
        添加报告章节
        
        Args:
            title: 章节标题
            content: 章节内容
            level: 标题级别（1-6）
        """
        section = {
            "title": title,
            "content": content,
            "level": level
        }
        self.report_sections.append(section)

    def generate_methodology_section(self) -> str:
        """生成分析方法概述章节"""
        content = """
### 1.1 数据与特征

本次分析使用以下特征进行站点画像：

**客流特征**:
- 早高峰进站量 (morning_peak_in)
- 早高峰出站量 (morning_peak_out)
- 晚高峰进站量 (evening_peak_in)
- 晚高峰出站量 (evening_peak_out)
- 换乘强度 (transfer_intensity)

**POI特征** (周边800米范围内):
- 居住类POI占比 (poi_residential)
- 商业类POI占比 (poi_commercial)
- 办公类POI占比 (poi_office)
- 交通类POI占比 (poi_transport)
- 其他POI占比 (poi_others)

**衍生特征**:
- 早晚高峰进出站比例
- 总客流量
- 客流不平衡指数
- POI熵值（多样性）
- 职住平衡指数

### 1.2 分析流程

1. **数据预处理**: 数据清洗、缺失值处理、异常值检测
2. **特征工程**: 构建衍生特征、标准化处理
3. **PCA降维**: 基于85%方差解释率确定最优主成分数量
4. **K-means聚类**: 综合肘部法则、轮廓系数、Calinski-Harabasz指数确定最优聚类数
5. **结果解析**: 基于客流模式和POI特征命名聚类
6. **业务洞察**: 提供公交接驳优化和末班车调整建议
"""
        return content

    def generate_pca_section(
        self,
        pca_analyzer,
        variance_df: pd.DataFrame
    ) -> str:
        """
        生成PCA分析章节
        
        Args:
            pca_analyzer: PCA分析器实例
            variance_df: 方差分析数据框
        
        Returns:
            章节内容字符串
        """
        summary = pca_analyzer.get_analysis_summary()
        
        content = f"""
- **最优主成分数量**: {summary['optimal_n_components']}
- **累计方差解释率**: {summary['total_variance_explained']:.2%}

### 2.1 各主成分方差解释率

| 主成分 | 方差解释率 | 累计方差解释率 |
|--------|-----------|---------------|
"""
        
        for _, row in variance_df.iterrows():
            content += (
                f"| {row['component']} | {row['variance_ratio_percent']} | "
                f"{row['cumulative_variance_percent']} |\n"
            )
        
        return content

    def generate_clustering_section(
        self,
        clusterer,
        metrics_df: pd.DataFrame,
        cluster_interpretations: Dict,
        station_info: pd.DataFrame,
        labels: np.ndarray
    ) -> str:
        """
        生成聚类分析章节
        
        Args:
            clusterer: K-means聚类器实例
            metrics_df: 聚类评估指标数据框
            cluster_interpretations: 聚类解释字典
            station_info: 站点信息
            labels: 聚类标签
        
        Returns:
            章节内容字符串
        """
        summary = clusterer.get_clustering_summary()
        
        content = f"""
### 3.1 最优聚类数确定

- **选择的聚类数**: {summary['n_clusters']}

#### 评估指标

| 聚类数 | 轮廓系数 | Calinski-Harabasz | Davies-Bouldin | 惯性值 |
|--------|---------|-------------------|----------------|--------|
"""
        
        for _, row in metrics_df.iterrows():
            silhouette = f"{row['silhouette_score']:.4f}" if pd.notna(row.get('silhouette_score')) else "N/A"
            ch = f"{row['calinski_harabasz_score']:.2f}" if pd.notna(row.get('calinski_harabasz_score')) else "N/A"
            db = f"{row['davies_bouldin_score']:.4f}" if pd.notna(row.get('davies_bouldin_score')) else "N/A"
            inertia = f"{row['inertia']:.0f}"
            
            is_optimal = "**(最优)**" if int(row['n_clusters']) == summary['n_clusters'] else ""
            
            content += (
                f"| {int(row['n_clusters'])} | {silhouette} | {ch} | "
                f"{db} | {inertia} | {is_optimal}\n"
            )
        
        content += """
### 3.2 聚类结果概览

"""
        
        station_df = station_info.copy()
        station_df["cluster"] = labels
        
        for cluster_id, interpretation in sorted(cluster_interpretations.items()):
            interp = interpretation["interpretation"]
            profile = interpretation["profile"]
            recs = interpretation["recommendations"]
            
            cluster_stations = station_df[station_df["cluster"] == cluster_id]
            station_count = len(cluster_stations)
            sample_stations = cluster_stations["station_name"].head(5).tolist()
            
            content += f"""
#### 簇 {cluster_id}: {interp['name']}

- **站点数量**: {station_count}
- **优先级**: {interp['priority']}

**核心特征**:
"""
            for feat in profile["dominant_features"]:
                content += f"- {feat['feature']}: {feat['direction']}\n"
            
            content += f"""
**典型站点**:
- {', '.join(sample_stations)}
"""
        
        return content

    def generate_recommendations_section(
        self,
        cluster_interpretations: Dict
    ) -> str:
        """
        生成业务建议章节
        
        Args:
            cluster_interpretations: 聚类解释字典
        
        Returns:
            章节内容字符串
        """
        content = """
## 4. 业务建议与优化方案

"""
        
        for cluster_id, interpretation in sorted(cluster_interpretations.items()):
            interp = interpretation["interpretation"]
            recs = interpretation["recommendations"]
            
            content += f"""
### 4.{cluster_id + 1} {interp['name']}

#### 公交接驳线路优化建议

"""
            for i, rec in enumerate(recs["bus_connection"], 1):
                content += f"- {rec}\n"
            
            content += f"""
#### 末班车时刻调整建议

"""
            for i, rec in enumerate(recs["last_train"], 1):
                content += f"- {rec}\n"
        
        return content

    def generate_visualization_section(self) -> str:
        """生成可视化结果章节"""
        content = """
## 5. 可视化结果

本次分析生成以下可视化图表：

1. **最优聚类数分析图** (`optimal_k_analysis.png`)
   - 肘部法则分析
   - 轮廓系数分析
   - Calinski-Harabasz指数分析
   - Davies-Bouldin指数分析

2. **PCA方差分析图** (`pca_variance_analysis.png`)
   - 主成分方差解释率柱状图
   - 累计方差解释率曲线
   - 碎石图（方差变化趋势）

3. **PCA可视化图** (`pca_visualization.png`)
   - 前两个主成分的散点图
   - 各类别站点分布饼图

4. **聚类雷达图** (`cluster_radar_chart.png`)
   - 各类别站点的多维特征雷达图
   - 包含客流特征和POI特征的综合对比

5. **特征热力图** (`feature_heatmap.png`)
   - 各类别特征值的热力图可视化
   - 标准化后的特征值对比
"""
        return content

    def generate_data_files_section(self) -> str:
        """生成数据文件章节"""
        content = """
## 6. 数据文件

分析结果同时输出为以下数据文件：

1. **聚类结果** (`station_clustering_results.csv`)
   - 包含所有站点的聚类标签
   - 可用于进一步的数据分析

2. **聚类中心** (`cluster_centers.csv`)
   - 各类别中心的特征值
   - 用于对比分析各类别特征

3. **聚类统计** (`cluster_statistics.csv`)
   - 各类别的统计特征（均值、标准差等）
   - 用于深入了解各类别分布
"""
        return content

    def generate_full_report(
        self,
        total_stations: int,
        n_clusters: int,
        pca_analyzer,
        variance_df: pd.DataFrame,
        clusterer,
        metrics_df: pd.DataFrame,
        cluster_interpretations: Dict,
        station_info: pd.DataFrame,
        labels: np.ndarray
    ) -> str:
        """
        生成完整分析报告
        
        Args:
            total_stations: 总站点数
            n_clusters: 聚类数
            pca_analyzer: PCA分析器
            variance_df: 方差分析数据框
            clusterer: 聚类器
            metrics_df: 聚类评估指标
            cluster_interpretations: 聚类解释
            station_info: 站点信息
            labels: 聚类标签
        
        Returns:
            完整报告内容字符串
        """
        report = f"""# 轨道交通站点客流画像分析报告

**生成时间**: {self.timestamp}
**分析站点总数**: {total_stations}
**聚类数量**: {n_clusters}

---

## 1. 分析方法概述
{self.generate_methodology_section()}

## 2. PCA降维分析结果
{self.generate_pca_section(pca_analyzer, variance_df)}

## 3. 聚类分析结果
{self.generate_clustering_section(
    clusterer, metrics_df, cluster_interpretations, station_info, labels
)}

{self.generate_recommendations_section(cluster_interpretations)}

{self.generate_visualization_section()}

{self.generate_data_files_section()}

---

*本报告由轨道交通站点客流画像分析系统自动生成*
*生成时间: {self.timestamp}*
"""
        return report

    def save_report(self, content: str, filename: str = "analysis_report.md"):
        """
        保存报告到文件
        
        Args:
            content: 报告内容
            filename: 输出文件名
        """
        output_path = config.get_output_path(filename)
        
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)
        
        print(f"报告已保存: {output_path}")


def generate_report(
    total_stations: int,
    n_clusters: int,
    pca_analyzer,
    variance_df: pd.DataFrame,
    clusterer,
    metrics_df: pd.DataFrame,
    cluster_interpretations: Dict,
    station_info: pd.DataFrame,
    labels: np.ndarray
) -> Tuple[str, ReportGenerator]:
    """
    便捷函数：生成分析报告
    
    Args:
        total_stations: 总站点数
        n_clusters: 聚类数
        pca_analyzer: PCA分析器
        variance_df: 方差分析数据框
        clusterer: 聚类器
        metrics_df: 聚类评估指标
        cluster_interpretations: 聚类解释
        station_info: 站点信息
        labels: 聚类标签
    
    Returns:
        (报告内容, 报告生成器实例)
    """
    generator = ReportGenerator()
    
    report_content = generator.generate_full_report(
        total_stations=total_stations,
        n_clusters=n_clusters,
        pca_analyzer=pca_analyzer,
        variance_df=variance_df,
        clusterer=clusterer,
        metrics_df=metrics_df,
        cluster_interpretations=cluster_interpretations,
        station_info=station_info,
        labels=labels
    )
    
    return report_content, generator


if __name__ == "__main__":
    print("ReportGenerator 模块已加载")
