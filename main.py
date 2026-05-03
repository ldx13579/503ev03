"""
轨道交通站点客流画像分析系统
============================

利用K-means与PCA进行轨道交通站点客流画像分析：
- 提取每个站点的进出站量、换乘客流强度、周边800米内POI分布等特征
- 经PCA降维后执行K-means聚类
- 将站点归为职住枢纽、商业核心、居住区内等典型类别
- 输出各聚类中心的雷达图，用于辅助公交接驳线路优化和末班车时刻调整

作者: 轨道交通客流分析团队
版本: 1.0.0
"""

import sys
import warnings
from pathlib import Path
import numpy as np

warnings.filterwarnings("ignore")

from config import config
from data_loader import DataLoader, load_and_preprocess
from feature_engineering import FeatureEngineer, engineer_features
from pca_analysis import PCAAnalyzer, perform_pca
from kmeans_clustering import KMeansClusterer, perform_kmeans
from visualization import Visualizer, create_visualizer
from cluster_interpretation import ClusterInterpreter, interpret_clusters
from report_generator import ReportGenerator, generate_report
from utils import save_to_csv


def check_dependencies():
    """检查依赖项是否安装"""
    required_packages = [
        "numpy",
        "pandas",
        "matplotlib",
        "seaborn",
        "sklearn",
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package)
        except ImportError:
            missing_packages.append(package)
    
    if missing_packages:
        print("错误: 缺少必要的Python包:")
        for pkg in missing_packages:
            print(f"  - {pkg}")
        print("\n请安装缺少的包:")
        print(f"  pip install {' '.join(missing_packages)}")
        sys.exit(1)
    
    print("所有依赖项检查通过!")


def print_banner():
    """打印程序启动横幅"""
    banner = """
╔══════════════════════════════════════════════════════════════╗
║         轨道交通站点客流画像分析系统                            ║
║         Subway Station Passenger Flow Profiling System        ║
╠══════════════════════════════════════════════════════════════╣
║  功能: K-means聚类 + PCA降维                                    ║
║  用途: 站点分类、接驳优化、末班车调整                            ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(banner)


def main():
    """主函数：执行完整的分析流程"""
    print_banner()
    
    print("=" * 60)
    print("步骤 1: 检查依赖项")
    print("=" * 60)
    check_dependencies()
    
    print("\n" + "=" * 60)
    print("步骤 2: 初始化配置")
    print("=" * 60)
    config.ensure_dirs()
    print(f"数据目录: {config.DATA_DIR}")
    print(f"输出目录: {config.OUTPUT_DIR}")
    print(f"PCA方差阈值: {config.PCA_VARIANCE_THRESHOLD * 100}%")
    print(f"聚类数范围: {config.KMEANS_MIN_CLUSTERS} - {config.KMEANS_MAX_CLUSTERS}")
    
    print("\n" + "=" * 60)
    print("步骤 3: 加载并预处理数据")
    print("=" * 60)
    try:
        loader, raw_features, station_info = load_and_preprocess(
            clean=True,
            remove_outliers=False
        )
    except Exception as e:
        print(f"错误: 数据加载失败 - {e}")
        sys.exit(1)
    
    print(f"\n原始数据形状: {raw_features.shape}")
    print(f"站点信息形状: {station_info.shape}")
    
    print("\n" + "=" * 60)
    print("步骤 4: 特征工程")
    print("=" * 60)
    engineered_features, feature_engineer = engineer_features(
        raw_features,
        build_derived=True,
        standardize=True,
        method="zscore"
    )
    
    print(f"\n原始特征数: {len(feature_engineer.original_features)}")
    print(f"衍生特征数: {len(feature_engineer.engineered_features)}")
    print(f"总特征数: {len(feature_engineer.all_features)}")
    
    print("\n特征列表:")
    for i, feat in enumerate(feature_engineer.all_features, 1):
        print(f"  {i}. {feat}")
    
    print("\n" + "=" * 60)
    print("步骤 5: PCA降维分析")
    print("=" * 60)
    pca_data, pca_analyzer = perform_pca(engineered_features)
    
    print(f"\n降维后数据形状: {pca_data.shape}")
    print(f"最优主成分数: {pca_analyzer.optimal_n_components_}")
    print(f"累计方差解释率: {pca_analyzer.cumulative_variance_ratio_[-1]:.2%}")
    
    variance_df = pca_analyzer.get_variance_analysis()
    print("\n方差分析详情:")
    print(variance_df[["component", "variance_ratio_percent", "cumulative_variance_percent"]].head(10))
    
    print("\n" + "=" * 60)
    print("步骤 6: K-means聚类分析")
    print("=" * 60)
    labels, clusterer = perform_kmeans(
        pca_data,
        n_clusters=None,
        find_optimal=True
    )
    
    print(f"\n最终聚类数: {clusterer.n_clusters}")
    print(f"惯性值: {clusterer.inertia_:.2f}")
    
    unique_labels, counts = np.unique(labels, return_counts=True)
    print("\n各类别站点数量:")
    for label, count in zip(unique_labels, counts):
        cluster_name = config.CLUSTER_NAMES.get(int(label), f"Cluster {label}")
        print(f"  {cluster_name}: {count} 个站点")
    
    print("\n" + "=" * 60)
    print("步骤 7: 聚类结果解释")
    print("=" * 60)
    
    feature_names = list(engineered_features.columns)
    df_with_labels = engineered_features.copy()
    df_with_labels["cluster"] = labels
    
    cluster_centers_original = df_with_labels.groupby("cluster")[feature_names].mean().reset_index()
    cluster_centers_original["cluster"] = cluster_centers_original["cluster"].astype(int)
    
    pca_cluster_centers = clusterer.get_cluster_centers(
        feature_names=list(pca_data.columns)
    )
    
    interpretations, interpreter = interpret_clusters(
        cluster_centers=cluster_centers_original,
        feature_names=feature_names,
        original_data=engineered_features,
        labels=labels
    )
    
    print("\n聚类解释结果:")
    for cluster_id, interp in sorted(interpretations.items()):
        print(f"\n--- 聚类 {cluster_id}: {interp['interpretation']['name']} ---")
        print(f"  类型: {interp['interpretation']['type']}")
        print(f"  优先级: {interp['interpretation']['priority']}")
        print(f"  典型模式: {interp['interpretation']['typical_pattern']}")
    
    print("\n" + "=" * 60)
    print("步骤 8: 生成可视化图表")
    print("=" * 60)
    
    visualizer = create_visualizer()
    
    print("\n生成PCA方差分析图...")
    visualizer.plot_pca_variance(
        explained_variance_ratio=pca_analyzer.explained_variance_ratio_,
        cumulative_variance_ratio=pca_analyzer.cumulative_variance_ratio_,
        threshold=config.PCA_VARIANCE_THRESHOLD
    )
    
    print("生成PCA可视化散点图...")
    visualizer.plot_pca_visualization(
        pca_data=pca_data,
        cluster_labels=labels,
        cluster_names=config.CLUSTER_NAMES
    )
    
    print("生成最优聚类数分析图...")
    visualizer.plot_optimal_k_analysis(
        metrics_df=clusterer.cluster_evaluation_,
        optimal_k=clusterer.optimal_n_clusters_
    )
    
    print("生成聚类雷达图...")
    radar_features = config.RADAR_FEATURES
    available_radar_features = [f for f in radar_features if f in feature_names]
    
    visualizer.plot_cluster_radar(
        cluster_centers=cluster_centers_original,
        feature_names=available_radar_features,
        cluster_names=config.CLUSTER_NAMES,
        normalize=True
    )
    
    print("生成特征热力图...")
    visualizer.plot_feature_heatmap(
        cluster_centers=cluster_centers_original,
        feature_names=available_radar_features,
        cluster_names=config.CLUSTER_NAMES,
        normalize=True
    )
    
    print("\n" + "=" * 60)
    print("步骤 9: 保存分析结果数据")
    print("=" * 60)
    
    print("\n保存聚类结果...")
    results_df = station_info.copy()
    results_df["cluster_label"] = labels
    results_df["cluster_name"] = results_df["cluster_label"].map(
        lambda x: config.CLUSTER_NAMES.get(x, f"Cluster {x}")
    )
    results_path = config.get_output_path("station_clustering_results.csv")
    save_to_csv(results_df, str(results_path))
    print(f"  已保存: {results_path}")
    
    print("\n保存聚类中心...")
    centers_df = cluster_centers_original.copy()
    centers_path = config.get_output_path("cluster_centers.csv")
    save_to_csv(centers_df, str(centers_path))
    print(f"  已保存: {centers_path}")
    
    print("\n保存聚类统计...")
    cluster_stats = clusterer.get_cluster_statistics(
        data=engineered_features,
        labels=labels
    )
    stats_path = config.get_output_path("cluster_statistics.csv")
    save_to_csv(cluster_stats, str(stats_path))
    print(f"  已保存: {stats_path}")
    
    print("\n" + "=" * 60)
    print("步骤 10: 生成分析报告")
    print("=" * 60)
    
    print("\n计算特征重要性...")
    importance_df = feature_engineer.calculate_composite_importance(
        engineered_features,
        feature_names=feature_names
    )
    if importance_df is not None and not importance_df.empty:
        importance_path = config.get_output_path("feature_importance.csv")
        save_to_csv(importance_df, str(importance_path))
        print(f"  已保存: {importance_path}")
        print("\n特征重要性排序 (Top 10):")
        print(importance_df[["feature", "variance", "business_weight", "composite_importance", "importance_ratio"]].head(10))
    else:
        importance_df = None
    
    cluster_stats = clusterer.get_cluster_statistics(
        data=engineered_features,
        labels=labels
    )
    
    report_content, report_gen = generate_report(
        total_stations=len(station_info),
        n_clusters=clusterer.n_clusters,
        pca_analyzer=pca_analyzer,
        variance_df=variance_df,
        clusterer=clusterer,
        metrics_df=clusterer.cluster_evaluation_,
        cluster_interpretations=interpretations,
        station_info=station_info,
        labels=labels,
        importance_df=importance_df,
        cluster_statistics=cluster_stats
    )
    
    report_gen.save_report(report_content)
    
    print("\n" + "=" * 60)
    print("分析完成!")
    print("=" * 60)
    
    print("\n输出文件列表:")
    output_files = [
        ("station_clustering_results.csv", "聚类结果"),
        ("cluster_centers.csv", "聚类中心"),
        ("cluster_statistics.csv", "聚类统计"),
        ("feature_importance.csv", "特征重要性"),
        ("analysis_report.md", "分析报告"),
        ("optimal_k_analysis.png", "最优聚类数分析图"),
        ("pca_variance_analysis.png", "PCA方差分析图"),
        ("pca_visualization.png", "PCA可视化图"),
        ("cluster_radar_chart.png", "聚类雷达图"),
        ("feature_heatmap.png", "特征热力图"),
    ]
    
    for filename, description in output_files:
        filepath = config.get_output_path(filename)
        if filepath.exists():
            print(f"  ✓ {description}: {filepath}")
        else:
            print(f"  ✗ {description}: 未生成")
    
    print("\n" + "=" * 60)
    print("分析摘要")
    print("=" * 60)
    print(f"总站点数: {len(station_info)}")
    print(f"聚类数: {clusterer.n_clusters}")
    print(f"PCA主成分数: {pca_analyzer.optimal_n_components_}")
    print(f"方差解释率: {pca_analyzer.cumulative_variance_ratio_[-1]:.2%}")
    
    print("\n聚类分布:")
    for cluster_id in sorted(config.CLUSTER_NAMES.keys()):
        count = sum(labels == cluster_id)
        if count > 0:
            percentage = count / len(labels) * 100
            print(f"  {config.CLUSTER_NAMES[cluster_id]}: {count} 个站点 ({percentage:.1f}%)")
    
    print("\n" + "=" * 60)
    print("感谢使用轨道交通站点客流画像分析系统!")
    print("=" * 60)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n程序被用户中断。")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n错误: 程序执行失败 - {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
