import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, RegularPolygon
from matplotlib.path import Path
from matplotlib.projections import register_projection
from matplotlib.projections.polar import PolarAxes
from matplotlib.spines import Spine
from matplotlib.transforms import Affine2D
import seaborn as sns
from typing import Optional, List, Dict, Tuple
import warnings

warnings.filterwarnings("ignore")

from config import config


class Visualizer:
    """可视化类：用于生成各种分析图表"""

    def __init__(self):
        """初始化可视化器"""
        self.figsize = config.VISUALIZATION_CONFIG["figure_size"]
        self.dpi = config.VISUALIZATION_CONFIG["dpi"]
        self.font_family = config.VISUALIZATION_CONFIG["font_family"]
        self.style = config.VISUALIZATION_CONFIG["style"]
        
        self._setup_matplotlib()

    def _setup_matplotlib(self):
        """设置matplotlib参数"""
        plt.style.use(self.style)
        plt.rcParams["font.sans-serif"] = [self.font_family, "Microsoft YaHei", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["figure.dpi"] = self.dpi

    def _save_figure(self, fig, filename: str):
        """保存图表到文件"""
        output_path = config.get_output_path(filename)
        fig.savefig(output_path, dpi=self.dpi, bbox_inches="tight", facecolor="white")
        print(f"图表已保存: {output_path}")
        plt.close(fig)

    def plot_pca_variance(
        self,
        explained_variance_ratio: np.ndarray,
        cumulative_variance_ratio: np.ndarray,
        threshold: float = 0.85,
        filename: str = "pca_variance_analysis.png"
    ):
        """
        绘制PCA方差分析图
        
        Args:
            explained_variance_ratio: 各主成分方差解释率
            cumulative_variance_ratio: 累计方差解释率
            threshold: 方差解释率阈值
            filename: 输出文件名
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        n_components = len(explained_variance_ratio)
        components = range(1, n_components + 1)
        
        ax1 = axes[0, 0]
        colors = ["#FF6B6B" if i < np.argmax(cumulative_variance_ratio >= threshold) + 1 
                  else "#CCCCCC" for i in range(n_components)]
        bars = ax1.bar(components, explained_variance_ratio * 100, color=colors, alpha=0.7)
        ax1.set_xlabel("主成分")
        ax1.set_ylabel("方差解释率 (%)")
        ax1.set_title("各主成分方差解释率")
        ax1.set_xticks(components[::max(1, n_components // 10)])
        ax1.axhline(y=threshold * 100 / n_components * 2, color="red", linestyle="--", alpha=0.5)
        
        ax2 = axes[0, 1]
        ax2.plot(components, cumulative_variance_ratio * 100, "bo-", linewidth=2, markersize=6)
        ax2.fill_between(components, cumulative_variance_ratio * 100, alpha=0.3)
        ax2.axhline(y=threshold * 100, color="red", linestyle="--", 
                     label=f"阈值: {threshold*100}%")
        optimal_k = np.argmax(cumulative_variance_ratio >= threshold) + 1
        ax2.axvline(x=optimal_k, color="green", linestyle="--",
                     label=f"最优: {optimal_k}个主成分")
        ax2.scatter([optimal_k], [cumulative_variance_ratio[optimal_k - 1] * 100], 
                    color="red", s=100, zorder=5)
        ax2.set_xlabel("主成分数量")
        ax2.set_ylabel("累计方差解释率 (%)")
        ax2.set_title("累计方差解释率曲线")
        ax2.set_xticks(components[::max(1, n_components // 10)])
        ax2.set_ylim([0, 105])
        ax2.legend(loc="lower right")
        ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        ax3.plot(components, explained_variance_ratio * 100, "ro-", linewidth=2)
        ax3.set_xlabel("主成分")
        ax3.set_ylabel("方差解释率 (%)")
        ax3.set_title("碎石图 (Scree Plot)")
        ax3.set_xticks(components[::max(1, n_components // 10)])
        ax3.grid(True, alpha=0.3)
        
        ax4 = axes[1, 1]
        variance_data = pd.DataFrame({
            "主成分": [f"PC{i+1}" for i in range(min(10, n_components))],
            "方差解释率": explained_variance_ratio[:min(10, n_components)] * 100
        })
        colors = plt.cm.Set3(np.linspace(0, 1, len(variance_data)))
        wedges, texts, autotexts = ax4.pie(
            variance_data["方差解释率"],
            labels=variance_data["主成分"],
            colors=colors,
            autopct="%1.1f%%",
            startangle=90
        )
        ax4.set_title("前10个主成分方差解释率分布")
        
        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_pca_visualization(
        self,
        pca_data: pd.DataFrame,
        cluster_labels: Optional[np.ndarray] = None,
        cluster_names: Optional[Dict[int, str]] = None,
        filename: str = "pca_visualization.png"
    ):
        """
        绘制PCA可视化散点图
        
        Args:
            pca_data: PCA转换后的数据
            cluster_labels: 聚类标签（可选）
            cluster_names: 聚类名称映射
            filename: 输出文件名
        """
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        ax1 = axes[0]
        if cluster_labels is not None:
            unique_labels = sorted(np.unique(cluster_labels))
            colors = [config.CLUSTER_COLORS.get(l, plt.cm.tab10(l)) for l in unique_labels]
            
            for i, label in enumerate(unique_labels):
                mask = cluster_labels == label
                cluster_name = cluster_names.get(label, f"Cluster {label}") if cluster_names else f"Cluster {label}"
                ax1.scatter(
                    pca_data.iloc[mask, 0],
                    pca_data.iloc[mask, 1],
                    c=[colors[i]],
                    label=cluster_name,
                    alpha=0.7,
                    s=100,
                    edgecolors="white",
                    linewidth=0.5
                )
            ax1.legend(loc="best")
        else:
            ax1.scatter(pca_data.iloc[:, 0], pca_data.iloc[:, 1], alpha=0.6, s=80)
        
        ax1.set_xlabel(f"PC1 ({pca_data.columns[0]})")
        ax1.set_ylabel(f"PC2 ({pca_data.columns[1]})")
        ax1.set_title("前两个主成分散点图")
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[1]
        if cluster_labels is not None:
            unique_labels = sorted(np.unique(cluster_labels))
            counts = [np.sum(cluster_labels == l) for l in unique_labels]
            cluster_names_list = [
                cluster_names.get(l, f"Cluster {l}") if cluster_names else f"Cluster {l}"
                for l in unique_labels
            ]
            colors = [config.CLUSTER_COLORS.get(l, plt.cm.tab10(l)) for l in unique_labels]
            
            wedges, texts, autotexts = ax2.pie(
                counts,
                labels=cluster_names_list,
                colors=colors,
                autopct="%1.1f%%",
                startangle=90
            )
            ax2.set_title("各类别站点数量分布")
        else:
            ax2.text(0.5, 0.5, "暂无聚类标签", ha="center", va="center", fontsize=12)
            ax2.set_title("聚类分布")
        
        plt.tight_layout()
        self._save_figure(fig, filename)

    def plot_optimal_k_analysis(
        self,
        metrics_df: pd.DataFrame,
        optimal_k: Optional[int] = None,
        filename: str = "optimal_k_analysis.png"
    ):
        """
        绘制最优聚类数分析图
        
        Args:
            metrics_df: 包含各k值评估指标的数据框
            optimal_k: 最优聚类数
            filename: 输出文件名
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        k_values = metrics_df["n_clusters"].values
        
        ax1 = axes[0, 0]
        ax1.plot(k_values, metrics_df["inertia"], "bo-", linewidth=2, markersize=8)
        if optimal_k:
            ax1.axvline(x=optimal_k, color="red", linestyle="--", alpha=0.7, label=f"最优k={optimal_k}")
            ax1.legend()
        ax1.set_xlabel("聚类数 (k)")
        ax1.set_ylabel("惯性值 (Inertia)")
        ax1.set_title("肘部法则分析 (Inertia)")
        ax1.set_xticks(k_values)
        ax1.grid(True, alpha=0.3)
        
        ax2 = axes[0, 1]
        if "silhouette_score" in metrics_df.columns:
            ax2.plot(k_values, metrics_df["silhouette_score"], "go-", linewidth=2, markersize=8)
            if optimal_k:
                ax2.axvline(x=optimal_k, color="red", linestyle="--", alpha=0.7)
            ax2.set_xlabel("聚类数 (k)")
            ax2.set_ylabel("轮廓系数 (Silhouette Score)")
            ax2.set_title("轮廓系数分析")
            ax2.set_xticks(k_values)
            ax2.grid(True, alpha=0.3)
        
        ax3 = axes[1, 0]
        if "calinski_harabasz_score" in metrics_df.columns:
            ax3.plot(k_values, metrics_df["calinski_harabasz_score"], "ro-", linewidth=2, markersize=8)
            if optimal_k:
                ax3.axvline(x=optimal_k, color="red", linestyle="--", alpha=0.7)
            ax3.set_xlabel("聚类数 (k)")
            ax3.set_ylabel("CH指数 (Calinski-Harabasz)")
            ax3.set_title("Calinski-Harabasz指数分析")
            ax3.set_xticks(k_values)
            ax3.grid(True, alpha=0.3)
        
        ax4 = axes[1, 1]
        if "davies_bouldin_score" in metrics_df.columns:
            ax4.plot(k_values, metrics_df["davies_bouldin_score"], "mo-", linewidth=2, markersize=8)
            if optimal_k:
                ax4.axvline(x=optimal_k, color="red", linestyle="--", alpha=0.7)
            ax4.set_xlabel("聚类数 (k)")
            ax4.set_ylabel("DB指数 (Davies-Bouldin)")
            ax4.set_title("Davies-Bouldin指数分析")
            ax4.set_xticks(k_values)
            ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_figure(fig, filename)

    def _radar_factory(self, num_vars, frame="polygon"):
        """创建雷达图投影"""
        theta = np.linspace(0, 2 * np.pi, num_vars, endpoint=False)

        class RadarTransform(PolarAxes.PolarTransform):
            def transform_path_non_affine(self, path):
                if path._interpolation_steps > 1:
                    path = path.interpolated(num_vars)
                return Path(self.transform(path.vertices), path.codes)

        class RadarAxes(PolarAxes):
            name = "radar"
            PolarTransform = RadarTransform

            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.set_theta_zero_location("N")

            def fill(self, *args, closed=True, **kwargs):
                return super().fill(closed=closed, *args, **kwargs)

            def plot(self, *args, **kwargs):
                lines = super().plot(*args, **kwargs)
                for line in lines:
                    x, y = line.get_data()
                    if x[0] != x[-1]:
                        x = np.append(x, x[0])
                        y = np.append(y, y[0])
                        line.set_data(x, y)

            def set_varlabels(self, labels):
                self.set_thetagrids(np.degrees(theta), labels)

            def _gen_axes_patch(self):
                if frame == "polygon":
                    return RegularPolygon((0.5, 0.5), num_vars, radius=.5, edgecolor="k")
                else:
                    return Circle((0.5, 0.5), .5)

            def _gen_axes_spines(self):
                if frame == "polygon":
                    spine = Spine(axes=self, spine_type="circle", 
                                  path=Path.unit_regular_polygon(num_vars))
                else:
                    spine = Spine(axes=self, spine_type="circle", path=Path.unit_circle())
                spine.set_transform(self.transAxes + Affine2D().scale(.5).translate(.5, .5))
                return {"polar": spine}

        register_projection(RadarAxes)
        return theta

    def plot_cluster_radar(
        self,
        cluster_centers: pd.DataFrame,
        feature_names: List[str],
        cluster_names: Optional[Dict[int, str]] = None,
        normalize: bool = True,
        filename: str = "cluster_radar_chart.png"
    ):
        """
        绘制聚类中心雷达图
        
        Args:
            cluster_centers: 聚类中心数据
            feature_names: 特征名称列表
            cluster_names: 聚类名称映射
            normalize: 是否归一化
            filename: 输出文件名
        """
        n_clusters = len(cluster_centers)
        n_features = len(feature_names)
        
        centers_data = cluster_centers[feature_names].values
        
        if normalize:
            centers_data = (centers_data - centers_data.min(axis=0)) / (
                centers_data.max(axis=0) - centers_data.min(axis=0) + 1e-8
            )
        
        theta = self._radar_factory(n_features, frame="polygon")
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection="radar"))
        
        colors = [config.CLUSTER_COLORS.get(i, plt.cm.tab10(i)) for i in range(n_clusters)]
        
        for i in range(n_clusters):
            cluster_name = cluster_names.get(i, f"Cluster {i}") if cluster_names else f"Cluster {i}"
            ax.plot(theta, centers_data[i], color=colors[i], linewidth=2, label=cluster_name)
            ax.fill(theta, centers_data[i], facecolor=colors[i], alpha=0.2)
        
        ax.set_varlabels(feature_names)
        ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.0))
        ax.set_title("聚类中心特征雷达图", size=14, y=1.1)
        
        ax.grid(True, alpha=0.3)
        
        self._save_figure(fig, filename)

    def plot_feature_heatmap(
        self,
        cluster_centers: pd.DataFrame,
        feature_names: List[str],
        cluster_names: Optional[Dict[int, str]] = None,
        normalize: bool = True,
        filename: str = "feature_heatmap.png"
    ):
        """
        绘制特征热力图
        
        Args:
            cluster_centers: 聚类中心数据
            feature_names: 特征名称列表
            cluster_names: 聚类名称映射
            normalize: 是否归一化
            filename: 输出文件名
        """
        centers_data = cluster_centers[feature_names].copy()
        
        if normalize:
            centers_data = (centers_data - centers_data.min()) / (centers_data.max() - centers_data.min() + 1e-8)
        
        if cluster_names:
            cluster_labels = [cluster_names.get(i, f"Cluster {i}") for i in range(len(centers_data))]
        else:
            cluster_labels = [f"Cluster {i}" for i in range(len(centers_data))]
        
        centers_data.index = cluster_labels
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        sns.heatmap(
            centers_data,
            annot=True,
            fmt=".2f",
            cmap="YlOrRd",
            ax=ax,
            cbar_kws={"label": "标准化值"},
            linewidths=0.5
        )
        
        ax.set_xlabel("特征")
        ax.set_ylabel("聚类类别")
        ax.set_title("各类别特征热力图")
        
        plt.tight_layout()
        self._save_figure(fig, filename)


def create_visualizer() -> Visualizer:
    """便捷函数：创建可视化器实例"""
    return Visualizer()


if __name__ == "__main__":
    print("Visualizer 模块已加载")
