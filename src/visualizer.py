"""
可视化模块
生成生命体征时序图（体温曲线、脉搏曲线、血压曲线），标注告警点
"""

import logging
from typing import Optional, Dict, Any, List, Tuple
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.gridspec import GridSpec

logger = logging.getLogger(__name__)

# 设置中文字体支持
matplotlib.rcParams['font.sans-serif'] = [
    'SimHei', 'WenQuanYi Micro Hei', 'Heiti TC', 'Microsoft YaHei', 'Arial Unicode MS', 'sans-serif'
]
matplotlib.rcParams['axes.unicode_minus'] = False

# 指标配置
INDICATOR_CONFIG: Dict[str, Dict[str, Any]] = {
    'temperature': {
        'label': '体温 (°C)',
        'color': '#e74c3c',
        'ylim': (35.0, 42.0),
        'unit': '°C',
    },
    'pulse': {
        'label': '脉搏 (次/分)',
        'color': '#e67e22',
        'ylim': (30, 200),
        'unit': '次/分',
    },
    'respiration': {
        'label': '呼吸 (次/分)',
        'color': '#27ae60',
        'ylim': (5, 40),
        'unit': '次/分',
    },
    'bp_sys': {
        'label': '收缩压 (mmHg)',
        'color': '#3498db',
        'ylim': (60, 250),
        'unit': 'mmHg',
    },
    'bp_dia': {
        'label': '舒张压 (mmHg)',
        'color': '#9b59b6',
        'ylim': (30, 150),
        'unit': 'mmHg',
    },
}

# 风险等级颜色
RISK_COLORS = {
    'critical': '#e74c3c',
    'high': '#e67e22',
    'medium': '#f1c40f',
    'low': '#27ae60',
}

# 严重程度颜色
SEVERITY_COLORS = {
    'critical': '#e74c3c',
    'high': '#e67e22',
    'medium': '#f1c40f',
    'low': '#27ae60',
}


class Visualizer:
    """生命体征可视化生成器"""

    def __init__(
        self,
        data_loader: Optional[Any] = None,
        time_series_analyzer: Optional[Any] = None,
        alert_engine: Optional[Any] = None,
        anomaly_detector: Optional[Any] = None,
    ):
        """
        初始化可视化器

        Args:
            data_loader: DataLoader 实例
            time_series_analyzer: TimeSeriesAnalyzer 实例
            alert_engine: AlertEngine 实例
            anomaly_detector: AnomalyDetector 实例
        """
        self.data_loader = data_loader
        self.time_series_analyzer = time_series_analyzer
        self.alert_engine = alert_engine
        self.anomaly_detector = anomaly_detector

    def set_data_loader(self, data_loader: Any) -> None:
        """设置数据加载器"""
        self.data_loader = data_loader

    def set_time_series_analyzer(self, analyzer: Any) -> None:
        """设置时序分析器"""
        self.time_series_analyzer = analyzer

    def set_alert_engine(self, engine: Any) -> None:
        """设置告警引擎"""
        self.alert_engine = engine

    def set_anomaly_detector(self, detector: Any) -> None:
        """设置异常检测器"""
        self.anomaly_detector = detector

    def _ensure_output_dir(self, output_path: str) -> Path:
        """确保输出目录存在"""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _get_patient_data(self, patient_id: str) -> pd.DataFrame:
        """获取患者数据"""
        if self.data_loader is not None:
            return self.data_loader.get_patient_data(patient_id)
        if self.time_series_analyzer is not None:
            return self.time_series_analyzer.get_patient_time_series(patient_id)
        return pd.DataFrame()

    def _get_patient_alerts(self, patient_id: str, patient_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """获取患者告警"""
        if self.alert_engine is None:
            return []
        return self.alert_engine.evaluate(patient_data)

    def plot_vital_signs(
        self,
        patient_id: str,
        output_path: Optional[str] = None,
        indicators: Optional[List[str]] = None,
        show_legend: bool = True,
        figure_size: Tuple[int, int] = (14, 10),
    ) -> Optional[str]:
        """
        绘制患者生命体征时序图（多指标分面图）

        Args:
            patient_id: 患者ID
            output_path: 输出文件路径（如为 None 则不保存）
            indicators: 要绘制的指标列表，默认为 ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']
            show_legend: 是否显示图例
            figure_size: 图形尺寸 (width, height)

        Returns:
            保存的文件路径，或 None（未保存时）
        """
        patient_data = self._get_patient_data(patient_id)
        if patient_data.empty:
            logger.warning(f"患者 {patient_id} 数据为空，无法绘制生命体征图")
            return None

        if 'timestamp' not in patient_data.columns:
            logger.error(f"患者数据缺少 timestamp 列")
            return None

        if indicators is None:
            indicators = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']

        # 筛选存在的指标
        available_indicators = [ind for ind in indicators if ind in patient_data.columns]

        if not available_indicators:
            logger.warning(f"患者 {patient_id} 数据中没有可用的指标")
            return None

        # 创建图形
        n_indicators = len(available_indicators)
        fig, axes = plt.subplots(n_indicators, 1, figsize=figure_size, sharex=True)
        if n_indicators == 1:
            axes = [axes]

        # 格式化时间
        patient_data = patient_data.sort_values('timestamp')
        times = patient_data['timestamp']

        # 获取告警点
        alerts = self._get_patient_alerts(patient_id, patient_data)

        # 获取异常检测结果
        anomaly_result = None
        if self.anomaly_detector is not None:
            anomaly_result = self.anomaly_detector.fit_predict(patient_data)

        for ax, indicator in zip(axes, available_indicators):
            config = INDICATOR_CONFIG.get(indicator, {})
            color = config.get('color', '#2c3e50')
            label = config.get('label', indicator)
            ylim = config.get('ylim', None)

            # 绘制主曲线
            values = patient_data[indicator]
            ax.plot(times, values, color=color, linewidth=1.5, alpha=0.9, label=label)

            # 填充区域（如果有有效值）
            valid_mask = values.notna()
            if valid_mask.any():
                ax.fill_between(times, values, alpha=0.15, color=color)

            # 标注异常点
            if anomaly_result is not None and f'is_anomaly_zscore_{indicator}' in anomaly_result.columns:
                anomaly_mask = patient_data.index.isin(
                    anomaly_result[anomaly_result[f'is_anomaly_zscore_{indicator}'] == True].index
                )
                if anomaly_mask.any():
                    ax.scatter(
                        times.values[anomaly_mask], values.values[anomaly_mask],
                        color=color, s=80, zorder=5, marker='o', edgecolors='red', linewidths=1.5,
                        label='异常点'
                    )

            # 标注告警点（如果该指标有对应告警）
            indicator_alerts = [
                a for a in alerts
                if a.get('details', {}).get('indicator') == indicator
            ]
            for alert in indicator_alerts:
                triggered_at = alert.get('triggered_at')
                if triggered_at is not None and triggered_at in times.values:
                    idx = list(times.values).index(triggered_at)
                    alert_value = values.iloc[idx] if idx < len(values) else None
                    if alert_value is not None and pd.notna(alert_value):
                        sev = alert.get('severity', 'medium')
                        sev_color = SEVERITY_COLORS.get(sev, '#e74c3c')
                        ax.axvline(x=triggered_at, color=sev_color, linestyle='--', alpha=0.6, linewidth=1)
                        ax.scatter(
                            [triggered_at], [alert_value],
                            color=sev_color, s=120, zorder=6, marker='v',
                            edgecolors='white', linewidths=1.5
                        )

            # 设置 y 轴范围
            if ylim:
                ax.set_ylim(ylim)

            ax.set_ylabel(label, fontsize=10)
            ax.grid(True, alpha=0.3, linestyle='--')
            ax.legend(loc='upper right', fontsize=8) if show_legend else None

        # 设置 x 轴格式
        if len(times) > 0:
            axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
            axes[-1].xaxis.set_major_locator(mdates.AutoDateLocator())
            plt.setp(axes[-1].xaxis.get_majorticklabels(), rotation=45, ha='right')

        fig.suptitle(f'患者 {patient_id} 生命体征时序图', fontsize=14, fontweight='bold')
        plt.tight_layout()

        saved_path = None
        if output_path:
            saved_path = self._ensure_output_dir(output_path)
            fig.savefig(saved_path, dpi=150, bbox_inches='tight', facecolor='white')
            logger.info(f"生命体征图已保存至: {saved_path}")
            plt.close(fig)

        return str(saved_path) if saved_path else None

    def plot_alert_timeline(
        self,
        patient_id: str,
        output_path: Optional[str] = None,
        figure_size: Tuple[int, int] = (12, 6),
    ) -> Optional[str]:
        """
        绘制患者告警时间线

        Args:
            patient_id: 患者ID
            output_path: 输出文件路径
            figure_size: 图形尺寸

        Returns:
            保存的文件路径，或 None
        """
        patient_data = self._get_patient_data(patient_id)
        if patient_data.empty:
            logger.warning(f"患者 {patient_id} 数据为空，无法绘制告警时间线")
            return None

        alerts = self._get_patient_alerts(patient_id, patient_data)
        if not alerts:
            logger.info(f"患者 {patient_id} 无告警，跳过时间线绘制")
            return None

        fig, ax = plt.subplots(figsize=figure_size)

        # 按严重程度分组
        severity_groups: Dict[str, List[Dict]] = {
            'critical': [], 'high': [], 'medium': [], 'low': []
        }
        for alert in alerts:
            sev = alert.get('severity', 'medium')
            if sev in severity_groups:
                severity_groups[sev].append(alert)

        # 绘制每个严重程度的告警
        y_positions = {'critical': 4, 'high': 3, 'medium': 2, 'low': 1}
        y_labels = {'critical': '严重', 'high': '高危', 'medium': '中危', 'low': '低危'}

        for severity in ['critical', 'high', 'medium', 'low']:
            alert_list = severity_groups.get(severity, [])
            if not alert_list:
                continue

            color = SEVERITY_COLORS.get(severity, '#95a5a6')
            y_pos = y_positions[severity]

            for i, alert in enumerate(alert_list):
                triggered_at = alert.get('triggered_at')
                if triggered_at is None:
                    continue

                rule_name = alert.get('rule_name', '未知')
                value = alert.get('details', {}).get('value', '')

                # 绘制告警点
                ax.scatter(
                    triggered_at, y_pos,
                    color=color, s=150, zorder=5, marker='o',
                    edgecolors='white', linewidths=1.5
                )

                # 添加标注
                label_text = f"{rule_name}"
                if value != '':
                    label_text += f"\n{value}"

                # 在点的上方添加标签（避免重叠）
                offset = 0.05
                ax.annotate(
                    label_text,
                    xy=(triggered_at, y_pos),
                    xytext=(triggered_at, y_pos + offset),
                    fontsize=7,
                    ha='center',
                    va='bottom',
                    color=color,
                    fontweight='bold',
                )

        # 设置轴
        ax.set_yticks(list(y_positions.values()))
        ax.set_yticklabels([y_labels[s] for s in y_positions.keys()])
        ax.set_xlabel('时间', fontsize=11)
        ax.set_title(f'患者 {patient_id} 告警时间线', fontsize=13, fontweight='bold')

        # 格式化 x 轴时间
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        ax.grid(True, alpha=0.3, axis='x', linestyle='--')
        ax.set_xlim(
            patient_data['timestamp'].min(),
            patient_data['timestamp'].max()
        )
        ax.set_ylim(0.5, 4.8)

        # 添加图例
        legend_handles = [
            plt.Line2D([0], [0], marker='o', color='w', markerfacecolor=SEVERITY_COLORS[s],
                       markersize=10, label=y_labels[s])
            for s in ['critical', 'high', 'medium', 'low']
            if severity_groups[s]
        ]
        if legend_handles:
            ax.legend(handles=legend_handles, loc='upper right', fontsize=9)

        plt.tight_layout()

        saved_path = None
        if output_path:
            saved_path = self._ensure_output_dir(output_path)
            fig.savefig(saved_path, dpi=150, bbox_inches='tight', facecolor='white')
            logger.info(f"告警时间线已保存至: {saved_path}")
            plt.close(fig)

        return str(saved_path) if saved_path else None

    def plot_risk_dashboard(
        self,
        patients: List[str],
        output_path: Optional[str] = None,
        figure_size: Tuple[int, int] = (14, 8),
    ) -> Optional[str]:
        """
        绘制多患者风险对比仪表盘

        Args:
            patients: 患者ID列表
            output_path: 输出文件路径
            figure_size: 图形尺寸

        Returns:
            保存的文件路径，或 None
        """
        if not patients:
            logger.warning("患者列表为空，无法绘制风险仪表盘")
            return None

        fig = plt.figure(figsize=figure_size)
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.25)

        # 1. 风险等级分布饼图
        ax1 = fig.add_subplot(gs[0, 0])
        risk_counts = {'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        patient_risks: Dict[str, str] = {}

        for pid in patients:
            patient_data = self._get_patient_data(pid)
            if patient_data.empty:
                patient_risks[pid] = 'low'
                continue

            alerts = self._get_patient_alerts(pid, patient_data)
            risk_level = self._compute_risk_level(alerts)
            patient_risks[pid] = risk_level
            risk_counts[risk_level] = risk_counts.get(risk_level, 0) + 1

        pie_labels = [f"{l}" for l, c in risk_counts.items() if c > 0]
        pie_values = [c for c in risk_counts.values() if c > 0]
        pie_colors = [RISK_COLORS[l] for l in ['critical', 'high', 'medium', 'low'] if risk_counts.get(l, 0) > 0]

        if pie_values:
            ax1.pie(
                pie_values, labels=pie_labels,
                colors=pie_colors, autopct='%1.0f%%',
                startangle=90, textprops={'fontsize': 10}
            )
            ax1.set_title('风险等级分布', fontsize=12, fontweight='bold')
        else:
            ax1.text(0.5, 0.5, '无数据', ha='center', va='center', fontsize=11)
            ax1.set_title('风险等级分布', fontsize=12, fontweight='bold')

        # 2. 各患者风险条形图
        ax2 = fig.add_subplot(gs[0, 1])
        risk_order = ['critical', 'high', 'medium', 'low']
        risk_numeric = {'critical': 4, 'high': 3, 'medium': 2, 'low': 1}

        patient_ids_for_plot = []
        risk_values = []
        bar_colors = []

        for pid in patients:
            risk = patient_risks.get(pid, 'low')
            patient_ids_for_plot.append(pid)
            risk_values.append(risk_numeric.get(risk, 1))
            bar_colors.append(RISK_COLORS.get(risk, '#95a5a6'))

        y_pos = range(len(patient_ids_for_plot))
        bars = ax2.barh(y_pos, risk_values, color=bar_colors, height=0.6, alpha=0.85)

        ax2.set_yticks(y_pos)
        ax2.set_yticklabels(patient_ids_for_plot, fontsize=9)
        ax2.set_xticks([1, 2, 3, 4])
        ax2.set_xticklabels(['低危', '中危', '高危', '危'], fontsize=9)
        ax2.set_xlabel('风险等级', fontsize=10)
        ax2.set_title('各患者风险对比', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3, axis='x', linestyle='--')

        # 3. 告警数量条形图
        ax3 = fig.add_subplot(gs[1, 0])
        alert_counts = []
        for pid in patients:
            patient_data = self._get_patient_data(pid)
            if patient_data.empty:
                alert_counts.append(0)
            else:
                alerts = self._get_patient_alerts(pid, patient_data)
                alert_counts.append(len(alerts))

        bars3 = ax3.bar(patients, alert_counts, color='#3498db', alpha=0.8, width=0.6)
        ax3.set_xlabel('患者ID', fontsize=10)
        ax3.set_ylabel('告警数量', fontsize=10)
        ax3.set_title('各患者告警数量统计', fontsize=12, fontweight='bold')
        ax3.grid(True, alpha=0.3, axis='y', linestyle='--')
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45, ha='right', fontsize=8)

        # 在柱子上标注数值
        for bar, count in zip(bars3, alert_counts):
            ax3.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                str(count), ha='center', va='bottom', fontsize=9
            )

        # 4. 异常检测评分热力图
        ax4 = fig.add_subplot(gs[1, 1])
        if self.anomaly_detector is not None:
            anomaly_matrix = []
            valid_patients = []

            for pid in patients:
                patient_data = self._get_patient_data(pid)
                if patient_data.empty:
                    continue

                result = self.anomaly_detector.fit_predict(patient_data)
                if 'combined_anomaly_score' in result.columns:
                    scores = result['combined_anomaly_score'].dropna().values
                    if len(scores) > 0:
                        anomaly_matrix.append(scores)
                        valid_patients.append(pid)

            if anomaly_matrix:
                # 对齐长度
                max_len = max(len(row) for row in anomaly_matrix)
                aligned_matrix = []
                for row in anomaly_matrix:
                    if len(row) < max_len:
                        row = np.concatenate([row, [np.nan] * (max_len - len(row))])
                    aligned_matrix.append(row)

                matrix = np.array(aligned_matrix)

                im = ax4.imshow(
                    matrix, aspect='auto', cmap='RdYlGn_r',
                    interpolation='nearest'
                )
                ax4.set_yticks(range(len(valid_patients)))
                ax4.set_yticklabels(valid_patients, fontsize=8)
                ax4.set_xlabel('时间点序号', fontsize=10)
                ax4.set_title('异常评分热力图', fontsize=12, fontweight='bold')

                plt.colorbar(im, ax=ax4, label='异常分数', shrink=0.8)
            else:
                ax4.text(0.5, 0.5, '无可用异常数据', ha='center', va='center', fontsize=10)
                ax4.set_title('异常评分热力图', fontsize=12, fontweight='bold')
        else:
            ax4.text(0.5, 0.5, '未配置异常检测器', ha='center', va='center', fontsize=10)
            ax4.set_title('异常评分热力图', fontsize=12, fontweight='bold')

        fig.suptitle('多患者风险仪表盘', fontsize=15, fontweight='bold', y=0.98)

        saved_path = None
        if output_path:
            saved_path = self._ensure_output_dir(output_path)
            fig.savefig(saved_path, dpi=150, bbox_inches='tight', facecolor='white')
            logger.info(f"风险仪表盘已保存至: {saved_path}")
            plt.close(fig)

        return str(saved_path) if saved_path else None

    def _compute_risk_level(self, alerts: List[Dict[str, Any]]) -> str:
        """根据告警计算风险等级"""
        if not alerts:
            return 'low'

        severity_counts: Dict[str, int] = {}
        for alert in alerts:
            sev = alert.get('severity', 'medium')
            severity_counts[sev] = severity_counts.get(sev, 0) + 1

        if severity_counts.get('critical', 0) >= 3:
            return 'critical'
        elif severity_counts.get('critical', 0) >= 1:
            return 'high'
        elif severity_counts.get('high', 0) >= 2:
            return 'high'
        elif severity_counts.get('high', 0) >= 1:
            return 'medium'
        elif severity_counts.get('medium', 0) >= 1:
            return 'medium'
        else:
            return 'low'

    def plot_single_indicator(
        self,
        patient_id: str,
        indicator: str,
        output_path: Optional[str] = None,
        figure_size: Tuple[int, int] = (12, 5),
    ) -> Optional[str]:
        """
        绘制单个指标时序图

        Args:
            patient_id: 患者ID
            indicator: 指标名称
            output_path: 输出文件路径
            figure_size: 图形尺寸

        Returns:
            保存的文件路径，或 None
        """
        patient_data = self._get_patient_data(patient_id)
        if patient_data.empty:
            logger.warning(f"患者 {patient_id} 数据为空")
            return None

        if indicator not in patient_data.columns:
            logger.warning(f"指标 {indicator} 不存在于患者数据中")
            return None

        fig, ax = plt.subplots(figsize=figure_size)

        patient_data = patient_data.sort_values('timestamp')
        times = patient_data['timestamp']
        values = patient_data[indicator]

        config = INDICATOR_CONFIG.get(indicator, {})
        color = config.get('color', '#2c3e50')
        label = config.get('label', indicator)
        ylim = config.get('ylim', None)

        ax.plot(times, values, color=color, linewidth=2, alpha=0.9, label=label)
        valid_mask = values.notna()
        if valid_mask.any():
            ax.fill_between(times, values, alpha=0.15, color=color)

        if ylim:
            ax.set_ylim(ylim)

        ax.set_xlabel('时间', fontsize=11)
        ax.set_ylabel(label, fontsize=11)
        ax.set_title(f'患者 {patient_id} - {label} 时序图', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3, linestyle='--')

        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')

        ax.legend(loc='upper right', fontsize=10)

        plt.tight_layout()

        saved_path = None
        if output_path:
            saved_path = self._ensure_output_dir(output_path)
            fig.savefig(saved_path, dpi=150, bbox_inches='tight', facecolor='white')
            logger.info(f"单指标图已保存至: {saved_path}")
            plt.close(fig)

        return str(saved_path) if saved_path else None

    def generate_all_visualizations(
        self,
        patient_id: str,
        output_dir: str,
    ) -> Dict[str, str]:
        """
        为单个患者生成所有可视化图表

        Args:
            patient_id: 患者ID
            output_dir: 输出目录

        Returns:
            图表路径字典 {'vital_signs': path, 'alert_timeline': path, ...}
        """
        results: Dict[str, str] = {}

        Path(output_dir).mkdir(parents=True, exist_ok=True)

        # 生命体征图
        vital_path = self.plot_vital_signs(
            patient_id=patient_id,
            output_path=str(Path(output_dir) / f'{patient_id}_vital_signs.png')
        )
        if vital_path:
            results['vital_signs'] = vital_path

        # 告警时间线
        alert_path = self.plot_alert_timeline(
            patient_id=patient_id,
            output_path=str(Path(output_dir) / f'{patient_id}_alert_timeline.png')
        )
        if alert_path:
            results['alert_timeline'] = alert_path

        logger.info(f"患者 {patient_id} 的可视化图表生成完成")
        return results
