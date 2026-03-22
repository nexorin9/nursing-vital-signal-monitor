"""
患者概览视图模块
为每个患者生成概览信息（住院天数、最新指标、告警次数、风险等级）
"""

import logging
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)


class PatientOverview:
    """患者概览视图生成器"""

    # 风险等级定义
    RISK_LEVELS = ['low', 'medium', 'high', 'critical']

    # 风险等级阈值配置
    RISK_THRESHOLDS: Dict[str, Dict[str, float]] = {
        'critical': {
            'alert_count': 3,          # critical 告警 >= 3
            'high_alert_count': 5,     # high 告警 >= 5
        },
        'high': {
            'alert_count': 1,          # critical 告警 >= 1
            'high_alert_count': 2,     # high 告警 >= 2
            'anomaly_rate': 0.3,       # 异常率 >= 30%
        },
        'medium': {
            'alert_count': 0,          # 有任何告警
            'anomaly_rate': 0.1,       # 异常率 >= 10%
        },
        'low': {
            'alert_count': 0,
            'anomaly_rate': 0.0,       # 无异常
        }
    }

    def __init__(
        self,
        data_loader: Optional[Any] = None,
        time_series_analyzer: Optional[Any] = None,
        alert_engine: Optional[Any] = None,
        anomaly_detector: Optional[Any] = None
    ):
        """
        初始化患者概览生成器

        Args:
            data_loader: 数据加载器（DataLoader 实例）
            time_series_analyzer: 时序分析器（TimeSeriesAnalyzer 实例）
            alert_engine: 告警引擎（AlertEngine 实例）
            anomaly_detector: 异常检测器（AnomalyDetector 实例）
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

    def get_overview(self, patient_id: str) -> Dict[str, Any]:
        """
        获取指定患者的概览信息

        Args:
            patient_id: 患者ID

        Returns:
            包含患者概览信息的字典:
            {
                'patient_id': str,
                'hospital_days': int,          # 住院天数
                'record_count': int,           # 记录条数
                'latest_vitals': {             # 最新生命体征
                    'temperature': float,
                    'pulse': float,
                    'respiration': float,
                    'bp_sys': float,
                    'bp_dia': float,
                },
                'alert_summary': {              # 告警摘要
                    'total': int,
                    'critical': int,
                    'high': int,
                    'medium': int,
                    'low': int,
                },
                'anomaly_summary': {            # 异常检测摘要
                    'total_anomalies': int,
                    'anomaly_rate': float,
                },
                'risk_level': str,             # 风险等级: low/medium/high/critical
                'risk_factors': List[str],     # 风险因素列表
            }
        """
        if self.data_loader is None:
            logger.error("未设置数据加载器")
            return {}

        # 获取患者数据
        patient_data = self.data_loader.get_patient_data(patient_id)
        if patient_data.empty:
            logger.warning(f"未找到患者 {patient_id} 的数据")
            return {'patient_id': patient_id, 'error': '患者数据不存在'}

        overview: Dict[str, Any] = {
            'patient_id': patient_id,
            'record_count': len(patient_data),
        }

        # 计算住院天数
        overview['hospital_days'] = self._compute_hospital_days(patient_data)

        # 获取最新生命体征
        overview['latest_vitals'] = self._get_latest_vitals(patient_data)

        # 获取告警摘要
        alert_summary = self._get_alert_summary(patient_id, patient_data)
        overview['alert_summary'] = alert_summary

        # 获取异常检测摘要
        anomaly_summary = self._get_anomaly_summary(patient_id, patient_data)
        overview['anomaly_summary'] = anomaly_summary

        # 计算风险等级
        risk_level, risk_factors = self.get_risk_level(
            alert_summary=alert_summary,
            anomaly_summary=anomaly_summary
        )
        overview['risk_level'] = risk_level
        overview['risk_factors'] = risk_factors

        logger.info(f"患者 {patient_id} 概览生成完成: 风险等级={risk_level}")
        return overview

    def _compute_hospital_days(self, patient_data: pd.DataFrame) -> int:
        """计算住院天数"""
        if 'timestamp' not in patient_data.columns or len(patient_data) == 0:
            return 0

        timestamps = patient_data['timestamp'].dropna()
        if len(timestamps) < 2:
            return 1

        time_diff = (timestamps.max() - timestamps.min()).total_seconds() / 86400
        return max(1, int(time_diff) + 1)

    def _get_latest_vitals(self, patient_data: pd.DataFrame) -> Dict[str, Any]:
        """获取最新生命体征"""
        if len(patient_data) == 0:
            return {}

        latest = patient_data.sort_values('timestamp').iloc[-1]

        vitals = {}
        vital_indicators = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']

        for indicator in vital_indicators:
            if indicator in latest and pd.notna(latest[indicator]):
                vitals[indicator] = round(float(latest[indicator]), 2)

        return vitals

    def _get_alert_summary(
        self,
        patient_id: str,
        patient_data: pd.DataFrame
    ) -> Dict[str, int]:
        """获取患者告警摘要"""
        summary = {
            'total': 0,
            'critical': 0,
            'high': 0,
            'medium': 0,
            'low': 0,
        }

        if self.alert_engine is None:
            logger.warning("未设置告警引擎，无法获取告警摘要")
            return summary

        # 评估告警
        alerts = self.alert_engine.evaluate(patient_data)

        # 按患者筛选（虽然 evaluate 已经按患者数据评估，但需要确认）
        patient_alerts = [a for a in alerts if self._is_alert_for_patient(a, patient_data)]

        summary['total'] = len(patient_alerts)

        for alert in patient_alerts:
            severity = alert.get('severity', 'medium').lower()
            if severity in summary:
                summary[severity] += 1

        return summary

    def _is_alert_for_patient(self, alert: Dict[str, Any], patient_data: pd.DataFrame) -> bool:
        """判断告警是否属于该患者"""
        # AlertEngine.evaluate() 已经按患者数据评估，所以如果传入了患者数据，
        # 那么所有告警都属于该患者
        return True

    def _get_anomaly_summary(
        self,
        patient_id: str,
        patient_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """获取患者异常检测摘要"""
        summary: Dict[str, Any] = {
            'total_anomalies': 0,
            'anomaly_rate': 0.0,
            'by_indicator': dict(),
        }

        if self.anomaly_detector is None:
            logger.warning("未设置异常检测器，无法获取异常摘要")
            return summary

        # 进行异常检测
        result_df = self.anomaly_detector.fit_predict(patient_data)

        if 'is_combined_anomaly' not in result_df.columns:
            return summary

        # 统计异常
        total_records = len(result_df)
        anomaly_records = result_df['is_combined_anomaly'].sum()

        summary['total_anomalies'] = int(anomaly_records)
        summary['anomaly_rate'] = round(anomaly_records / total_records, 4) if total_records > 0 else 0.0

        # 各指标异常统计
        for indicator in ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']:
            zscore_col = f'is_anomaly_zscore_{indicator}'
            if zscore_col in result_df.columns:
                count = int(result_df[zscore_col].sum())
                if count > 0:
                    summary['by_indicator'][indicator] = count

        return summary

    def get_risk_level(
        self,
        alert_summary: Optional[Dict[str, int]] = None,
        anomaly_summary: Optional[Dict[str, Any]] = None
    ) -> Tuple[str, List[str]]:
        """
        综合告警次数和异常检测结果计算风险等级

        Args:
            alert_summary: 告警摘要字典
            anomaly_summary: 异常检测摘要字典

        Returns:
            (risk_level, risk_factors): 风险等级和风险因素列表
        """
        risk_level = 'low'
        risk_factors: List[str] = []

        if alert_summary is None:
            alert_summary = {'total': 0, 'critical': 0, 'high': 0, 'medium': 0, 'low': 0}

        if anomaly_summary is None:
            anomaly_summary = {'total_anomalies': 0, 'anomaly_rate': 0.0}

        critical_count = alert_summary.get('critical', 0)
        high_count = alert_summary.get('high', 0)
        total_alerts = alert_summary.get('total', 0)
        anomaly_rate = anomaly_summary.get('anomaly_rate', 0.0)
        total_anomalies = anomaly_summary.get('total_anomalies', 0)

        # 判断风险等级（按优先级从高到低）
        # Critical 级别
        if critical_count >= self.RISK_THRESHOLDS['critical']['alert_count']:
            risk_level = 'critical'
            risk_factors.append(f'严重告警 {critical_count} 次')
        elif high_count >= self.RISK_THRESHOLDS['critical']['high_alert_count']:
            risk_level = 'critical'
            risk_factors.append(f'高危告警 {high_count} 次')

        # High 级别
        if risk_level == 'low':
            if critical_count >= 1:
                risk_level = 'high'
                risk_factors.append(f'严重告警 {critical_count} 次')
            elif high_count >= self.RISK_THRESHOLDS['high']['high_alert_count']:
                risk_level = 'high'
                risk_factors.append(f'高危告警 {high_count} 次')
            elif anomaly_rate >= self.RISK_THRESHOLDS['high']['anomaly_rate']:
                risk_level = 'high'
                risk_factors.append(f'异常率偏高 ({anomaly_rate:.1%})')

        # Medium 级别
        if risk_level == 'low':
            if total_alerts >= 1:
                risk_level = 'medium'
                if critical_count > 0:
                    risk_factors.append(f'严重告警 {critical_count} 次')
                elif high_count > 0:
                    risk_factors.append(f'高危告警 {high_count} 次')
                elif alert_summary.get('medium', 0) > 0:
                    risk_factors.append(f'中危告警 {alert_summary.get("medium", 0)} 次')
                else:
                    risk_factors.append(f'低危告警 {alert_summary.get("low", 0)} 次')
            elif anomaly_rate >= self.RISK_THRESHOLDS['medium']['anomaly_rate']:
                risk_level = 'medium'
                risk_factors.append(f'存在异常 ({total_anomalies} 次)')

        # Low 级别
        if risk_level == 'low':
            risk_factors.append('生命体征平稳')

        return risk_level, risk_factors

    def render_overview_table(
        self,
        overviews: Optional[List[Dict[str, Any]]] = None,
        patient_ids: Optional[List[str]] = None
    ) -> str:
        """
        渲染患者概览表格（文本格式）

        Args:
            overviews: 概览字典列表（若为 None，则使用 patient_ids 重新生成）
            patient_ids: 患者ID列表（当 overviews 为 None 时使用）

        Returns:
            格式化的概览表格字符串
        """
        if overviews is None:
            if patient_ids is None or self.data_loader is None:
                return "错误: 缺少 overviews 或 patient_ids 参数"

            overviews = []
            for pid in patient_ids:
                overview = self.get_overview(pid)
                if 'error' not in overview:
                    overviews.append(overview)

        if not overviews:
            return "无可用患者数据"

        # 表头
        lines = []
        lines.append("=" * 100)
        lines.append("患者概览一览表".center(90))
        lines.append("=" * 100)
        lines.append(f"{'患者ID':<10} {'住院天数':<8} {'最新体征':<40} {'告警(危/高/中/低)':<20} {'风险等级':<10}")
        lines.append("-" * 100)

        # 指标名称映射
        indicator_labels = {
            'temperature': '体温',
            'pulse': '脉搏',
            'respiration': '呼吸',
            'bp_sys': '收缩压',
            'bp_dia': '舒张压',
        }

        # 数据行
        for overview in overviews:
            pid = overview.get('patient_id', 'N/A')
            days = overview.get('hospital_days', 0)
            alerts = overview.get('alert_summary', {})
            risk = overview.get('risk_level', 'unknown')

            # 最新体征
            vitals = overview.get('latest_vitals', {})
            if vitals:
                vital_strs = []
                for ind, label in indicator_labels.items():
                    if ind in vitals:
                        if ind == 'temperature':
                            vital_strs.append(f"{label}:{vitals[ind]}°C")
                        elif ind.startswith('bp_'):
                            vital_strs.append(f"{label}:{vitals[ind]}")
                        else:
                            vital_strs.append(f"{label}:{vitals[ind]}")
                vitals_str = ", ".join(vital_strs[:4])  # 限制长度
            else:
                vitals_str = "N/A"

            # 告警摘要
            alert_str = f"{alerts.get('critical', 0)}/{alerts.get('high', 0)}/{alerts.get('medium', 0)}/{alerts.get('low', 0)}"

            # 风险等级标签
            risk_labels = {'low': '低危', 'medium': '中危', 'high': '高危', 'critical': '危'}
            risk_label = risk_labels.get(risk, risk)

            lines.append(f"{pid:<10} {days:<8} {vitals_str:<40} {alert_str:<20} {risk_label:<10}")

        lines.append("=" * 100)
        lines.append(f"共 {len(overviews)} 名患者")

        return "\n".join(lines)

    def get_risk_level_color(self, risk_level: str) -> str:
        """
        获取风险等级对应的颜色代码（用于终端输出）

        Args:
            risk_level: 风险等级

        Returns:
            颜色代码字符串
        """
        colors = {
            'low': '\033[92m',      # 绿色
            'medium': '\033[93m',   # 黄色
            'high': '\033[91m',     # 红色
            'critical': '\033[95m', # 洋红
        }
        reset = '\033[0m'
        return colors.get(risk_level, '') + risk_level + reset

    def get_all_patients_overview(self) -> List[Dict[str, Any]]:
        """
        获取所有患者的概览信息

        Returns:
            所有患者的概览信息列表
        """
        if self.data_loader is None:
            logger.error("未设置数据加载器")
            return []

        patient_ids = self.data_loader.get_patients()
        overviews = []

        for pid in patient_ids:
            overview = self.get_overview(pid)
            if 'error' not in overview:
                overviews.append(overview)

        return overviews

    def get_patients_by_risk(self, risk_level: str) -> List[str]:
        """
        获取指定风险等级的患者ID列表

        Args:
            risk_level: 风险等级 (low/medium/high/critical)

        Returns:
            该风险等级的患者ID列表
        """
        overviews = self.get_all_patients_overview()
        return [
            o['patient_id'] for o in overviews
            if o.get('risk_level') == risk_level
        ]

    def get_summary_stats(self) -> Dict[str, Any]:
        """
        获取所有患者的汇总统计

        Returns:
            汇总统计字典
        """
        overviews = self.get_all_patients_overview()

        if not overviews:
            return {
                'total_patients': 0,
                'by_risk_level': {},
                'total_alerts': 0,
                'total_anomalies': 0,
            }

        stats: Dict[str, Any] = {
            'total_patients': len(overviews),
            'by_risk_level': {'critical': 0, 'high': 0, 'medium': 0, 'low': 0},
            'total_alerts': 0,
            'total_anomalies': 0,
            'average_alert_per_patient': 0.0,
            'average_anomaly_rate': 0.0,
        }

        total_alerts = 0
        total_anomalies = 0

        for overview in overviews:
            risk: str = overview.get('risk_level', 'low')
            if risk in stats['by_risk_level']:
                stats['by_risk_level'][risk] += 1

            alerts = overview.get('alert_summary', {})
            total_alerts += alerts.get('total', 0)

            anomaly = overview.get('anomaly_summary', {})
            total_anomalies += anomaly.get('total_anomalies', 0)

        stats['total_alerts'] = total_alerts
        stats['total_anomalies'] = total_anomalies
        stats['average_alert_per_patient'] = round(total_alerts / len(overviews), 2) if overviews else 0.0

        anomaly_rates = [o.get('anomaly_summary', {}).get('anomaly_rate', 0.0) for o in overviews]
        stats['average_anomaly_rate'] = round(sum(anomaly_rates) / len(anomaly_rates), 4) if anomaly_rates else 0.0

        return stats


def create_patient_overview(
    data_loader: Any,
    time_series_analyzer: Any,
    alert_engine: Any,
    anomaly_detector: Any
) -> PatientOverview:
    """
    创建患者概览生成器的便捷函数

    Args:
        data_loader: 数据加载器
        time_series_analyzer: 时序分析器
        alert_engine: 告警引擎
        anomaly_detector: 异常检测器

    Returns:
        PatientOverview 实例
    """
    return PatientOverview(
        data_loader=data_loader,
        time_series_analyzer=time_series_analyzer,
        alert_engine=alert_engine,
        anomaly_detector=anomaly_detector
    )