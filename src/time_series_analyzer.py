"""
护理记录时序分析器
将护理记录按患者ID组织为时序，支持滑动窗口统计（每小时/每班次）
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta
import logging
from scipy import stats

logger = logging.getLogger(__name__)


class TimeSeriesAnalyzer:
    """生命体征时序分析器"""

    # 班次定义（小时）
    SHIFT_DEFINITIONS = {
        'day': {'start': 8, 'end': 20},   # 白班: 8:00-20:00
        'night': {'start': 20, 'end': 8},  # 夜班: 20:00-次日8:00
    }

    # 生命体征指标列表
    VITAL_SIGNS = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']

    def __init__(self, data: Optional[pd.DataFrame] = None):
        """
        初始化时序分析器

        Args:
            data: 护理记录 DataFrame，应包含 patient_id, timestamp 及生命体征列
        """
        self.data: Optional[pd.DataFrame] = data
        self.time_series_data: Dict[str, pd.DataFrame] = {}
        if data is not None:
            self._build_time_series()

    def set_data(self, data: pd.DataFrame) -> None:
        """设置数据并构建时序"""
        self.data = data
        self._build_time_series()

    def _build_time_series(self) -> None:
        """按 patient_id 构建时序数据"""
        if self.data is None:
            logger.warning("数据为空，无法构建时序")
            return

        if 'patient_id' not in self.data.columns or 'timestamp' not in self.data.columns:
            logger.error("数据中缺少 patient_id 或 timestamp 列")
            return

        # 确保 timestamp 是 datetime 类型
        df = self.data.copy()
        if not pd.api.types.is_datetime64_any_dtype(df['timestamp']):
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        # 按 patient_id 和 timestamp 排序
        df = df.sort_values(['patient_id', 'timestamp'])
        df = df.reset_index(drop=True)

        # 按患者分组构建时序字典
        self.time_series_data = {}
        for patient_id, group in df.groupby('patient_id'):
            patient_df = group.sort_values('timestamp').reset_index(drop=True)
            self.time_series_data[str(patient_id)] = patient_df

        logger.info(f"已为 {len(self.time_series_data)} 个患者构建时序数据")

    def get_patient_time_series(self, patient_id: str) -> pd.DataFrame:
        """
        获取指定患者的时序数据

        Args:
            patient_id: 患者ID

        Returns:
            该患者的时序 DataFrame，按 timestamp 排序
        """
        if patient_id not in self.time_series_data:
            logger.warning(f"未找到患者 {patient_id} 的时序数据")
            return pd.DataFrame()
        return self.time_series_data[patient_id].copy()

    def compute_hourly_stats(self, patient_id: str) -> pd.DataFrame:
        """
        计算每小时统计量

        Args:
            patient_id: 患者ID

        Returns:
            包含每小时统计量的 DataFrame
            - hour: 小时 (0-23)
            - temperature/pulse/respiration/bp_sys/bp_dia: 该小时的平均值
            - record_count: 该小时的记录数
        """
        patient_data = self.get_patient_time_series(patient_id)
        if patient_data.empty:
            return pd.DataFrame()

        df = patient_data.copy()
        df['hour'] = df['timestamp'].dt.hour

        # 按小时分组计算统计量
        hourly_stats = df.groupby('hour').agg({
            'temperature': 'mean',
            'pulse': 'mean',
            'respiration': 'mean',
            'bp_sys': 'mean',
            'bp_dia': 'mean',
            'patient_id': 'count'  # 记录数
        }).rename(columns={'patient_id': 'record_count'})

        # 补充缺失的小时（返回完整24小时）
        all_hours = pd.DataFrame({'hour': range(24)})
        hourly_stats = all_hours.merge(hourly_stats, left_on='hour', right_index=True, how='left')

        logger.debug(f"患者 {patient_id} 每小时统计计算完成")
        return hourly_stats

    def compute_shift_stats(self, patient_id: str) -> Dict[str, Dict[str, float]]:
        """
        计算每班次统计量（白班/夜班）

        Args:
            patient_id: 患者ID

        Returns:
            班次统计数据字典:
            {
                'day': {'temperature': val, 'pulse': val, ...},
                'night': {'temperature': val, 'pulse': val, ...}
            }
        """
        patient_data = self.get_patient_time_series(patient_id)
        if patient_data.empty:
            return {'day': {}, 'night': {}}

        df = patient_data.copy()
        df['hour'] = df['timestamp'].dt.hour

        shift_stats: Dict[str, Dict[str, float]] = {}

        # 白班: 8:00-20:00
        day_data = df[(df['hour'] >= 8) & (df['hour'] < 20)]
        shift_stats['day'] = self._compute_mean_stats(day_data)

        # 夜班: 20:00-次日8:00
        night_data = df[(df['hour'] >= 20) | (df['hour'] < 8)]
        shift_stats['night'] = self._compute_mean_stats(night_data)

        logger.debug(f"患者 {patient_id} 班次统计计算完成: 白班{len(day_data)}条, 夜班{len(night_data)}条")
        return shift_stats

    def _compute_mean_stats(self, df: pd.DataFrame) -> Dict[str, float]:
        """计算指定数据的平均值统计"""
        stats_dict: Dict[str, float] = {}
        for col in self.VITAL_SIGNS:
            if col in df.columns:
                mean_val = df[col].mean()
                if pd.notna(mean_val):
                    stats_dict[col] = round(mean_val, 2)
                else:
                    stats_dict[col] = np.nan
        return stats_dict

    def trend_slope(self, patient_id: str, indicator: str) -> Tuple[float, float, float]:
        """
        计算指定指标的趋势斜率（使用线性回归）

        Args:
            patient_id: 患者ID
            indicator: 指标名称 (temperature/pulse/respiration/bp_sys/bp_dia)

        Returns:
            (slope, intercept, r_value):
            - slope: 斜率（单位: 指标值/小时）
            - intercept: 截距
            - r_value: 相关系数
        """
        patient_data = self.get_patient_time_series(patient_id)
        if patient_data.empty:
            logger.warning(f"患者 {patient_id} 数据为空，无法计算趋势")
            return (0.0, 0.0, 0.0)

        if indicator not in patient_data.columns:
            logger.error(f"指标 {indicator} 不存在于数据中")
            return (0.0, 0.0, 0.0)

        df = patient_data.copy()
        # 移除缺失值
        df = df.dropna(subset=[indicator, 'timestamp'])
        if len(df) < 2:
            logger.warning(f"患者 {patient_id} 的 {indicator} 数据点不足，无法计算趋势")
            return (0.0, 0.0, 0.0)

        # 将时间转换为小时数值
        df['hours'] = (df['timestamp'] - df['timestamp'].min()).dt.total_seconds() / 3600

        # 线性回归
        x = df['hours'].values
        y = df[indicator].values

        slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)

        logger.debug(
            f"患者 {patient_id} 的 {indicator} 趋势: slope={slope:.4f}, "
            f"intercept={intercept:.2f}, r={r_value:.3f}"
        )
        return (round(slope, 6), round(intercept, 4), round(r_value, 4))

    def get_all_trends(self, patient_id: str) -> Dict[str, Dict[str, float]]:
        """
        获取患者所有指标的趋势信息

        Args:
            patient_id: 患者ID

        Returns:
            包含各指标趋势的字典
        """
        trends: Dict[str, Dict[str, float]] = {}
        for indicator in self.VITAL_SIGNS:
            slope, intercept, r_value = self.trend_slope(patient_id, indicator)
            trends[indicator] = {
                'slope': slope,
                'intercept': intercept,
                'r_value': r_value,
            }
        return trends

    def correlation_matrix(self, patient_id: str) -> pd.DataFrame:
        """
        计算患者生命体征指标间的相关性矩阵

        Args:
            patient_id: 患者ID

        Returns:
            相关性矩阵 DataFrame
        """
        patient_data = self.get_patient_time_series(patient_id)
        if patient_data.empty:
            return pd.DataFrame()

        # 选择生命体征列
        cols = [c for c in self.VITAL_SIGNS if c in patient_data.columns]
        vital_data = patient_data[cols].dropna()

        if len(vital_data) < 2:
            logger.warning(f"患者 {patient_id} 数据点不足，无法计算相关性")
            return pd.DataFrame()

        # 计算相关系数矩阵
        corr_matrix = vital_data.corr()

        logger.debug(f"患者 {patient_id} 相关性矩阵计算完成")
        return corr_matrix

    def get_time_range(self, patient_id: str) -> Tuple[Optional[datetime], Optional[datetime]]:
        """
        获取患者数据的起止时间

        Args:
            patient_id: 患者ID

        Returns:
            (start_time, end_time)
        """
        patient_data = self.get_patient_time_series(patient_id)
        if patient_data.empty:
            return (None, None)

        start_time = patient_data['timestamp'].min()
        end_time = patient_data['timestamp'].max()
        return (start_time, end_time)

    def get_record_count(self, patient_id: str) -> int:
        """获取患者记录数"""
        patient_data = self.get_patient_time_series(patient_id)
        return len(patient_data)

    def get_summary(self, patient_id: str) -> Dict[str, Any]:
        """
        获取患者时序分析摘要

        Args:
            patient_id: 患者ID

        Returns:
            包含分析摘要的字典
        """
        patient_data = self.get_patient_time_series(patient_id)
        if patient_data.empty:
            return {}

        start_time, end_time = self.get_time_range(patient_id)
        trends = self.get_all_trends(patient_id)
        corr = self.correlation_matrix(patient_id)

        summary: Dict[str, Any] = {
            'patient_id': patient_id,
            'record_count': len(patient_data),
            'start_time': start_time,
            'end_time': end_time,
            'duration_hours': None,
            'trends': trends,
        }

        if start_time and end_time:
            summary['duration_hours'] = round(
                (end_time - start_time).total_seconds() / 3600, 1
            )

        # 各指标统计
        stats_dict: Dict[str, Dict[str, Optional[float]]] = {}
        for col in self.VITAL_SIGNS:
            if col in patient_data.columns:
                stats_dict[col] = {
                    'min': round(float(patient_data[col].min()), 2) if pd.notna(patient_data[col].min()) else None,
                    'max': round(float(patient_data[col].max()), 2) if pd.notna(patient_data[col].max()) else None,
                    'mean': round(float(patient_data[col].mean()), 2) if pd.notna(patient_data[col].mean()) else None,
                    'std': round(float(patient_data[col].std()), 2) if pd.notna(patient_data[col].std()) else None,
                }
        summary['vital_stats'] = stats_dict

        return summary
