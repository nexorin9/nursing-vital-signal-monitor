"""
单元测试: 生命体征时序分析器
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.time_series_analyzer import TimeSeriesAnalyzer


@pytest.fixture
def sample_data():
    """创建示例护理记录数据"""
    records = []
    base_time = datetime(2026, 3, 16, 6, 0, 0)

    for i in range(48):  # 48条记录，跨越2天
        t = base_time + timedelta(hours=i)
        records.append({
            'patient_id': 'P001',
            'timestamp': t,
            'temperature': 36.5 + np.sin(i / 6) * 0.5,  # 模拟体温周期性波动
            'pulse': 70 + int(np.sin(i / 4) * 10),
            'respiration': 18 + int(np.cos(i / 8) * 2),
            'bp_sys': 120 + int(np.sin(i / 6) * 15),
            'bp_dia': 80 + int(np.cos(i / 6) * 8),
            'in_amount': 2000 + i * 10,
            'out_amount': 1800 + i * 8,
        })

    return pd.DataFrame(records)


@pytest.fixture
def multi_patient_data():
    """创建多患者数据"""
    records = []
    base_time = datetime(2026, 3, 16, 6, 0, 0)

    for patient_id in ['P001', 'P002']:
        for i in range(24):
            t = base_time + timedelta(hours=i)
            records.append({
                'patient_id': patient_id,
                'timestamp': t,
                'temperature': 36.5 + (0.1 if patient_id == 'P002' else 0),
                'pulse': 72 + (5 if patient_id == 'P002' else 0),
                'respiration': 18,
                'bp_sys': 120 + (10 if patient_id == 'P002' else 0),
                'bp_dia': 80,
            })

    return pd.DataFrame(records)


class TestTimeSeriesAnalyzer:
    """测试 TimeSeriesAnalyzer 类"""

    def test_init_with_data(self, sample_data):
        """测试使用数据初始化"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        assert analyzer.data is not None
        assert len(analyzer.time_series_data) == 1
        assert 'P001' in analyzer.time_series_data

    def test_init_without_data(self):
        """测试无数据初始化"""
        analyzer = TimeSeriesAnalyzer()
        assert analyzer.data is None
        assert len(analyzer.time_series_data) == 0

    def test_set_data(self, sample_data):
        """测试设置数据"""
        analyzer = TimeSeriesAnalyzer()
        analyzer.set_data(sample_data)
        assert analyzer.data is not None
        assert 'P001' in analyzer.time_series_data

    def test_get_patient_time_series(self, sample_data):
        """测试获取患者时序数据"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        ts = analyzer.get_patient_time_series('P001')
        assert len(ts) == 48
        assert ts['timestamp'].is_monotonic_increasing

    def test_get_patient_time_series_not_found(self, sample_data):
        """测试获取不存在的患者数据"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        ts = analyzer.get_patient_time_series('P999')
        assert ts.empty

    def test_compute_hourly_stats(self, sample_data):
        """测试每小时统计"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        stats = analyzer.compute_hourly_stats('P001')
        assert len(stats) == 24
        assert 'hour' in stats.columns
        assert 'temperature' in stats.columns
        assert 'pulse' in stats.columns
        assert 'record_count' in stats.columns

    def test_compute_hourly_stats_empty(self):
        """测试空数据的每小时统计"""
        analyzer = TimeSeriesAnalyzer(pd.DataFrame())
        stats = analyzer.compute_hourly_stats('P001')
        assert stats.empty

    def test_compute_shift_stats(self, sample_data):
        """测试班次统计"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        shift_stats = analyzer.compute_shift_stats('P001')
        assert 'day' in shift_stats
        assert 'night' in shift_stats
        assert 'temperature' in shift_stats['day']
        assert 'pulse' in shift_stats['day']

    def test_compute_shift_stats_empty(self):
        """测试空数据的班次统计"""
        analyzer = TimeSeriesAnalyzer(pd.DataFrame())
        shift_stats = analyzer.compute_shift_stats('P001')
        assert shift_stats['day'] == {}
        assert shift_stats['night'] == {}

    def test_trend_slope(self, sample_data):
        """测试趋势斜率计算"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        slope, intercept, r_value = analyzer.trend_slope('P001', 'temperature')
        # 斜率应该接近0（因为体温是周期性波动）
        assert isinstance(slope, float)
        assert isinstance(intercept, float)
        assert isinstance(r_value, float)
        # r_value 可能是很小的值，因为数据是周期性的

    def test_trend_slope_with_upward_trend(self):
        """测试上升趋势"""
        records = []
        base_time = datetime(2026, 3, 16, 6, 0, 0)
        for i in range(24):
            t = base_time + timedelta(hours=i)
            records.append({
                'patient_id': 'P001',
                'timestamp': t,
                'temperature': 36.5 + i * 0.05,  # 持续上升
                'pulse': 70,
                'respiration': 18,
                'bp_sys': 120,
                'bp_dia': 80,
            })
        df = pd.DataFrame(records)

        analyzer = TimeSeriesAnalyzer(df)
        slope, intercept, r_value = analyzer.trend_slope('P001', 'temperature')
        assert slope > 0  # 斜率应为正
        assert r_value > 0.5  # 应该有正相关

    def test_trend_slope_invalid_indicator(self, sample_data):
        """测试无效指标"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        slope, intercept, r_value = analyzer.trend_slope('P001', 'invalid_column')
        assert slope == 0.0
        assert intercept == 0.0
        assert r_value == 0.0

    def test_trend_slope_insufficient_data(self):
        """测试数据点不足"""
        records = [{
            'patient_id': 'P001',
            'timestamp': datetime(2026, 3, 16, 6, 0, 0),
            'temperature': 36.5,
            'pulse': 70,
            'respiration': 18,
            'bp_sys': 120,
            'bp_dia': 80,
        }]
        df = pd.DataFrame(records)

        analyzer = TimeSeriesAnalyzer(df)
        slope, intercept, r_value = analyzer.trend_slope('P001', 'temperature')
        assert slope == 0.0

    def test_get_all_trends(self, sample_data):
        """测试获取所有指标趋势"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        trends = analyzer.get_all_trends('P001')
        assert 'temperature' in trends
        assert 'pulse' in trends
        assert 'respiration' in trends
        assert 'bp_sys' in trends
        assert 'bp_dia' in trends
        for indicator, trend_data in trends.items():
            assert 'slope' in trend_data
            assert 'intercept' in trend_data
            assert 'r_value' in trend_data

    def test_correlation_matrix(self, sample_data):
        """测试相关性矩阵"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        corr = analyzer.correlation_matrix('P001')
        assert not corr.empty
        assert 'temperature' in corr.columns
        assert 'pulse' in corr.columns
        # 对角线应为1
        assert corr.loc['temperature', 'temperature'] == 1.0

    def test_correlation_matrix_empty(self):
        """测试空数据的相关性矩阵"""
        analyzer = TimeSeriesAnalyzer(pd.DataFrame())
        corr = analyzer.correlation_matrix('P001')
        assert corr.empty

    def test_get_time_range(self, sample_data):
        """测试获取时间范围"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        start, end = analyzer.get_time_range('P001')
        assert start is not None
        assert end is not None
        assert end > start

    def test_get_record_count(self, sample_data):
        """测试获取记录数"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        count = analyzer.get_record_count('P001')
        assert count == 48

    def test_get_summary(self, sample_data):
        """测试获取摘要"""
        analyzer = TimeSeriesAnalyzer(sample_data)
        summary = analyzer.get_summary('P001')
        assert summary['patient_id'] == 'P001'
        assert summary['record_count'] == 48
        assert 'start_time' in summary
        assert 'end_time' in summary
        assert 'duration_hours' in summary
        assert 'trends' in summary
        assert 'vital_stats' in summary
        assert 'temperature' in summary['vital_stats']

    def test_multi_patient_data(self, multi_patient_data):
        """测试多患者数据"""
        analyzer = TimeSeriesAnalyzer(multi_patient_data)
        assert len(analyzer.time_series_data) == 2
        assert 'P001' in analyzer.time_series_data
        assert 'P002' in analyzer.time_series_data

        # 分别计算统计
        ts1 = analyzer.get_patient_time_series('P001')
        ts2 = analyzer.get_patient_time_series('P002')
        assert len(ts1) == 24
        assert len(ts2) == 24

    def test_timestamp_sorting(self, multi_patient_data):
        """测试时间戳排序"""
        analyzer = TimeSeriesAnalyzer(multi_patient_data)
        ts = analyzer.get_patient_time_series('P001')
        assert ts['timestamp'].is_monotonic_increasing


class TestShiftDefinitions:
    """测试班次定义"""

    def test_day_shift(self):
        """测试白班定义 (8:00-20:00)"""
        records = []
        base_time = datetime(2026, 3, 16, 10, 0, 0)  # 10:00 白班时间
        for i in range(5):
            t = base_time + timedelta(hours=i)
            records.append({
                'patient_id': 'P001',
                'timestamp': t,
                'temperature': 36.5,
                'pulse': 70,
                'respiration': 18,
                'bp_sys': 120,
                'bp_dia': 80,
            })
        df = pd.DataFrame(records)

        analyzer = TimeSeriesAnalyzer(df)
        shift_stats = analyzer.compute_shift_stats('P001')
        assert 'day' in shift_stats
        assert 'temperature' in shift_stats['day']

    def test_night_shift(self):
        """测试夜班定义 (20:00-次日8:00)"""
        records = []
        base_time = datetime(2026, 3, 16, 22, 0, 0)  # 22:00 夜班时间
        for i in range(5):
            t = base_time + timedelta(hours=i)
            records.append({
                'patient_id': 'P001',
                'timestamp': t,
                'temperature': 36.5,
                'pulse': 70,
                'respiration': 18,
                'bp_sys': 120,
                'bp_dia': 80,
            })
        df = pd.DataFrame(records)

        analyzer = TimeSeriesAnalyzer(df)
        shift_stats = analyzer.compute_shift_stats('P001')
        assert 'night' in shift_stats
        assert 'temperature' in shift_stats['night']
