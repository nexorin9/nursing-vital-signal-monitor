"""
可视化模块单元测试
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
import tempfile
import os

# 导入被测模块
import sys
sys.path.insert(0, str(Path(__file__).parent.parent / 'src'))

from visualizer import Visualizer, INDICATOR_CONFIG, RISK_COLORS, SEVERITY_COLORS


class TestVisualizer:
    """Visualizer 单元测试"""

    @pytest.fixture
    def sample_patient_data(self):
        """创建示例患者数据"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        records = []

        for i in range(48):  # 48 小时数据，每小时一条
            ts = base_time + timedelta(hours=i)
            records.append({
                'patient_id': 'P001',
                'timestamp': ts,
                'temperature': 36.5 + 0.3 * np.sin(i / 6) + np.random.normal(0, 0.1),
                'pulse': 75 + 10 * np.sin(i / 8) + np.random.normal(0, 5),
                'respiration': 18 + 2 * np.sin(i / 12) + np.random.normal(0, 1),
                'bp_sys': 120 + 10 * np.sin(i / 10) + np.random.normal(0, 5),
                'bp_dia': 80 + 5 * np.sin(i / 10) + np.random.normal(0, 3),
                'in_amount': 100 + np.random.normal(0, 20),
                'out_amount': 80 + np.random.normal(0, 15),
                'in_out_balance': 20 + np.random.normal(0, 10),
            })

        return pd.DataFrame(records)

    @pytest.fixture
    def sample_multi_patient_data(self):
        """创建多患者数据"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        records = []

        for pid in ['P001', 'P002', 'P003']:
            for i in range(24):
                ts = base_time + timedelta(hours=i)
                records.append({
                    'patient_id': pid,
                    'timestamp': ts,
                    'temperature': 36.5 + np.random.normal(0, 0.3),
                    'pulse': 75 + np.random.normal(0, 10),
                    'respiration': 18 + np.random.normal(0, 2),
                    'bp_sys': 120 + np.random.normal(0, 10),
                    'bp_dia': 80 + np.random.normal(0, 5),
                })

        return pd.DataFrame(records)

    @pytest.fixture
    def mock_data_loader(self, sample_patient_data):
        """创建 Mock 数据加载器"""
        class MockDataLoader:
            def __init__(self, data):
                self.data = data

            def get_patient_data(self, patient_id):
                return self.data[self.data['patient_id'] == patient_id].copy()

            def get_patients(self):
                return self.data['patient_id'].unique().tolist()

        return MockDataLoader(sample_patient_data)

    @pytest.fixture
    def mock_time_series_analyzer(self, sample_patient_data):
        """创建 Mock 时序分析器"""
        class MockTimeSeriesAnalyzer:
            def __init__(self, data):
                self.data = data
                self.time_series_data = {}
                for pid, grp in data.groupby('patient_id'):
                    self.time_series_data[pid] = grp.sort_values('timestamp')

            def get_patient_time_series(self, patient_id):
                return self.time_series_data.get(patient_id, pd.DataFrame()).copy()

        return MockTimeSeriesAnalyzer(sample_patient_data)

    @pytest.fixture
    def mock_alert_engine(self):
        """创建 Mock 告警引擎"""
        class MockAlertEngine:
            def __init__(self):
                self.alerts = [
                    {
                        'rule_id': 'rule_1',
                        'rule_name': '体温过高',
                        'severity': 'high',
                        'triggered_at': datetime(2024, 1, 1, 14, 0, 0),
                        'details': {'indicator': 'temperature', 'value': 38.6}
                    },
                    {
                        'rule_id': 'rule_2',
                        'rule_name': '脉搏过速',
                        'severity': 'medium',
                        'triggered_at': datetime(2024, 1, 1, 18, 0, 0),
                        'details': {'indicator': 'pulse', 'value': 125}
                    },
                ]

            def evaluate(self, patient_data):
                return self.alerts

        return MockAlertEngine()

    @pytest.fixture
    def mock_anomaly_detector(self):
        """创建 Mock 异常检测器"""
        class MockAnomalyDetector:
            def fit_predict(self, patient_data):
                df = patient_data.copy()
                for col in ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']:
                    if col in df.columns:
                        df[f'is_anomaly_zscore_{col}'] = False
                        df.loc[df.sample(frac=0.1).index, f'is_anomaly_zscore_{col}'] = True
                df['combined_anomaly_score'] = np.random.uniform(-1, 0, len(df))
                return df

        return MockAnomalyDetector()

    @pytest.fixture
    def visualizer(self, mock_data_loader, mock_time_series_analyzer, mock_alert_engine, mock_anomaly_detector):
        """创建 Visualizer 实例"""
        return Visualizer(
            data_loader=mock_data_loader,
            time_series_analyzer=mock_time_series_analyzer,
            alert_engine=mock_alert_engine,
            anomaly_detector=mock_anomaly_detector,
        )

    @pytest.fixture
    def temp_output_dir(self):
        """创建临时输出目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield tmpdir

    def test_visualizer_init(self):
        """测试 Visualizer 初始化"""
        v = Visualizer()
        assert v.data_loader is None
        assert v.time_series_analyzer is None
        assert v.alert_engine is None
        assert v.anomaly_detector is None

    def test_visualizer_setters(self, mock_data_loader, mock_time_series_analyzer, mock_alert_engine, mock_anomaly_detector):
        """测试 setter 方法"""
        v = Visualizer()
        v.set_data_loader(mock_data_loader)
        v.set_time_series_analyzer(mock_time_series_analyzer)
        v.set_alert_engine(mock_alert_engine)
        v.set_anomaly_detector(mock_anomaly_detector)

        assert v.data_loader is not None
        assert v.time_series_analyzer is not None
        assert v.alert_engine is not None
        assert v.anomaly_detector is not None

    def test_plot_vital_signs(self, visualizer, temp_output_dir, sample_patient_data):
        """测试绘制生命体征图"""
        output_path = os.path.join(temp_output_dir, 'vital_signs.png')

        result = visualizer.plot_vital_signs(
            patient_id='P001',
            output_path=output_path,
            indicators=['temperature', 'pulse'],
        )

        assert result is not None
        assert os.path.exists(result)
        assert os.path.getsize(result) > 0

    def test_plot_vital_signs_empty_data(self, visualizer, temp_output_dir):
        """测试空数据时绘图返回 None"""
        result = visualizer.plot_vital_signs(
            patient_id='NONEXISTENT',
            output_path=os.path.join(temp_output_dir, 'empty.png'),
        )
        assert result is None

    def test_plot_vital_signs_with_alerts(self, visualizer, temp_output_dir, sample_patient_data):
        """测试带告警的生命体征图"""
        output_path = os.path.join(temp_output_dir, 'vital_with_alerts.png')

        result = visualizer.plot_vital_signs(
            patient_id='P001',
            output_path=output_path,
        )

        assert result is not None
        assert os.path.exists(result)

    def test_plot_alert_timeline(self, visualizer, temp_output_dir, sample_patient_data):
        """测试绘制告警时间线"""
        output_path = os.path.join(temp_output_dir, 'alert_timeline.png')

        result = visualizer.plot_alert_timeline(
            patient_id='P001',
            output_path=output_path,
        )

        assert result is not None
        assert os.path.exists(result)

    def test_plot_alert_timeline_no_alerts(self, visualizer, temp_output_dir):
        """测试无告警时返回 None"""
        class NoAlertEngine:
            def evaluate(self, patient_data):
                return []

        visualizer.set_alert_engine(NoAlertEngine())

        result = visualizer.plot_alert_timeline(
            patient_id='P001',
            output_path=os.path.join(temp_output_dir, 'no_alerts.png'),
        )
        assert result is None

    def test_plot_risk_dashboard(self, mock_data_loader, mock_alert_engine, mock_anomaly_detector, temp_output_dir, sample_multi_patient_data):
        """测试多患者风险仪表盘"""
        # 创建多患者数据加载器
        class MockMultiPatientLoader:
            def __init__(self, data):
                self.data = data

            def get_patient_data(self, patient_id):
                return self.data[self.data['patient_id'] == patient_id].copy()

            def get_patients(self):
                return self.data['patient_id'].unique().tolist()

        loader = MockMultiPatientLoader(sample_multi_patient_data)

        class MockMultiPatientAnalyzer:
            def __init__(self, data):
                self.data = data
                self.time_series_data = {}
                for pid, grp in data.groupby('patient_id'):
                    self.time_series_data[pid] = grp.sort_values('timestamp')

            def get_patient_time_series(self, patient_id):
                return self.time_series_data.get(patient_id, pd.DataFrame()).copy()

        analyzer = MockMultiPatientAnalyzer(sample_multi_patient_data)

        v = Visualizer(
            data_loader=loader,
            time_series_analyzer=analyzer,
            alert_engine=mock_alert_engine,
            anomaly_detector=mock_anomaly_detector,
        )

        output_path = os.path.join(temp_output_dir, 'risk_dashboard.png')
        result = v.plot_risk_dashboard(
            patients=['P001', 'P002', 'P003'],
            output_path=output_path,
        )

        assert result is not None
        assert os.path.exists(result)
        assert os.path.getsize(result) > 0

    def test_plot_single_indicator(self, visualizer, temp_output_dir, sample_patient_data):
        """测试单指标绘图"""
        output_path = os.path.join(temp_output_dir, 'single_indicator.png')

        result = visualizer.plot_single_indicator(
            patient_id='P001',
            indicator='temperature',
            output_path=output_path,
        )

        assert result is not None
        assert os.path.exists(result)

    def test_generate_all_visualizations(self, visualizer, temp_output_dir, sample_patient_data):
        """测试生成所有可视化"""
        results = visualizer.generate_all_visualizations(
            patient_id='P001',
            output_dir=temp_output_dir,
        )

        assert 'vital_signs' in results
        assert 'alert_timeline' in results
        assert os.path.exists(results['vital_signs'])
        assert os.path.exists(results['alert_timeline'])

    def test_compute_risk_level(self, visualizer):
        """测试风险等级计算"""
        # 无告警
        assert visualizer._compute_risk_level([]) == 'low'

        # 低危告警 -> 低危（单条 low 不会升级）
        low_alerts = [{'severity': 'low'}]
        assert visualizer._compute_risk_level(low_alerts) == 'low'

        # 中危告警
        medium_alerts = [{'severity': 'medium'}]
        assert visualizer._compute_risk_level(medium_alerts) == 'medium'

        # 高危告警
        high_alerts = [{'severity': 'high'}]
        assert visualizer._compute_risk_level(high_alerts) == 'medium'

        # 多个高危
        multiple_high = [{'severity': 'high'}, {'severity': 'high'}]
        assert visualizer._compute_risk_level(multiple_high) == 'high'

        # 严重告警
        critical_alerts = [{'severity': 'critical'}]
        assert visualizer._compute_risk_level(critical_alerts) == 'high'

        # 多个严重
        multiple_critical = [{'severity': 'critical'}, {'severity': 'critical'}, {'severity': 'critical'}]
        assert visualizer._compute_risk_level(multiple_critical) == 'critical'

    def test_indicator_config(self):
        """测试指标配置存在且完整"""
        expected_indicators = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']
        for ind in expected_indicators:
            assert ind in INDICATOR_CONFIG
            assert 'label' in INDICATOR_CONFIG[ind]
            assert 'color' in INDICATOR_CONFIG[ind]
            assert 'ylim' in INDICATOR_CONFIG[ind]

    def test_risk_colors(self):
        """测试风险等级颜色配置"""
        expected_levels = ['critical', 'high', 'medium', 'low']
        for level in expected_levels:
            assert level in RISK_COLORS
            assert RISK_COLORS[level] is not None

    def test_severity_colors(self):
        """测试严重程度颜色配置"""
        expected_levels = ['critical', 'high', 'medium', 'low']
        for level in expected_levels:
            assert level in SEVERITY_COLORS
            assert SEVERITY_COLORS[level] is not None

    def test_plot_without_output_path(self, visualizer, sample_patient_data):
        """测试不保存文件时返回 None"""
        result = visualizer.plot_vital_signs(patient_id='P001')
        assert result is None

    def test_plot_with_invalid_indicator(self, visualizer, temp_output_dir, sample_patient_data):
        """测试无效指标时返回 None"""
        output_path = os.path.join(temp_output_dir, 'invalid.png')
        result = visualizer.plot_vital_signs(
            patient_id='P001',
            output_path=output_path,
            indicators=['invalid_indicator'],
        )
        assert result is None


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
