"""
患者概览视图单元测试
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from src.patient_overview import PatientOverview


# ============== 测试数据生成辅助函数 ==============

def create_sample_patient_data(
    patient_id: str = 'P001',
    hours: int = 48,
    start_time: datetime = None
) -> pd.DataFrame:
    """
    创建示例患者数据

    Args:
        patient_id: 患者ID
        hours: 数据时间跨度（小时）
        start_time: 起始时间
    """
    if start_time is None:
        start_time = datetime(2026, 3, 16, 8, 0, 0)

    records = []
    for i in range(hours):
        timestamp = start_time + timedelta(hours=i)
        records.append({
            'patient_id': patient_id,
            'timestamp': timestamp,
            'temperature': 36.5 + np.random.randn() * 0.3,
            'pulse': 72 + np.random.randn() * 8,
            'respiration': 18 + np.random.randn() * 2,
            'bp_sys': 120 + np.random.randn() * 10,
            'bp_dia': 80 + np.random.randn() * 6,
            'in_amount': 2000 + np.random.randn() * 300,
            'out_amount': 1800 + np.random.randn() * 200,
            'in_out_balance': 200 + np.random.randn() * 100,
        })

    df = pd.DataFrame(records)
    df = df.sort_values('timestamp').reset_index(drop=True)
    return df


def create_mock_data_loader(patient_ids: list = None) -> 'MockDataLoader':
    """创建模拟数据加载器"""
    if patient_ids is None:
        patient_ids = ['P001', 'P002', 'P003']

    loader = MockDataLoader()
    for pid in patient_ids:
        loader.add_patient_data(pid, create_sample_patient_data(pid))
    return loader


# ============== 模拟类 ==============

class MockDataLoader:
    """模拟数据加载器"""

    def __init__(self):
        self.data: pd.DataFrame = pd.DataFrame()
        self._patient_data: dict = {}

    def add_patient_data(self, patient_id: str, data: pd.DataFrame) -> None:
        """添加患者数据"""
        self._patient_data[patient_id] = data
        if self.data.empty:
            self.data = data.copy()
        else:
            self.data = pd.concat([self.data, data], ignore_index=True)

    def get_patient_data(self, patient_id: str) -> pd.DataFrame:
        """获取指定患者数据"""
        return self._patient_data.get(patient_id, pd.DataFrame())

    def get_patients(self) -> list:
        """获取所有患者ID"""
        return list(self._patient_data.keys())

    def get_data(self) -> pd.DataFrame:
        """获取所有数据"""
        return self.data


class MockAlertEngine:
    """模拟告警引擎"""

    def __init__(self, alerts: dict = None):
        """
        初始化模拟告警引擎

        Args:
            alerts: 患者ID -> 告警列表的字典
        """
        self._alerts = alerts or {}
        self.active_alerts = []

    def evaluate(self, patient_data: pd.DataFrame) -> list:
        """评估告警"""
        if patient_data.empty or 'patient_id' not in patient_data.columns:
            return []

        patient_id = patient_data['patient_id'].iloc[0]
        alerts = self._alerts.get(patient_id, [])
        self.active_alerts = alerts
        return alerts

    def get_active_alerts(self) -> list:
        """获取活跃告警"""
        return self.active_alerts


class MockAnomalyDetector:
    """模拟异常检测器"""

    def __init__(self, anomaly_rate: float = 0.0):
        """
        初始化模拟异常检测器

        Args:
            anomaly_rate: 异常率 (0.0 - 1.0)
        """
        self._anomaly_rate = anomaly_rate

    def fit_predict(self, patient_data: pd.DataFrame) -> pd.DataFrame:
        """进行异常检测"""
        df = patient_data.copy()

        if len(df) == 0:
            return df

        # 添加异常检测列
        n_anomalies = int(len(df) * self._anomaly_rate)
        df['is_combined_anomaly'] = False
        df['anomaly_score_if'] = -0.5  # 默认分数

        if n_anomalies > 0:
            anomaly_indices = np.random.choice(df.index, n_anomalies, replace=False)
            df.loc[anomaly_indices, 'is_combined_anomaly'] = True

        # 添加 z-score 异常标记
        for indicator in ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']:
            if indicator in df.columns:
                df[f'is_anomaly_zscore_{indicator}'] = False

        return df


# ============== 测试类 ==============

class TestPatientOverviewInit:
    """测试 PatientOverview 初始化"""

    def test_init_with_all_components(self):
        """测试带所有组件初始化"""
        loader = create_mock_data_loader()
        analyzer = MockAlertEngine()
        detector = MockAnomalyDetector()

        overview = PatientOverview(
            data_loader=loader,
            time_series_analyzer=None,
            alert_engine=analyzer,
            anomaly_detector=detector
        )

        assert overview.data_loader is loader
        assert overview.alert_engine is analyzer
        assert overview.anomaly_detector is detector

    def test_init_empty(self):
        """测试空初始化"""
        overview = PatientOverview()
        assert overview.data_loader is None
        assert overview.alert_engine is None
        assert overview.anomaly_detector is None

    def test_set_data_loader(self):
        """测试设置数据加载器"""
        overview = PatientOverview()
        loader = create_mock_data_loader()
        overview.set_data_loader(loader)
        assert overview.data_loader is loader


class TestComputeHospitalDays:
    """测试住院天数计算"""

    def test_compute_single_day(self):
        """测试单日数据"""
        loader = create_mock_data_loader(['P001'])
        overview = PatientOverview(data_loader=loader)

        patient_data = loader.get_patient_data('P001')
        days = overview._compute_hospital_days(patient_data)
        assert days >= 1

    def test_compute_multi_day(self):
        """测试多日数据"""
        loader = create_mock_data_loader()
        overview = PatientOverview(data_loader=loader)

        patient_data = loader.get_patient_data('P001')
        days = overview._compute_hospital_days(patient_data)
        assert days >= 1


class TestGetLatestVitals:
    """测试最新生命体征获取"""

    def test_get_latest_vitals(self):
        """测试获取最新生命体征"""
        loader = create_mock_data_loader(['P001'])
        overview = PatientOverview(data_loader=loader)

        patient_data = loader.get_patient_data('P001')
        vitals = overview._get_latest_vitals(patient_data)

        assert 'temperature' in vitals
        assert 'pulse' in vitals
        assert 'respiration' in vitals
        assert 'bp_sys' in vitals
        assert 'bp_dia' in vitals

    def test_get_latest_vitals_empty(self):
        """测试空数据"""
        overview = PatientOverview()
        vitals = overview._get_latest_vitals(pd.DataFrame())
        assert vitals == {}


class TestGetRiskLevel:
    """测试风险等级计算"""

    def test_risk_level_low(self):
        """测试低风险等级"""
        overview = PatientOverview()

        alert_summary = {'total': 0, 'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        anomaly_summary = {'total_anomalies': 0, 'anomaly_rate': 0.0}

        risk_level, risk_factors = overview.get_risk_level(alert_summary, anomaly_summary)

        assert risk_level == 'low'
        assert '生命体征平稳' in risk_factors

    def test_risk_level_critical_by_critical_alerts(self):
        """测试 critical 告警触发的危风险等级"""
        overview = PatientOverview()

        alert_summary = {'total': 5, 'critical': 3, 'high': 2, 'medium': 0, 'low': 0}
        anomaly_summary = {'total_anomalies': 5, 'anomaly_rate': 0.1}

        risk_level, risk_factors = overview.get_risk_level(alert_summary, anomaly_summary)

        assert risk_level == 'critical'
        assert any('严重告警' in f for f in risk_factors)

    def test_risk_level_critical_by_high_alerts(self):
        """测试大量 high 告警触发的危风险等级"""
        overview = PatientOverview()

        alert_summary = {'total': 10, 'critical': 0, 'high': 6, 'medium': 3, 'low': 1}
        anomaly_summary = {'total_anomalies': 10, 'anomaly_rate': 0.2}

        risk_level, risk_factors = overview.get_risk_level(alert_summary, anomaly_summary)

        assert risk_level == 'critical'

    def test_risk_level_high_by_anomaly_rate(self):
        """测试高异常率导致的高风险等级"""
        overview = PatientOverview()

        alert_summary = {'total': 0, 'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        anomaly_summary = {'total_anomalies': 15, 'anomaly_rate': 0.4}

        risk_level, risk_factors = overview.get_risk_level(alert_summary, anomaly_summary)

        assert risk_level == 'high'
        assert any('异常率' in f for f in risk_factors)

    def test_risk_level_medium_by_single_alert(self):
        """测试单个告警导致的中风险等级"""
        overview = PatientOverview()

        alert_summary = {'total': 1, 'critical': 0, 'high': 0, 'medium': 1, 'low': 0}
        anomaly_summary = {'total_anomalies': 0, 'anomaly_rate': 0.0}

        risk_level, risk_factors = overview.get_risk_level(alert_summary, anomaly_summary)

        assert risk_level == 'medium'

    def test_risk_level_medium_by_anomaly_rate(self):
        """测试中等异常率导致的中风险等级"""
        overview = PatientOverview()

        alert_summary = {'total': 0, 'critical': 0, 'high': 0, 'medium': 0, 'low': 0}
        anomaly_summary = {'total_anomalies': 5, 'anomaly_rate': 0.15}

        risk_level, risk_factors = overview.get_risk_level(alert_summary, anomaly_summary)

        assert risk_level == 'medium'


class TestGetAlertSummary:
    """测试告警摘要获取"""

    def test_get_alert_summary_with_engine(self):
        """测试有告警引擎时的摘要获取"""
        loader = create_mock_data_loader(['P001'])
        alerts = [
            {'rule_id': 'rule_1', 'rule_name': '体温过高', 'severity': 'high', 'triggered_at': datetime.now()},
            {'rule_id': 'rule_2', 'rule_name': '脉搏过速', 'severity': 'medium', 'triggered_at': datetime.now()},
        ]
        engine = MockAlertEngine({'P001': alerts})
        overview = PatientOverview(data_loader=loader, alert_engine=engine)

        patient_data = loader.get_patient_data('P001')
        summary = overview._get_alert_summary('P001', patient_data)

        assert summary['total'] == 2
        assert summary['high'] == 1
        assert summary['medium'] == 1

    def test_get_alert_summary_without_engine(self):
        """测试无告警引擎时的摘要获取"""
        loader = create_mock_data_loader(['P001'])
        overview = PatientOverview(data_loader=loader)

        patient_data = loader.get_patient_data('P001')
        summary = overview._get_alert_summary('P001', patient_data)

        assert summary['total'] == 0


class TestGetAnomalySummary:
    """测试异常检测摘要获取"""

    def test_get_anomaly_summary_with_detector(self):
        """测试有异常检测器时的摘要获取"""
        loader = create_mock_data_loader(['P001'])
        detector = MockAnomalyDetector(anomaly_rate=0.2)
        overview = PatientOverview(data_loader=loader, anomaly_detector=detector)

        patient_data = loader.get_patient_data('P001')
        summary = overview._get_anomaly_summary('P001', patient_data)

        assert 'total_anomalies' in summary
        assert 'anomaly_rate' in summary
        # 异常率在 0.1-0.3 范围内（由于随机性）
        assert 0.1 <= summary['anomaly_rate'] <= 0.3

    def test_get_anomaly_summary_without_detector(self):
        """测试无异常检测器时的摘要获取"""
        loader = create_mock_data_loader(['P001'])
        overview = PatientOverview(data_loader=loader)

        patient_data = loader.get_patient_data('P001')
        summary = overview._get_anomaly_summary('P001', patient_data)

        assert summary['total_anomalies'] == 0
        assert summary['anomaly_rate'] == 0.0


class TestGetOverview:
    """测试 get_overview 方法"""

    def test_get_overview_success(self):
        """测试成功获取概览"""
        loader = create_mock_data_loader(['P001'])
        alerts = [
            {'rule_id': 'rule_1', 'rule_name': '体温过高', 'severity': 'high', 'triggered_at': datetime.now()},
        ]
        engine = MockAlertEngine({'P001': alerts})
        detector = MockAnomalyDetector(anomaly_rate=0.1)
        overview = PatientOverview(
            data_loader=loader,
            alert_engine=engine,
            anomaly_detector=detector
        )

        result = overview.get_overview('P001')

        assert 'patient_id' in result
        assert result['patient_id'] == 'P001'
        assert 'record_count' in result
        assert 'latest_vitals' in result
        assert 'alert_summary' in result
        assert 'anomaly_summary' in result
        assert 'risk_level' in result
        assert 'risk_factors' in result

    def test_get_overview_nonexistent_patient(self):
        """测试获取不存在的患者"""
        loader = create_mock_data_loader(['P001'])
        overview = PatientOverview(data_loader=loader)

        result = overview.get_overview('NONEXISTENT')

        assert 'error' in result

    def test_get_overview_without_loader(self):
        """测试未设置数据加载器"""
        overview = PatientOverview()
        result = overview.get_overview('P001')

        assert result == {}


class TestRenderOverviewTable:
    """测试概览表格渲染"""

    def test_render_overview_table_with_data(self):
        """测试有数据时的表格渲染"""
        loader = create_mock_data_loader(['P001', 'P002'])
        alerts_p1 = [
            {'rule_id': 'rule_1', 'rule_name': '体温过高', 'severity': 'high', 'triggered_at': datetime.now()},
        ]
        engine = MockAlertEngine({'P001': alerts_p1})
        detector = MockAnomalyDetector(anomaly_rate=0.1)
        overview = PatientOverview(
            data_loader=loader,
            alert_engine=engine,
            anomaly_detector=detector
        )

        table = overview.render_overview_table(patient_ids=['P001', 'P002'])

        assert '患者概览一览表' in table
        assert 'P001' in table
        assert 'P002' in table

    def test_render_overview_table_empty(self):
        """测试空数据时的表格渲染"""
        overview = PatientOverview()
        table = overview.render_overview_table(patient_ids=['P001'])

        assert '无可用患者数据' in table or '错误' in table


class TestGetRiskLevelColor:
    """测试风险等级颜色获取"""

    def test_get_risk_level_color(self):
        """测试各风险等级颜色"""
        overview = PatientOverview()

        assert 'low' in overview.get_risk_level_color('low')
        assert 'medium' in overview.get_risk_level_color('medium')
        assert 'high' in overview.get_risk_level_color('high')
        assert 'critical' in overview.get_risk_level_color('critical')


class TestGetAllPatientsOverview:
    """测试获取所有患者概览"""

    def test_get_all_patients_overview(self):
        """测试获取所有患者概览"""
        loader = create_mock_data_loader(['P001', 'P002', 'P003'])
        engine = MockAlertEngine()
        detector = MockAnomalyDetector()
        overview = PatientOverview(
            data_loader=loader,
            alert_engine=engine,
            anomaly_detector=detector
        )

        results = overview.get_all_patients_overview()

        assert len(results) == 3
        patient_ids = [r['patient_id'] for r in results]
        assert 'P001' in patient_ids
        assert 'P002' in patient_ids
        assert 'P003' in patient_ids

    def test_get_all_patients_overview_without_loader(self):
        """测试未设置加载器时获取所有患者概览"""
        overview = PatientOverview()
        results = overview.get_all_patients_overview()

        assert results == []


class TestGetPatientsByRisk:
    """测试按风险等级筛选患者"""

    def test_get_patients_by_risk(self):
        """测试按风险等级筛选"""
        loader = create_mock_data_loader(['P001', 'P002', 'P003'])

        # 设置不同的告警级别
        alerts_p1 = [
            {'rule_id': 'rule_1', 'severity': 'critical', 'triggered_at': datetime.now()},
            {'rule_id': 'rule_2', 'severity': 'critical', 'triggered_at': datetime.now()},
            {'rule_id': 'rule_3', 'severity': 'critical', 'triggered_at': datetime.now()},
        ]
        alerts_p2 = [
            {'rule_id': 'rule_1', 'severity': 'high', 'triggered_at': datetime.now()},
        ]
        engine = MockAlertEngine({'P001': alerts_p1, 'P002': alerts_p2, 'P003': []})
        detector = MockAnomalyDetector()
        overview = PatientOverview(
            data_loader=loader,
            alert_engine=engine,
            anomaly_detector=detector
        )

        critical_patients = overview.get_patients_by_risk('critical')
        high_patients = overview.get_patients_by_risk('high')
        low_patients = overview.get_patients_by_risk('low')

        assert 'P001' in critical_patients
        assert 'P002' in high_patients or 'P003' in low_patients


class TestGetSummaryStats:
    """测试汇总统计"""

    def test_get_summary_stats(self):
        """测试获取汇总统计"""
        loader = create_mock_data_loader(['P001', 'P002'])
        alerts_p1 = [
            {'rule_id': 'rule_1', 'severity': 'high', 'triggered_at': datetime.now()},
        ]
        engine = MockAlertEngine({'P001': alerts_p1})
        detector = MockAnomalyDetector(anomaly_rate=0.15)
        overview = PatientOverview(
            data_loader=loader,
            alert_engine=engine,
            anomaly_detector=detector
        )

        stats = overview.get_summary_stats()

        assert 'total_patients' in stats
        assert stats['total_patients'] == 2
        assert 'by_risk_level' in stats
        assert 'total_alerts' in stats
        assert 'total_anomalies' in stats
        assert 'average_alert_per_patient' in stats
        assert 'average_anomaly_rate' in stats


# ============== 运行测试 ==============

if __name__ == "__main__":
    pytest.main([__file__, "-v"])