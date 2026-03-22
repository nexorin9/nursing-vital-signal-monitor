"""
pytest 共享 fixtures
提供测试所需的通用测试数据和辅助函数
"""

import pytest
import pandas as pd
import sys
from pathlib import Path
import importlib.util

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.parent


def load_module_from_path(module_name, file_path):
    """动态加载模块"""
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# 加载各模块
SRC_PATH = PROJECT_ROOT / 'src'
DATA_LOADER_PATH = SRC_PATH / 'data_loader.py'
TIME_SERIES_PATH = SRC_PATH / 'time_series_analyzer.py'
ALERT_ENGINE_PATH = SRC_PATH / 'alert_engine.py'
ANOMALY_DETECTOR_PATH = SRC_PATH / 'anomaly_detector.py'
VALIDATORS_PATH = SRC_PATH / 'validators.py'
EXPORTER_PATH = SRC_PATH / 'exporter.py'
REPORT_GENERATOR_PATH = SRC_PATH / 'report_generator.py'
PATIENT_OVERVIEW_PATH = SRC_PATH / 'patient_overview.py'
CONFIG_MANAGER_PATH = SRC_PATH / 'config_manager.py'

data_loader_module = load_module_from_path('data_loader', str(DATA_LOADER_PATH))
time_series_module = load_module_from_path('time_series_analyzer', str(TIME_SERIES_PATH))
alert_engine_module = load_module_from_path('alert_engine', str(ALERT_ENGINE_PATH))
anomaly_detector_module = load_module_from_path('anomaly_detector', str(ANOMALY_DETECTOR_PATH))
validators_module = load_module_from_path('validators', str(VALIDATORS_PATH))
exporter_module = load_module_from_path('exporter', str(EXPORTER_PATH))
report_generator_module = load_module_from_path('report_generator', str(REPORT_GENERATOR_PATH))
patient_overview_module = load_module_from_path('patient_overview', str(PATIENT_OVERVIEW_PATH))
config_manager_module = load_module_from_path('config_manager', str(CONFIG_MANAGER_PATH))

# 导出模块
DataLoader = data_loader_module.DataLoader
load_nursing_records = data_loader_module.load_nursing_records
TimeSeriesAnalyzer = time_series_module.TimeSeriesAnalyzer
AlertEngine = alert_engine_module.AlertEngine
AnomalyDetector = anomaly_detector_module.AnomalyDetector
validate_record = validators_module.validate_record
validate_dataset = validators_module.validate_dataset
generate_data_quality_report = validators_module.generate_data_quality_report
export_alerts_csv = exporter_module.export_alerts_csv
export_alerts_excel = exporter_module.export_alerts_excel
export_full_report_json = exporter_module.export_full_report_json
ReportGenerator = report_generator_module.ReportGenerator
PatientOverview = patient_overview_module.PatientOverview
ConfigManager = config_manager_module.ConfigManager


@pytest.fixture
def project_root():
    """项目根目录"""
    return PROJECT_ROOT


@pytest.fixture
def sample_csv_path(tmp_path):
    """创建临时 CSV 测试文件（包含正常和异常数据）"""
    csv_content = """patient_id,timestamp,temperature,pulse,respiration,bp_sys,bp_dia,in_amount,out_amount,in_out_balance,nursing_note,alert_level
P001,2026-03-16 06:00:00,36.6,67,17,121,84,2492,2058,434,患者一般情况良好,normal
P001,2026-03-16 08:00:00,36.8,72,18,125,86,2374,1703,671,患者配合治疗良好,normal
P001,2026-03-16 10:00:00,37.0,75,19,122,85,2100,1800,300,患者体温略升高,normal
P001,2026-03-16 12:00:00,38.6,125,24,155,105,2200,2000,200,患者体温升高明显,warning
P002,2026-03-16 06:00:00,37.2,88,20,138,92,2000,1800,200,患者有轻微发热,normal
P002,2026-03-16 08:00:00,38.9,130,26,160,108,2100,2100,0,患者高热需要关注,warning
P002,2026-03-16 10:00:00,37.5,95,22,145,95,1900,1850,50,患者热退中,normal
P003,2026-03-16 06:00:00,36.5,70,18,118,78,2200,1900,300,患者一般情况正常,normal
P003,2026-03-16 08:00:00,36.7,72,17,120,80,2300,2000,300,患者生命体征平稳,normal
"""
    csv_file = tmp_path / "test_records.csv"
    csv_file.write_text(csv_content, encoding='utf-8')
    return str(csv_file)


@pytest.fixture
def sample_json_path(tmp_path):
    """创建临时 JSON 测试文件"""
    json_content = """[
    {
        "patient_id": "P001",
        "timestamp": "2026-03-16 06:00:00",
        "temperature": 36.6,
        "pulse": 67,
        "respiration": 17,
        "bp_sys": 121,
        "bp_dia": 84,
        "in_amount": 2492,
        "out_amount": 2058,
        "in_out_balance": 434,
        "nursing_note": "患者一般情况良好",
        "alert_level": "normal"
    },
    {
        "patient_id": "P002",
        "timestamp": "2026-03-16 06:00:00",
        "temperature": 37.2,
        "pulse": 88,
        "respiration": 20,
        "bp_sys": 138,
        "bp_dia": 92,
        "in_amount": 2000,
        "out_amount": 1800,
        "in_out_balance": 200,
        "nursing_note": "患者有轻微发热",
        "alert_level": "normal"
    }
]"""
    json_file = tmp_path / "test_records.json"
    json_file.write_text(json_content, encoding='utf-8')
    return str(json_file)


@pytest.fixture
def sample_dataframe(sample_csv_path):
    """加载示例数据为 DataFrame"""
    loader = DataLoader()
    df = loader.load_csv(sample_csv_path)
    return df


@pytest.fixture
def alert_rules():
    """标准告警规则配置"""
    return [
        {
            'name': '体温过高',
            'indicator': 'temperature',
            'type': 'threshold',
            'threshold': 38.5,
            'condition': '>',
            'severity': 'warning'
        },
        {
            'name': '脉搏过快',
            'indicator': 'pulse',
            'type': 'threshold',
            'threshold': 120,
            'condition': '>',
            'severity': 'warning'
        },
        {
            'name': '高血糖',
            'indicator': 'bp_sys',
            'type': 'threshold',
            'threshold': 140,
            'condition': '>',
            'severity': 'normal'
        },
    ]


@pytest.fixture
def config_dict():
    """测试用配置字典"""
    return {
        'llm': {
            'model': 'gpt-3.5-turbo',
            'temperature': 0.7,
            'api_key': 'test-key',
        },
        'alerts': {
            'enabled': True,
            'severity_threshold': 'warning'
        },
        'output': {
            'format': 'markdown',
            'include_charts': False
        }
    }


@pytest.fixture
def mock_patient_data():
    """模拟患者时序数据"""
    data = {
        'patient_id': ['P001'] * 5,
        'timestamp': pd.date_range('2026-03-16 06:00:00', periods=5, freq='2h'),
        'temperature': [36.6, 36.8, 37.0, 38.6, 38.9],
        'pulse': [67, 72, 75, 125, 130],
        'respiration': [17, 18, 19, 24, 26],
        'bp_sys': [121, 125, 122, 155, 160],
        'bp_dia': [84, 86, 85, 105, 108],
        'in_amount': [2492, 2374, 2100, 2200, 2100],
        'out_amount': [2058, 1703, 1800, 2000, 2100],
        'in_out_balance': [434, 671, 300, 200, 0],
        'nursing_note': ['良好', '良好', '略升高', '明显升高', '高热'],
        'alert_level': ['normal', 'normal', 'normal', 'warning', 'warning']
    }
    return pd.DataFrame(data)


@pytest.fixture(autouse=True)
def reset_modules():
    """每个测试后重置模块状态"""
    yield
    # 测试隔离：不需要清理，只要测试不依赖全局状态即可
