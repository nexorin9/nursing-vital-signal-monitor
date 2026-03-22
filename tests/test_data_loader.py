"""
护理记录数据加载器单元测试
"""

import pytest
import pandas as pd
from pathlib import Path
import sys
import os
import importlib.util

# 动态加载 data_loader 模块，避免路径冲突
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
DATA_LOADER_PATH = PROJECT_ROOT / 'src' / 'data_loader.py'

data_loader_module = load_module_from_path('data_loader', str(DATA_LOADER_PATH))
DataLoader = data_loader_module.DataLoader
load_nursing_records = data_loader_module.load_nursing_records


class TestDataLoader:
    """DataLoader 测试类"""

    @pytest.fixture
    def sample_csv_path(self, tmp_path):
        """创建临时 CSV 测试文件"""
        csv_content = """patient_id,timestamp,temperature,pulse,respiration,bp_sys,bp_dia,in_amount,out_amount,in_out_balance,nursing_note,alert_level
P001,2026-03-16 06:00:00,36.6,67,17,121,84,2492,2058,434,患者一般情况良好,normal
P001,2026-03-16 08:00:00,36.8,72,18,125,86,2374,1703,671,患者配合治疗良好,normal
P002,2026-03-16 06:00:00,37.2,88,20,138,92,2000,1800,200,患者有轻微发热,normal
P002,2026-03-16 08:00:00,38.6,125,25,155,105,2100,1950,150,患者体温升高,warning
"""
        csv_file = tmp_path / "test_records.csv"
        csv_file.write_text(csv_content, encoding='utf-8')
        return str(csv_file)

    @pytest.fixture
    def sample_json_path(self, tmp_path):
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

    def test_load_csv(self, sample_csv_path):
        """测试 CSV 加载"""
        loader = DataLoader()
        df = loader.load_csv(sample_csv_path)

        assert df is not None
        assert len(df) == 4
        assert 'patient_id' in df.columns
        assert 'temperature' in df.columns
        assert 'pulse' in df.columns

    def test_load_json(self, sample_json_path):
        """测试 JSON 加载"""
        loader = DataLoader()
        df = loader.load_json(sample_json_path)

        assert df is not None
        assert len(df) == 2
        assert 'patient_id' in df.columns

    def test_column_mapping(self, sample_csv_path):
        """测试列名映射"""
        loader = DataLoader()
        df = loader.load_csv(sample_csv_path)

        mapping = loader.get_column_mapping()
        assert len(mapping) > 0

    def test_validate_schema(self, sample_csv_path):
        """测试数据验证"""
        loader = DataLoader()
        df = loader.load_csv(sample_csv_path)

        assert loader.validate_schema() is True
        assert len(loader.get_validation_errors()) == 0

    def test_get_patients(self, sample_csv_path):
        """测试获取患者列表"""
        loader = DataLoader(enable_privacy_mode=False)
        loader.load_csv(sample_csv_path)

        patients = loader.get_patients()
        assert len(patients) == 2
        assert 'P001' in patients
        assert 'P002' in patients

    def test_get_patient_data(self, sample_csv_path):
        """测试获取单个患者数据"""
        loader = DataLoader(enable_privacy_mode=False)
        loader.load_csv(sample_csv_path)

        patient_data = loader.get_patient_data('P001')
        assert len(patient_data) == 2
        assert all(patient_data['patient_id'] == 'P001')

    def test_data_cleaning_outliers(self):
        """测试异常值标记"""
        # 创建包含异常值的数据
        data = {
            'patient_id': ['P001', 'P001'],
            'timestamp': ['2026-03-16 06:00:00', '2026-03-16 08:00:00'],
            'temperature': [36.6, 50.0],  # 50.0 是异常值
            'pulse': [67, 300],  # 300 是异常值
            'respiration': [17, 18],
            'bp_sys': [121, 122],
            'bp_dia': [84, 85],
        }
        df = pd.DataFrame(data)

        loader = DataLoader()
        df_cleaned = loader._clean_data(df)

        # 异常值应该被标记为 NA
        assert pd.isna(df_cleaned.loc[1, 'temperature'])
        assert pd.isna(df_cleaned.loc[1, 'pulse'])

    def test_timestamp_parsing(self, sample_csv_path):
        """测试时间戳解析"""
        loader = DataLoader()
        df = loader.load_csv(sample_csv_path)

        assert df['timestamp'].dtype == 'datetime64[ns]'

    def test_sorting(self, sample_csv_path):
        """测试数据排序"""
        loader = DataLoader()
        df = loader.load_csv(sample_csv_path)

        # 验证按 patient_id 和 timestamp 排序
        for i in range(len(df) - 1):
            if df.iloc[i]['patient_id'] == df.iloc[i + 1]['patient_id']:
                assert df.iloc[i]['timestamp'] <= df.iloc[i + 1]['timestamp']

    def test_load_nursing_records_convenience_function(self, sample_csv_path):
        """测试便捷加载函数"""
        df = load_nursing_records(sample_csv_path)

        assert df is not None
        assert len(df) == 4

    def test_data_quality_summary(self, sample_csv_path):
        """测试数据质量摘要"""
        loader = DataLoader()
        loader.load_csv(sample_csv_path)

        summary = loader.get_data_quality_summary()

        assert summary['total_records'] == 4
        assert summary['total_patients'] == 2
        assert 'missing_values' in summary
        assert 'data_types' in summary

    def test_file_not_found(self):
        """测试文件不存在"""
        loader = DataLoader()

        with pytest.raises(FileNotFoundError):
            loader.load_csv('/nonexistent/path/file.csv')

    def test_missing_required_columns(self, tmp_path):
        """测试缺少必需列"""
        # 创建缺少必需列的 CSV
        csv_content = """patient_id,temperature
P001,36.6
P002,37.2
"""
        csv_file = tmp_path / "incomplete.csv"
        csv_file.write_text(csv_content, encoding='utf-8')

        loader = DataLoader()
        df = loader.load_csv(str(csv_file))

        # 验证应该失败或警告
        assert loader.validate_schema() is False
        assert len(loader.get_validation_errors()) > 0


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
