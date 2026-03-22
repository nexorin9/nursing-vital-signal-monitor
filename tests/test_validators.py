"""
数据验证模块单元测试
"""

import pytest
import pandas as pd
from pathlib import Path
import sys
import importlib.util

# 动态加载 validators 模块
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
VALIDATORS_PATH = PROJECT_ROOT / 'src' / 'validators.py'

validators_module = load_module_from_path('validators', str(VALIDATORS_PATH))
DataValidator = validators_module.DataValidator
validate_record = validators_module.validate_record
validate_dataset = validators_module.validate_dataset
generate_data_quality_report = validators_module.generate_data_quality_report


class TestDataValidator:
    """DataValidator 测试类"""

    @pytest.fixture
    def valid_record(self):
        """有效的护理记录"""
        return {
            'patient_id': 'P001',
            'timestamp': '2026-03-16 06:00:00',
            'temperature': 36.6,
            'pulse': 67,
            'respiration': 17,
            'bp_sys': 121,
            'bp_dia': 84,
            'in_amount': 2492,
            'out_amount': 2058,
            'in_out_balance': 434,
        }

    @pytest.fixture
    def sample_df(self):
        """示例数据集"""
        data = {
            'patient_id': ['P001', 'P001', 'P002', 'P002'],
            'timestamp': [
                '2026-03-16 06:00:00',
                '2026-03-16 08:00:00',
                '2026-03-16 06:00:00',
                '2026-03-16 08:00:00',
            ],
            'temperature': [36.6, 36.8, 37.2, 38.6],
            'pulse': [67, 72, 88, 125],
            'respiration': [17, 18, 20, 25],
            'bp_sys': [121, 125, 138, 155],
            'bp_dia': [84, 86, 92, 105],
            'in_amount': [2492, 2374, 2000, 2100],
            'out_amount': [2058, 1703, 1800, 1950],
            'in_out_balance': [434, 671, 200, 150],
            'nursing_note': ['患者一般情况良好', '患者配合治疗良好', '患者有轻微发热', '患者体温升高'],
            'alert_level': ['normal', 'normal', 'normal', 'warning'],
        }
        return pd.DataFrame(data)

    def test_validate_record_valid(self, valid_record):
        """测试验证有效记录"""
        validator = DataValidator()
        result = validator.validate_record(valid_record)

        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_validate_record_missing_required(self):
        """测试验证缺少必填字段的记录"""
        record = {
            'patient_id': 'P001',
            'temperature': 36.6,
            # 缺少 timestamp, pulse, respiration, bp_sys, bp_dia
        }
        validator = DataValidator()
        result = validator.validate_record(record)

        assert result.is_valid is False
        assert len(result.errors) > 0
        assert any('timestamp' in err for err in result.errors)
        assert any('pulse' in err for err in result.errors)

    def test_validate_record_out_of_range(self):
        """测试验证超出范围的数值"""
        record = {
            'patient_id': 'P001',
            'timestamp': '2026-03-16 06:00:00',
            'temperature': 45.0,  # 超出范围 (正常 35-42)
            'pulse': 250,  # 超出范围 (正常 30-200)
            'respiration': 17,
            'bp_sys': 121,
            'bp_dia': 84,
        }
        validator = DataValidator()
        result = validator.validate_record(record)

        assert result.is_valid is False
        assert any('体温' in err for err in result.errors)
        assert any('脉搏' in err for err in result.errors)

    def test_validate_record_invalid_bp_logic(self):
        """测试验证血压逻辑错误（舒张压 >= 收缩压）"""
        record = {
            'patient_id': 'P001',
            'timestamp': '2026-03-16 06:00:00',
            'temperature': 36.6,
            'pulse': 67,
            'respiration': 17,
            'bp_sys': 100,
            'bp_dia': 120,  # 舒张压不应该 >= 收缩压
        }
        validator = DataValidator()
        result = validator.validate_record(record)

        assert result.is_valid is False
        assert any('舒张压' in err and '收缩压' in err for err in result.errors)

    def test_validate_record_invalid_timestamp(self):
        """测试验证无效时间戳"""
        record = {
            'patient_id': 'P001',
            'timestamp': 'not-a-valid-timestamp',
            'temperature': 36.6,
            'pulse': 67,
            'respiration': 17,
            'bp_sys': 121,
            'bp_dia': 84,
        }
        validator = DataValidator()
        result = validator.validate_record(record)

        assert result.is_valid is False
        assert any('timestamp' in err for err in result.errors)

    def test_validate_dataset_valid(self, sample_df):
        """测试验证有效数据集"""
        validator = DataValidator()
        result = validator.validate_dataset(sample_df)

        assert result.is_valid is True
        assert len(result.errors) == 0

    def test_validate_dataset_empty(self):
        """测试验证空数据集"""
        validator = DataValidator()
        result = validator.validate_dataset(pd.DataFrame())

        assert result.is_valid is False
        assert any('空' in err for err in result.errors)

    def test_validate_dataset_missing_columns(self):
        """测试验证缺少必需列的数据集"""
        data = {
            'patient_id': ['P001', 'P002'],
            'temperature': [36.6, 37.2],
            # 缺少其他必需列
        }
        df = pd.DataFrame(data)
        validator = DataValidator()
        result = validator.validate_dataset(df)

        assert result.is_valid is False
        assert any('缺少必需列' in err for err in result.errors)

    def test_validate_dataset_duplicates(self, sample_df):
        """测试验证重复记录"""
        # 添加一条重复记录
        duplicate_row = sample_df.iloc[0].copy()
        df_with_dup = pd.concat([sample_df, pd.DataFrame([duplicate_row])], ignore_index=True)

        validator = DataValidator()
        result = validator.validate_dataset(df_with_dup)

        assert result.is_valid is False
        assert any('重复' in err for err in result.errors)

    def test_validate_dataset_high_missing_rate(self):
        """测试验证高缺失率"""
        data = {
            'patient_id': ['P001', 'P001', 'P001', 'P001'] * 10,
            'timestamp': ['2026-03-16 06:00:00'] * 40,
            'temperature': [36.6, None, None, None] * 10,  # 75% 缺失率
            'pulse': [67, 72, 88, 125] * 10,
            'respiration': [17, 18, 20, 25] * 10,
            'bp_sys': [121, 125, 138, 155] * 10,
            'bp_dia': [84, 86, 92, 105] * 10,
        }
        df = pd.DataFrame(data)
        validator = DataValidator()
        result = validator.validate_dataset(df)

        assert result.is_valid is False
        assert any('缺失率过高' in err or '缺失率较高' in err for err in result.errors)

    def test_generate_data_quality_report(self, sample_df):
        """测试生成数据质量报告"""
        validator = DataValidator()
        report = validator.generate_data_quality_report(sample_df)

        assert 'status' in report
        assert 'total_records' in report
        assert report['total_records'] == 4
        assert report['total_patients'] == 2
        assert 'field_stats' in report
        assert 'data_quality' in report

    def test_generate_data_quality_report_empty(self):
        """测试生成空数据集的质量报告"""
        validator = DataValidator()
        report = validator.generate_data_quality_report(pd.DataFrame())

        assert report['status'] == 'error'
        assert report['total_records'] == 0

    def test_data_quality_report_field_stats(self, sample_df):
        """测试数据质量报告字段统计"""
        validator = DataValidator()
        report = validator.generate_data_quality_report(sample_df)

        # 检查 temperature 字段统计
        assert 'temperature' in report['field_stats']
        temp_stats = report['field_stats']['temperature']
        assert 'min' in temp_stats
        assert 'max' in temp_stats
        assert 'mean' in temp_stats

    def test_data_quality_report_time_range(self, sample_df):
        """测试数据质量报告时间范围"""
        validator = DataValidator()
        report = validator.generate_data_quality_report(sample_df)

        assert 'time_range' in report
        assert 'start' in report['time_range']
        assert 'end' in report['time_range']
        assert 'span_days' in report['time_range']

    def test_data_quality_score_calculation(self):
        """测试数据质量评分计算"""
        # 创建有问题的数据集
        data = {
            'patient_id': ['P001', 'P001'],
            'timestamp': ['2026-03-16 06:00:00', '2026-03-16 08:00:00'],
            'temperature': [None, 36.6],  # 50% 缺失
            'pulse': [67, 72],
            'respiration': [17, 18],
            'bp_sys': [121, 122],
            'bp_dia': [84, 85],
        }
        df = pd.DataFrame(data)
        validator = DataValidator()
        report = validator.generate_data_quality_report(df)

        assert 'score' in report['data_quality']
        assert 'grade' in report['data_quality']
        assert report['data_quality']['score'] < 100  # 有问题应该扣分

    def test_convenience_functions(self, valid_record, sample_df):
        """测试便捷函数"""
        # 测试 validate_record
        result = validate_record(valid_record)
        assert result.is_valid is True

        # 测试 validate_dataset
        result = validate_dataset(sample_df)
        assert result.is_valid is True

        # 测试 generate_data_quality_report
        report = generate_data_quality_report(sample_df)
        assert 'total_records' in report

    def test_validation_result_bool(self):
        """测试 ValidationResult 的布尔转换"""
        validator = DataValidator()

        # 有效记录
        valid_record = {
            'patient_id': 'P001',
            'timestamp': '2026-03-16 06:00:00',
            'temperature': 36.6,
            'pulse': 67,
            'respiration': 17,
            'bp_sys': 121,
            'bp_dia': 84,
        }
        result = validator.validate_record(valid_record)
        assert bool(result) is True

        # 无效记录
        invalid_record = {
            'patient_id': 'P001',
            # 缺少必填字段
        }
        result = validator.validate_record(invalid_record)
        assert bool(result) is False


if __name__ == '__main__':
    pytest.main([__file__, '-v'])