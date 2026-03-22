"""
隐私模块单元测试
测试患者ID匿名化、手机号脱敏、审计跟踪功能
"""

import pytest
import pandas as pd
from datetime import datetime


class TestAnonymizePatientId:
    """测试患者ID匿名化功能"""

    def test_anonymize_patient_id_basic(self):
        """测试基本匿名化功能"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True, 'salt': 'test_salt'})
        original_id = "P001"
        anonymized = processor.anonymize_patient_id(original_id)

        # 匿名化后的ID应该以 ANON_ 开头
        assert anonymized.startswith('ANON_P')
        # 不应该等于原始ID
        assert anonymized != original_id
        # 长度应该是前缀(6) + 下划线(1) + 16位哈希(16) = 23
        assert len(anonymized) == 23

    def test_anonymize_patient_id_different_salts(self):
        """测试不同盐值产生不同结果"""
        from src.privacy import PrivacyProcessor

        processor1 = PrivacyProcessor({'enabled': True, 'salt': 'salt1'})
        processor2 = PrivacyProcessor({'enabled': True, 'salt': 'salt2'})

        original_id = "P001"
        result1 = processor1.anonymize_patient_id(original_id)
        result2 = processor2.anonymize_patient_id(original_id)

        # 不同盐值应该产生不同的匿名化结果
        assert result1 != result2

    def test_anonymize_patient_id_no_salt(self):
        """测试不使用盐值的匿名化"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True, 'salt': ''})
        original_id = "P001"
        anonymized = processor.anonymize_patient_id(original_id, use_salt=False)

        assert anonymized.startswith('ANON_P')
        assert anonymized != original_id

    def test_anonymize_patient_id_disabled(self):
        """测试禁用隐私模式时返回原始ID"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': False})
        original_id = "P001"
        result = processor.anonymize_patient_id(original_id)

        assert result == original_id

    def test_anonymize_patient_id_empty(self):
        """测试空ID处理"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        assert processor.anonymize_patient_id("") == ""
        assert processor.anonymize_patient_id(None) is None

    def test_anonymize_patient_id_different_prefixes(self):
        """测试不同前缀的ID"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True, 'salt': 'test'})

        # P前缀
        result_p = processor.anonymize_patient_id("P001")
        assert result_p.startswith('ANON_P')

        # M前缀
        result_m = processor.anonymize_patient_id("M001")
        assert result_m.startswith('ANON_M')

        # 其他前缀
        result_other = processor.anonymize_patient_id("X001")
        assert result_other.startswith('ANON')

    def test_anonymize_patient_id_consistent(self):
        """测试相同ID产生相同匿名化结果（相同盐值）"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True, 'salt': 'consistent_salt'})
        original_id = "P001"

        result1 = processor.anonymize_patient_id(original_id)
        result2 = processor.anonymize_patient_id(original_id)

        assert result1 == result2


class TestMaskPhoneNumber:
    """测试手机号脱敏功能"""

    def test_mask_phone_basic(self):
        """测试基本手机号脱敏"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        text = "患者联系电话：13812345678"
        result = processor.mask_phone_number(text)

        # 应该保留前三位和后四位，中间用****代替
        assert "138****5678" in result
        assert "12345678" not in result  # 原始中间部分不应出现

    def test_mask_phone_with_dashes(self):
        """测试带横杠的手机号"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        text = "电话：138-1234-5678"
        result = processor.mask_phone_number(text)

        assert "138****5678" in result

    def test_mask_phone_with_spaces(self):
        """测试带空格的手机号"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        text = "电话：138 1234 5678"
        result = processor.mask_phone_number(text)

        assert "138****5678" in result

    def test_mask_phone_disabled(self):
        """测试禁用隐私模式"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': False})
        text = "患者联系电话：13812345678"
        result = processor.mask_phone_number(text)

        # 应该保持原样
        assert "13812345678" in result

    def test_mask_phone_empty(self):
        """测试空文本"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        assert processor.mask_phone_number("") == ""
        assert processor.mask_phone_number(None) is None

    def test_mask_phone_no_phone(self):
        """测试不含手机号的文本"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        text = "这是一段没有手机号的普通文本"
        result = processor.mask_phone_number(text)

        assert result == text

    def test_mask_phone_multiple(self):
        """测试多个手机号"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})
        text = "电话1：13812345678，电话2：13923456789"
        result = processor.mask_phone_number(text)

        assert "138****5678" in result
        assert "139****6789" in result

    def test_mask_phone_different_prefixes(self):
        """测试不同运营商的手机号"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True})

        # 移动
        result_移动 = processor.mask_phone_number("移动：13812345678")
        assert "138****5678" in result_移动

        # 联通
        result_联通 = processor.mask_phone_number("联通：18612345678")
        assert "186****5678" in result_联通

        # 电信
        result_电信 = processor.mask_phone_number("电信：19912345678")
        assert "199****5678" in result_电信


class TestAuditTrail:
    """测试审计跟踪功能"""

    def test_audit_trail_record(self):
        """测试审计记录功能"""
        from src.privacy import get_audit_trail

        audit = get_audit_trail()
        audit.clear()  # 清空之前的记录

        audit.record('load', 'patient_id', {'file': 'test.csv'}, 'P001')

        records = audit.get_records()
        assert len(records) == 1
        assert records[0]['operation'] == 'load'
        assert records[0]['data_type'] == 'patient_id'

    def test_audit_trail_summary(self):
        """测试审计摘要功能"""
        from src.privacy import get_audit_trail

        audit = get_audit_trail()
        audit.clear()

        audit.record('load', 'patient_id')
        audit.record('anonymize', 'patient_id')
        audit.record('load', 'patient_id')

        summary = audit.get_summary()
        assert summary['total_operations'] == 3
        assert summary['operations_by_type']['load'] == 2
        assert summary['operations_by_type']['anonymize'] == 1

    def test_audit_trail_clear(self):
        """测试清空审计记录"""
        from src.privacy import get_audit_trail

        audit = get_audit_trail()
        initial_count = len(audit.get_records())
        audit.record('load', 'patient_id')

        assert len(audit.get_records()) == initial_count + 1

        audit.clear()

        assert len(audit.get_records()) == 0

    def test_audit_trail_singleton(self):
        """测试单例模式"""
        from src.privacy import get_audit_trail

        audit1 = get_audit_trail()
        audit2 = get_audit_trail()

        assert audit1 is audit2


class TestPrivacyProcessor:
    """测试隐私处理器"""

    def test_process_record(self):
        """测试记录处理"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': True, 'salt': 'test'})

        record = {
            'patient_id': 'P001',
            'nursing_note': '患者电话：13812345678',
            'temperature': 37.0
        }

        result = processor.process_record(record)

        # 患者ID应该被匿名化
        assert result['patient_id'].startswith('ANON_P')
        assert result['patient_id'] != 'P001'

        # 护理记录中的手机号应该被脱敏
        assert '138****5678' in result['nursing_note']

        # 其他字段保持不变
        assert result['temperature'] == 37.0

    def test_process_record_disabled(self):
        """测试禁用隐私处理的记录处理"""
        from src.privacy import PrivacyProcessor

        processor = PrivacyProcessor({'enabled': False})

        record = {
            'patient_id': 'P001',
            'nursing_note': '患者电话：13812345678',
        }

        result = processor.process_record(record)

        # 应该保持原样
        assert result['patient_id'] == 'P001'
        assert '13812345678' in result['nursing_note']


class TestPrivacyProcessorIntegration:
    """集成测试：与 DataLoader 集成"""

    def test_data_loader_with_privacy(self):
        """测试 DataLoader 启用隐私处理"""
        import os
        import sys

        # 确保可以导入
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

        from src.data_loader import DataLoader

        # 创建带隐私处理的 DataLoader
        loader = DataLoader(enable_privacy_mode=True)

        # 验证隐私配置
        assert loader.enable_privacy_mode is True
        assert loader.privacy_processor is not None

    def test_data_loader_disable_privacy(self):
        """测试 DataLoader 禁用隐私处理"""
        import os
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

        from src.data_loader import DataLoader

        # 创建禁用隐私处理的 DataLoader
        loader = DataLoader(enable_privacy_mode=False)

        assert loader.enable_privacy_mode is False

    def test_set_privacy_mode(self):
        """测试动态切换隐私模式"""
        import os
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

        from src.data_loader import DataLoader

        loader = DataLoader(enable_privacy_mode=True)
        assert loader.is_privacy_enabled() is True

        loader.set_privacy_mode(False)
        assert loader.is_privacy_enabled() is False

        loader.set_privacy_mode(True)
        assert loader.is_privacy_enabled() is True


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_anonymize_patient_id_function(self):
        """测试便捷函数 anonymize_patient_id"""
        from src.privacy import anonymize_patient_id

        result = anonymize_patient_id("P001")
        assert result.startswith('ANON_P')

    def test_mask_phone_number_function(self):
        """测试便捷函数 mask_phone_number"""
        from src.privacy import mask_phone_number

        result = mask_phone_number("电话：13812345678")
        assert "138****5678" in result

    def test_create_privacy_processor(self):
        """测试创建隐私处理器便捷函数"""
        from src.privacy import create_privacy_processor

        processor = create_privacy_processor({'enabled': True})
        assert processor.config['enabled'] is True


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
