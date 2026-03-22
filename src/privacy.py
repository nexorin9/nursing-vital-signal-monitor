"""
数据隐私处理模块
提供患者ID匿名化、手机号脱敏、数据处理审计跟踪功能
确保数据处理合规
"""

import hashlib
import re
import logging
from datetime import datetime
from typing import Optional, List, Dict, Any, Callable
from functools import wraps
import json

logger = logging.getLogger(__name__)


# 隐私配置
DEFAULT_PRIVACY_CONFIG = {
    'enabled': True,  # 默认启用隐私保护
    'hash_algorithm': 'sha256',  # 哈希算法
    'salt': '',  # 盐值（可通过环境变量或配置文件设置）
    'audit_enabled': True,  # 审计跟踪默认启用
}


class AuditTrail:
    """审计跟踪器 - 记录所有数据处理操作"""

    _instance: Optional['AuditTrail'] = None
    _records: List[Dict[str, Any]] = []

    def __new__(cls) -> 'AuditTrail':
        """单例模式"""
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._records = []
        return cls._instance

    def record(
        self,
        operation: str,
        data_type: str,
        details: Optional[Dict[str, Any]] = None,
        patient_id: Optional[str] = None,
    ) -> None:
        """
        记录一条审计日志

        Args:
            operation: 操作类型（如 'load', 'anonymize', 'export'）
            data_type: 数据类型（如 'patient_id', 'phone_number', 'full_record'）
            details: 操作详情
            patient_id: 患者ID（如果是原始ID会记录匿名前的ID）
        """
        record = {
            'timestamp': datetime.now().isoformat(),
            'operation': operation,
            'data_type': data_type,
            'details': details or {},
            'patient_id': patient_id,  # 可能是原始ID，用于审计
        }
        self._records.append(record)
        logger.debug(f"审计记录: {operation} - {data_type}")

    def get_records(self) -> List[Dict[str, Any]]:
        """获取所有审计记录"""
        return self._records.copy()

    def clear(self) -> None:
        """清空审计记录"""
        self._records.clear()
        logger.debug("审计记录已清空")

    def get_summary(self) -> Dict[str, Any]:
        """获取审计摘要"""
        if not self._records:
            return {'total_operations': 0}

        operations = {}
        for record in self._records:
            op = record['operation']
            operations[op] = operations.get(op, 0) + 1

        return {
            'total_operations': len(self._records),
            'operations_by_type': operations,
            'first_record': self._records[0]['timestamp'] if self._records else None,
            'last_record': self._records[-1]['timestamp'] if self._records else None,
        }

    def export_to_json(self, file_path: str) -> None:
        """导出审计记录到 JSON 文件"""
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump({
                'export_time': datetime.now().isoformat(),
                'summary': self.get_summary(),
                'records': self._records,
            }, f, ensure_ascii=False, indent=2)
        logger.info(f"审计记录已导出到: {file_path}")


def get_audit_trail() -> AuditTrail:
    """获取审计跟踪器单例"""
    return AuditTrail()


def audit_operation(
    operation: str,
    data_type: str = 'unknown',
) -> Callable:
    """
    审计操作装饰器

    Args:
        operation: 操作名称
        data_type: 数据类型
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        def wrapper(*args, **kwargs):
            audit = get_audit_trail()

            # 尝试从参数中提取患者ID
            patient_id = None
            if args:
                # 假设第一个参数是 patient_id 或包含 patient_id 的数据
                if isinstance(args[0], str) and 'patient' in str(args[0]).lower():
                    patient_id = args[0]

            audit.record(operation, data_type, {
                'function': func.__name__,
                'args': str(args)[:200],  # 限制长度
            }, patient_id)

            return func(*args, **kwargs)
        return wrapper
    return decorator


class PrivacyProcessor:
    """隐私数据处理器"""

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        初始化隐私处理器

        Args:
            config: 隐私配置，包含 enabled, hash_algorithm, salt, audit_enabled
        """
        self.config = {**DEFAULT_PRIVACY_CONFIG, **(config or {})}
        self.audit = get_audit_trail()

    def anonymize_patient_id(
        self,
        patient_id: str,
        use_salt: bool = True,
    ) -> str:
        """
        对患者ID进行匿名化处理（哈希处理）

        Args:
            patient_id: 原始患者ID
            use_salt: 是否使用盐值

        Returns:
            匿名化后的患者ID（哈希值前16位 + 原ID类型前缀）
        """
        if not self.config.get('enabled', True):
            self.audit.record('anonymize_skip', 'patient_id', {'reason': 'privacy_disabled'}, patient_id)
            return patient_id

        if not patient_id:
            return patient_id

        # 记录审计
        self.audit.record('anonymize', 'patient_id', {
            'original_id': patient_id,
            'use_salt': use_salt,
        }, patient_id)

        # 构建哈希输入
        salt = self.config.get('salt', '') if use_salt else ''
        hash_input = f"{salt}{patient_id}".encode('utf-8')

        # 使用配置的哈希算法
        algorithm = self.config.get('hash_algorithm', 'sha256')
        if algorithm == 'sha256':
            hash_result = hashlib.sha256(hash_input).hexdigest()
        elif algorithm == 'sha384':
            hash_result = hashlib.sha384(hash_input).hexdigest()
        elif algorithm == 'sha512':
            hash_result = hashlib.sha512(hash_input).hexdigest()
        elif algorithm == 'md5':
            hash_result = hashlib.md5(hash_input).hexdigest()
        else:
            # 默认使用 sha256
            hash_result = hashlib.sha256(hash_input).hexdigest()

        # 提取哈希前16位作为匿名ID
        anonymized = hash_result[:16]

        # 添加类型前缀便于识别（如 P001 -> ANON_P_xxxx）
        if patient_id.startswith('P') or patient_id.startswith('p'):
            prefix = 'ANON_P'
        elif patient_id.startswith('M') or patient_id.startswith('m'):
            prefix = 'ANON_M'
        else:
            prefix = 'ANON'

        return f"{prefix}_{anonymized}"

    def mask_phone_number(self, text: str) -> str:
        """
        脱敏手机号

        识别并脱敏文本中的手机号，保留前三位和后四位

        Args:
            text: 包含手机号的文本

        Returns:
            脱敏后的文本
        """
        if not self.config.get('enabled', True):
            self.audit.record('mask_phone_skip', 'phone_number', {'reason': 'privacy_disabled'})
            return text

        if not text:
            return text

        # 中国手机号正则：1开头11位数字
        # 支持各种格式：13812345678, 138-1234-5678, 138 1234 5678 等
        phone_pattern = r'(1[3-9]\d{1})[-\s]?(\d{4})[-\s]?(\d{4})'

        def mask_match(match: re.Match) -> str:
            original = match.group(0)
            first_three = match.group(1)
            last_four = match.group(3)
            masked = f"{first_three}****{last_four}"

            # 记录审计
            self.audit.record('mask', 'phone_number', {
                'original_length': len(original),
                'masked': masked,
            })

            return masked

        result = re.sub(phone_pattern, mask_match, text)

        # 如果文本中有手机号变化，记录审计
        if result != text:
            self.audit.record('mask_phone', 'phone_number', {
                'text_length': len(text),
            })

        return result

    def mask_all_phones_in_dataset(self, text_field: str) -> str:
        """
        批量脱敏数据集中的手机号（便捷方法）

        Args:
            text_field: 可能包含手机号的文本字段

        Returns:
            脱敏后的文本
        """
        return self.mask_phone_number(text_field)

    def process_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        """
        处理单条记录，应用隐私保护

        Args:
            record: 原始记录

        Returns:
            处理后的记录
        """
        if not self.config.get('enabled', True):
            return record

        processed = record.copy()

        # 匿名化患者ID
        if 'patient_id' in processed and processed['patient_id']:
            original_id = processed['patient_id']
            processed['patient_id'] = self.anonymize_patient_id(original_id)
            self.audit.record('process_record', 'patient_id', {
                'original_id': original_id,
                'anonymized_id': processed['patient_id'],
            }, original_id)

        # 脱敏护理记录文本中的手机号
        if 'nursing_note' in processed and processed['nursing_note']:
            original_note = processed['nursing_note']
            processed['nursing_note'] = self.mask_phone_number(original_note)
            if original_note != processed['nursing_note']:
                self.audit.record('process_record', 'nursing_note', {
                    'phone_masked': True,
                })

        return processed


def create_privacy_processor(config: Optional[Dict[str, Any]] = None) -> PrivacyProcessor:
    """
    创建隐私处理器便捷函数

    Args:
        config: 隐私配置

    Returns:
        PrivacyProcessor 实例
    """
    return PrivacyProcessor(config)


def anonymize_patient_id(patient_id: str, config: Optional[Dict[str, Any]] = None) -> str:
    """
    匿名化患者ID便捷函数

    Args:
        patient_id: 原始患者ID
        config: 隐私配置

    Returns:
        匿名化后的患者ID
    """
    processor = PrivacyProcessor(config)
    return processor.anonymize_patient_id(patient_id)


def mask_phone_number(text: str, config: Optional[Dict[str, Any]] = None) -> str:
    """
    脱敏手机号便捷函数

    Args:
        text: 包含手机号的文本
        config: 隐私配置

    Returns:
        脱敏后的文本
    """
    processor = PrivacyProcessor(config)
    return processor.mask_phone_number(text)
