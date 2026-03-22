"""
护理记录数据加载器
支持加载 CSV/JSON 格式的护理记录，支持字段映射和基础数据清洗
支持隐私处理（患者ID匿名化、手机号脱敏）
"""

import csv
import json
import pandas as pd
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

# 尝试导入隐私模块
try:
    from .privacy import PrivacyProcessor, get_audit_trail
    PRIVACY_AVAILABLE = True
except ImportError:
    try:
        from privacy import PrivacyProcessor, get_audit_trail
        PRIVACY_AVAILABLE = True
    except ImportError:
        PRIVACY_AVAILABLE = False
        logger.warning("隐私模块不可用，隐私处理功能将被禁用")


class DataLoader:
    """护理记录数据加载器"""

    # 标准字段定义
    REQUIRED_COLUMNS = [
        'patient_id',
        'timestamp',
        'temperature',
        'pulse',
        'respiration',
        'bp_sys',
        'bp_dia',
    ]

    OPTIONAL_COLUMNS = [
        'in_amount',
        'out_amount',
        'in_out_balance',
        'nursing_note',
        'alert_level',
    ]

    # 列名映射表（支持多种命名方式）
    COLUMN_MAPPINGS = {
        'patient_id': ['patient_id', 'patientid', 'patient_id', 'pid', 'id'],
        'timestamp': ['timestamp', 'time', 'record_time', 'datetime', 'record_datetime'],
        'temperature': ['temperature', 'temp', 'body_temp', '体温'],
        'pulse': ['pulse', 'heart_rate', 'hr', '脉搏'],
        'respiration': ['respiration', 'resp', 'breath', '呼吸'],
        'bp_sys': ['bp_sys', 'systolic', 'bp_systolic', '收缩压'],
        'bp_dia': ['bp_dia', 'diastolic', 'bp_diastolic', '舒张压'],
        'in_amount': ['in_amount', 'inflow', 'intake', '入量'],
        'out_amount': ['out_amount', 'outflow', 'output', '出量'],
        'in_out_balance': ['in_out_balance', 'balance', '出入量平衡'],
        'nursing_note': ['nursing_note', 'note', 'nursing_record', '护理记录'],
        'alert_level': ['alert_level', 'alert', 'level', '告警级别'],
    }

    def __init__(self, enable_privacy_mode: bool = True, privacy_config: Optional[Dict[str, Any]] = None):
        """
        初始化数据加载器

        Args:
            enable_privacy_mode: 是否启用隐私保护（默认 True）
            privacy_config: 隐私配置字典
        """
        self.data: Optional[pd.DataFrame] = None
        self.column_mapping: Dict[str, str] = {}
        self.validation_errors: List[str] = []
        self.enable_privacy_mode = enable_privacy_mode
        self.privacy_config = privacy_config or {}
        self.privacy_processor: Optional['PrivacyProcessor'] = None

        # 初始化隐私处理器
        if self.enable_privacy_mode and PRIVACY_AVAILABLE:
            self.privacy_processor = PrivacyProcessor(self.privacy_config)
            logger.info("隐私处理模块已启用")

    def load_csv(self, file_path: str, encoding: str = 'utf-8') -> pd.DataFrame:
        """加载 CSV 文件"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        logger.info(f"正在加载 CSV 文件: {file_path}")

        # 读取 CSV
        try:
            df = pd.read_csv(file_path, encoding=encoding)
        except UnicodeDecodeError:
            # 尝试其他编码
            df = pd.read_csv(file_path, encoding='gbk')

        # 应用列名映射
        df = self._apply_column_mapping(df)

        # 验证数据
        self._validate_schema(df)

        # 数据清洗
        df = self._clean_data(df)

        self.data = df
        logger.info(f"成功加载 {len(df)} 条记录")

        # 应用隐私处理
        if self.enable_privacy_mode:
            self.data = self._apply_privacy_processing(self.data)

        return df

    def load_json(self, file_path: str) -> pd.DataFrame:
        """加载 JSON 文件"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        logger.info(f"正在加载 JSON 文件: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 支持多种 JSON 格式
        if isinstance(data, list):
            records = data
        elif isinstance(data, dict):
            # 如果是包含 records 键的字典
            if 'records' in data:
                records = data['records']
            elif 'data' in data:
                records = data['data']
            else:
                records = [data]
        else:
            raise ValueError(f"不支持的 JSON 格式: {type(data)}")

        df = pd.DataFrame(records)

        # 应用列名映射
        df = self._apply_column_mapping(df)

        # 验证数据
        self._validate_schema(df)

        # 数据清洗
        df = self._clean_data(df)

        self.data = df
        logger.info(f"成功加载 {len(df)} 条记录")

        # 应用隐私处理
        if self.enable_privacy_mode:
            self.data = self._apply_privacy_processing(self.data)

        return df

    def _apply_column_mapping(self, df: pd.DataFrame) -> pd.DataFrame:
        """自动检测并应用列名映射"""
        self.column_mapping = {}

        # 创建反向映射表（实际列名 -> 标准列名）
        reverse_mapping: Dict[str, str] = {}
        for standard_name, aliases in self.COLUMN_MAPPINGS.items():
            for alias in aliases:
                reverse_mapping[alias.lower()] = standard_name

        # 标准化列名
        new_columns = {}
        for col in df.columns:
            col_lower = col.lower().strip()
            if col_lower in reverse_mapping:
                new_columns[col] = reverse_mapping[col_lower]
                self.column_mapping[col] = reverse_mapping[col_lower]

        # 重命名列
        df = df.rename(columns=new_columns)

        # 检查必需列是否存在
        missing_cols = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_cols:
            logger.warning(f"缺少必需列: {missing_cols}")

        return df

    def _validate_schema(self, df: pd.DataFrame) -> bool:
        """验证数据模式"""
        self.validation_errors = []

        # 检查必需列
        missing_required = set(self.REQUIRED_COLUMNS) - set(df.columns)
        if missing_required:
            self.validation_errors.append(f"缺少必需列: {missing_required}")
            logger.error(f"数据验证失败: 缺少必需列 {missing_required}")
            return False

        # 检查 patient_id
        if 'patient_id' in df.columns and df['patient_id'].isna().all():
            self.validation_errors.append("patient_id 全部为空")
            logger.error("数据验证失败: patient_id 全部为空")
            return False

        # 检查 timestamp
        if 'timestamp' in df.columns:
            try:
                pd.to_datetime(df['timestamp'])
            except Exception as e:
                self.validation_errors.append(f"timestamp 格式错误: {e}")
                logger.error(f"数据验证失败: timestamp 格式错误 - {e}")
                return False

        logger.info("数据模式验证通过")
        return True

    def validate_schema(self, df: Optional[pd.DataFrame] = None) -> bool:
        """公开的验证方法"""
        if df is None:
            df = self.data
        if df is None:
            return False
        return self._validate_schema(df)

    def _clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """基础数据清洗"""
        # 复制数据框避免修改原始数据
        df = df.copy()

        # 1. 日期时间解析
        if 'timestamp' in df.columns:
            df['timestamp'] = pd.to_datetime(df['timestamp'], errors='coerce')

        # 2. 数值列处理
        numeric_columns = ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia',
                          'in_amount', 'out_amount', 'in_out_balance']

        for col in numeric_columns:
            if col in df.columns:
                # 转换为数值，无法转换的设为 NaN
                df[col] = pd.to_numeric(df[col], errors='coerce')

                # 标记异常值（超出合理范围的标记为 NaN）
                df = self._mark_outliers(df, col)

        # 3. 缺失值处理
        # 对于生命体征，缺失值保持为 NaN（便于后续处理）
        # 对于 patient_id，删除缺失记录
        if 'patient_id' in df.columns:
            df = df.dropna(subset=['patient_id'])

        # 4. 按 patient_id 和 timestamp 排序
        if 'patient_id' in df.columns and 'timestamp' in df.columns:
            df = df.sort_values(['patient_id', 'timestamp'])
            df = df.reset_index(drop=True)

        logger.info(f"数据清洗完成: {len(df)} 条有效记录")
        return df

    def _mark_outliers(self, df: pd.DataFrame, column: str) -> pd.DataFrame:
        """标记异常值"""
        if column not in df.columns:
            return df

        # 定义合理范围
        normal_ranges = {
            'temperature': (35.0, 42.0),  # 体温: 35-42°C
            'pulse': (30, 200),            # 脉搏: 30-200 次/分
            'respiration': (5, 40),       # 呼吸: 5-40 次/分
            'bp_sys': (60, 250),          # 收缩压: 60-250 mmHg
            'bp_dia': (30, 150),          # 舒张压: 30-150 mmHg
            'in_amount': (0, 10000),      # 入量: 0-10000 ml
            'out_amount': (0, 10000),     # 出量: 0-10000 ml
            'in_out_balance': (-5000, 5000),  # 出入量平衡: -5000 to 5000 ml
        }

        if column in normal_ranges:
            min_val, max_val = normal_ranges[column]
            # 超出范围的标记为 NaN（异常值）
            df.loc[(df[column] < min_val) | (df[column] > max_val), column] = pd.NA

        return df

    def get_data(self) -> Optional[pd.DataFrame]:
        """获取加载的数据"""
        return self.data

    def get_patients(self) -> List[str]:
        """获取所有患者ID"""
        if self.data is None:
            return []
        if 'patient_id' in self.data.columns:
            return self.data['patient_id'].unique().tolist()
        return []

    def get_patient_data(self, patient_id: str) -> pd.DataFrame:
        """获取指定患者的数据"""
        if self.data is None:
            return pd.DataFrame()
        return self.data[self.data['patient_id'] == patient_id].copy()

    def get_column_mapping(self) -> Dict[str, str]:
        """获取列名映射关系"""
        return self.column_mapping.copy()

    def get_validation_errors(self) -> List[str]:
        """获取验证错误列表"""
        return self.validation_errors.copy()

    def get_data_quality_summary(self) -> Dict[str, Any]:
        """获取数据质量摘要"""
        if self.data is None:
            return {}

        summary: Dict[str, Any] = {
            'total_records': len(self.data),
            'total_patients': self.data['patient_id'].nunique() if 'patient_id' in self.data.columns else 0,
            'missing_values': dict(),
            'data_types': dict(),
        }

        # 缺失值统计
        for col in self.data.columns:
            missing_count = self.data[col].isna().sum()
            if missing_count > 0:
                summary['missing_values'][col] = {
                    'count': int(missing_count),
                    'percentage': round(missing_count / len(self.data) * 100, 2)
                }

        # 数据类型
        for col in self.data.columns:
            summary['data_types'][col] = str(self.data[col].dtype)

        return summary

    def validate_data(self) -> bool:
        """
        使用 DataValidator 验证数据集
        检查重复、无效值、缺失率等
        返回: 验证是否通过
        """
        if self.data is None:
            logger.error("数据未加载，无法验证")
            return False

        # 动态导入避免循环依赖
        try:
            from validators import DataValidator
        except ImportError:
            from .validators import DataValidator

        validator = DataValidator()
        result = validator.validate_dataset(self.data)

        if not result.is_valid:
            logger.error(f"数据验证失败: {result.errors}")
            self.validation_errors.extend(result.errors)

        if result.warnings:
            logger.warning(f"数据验证警告: {result.warnings}")
            self.validation_errors.extend(result.warnings)

        return result.is_valid

    def get_full_quality_report(self) -> Dict[str, Any]:
        """
        生成完整的数据质量报告
        包含字段统计、数据质量评分等
        """
        if self.data is None:
            return {'status': 'error', 'message': '数据未加载'}

        # 动态导入避免循环依赖
        try:
            from validators import generate_data_quality_report
        except ImportError:
            from .validators import generate_data_quality_report

        return generate_data_quality_report(self.data)

    def _apply_privacy_processing(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        应用隐私处理：匿名化患者ID、脱敏手机号

        Args:
            df: 原始 DataFrame

        Returns:
            应用隐私处理后的 DataFrame
        """
        if df is None or df.empty:
            return df

        if not PRIVACY_AVAILABLE or self.privacy_processor is None:
            logger.warning("隐私处理器不可用，跳过隐私处理")
            return df

        logger.info("正在应用隐私处理...")

        # 复制数据框避免修改原始数据
        df = df.copy()

        # 1. 匿名化患者ID
        if 'patient_id' in df.columns:
            original_ids = df['patient_id'].copy()
            df['patient_id'] = df['patient_id'].apply(
                lambda x: self.privacy_processor.anonymize_patient_id(str(x)) if pd.notna(x) else x
            )
            # 记录审计
            self.privacy_processor.audit.record(
                'batch_anonymize', 'patient_id',
                {'count': len(df), 'sample_original': str(original_ids.iloc[0]) if len(original_ids) > 0 else None}
            )

        # 2. 脱敏护理记录文本中的手机号
        if 'nursing_note' in df.columns:
            df['nursing_note'] = df['nursing_note'].apply(
                lambda x: self.privacy_processor.mask_phone_number(str(x)) if pd.notna(x) else x
            )

        logger.info("隐私处理完成")
        return df

    def get_privacy_audit_trail(self) -> Optional[Dict[str, Any]]:
        """
        获取隐私处理审计跟踪记录

        Returns:
            审计摘要字典，如果隐私模块不可用则返回 None
        """
        if not PRIVACY_AVAILABLE:
            return None

        audit = get_audit_trail()
        return audit.get_summary()

    def set_privacy_mode(self, enabled: bool) -> None:
        """
        设置隐私模式开关

        Args:
            enabled: 是否启用隐私模式
        """
        self.enable_privacy_mode = enabled
        if enabled and PRIVACY_AVAILABLE and self.privacy_processor is None:
            self.privacy_processor = PrivacyProcessor(self.privacy_config)
        logger.info(f"隐私模式已{'启用' if enabled else '禁用'}")

    def is_privacy_enabled(self) -> bool:
        """
        检查隐私模式是否启用

        Returns:
            是否启用隐私模式
        """
        return self.enable_privacy_mode


def load_nursing_records(file_path: str, file_format: Optional[str] = None) -> pd.DataFrame:
    """便捷函数：加载护理记录"""
    loader = DataLoader()

    if file_format is None:
        file_format = Path(file_path).suffix.lower()

    if file_format == '.csv' or file_format == 'csv':
        return loader.load_csv(file_path)
    elif file_format == '.json' or file_format == 'json':
        return loader.load_json(file_path)
    else:
        raise ValueError(f"不支持的文件格式: {file_format}")
