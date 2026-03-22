"""
数据验证模块
验证输入数据格式和完整性，生成数据质量报告
"""

import logging
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass
import pandas as pd
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """验证结果"""
    is_valid: bool
    errors: List[str]
    warnings: List[str]

    def __bool__(self) -> bool:
        return self.is_valid


class DataValidator:
    """数据验证器"""

    # 必填字段
    REQUIRED_FIELDS = [
        'patient_id',
        'timestamp',
        'temperature',
        'pulse',
        'respiration',
        'bp_sys',
        'bp_dia',
    ]

    # 可选字段
    OPTIONAL_FIELDS = [
        'in_amount',
        'out_amount',
        'in_out_balance',
        'nursing_note',
        'alert_level',
    ]

    # 数值字段的合理范围
    VALUE_RANGES = {
        'temperature': (35.0, 42.0, '体温 (°C)'),
        'pulse': (30, 200, '脉搏 (次/分)'),
        'respiration': (5, 40, '呼吸 (次/分)'),
        'bp_sys': (60, 250, '收缩压 (mmHg)'),
        'bp_dia': (30, 150, '舒张压 (mmHg)'),
        'in_amount': (0, 10000, '入量 (ml)'),
        'out_amount': (0, 10000, '出量 (ml)'),
        'in_out_balance': (-5000, 5000, '出入量平衡 (ml)'),
    }

    def __init__(self):
        self.validation_errors: List[str] = []
        self.validation_warnings: List[str] = []

    def validate_record(self, record: Dict[str, Any]) -> ValidationResult:
        """
        验证单条记录
        检查必填字段、数据类型、范围
        """
        errors: List[str] = []
        warnings: List[str] = []

        # 1. 检查必填字段
        for field in self.REQUIRED_FIELDS:
            if field not in record or record[field] is None or record[field] == '':
                errors.append(f"缺少必填字段: {field}")

        # 2. 检查数据类型
        # patient_id 应该是字符串
        if 'patient_id' in record and record['patient_id'] is not None:
            if not isinstance(record['patient_id'], (str, int)):
                errors.append(f"patient_id 类型错误: 期望 str 或 int，实际 {type(record['patient_id']).__name__}")

        # timestamp 应该是 datetime 或可转换的字符串
        if 'timestamp' in record and record['timestamp'] is not None:
            if isinstance(record['timestamp'], str):
                try:
                    pd.to_datetime(record['timestamp'])
                except Exception:
                    errors.append(f"timestamp 格式错误: {record['timestamp']}")
            elif not isinstance(record['timestamp'], (datetime, pd.Timestamp)):
                errors.append(f"timestamp 类型错误: 期望 datetime 或 str，实际 {type(record['timestamp']).__name__}")

        # 3. 检查数值范围
        for field, (min_val, max_val, desc) in self.VALUE_RANGES.items():
            if field in record and record[field] is not None and record[field] != '':
                try:
                    value = float(record[field])
                    if value < min_val or value > max_val:
                        errors.append(f"{desc}超出合理范围: {value} (正常范围: {min_val}-{max_val})")
                except (ValueError, TypeError):
                    errors.append(f"{desc}值类型错误: {record[field]}")

        # 4. 业务逻辑检查
        # 舒张压不应高于收缩压
        if 'bp_sys' in record and 'bp_dia' in record:
            bp_sys = record.get('bp_sys')
            bp_dia = record.get('bp_dia')
            if bp_sys is not None and bp_dia is not None:
                try:
                    sys_val = float(bp_sys)
                    dia_val = float(bp_dia)
                    if dia_val >= sys_val:
                        errors.append(f"血压数据逻辑错误: 舒张压({dia_val}) >= 收缩压({sys_val})")
                except (ValueError, TypeError):
                    pass

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )

    def validate_dataset(self, df: pd.DataFrame) -> ValidationResult:
        """
        验证整个数据集
        检查重复、无效值、缺失率
        """
        errors: List[str] = []
        warnings: List[str] = []

        if df is None or df.empty:
            errors.append("数据集为空")
            return ValidationResult(is_valid=False, errors=errors, warnings=warnings)

        total_records = len(df)

        # 1. 检查必需列是否存在
        missing_cols = set(self.REQUIRED_FIELDS) - set(df.columns)
        if missing_cols:
            errors.append(f"缺少必需列: {missing_cols}")

        # 2. 检查重复记录
        if 'patient_id' in df.columns and 'timestamp' in df.columns:
            duplicate_mask = df.duplicated(subset=['patient_id', 'timestamp'], keep=False)
            duplicate_count = duplicate_mask.sum()
            if duplicate_count > 0:
                errors.append(f"发现 {duplicate_count} 条重复记录 (patient_id + timestamp)")

        # 3. 检查缺失率
        for field in self.REQUIRED_FIELDS:
            if field in df.columns:
                missing_count = df[field].isna().sum()
                missing_pct = missing_count / total_records * 100
                if missing_pct > 50:
                    errors.append(f"字段 {field} 缺失率过高: {missing_pct:.1f}% ({missing_count}/{total_records})")
                elif missing_pct > 20:
                    warnings.append(f"字段 {field} 缺失率较高: {missing_pct:.1f}% ({missing_count}/{total_records})")

        # 4. 检查无效值
        for field, (min_val, max_val, desc) in self.VALUE_RANGES.items():
            if field in df.columns:
                try:
                    numeric_values = pd.to_numeric(df[field], errors='coerce')
                    out_of_range = ((numeric_values < min_val) | (numeric_values > max_val)).sum()
                    if out_of_range > 0:
                        pct = out_of_range / total_records * 100
                        errors.append(f"字段 {field} 有 {out_of_range} 条记录超出范围 ({pct:.1f}%)")
                except Exception:
                    pass

        # 5. 检查血压逻辑
        if 'bp_sys' in df.columns and 'bp_dia' in df.columns:
            try:
                bp_sys = pd.to_numeric(df['bp_sys'], errors='coerce')
                bp_dia = pd.to_numeric(df['bp_dia'], errors='coerce')
                invalid_bp = (bp_dia >= bp_sys).sum()
                if invalid_bp > 0:
                    errors.append(f"血压逻辑错误: {invalid_bp} 条记录舒张压 >= 收缩压")
            except Exception:
                pass

        # 6. 检查时间连续性（同一患者）
        if 'patient_id' in df.columns and 'timestamp' in df.columns:
            for patient_id in df['patient_id'].unique():
                patient_df = df[df['patient_id'] == patient_id]
                if len(patient_df) > 1:
                    timestamps = pd.to_datetime(patient_df['timestamp'])
                    time_diffs = timestamps.sort_values().diff()
                    # 检查是否有时间倒退
                    backward = (time_diffs < pd.Timedelta(0)).sum()
                    if backward > 0:
                        warnings.append(f"患者 {patient_id} 有 {backward} 条记录时间倒退")

        return ValidationResult(
            is_valid=len(errors) == 0,
            errors=errors,
            warnings=warnings
        )

    def generate_data_quality_report(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        生成数据质量报告
        """
        if df is None or df.empty:
            return {
                'status': 'error',
                'message': '数据集为空',
                'total_records': 0,
            }

        total_records = len(df)
        report: Dict[str, Any] = {
            'status': 'ok',
            'total_records': total_records,
            'total_patients': df['patient_id'].nunique() if 'patient_id' in df.columns else 0,
            'time_range': {},
            'field_stats': {},
            'data_quality': {},
            'issues': [],
        }

        # 1. 时间范围
        if 'timestamp' in df.columns:
            try:
                timestamps = pd.to_datetime(df['timestamp'])
                report['time_range'] = {
                    'start': timestamps.min().isoformat() if not timestamps.isna().all() else None,
                    'end': timestamps.max().isoformat() if not timestamps.isna().all() else None,
                    'span_days': (timestamps.max() - timestamps.min()).days if not timestamps.isna().all() else 0,
                }
            except Exception:
                pass

        # 2. 字段统计
        all_fields = self.REQUIRED_FIELDS + self.OPTIONAL_FIELDS
        for field in all_fields:
            if field in df.columns:
                total_count = total_records
                missing_count = df[field].isna().sum()
                missing_pct = missing_count / total_count * 100
                valid_count = total_count - missing_count

                field_info: Dict[str, Any] = {
                    'total': total_count,
                    'missing': missing_count,
                    'missing_pct': round(missing_pct, 2),
                    'valid': valid_count,
                }

                # 数值字段额外统计
                if field in self.VALUE_RANGES:
                    try:
                        numeric_values = pd.to_numeric(df[field], errors='coerce')
                        field_info.update({
                            'min': float(numeric_values.min()) if not numeric_values.isna().all() else None,
                            'max': float(numeric_values.max()) if not numeric_values.isna().all() else None,
                            'mean': float(numeric_values.mean()) if not numeric_values.isna().all() else None,
                            'std': float(numeric_values.std()) if not numeric_values.isna().all() else None,
                        })
                        # 超出范围的统计
                        min_val, max_val, _ = self.VALUE_RANGES[field]
                        out_of_range = ((numeric_values < min_val) | (numeric_values > max_val)).sum()
                        field_info['out_of_range'] = int(out_of_range)
                    except Exception:
                        pass

                # 非空唯一值统计
                if field in ['patient_id', 'nursing_note', 'alert_level']:
                    unique_values = df[field].dropna().unique()
                    field_info['unique_count'] = len(unique_values)
                    if field == 'alert_level':
                        field_info['unique_values'] = unique_values.tolist()

                report['field_stats'][field] = field_info

        # 3. 数据质量评分
        quality_score: float = 100.0
        issues: List[str] = []

        # 缺失率扣分
        for field in self.REQUIRED_FIELDS:
            if field in df.columns:
                missing_pct = df[field].isna().sum() / total_records * 100
                if missing_pct > 20:
                    quality_score -= (missing_pct - 20) * 0.5
                    issues.append(f"字段 {field} 缺失率较高 ({missing_pct:.1f}%)")

        # 重复记录扣分
        if 'patient_id' in df.columns and 'timestamp' in df.columns:
            dup_count = df.duplicated(subset=['patient_id', 'timestamp']).sum()
            if dup_count > 0:
                quality_score -= dup_count / total_records * 50
                issues.append(f"存在 {dup_count} 条重复记录")

        report['data_quality'] = {
            'score': max(0, round(quality_score, 1)),
            'grade': self._score_to_grade(quality_score),
            'issues': issues,
        }

        return report

    def _score_to_grade(self, score: float) -> str:
        """根据分数返回等级"""
        if score >= 90:
            return 'A'
        elif score >= 80:
            return 'B'
        elif score >= 70:
            return 'C'
        elif score >= 60:
            return 'D'
        else:
            return 'F'


def validate_record(record: Dict[str, Any]) -> ValidationResult:
    """便捷函数：验证单条记录"""
    validator = DataValidator()
    return validator.validate_record(record)


def validate_dataset(df: pd.DataFrame) -> ValidationResult:
    """便捷函数：验证数据集"""
    validator = DataValidator()
    return validator.validate_dataset(df)


def generate_data_quality_report(df: pd.DataFrame) -> Dict[str, Any]:
    """便捷函数：生成数据质量报告"""
    validator = DataValidator()
    return validator.generate_data_quality_report(df)