"""
导出模块单元测试
"""

import json
import os
import pytest
import tempfile
from datetime import datetime

import pandas as pd

from src.exporter import (
    Exporter,
    export_alerts_csv,
    export_alerts_excel,
    export_full_report_json,
    _make_serializable,
    _format_datetime,
    _format_value
)


# ============== 测试辅助函数 ==============

def create_sample_alerts() -> list:
    """创建示例告警数据"""
    return [
        {
            'rule_id': 'rule_1',
            'rule_name': '体温过高',
            'severity': 'high',
            'triggered_at': datetime(2026, 3, 16, 10, 30, 0),
            'details': {
                'indicator': 'temperature',
                'value': 39.2,
                'threshold': 38.5,
                'operator': '>',
                'duration_hours': 2.5
            }
        },
        {
            'rule_id': 'rule_3',
            'rule_name': '舒张压异常',
            'severity': 'medium',
            'triggered_at': datetime(2026, 3, 16, 14, 0, 0),
            'details': {
                'indicator': 'bp_dia',
                'value': 105.0,
                'conditions': [
                    {'operator': '>', 'threshold': 100},
                    {'operator': '<', 'threshold': 60}
                ]
            }
        },
        {
            'rule_id': 'rule_5',
            'rule_name': '收缩压急剧下降',
            'severity': 'high',
            'triggered_at': datetime(2026, 3, 16, 16, 45, 0),
            'details': {
                'indicator': 'bp_sys',
                'start_value': 140.0,
                'end_value': 115.0,
                'change': -25.0,
                'direction': 'decrease'
            }
        }
    ]


def create_sample_analysis_result() -> dict:
    """创建示例分析结果"""
    return {
        'patient_id': 'P001',
        'time_range': {
            'start': datetime(2026, 3, 10, 8, 0, 0),
            'end': datetime(2026, 3, 16, 20, 0, 0)
        },
        'alert_count': 3,
        'risk_level': '高',
        'alerts': create_sample_alerts(),
        'anomaly_score': 0.75,
        'vital_stats': {
            'temperature': {'min': 36.2, 'max': 39.2, 'mean': 37.1},
            'pulse': {'min': 68, 'max': 130, 'mean': 82}
        }
    }


# ============== 测试辅助函数 ==============

class TestFormatHelpers:
    """测试格式化辅助函数"""

    def test_format_datetime_with_datetime(self):
        """测试格式化 datetime 对象"""
        dt = datetime(2026, 3, 16, 10, 30, 0)
        result = _format_datetime(dt)
        assert result == '2026-03-16 10:30:00'

    def test_format_datetime_with_pandas_timestamp(self):
        """测试格式化 pandas Timestamp"""
        ts = pd.Timestamp('2026-03-16 10:30:00')
        result = _format_datetime(ts)
        assert result == '2026-03-16 10:30:00'

    def test_format_datetime_with_none(self):
        """测试格式化 None"""
        result = _format_datetime(None)
        assert result == ''

    def test_format_datetime_with_string(self):
        """测试格式化字符串"""
        result = _format_datetime('not a date')
        assert result == 'not a date'

    def test_format_value_with_float(self):
        """测试格式化浮点数"""
        result = _format_value(39.256)
        assert result == '39.26'

    def test_format_value_with_int(self):
        """测试格式化整数"""
        result = _format_value(100)
        assert result == '100'

    def test_format_value_with_none(self):
        """测试格式化 None"""
        result = _format_value(None)
        assert result == ''


class TestMakeSerializable:
    """测试可序列化转换"""

    def test_make_serializable_with_datetime(self):
        """测试 datetime 转换"""
        dt = datetime(2026, 3, 16, 10, 30, 0)
        result = _make_serializable(dt)
        assert result == '2026-03-16T10:30:00'

    def test_make_serializable_with_dataframe(self):
        """测试 DataFrame 转换"""
        df = pd.DataFrame({'a': [1, 2], 'b': [3, 4]})
        result = _make_serializable(df)
        assert isinstance(result, list)
        assert len(result) == 2

    def test_make_serializable_with_list(self):
        """测试列表转换"""
        data = [1, '2', datetime(2026, 3, 16)]
        result = _make_serializable(data)
        assert result == [1, '2', '2026-03-16T00:00:00']

    def test_make_serializable_with_dict(self):
        """测试字典转换"""
        data = {'key': 'value', 'date': datetime(2026, 3, 16)}
        result = _make_serializable(data)
        assert result['key'] == 'value'
        assert result['date'] == '2026-03-16T00:00:00'


# ============== 测试 CSV 导出 ==============

class TestExportAlertsCsv:
    """测试 CSV 导出功能"""

    def test_export_alerts_csv_basic(self):
        """测试基本 CSV 导出"""
        alerts = create_sample_alerts()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            export_alerts_csv(alerts, output_path)

            # 验证文件存在
            assert os.path.exists(output_path)

            # 验证内容
            df = pd.read_csv(output_path, encoding='utf-8-sig')
            assert len(df) == 3
            assert 'rule_id' in df.columns
            assert 'rule_name' in df.columns
            assert 'severity' in df.columns

            # 验证数据
            assert df.loc[0, 'rule_id'] == 'rule_1'
            assert df.loc[0, 'severity'] == 'high'
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_export_alerts_csv_empty(self):
        """测试空告警列表导出"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            export_alerts_csv([], output_path)

            # 验证文件存在但为空
            assert os.path.exists(output_path)

            df = pd.read_csv(output_path, encoding='utf-8-sig')
            assert len(df) == 0
            assert list(df.columns) == ['rule_id', 'rule_name', 'severity', 'triggered_at', 'indicator', 'value', 'details']
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_export_alerts_csv_creates_directory(self):
        """测试自动创建目录"""
        alerts = create_sample_alerts()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'subdir', 'alerts.csv')

            export_alerts_csv(alerts, output_path)

            assert os.path.exists(output_path)

            df = pd.read_csv(output_path, encoding='utf-8-sig')
            assert len(df) == 3


# ============== 测试 Excel 导出 ==============

class TestExportAlertsExcel:
    """测试 Excel 导出功能"""

    def test_export_alerts_excel_basic(self):
        """测试基本 Excel 导出"""
        alerts = create_sample_alerts()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.xlsx', delete=False) as f:
            output_path = f.name

        try:
            export_alerts_excel(alerts, output_path)

            # 验证文件存在
            assert os.path.exists(output_path)

            # 验证内容
            df = pd.read_excel(output_path, sheet_name='告警列表')
            assert len(df) == 3
            assert '规则ID' in df.columns
            assert '规则名称' in df.columns

            # 验证数据
            assert df.loc[0, '规则ID'] == 'rule_1'
            assert df.loc[0, '严重程度'] == 'high'
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_export_alerts_excel_empty(self):
        """测试空告警列表导出"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.xlsx', delete=False) as f:
            output_path = f.name

        try:
            export_alerts_excel([], output_path)

            # 验证文件存在
            assert os.path.exists(output_path)

            # 验证工作表存在
            xl = pd.ExcelFile(output_path)
            assert '告警列表' in xl.sheet_names
            xl.close()
        finally:
            if os.path.exists(output_path):
                try:
                    os.unlink(output_path)
                except PermissionError:
                    pass  # Windows 下文件可能仍被占用

    def test_export_alerts_excel_has_summary_sheet(self):
        """测试告警摘要工作表"""
        alerts = create_sample_alerts()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.xlsx', delete=False) as f:
            output_path = f.name

        try:
            export_alerts_excel(alerts, output_path)

            xl = pd.ExcelFile(output_path)
            assert '告警摘要' in xl.sheet_names
            xl.close()
        finally:
            if os.path.exists(output_path):
                try:
                    os.unlink(output_path)
                except PermissionError:
                    pass  # Windows 下文件可能仍被占用


# ============== 测试 JSON 导出 ==============

class TestExportFullReportJson:
    """测试 JSON 导出功能"""

    def test_export_full_report_json_basic(self):
        """测试基本 JSON 导出"""
        result = create_sample_analysis_result()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            export_full_report_json(result, output_path)

            # 验证文件存在
            assert os.path.exists(output_path)

            # 验证内容可解析
            with open(output_path, 'r', encoding='utf-8') as f:
                loaded = json.load(f)

            assert loaded['patient_id'] == 'P001'
            assert loaded['alert_count'] == 3
            assert loaded['risk_level'] == '高'
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_export_full_report_json_datetime_serialization(self):
        """测试 datetime 序列化"""
        result = create_sample_analysis_result()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            export_full_report_json(result, output_path)

            with open(output_path, 'r', encoding='utf-8') as f:
                loaded = json.load(f)

            # 验证 datetime 被正确序列化为 ISO 格式字符串
            assert 'T' in loaded['time_range']['start']
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_export_full_report_json_creates_directory(self):
        """测试自动创建目录"""
        result = create_sample_analysis_result()

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, 'subdir', 'report.json')

            export_full_report_json(result, output_path)

            assert os.path.exists(output_path)


# ============== 测试 Exporter 类 ==============

class TestExporterClass:
    """测试 Exporter 类"""

    def test_exporter_export_alerts_csv(self):
        """测试 Exporter 导出 CSV"""
        exporter = Exporter()
        alerts = create_sample_alerts()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            exporter.export_alerts(alerts, output_path, format='csv')

            assert exporter.last_export_path == output_path
            assert os.path.exists(output_path)

            df = pd.read_csv(output_path, encoding='utf-8-sig')
            assert len(df) == 3
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_exporter_export_alerts_excel(self):
        """测试 Exporter 导出 Excel"""
        exporter = Exporter()
        alerts = create_sample_alerts()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.xlsx', delete=False) as f:
            output_path = f.name

        try:
            exporter.export_alerts(alerts, output_path, format='excel')

            assert exporter.last_export_path == output_path
            assert os.path.exists(output_path)
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_exporter_export_analysis_result(self):
        """测试 Exporter 导出分析结果"""
        exporter = Exporter()
        result = create_sample_analysis_result()

        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
            output_path = f.name

        try:
            exporter.export_analysis_result(result, output_path)

            assert exporter.last_export_path == output_path
            assert os.path.exists(output_path)

            with open(output_path, 'r', encoding='utf-8') as f:
                loaded = json.load(f)

            assert loaded['patient_id'] == 'P001'
        finally:
            if os.path.exists(output_path):
                os.unlink(output_path)

    def test_exporter_invalid_format(self):
        """测试 Exporter 无效格式"""
        exporter = Exporter()

        with pytest.raises(ValueError) as excinfo:
            exporter.export_alerts([], '/tmp/test.csv', format='invalid')

        assert '不支持' in str(excinfo.value)


# ============== 运行测试 ==============

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
