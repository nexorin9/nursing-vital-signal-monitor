"""
报告生成器单元测试
"""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from pathlib import Path
import tempfile
import os

from src.report_generator import ReportGenerator


# ============== 测试数据生成辅助函数 ==============

def create_test_patient_data() -> pd.DataFrame:
    """创建测试用患者数据"""
    patient_id = "P001"
    base_time = datetime(2026, 3, 20, 8, 0, 0)

    records = []
    for i in range(48):  # 48小时数据，每小时1条
        ts = base_time + timedelta(hours=i)
        records.append({
            'patient_id': patient_id,
            'timestamp': ts,
            'temperature': 36.5 + np.random.randn() * 0.3,
            'pulse': 75 + np.random.randn() * 8,
            'respiration': 18 + np.random.randn() * 2,
            'bp_sys': 120 + np.random.randn() * 10,
            'bp_dia': 80 + np.random.randn() * 6,
        })

    return pd.DataFrame(records)


def create_test_alerts() -> list:
    """创建测试用告警数据"""
    base_time = datetime(2026, 3, 20, 8, 0, 0)
    return [
        {
            'rule_id': 'rule_1',
            'rule_name': '体温过高',
            'severity': 'high',
            'triggered_at': base_time + timedelta(hours=12),
            'details': {'indicator': 'temperature', 'value': 38.8, 'threshold': 38.5}
        },
        {
            'rule_id': 'rule_2',
            'rule_name': '脉搏过速',
            'severity': 'medium',
            'triggered_at': base_time + timedelta(hours=18),
            'details': {'indicator': 'pulse', 'value': 125, 'threshold': 120}
        },
        {
            'rule_id': 'rule_3',
            'rule_name': '舒张压异常',
            'severity': 'critical',
            'triggered_at': base_time + timedelta(hours=24),
            'details': {'indicator': 'bp_dia', 'value': 105, 'threshold': 100}
        },
    ]


# ============== 测试用例 ==============

class TestReportGeneratorBuild:
    """测试 build_report_data"""

    def test_build_report_data_basic(self):
        """测试基本报告数据构建"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()
        alerts = create_test_alerts()

        data = generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=alerts,
        )

        assert data is not None
        assert data['patient_id'] == "P001"
        assert data['record_count'] == 48
        assert 'vital_stats' in data
        assert 'alert_summary' in data
        assert 'temperature' in data['vital_stats']
        assert 'pulse' in data['vital_stats']

    def test_build_report_data_with_observation_log(self):
        """测试带观察日志的报告数据"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()
        obs_log = "患者体温略高，需要加强监测。"

        data = generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=[],
            observation_log=obs_log,
        )

        assert data['observation_log'] == obs_log

    def test_build_report_data_empty_alerts(self):
        """测试空告警列表"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()

        data = generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=[],
        )

        summary = data['alert_summary']
        assert summary['total'] == 0
        assert summary['by_severity'] == {}


class TestReportGeneratorText:
    """测试纯文本报告生成"""

    def test_generate_text_report(self):
        """测试文本报告生成"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()
        alerts = create_test_alerts()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=alerts,
        )

        text_report = generator.generate_text_report()

        assert "护理生命体征分析报告" in text_report
        assert "P001" in text_report
        assert "体温" in text_report
        assert "脉搏" in text_report
        assert "告警总数" in text_report
        assert "3" in text_report  # 3条告警

    def test_generate_text_report_no_data(self):
        """测试无数据时的文本报告"""
        generator = ReportGenerator()
        text_report = generator.generate_text_report()
        assert "错误" in text_report


class TestReportGeneratorMarkdown:
    """测试 Markdown 报告生成"""

    def test_generate_markdown_report(self):
        """测试 Markdown 报告生成"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()
        alerts = create_test_alerts()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=alerts,
        )

        md_report = generator.generate_markdown_report()

        assert "# 护理生命体征分析报告" in md_report
        assert "| 指标 |" in md_report  # 表格
        assert "## 告警摘要" in md_report
        assert "## 生命体征概览" in md_report
        assert "🔴" in md_report  # 严重告警图标

    def test_generate_markdown_report_with_log(self):
        """测试带观察日志的 Markdown 报告"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=[],
            observation_log="患者状态良好，继续监测。",
        )

        md_report = generator.generate_markdown_report()
        assert "## AI 护理观察日志" in md_report
        assert "患者状态良好" in md_report


class TestReportGeneratorHTML:
    """测试 HTML 报告生成"""

    def test_generate_html_report(self):
        """测试 HTML 报告生成"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()
        alerts = create_test_alerts()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=alerts,
        )

        html_report = generator.generate_html_report()

        assert "<html" in html_report
        assert "<title>" in html_report
        assert "护理生命体征分析报告" in html_report
        assert "<table" in html_report
        assert "<h2>" in html_report
        assert "P001" in html_report

    def test_generate_html_report_no_data(self):
        """测试无数据时的 HTML 报告"""
        generator = ReportGenerator()
        html_report = generator.generate_html_report()
        assert "错误" in html_report


class TestReportGeneratorExport:
    """测试报告导出功能"""

    def test_export_text_report(self):
        """测试导出文本报告"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=[],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.txt")
            generator.export_report(output_path, format='text')

            assert Path(output_path).exists()
            content = Path(output_path).read_text(encoding='utf-8')
            assert "护理生命体征分析报告" in content

    def test_export_markdown_report(self):
        """测试导出 Markdown 报告"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=[],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.md")
            generator.export_report(output_path, format='md')

            assert Path(output_path).exists()
            content = Path(output_path).read_text(encoding='utf-8')
            assert "# 护理生命体征分析报告" in content

    def test_export_html_report(self):
        """测试导出 HTML 报告"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()

        generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=[],
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            output_path = os.path.join(tmpdir, "report.html")
            generator.export_report(output_path, format='html')

            assert Path(output_path).exists()
            content = Path(output_path).read_text(encoding='utf-8')
            assert "<html" in content

    def test_export_unsupported_format(self):
        """测试不支持的格式"""
        generator = ReportGenerator()
        with pytest.raises(ValueError) as excinfo:
            generator.export_report("/tmp/report.xyz", format='xyz')
        assert "不支持" in str(excinfo.value)


class TestReportGeneratorIntegration:
    """集成测试"""

    def test_full_workflow(self):
        """测试完整工作流"""
        generator = ReportGenerator()
        patient_data = create_test_patient_data()
        alerts = create_test_alerts()

        # 构建数据
        data = generator.build_report_data(
            patient_id="P001",
            patient_data=patient_data,
            alerts=alerts,
            observation_log="测试观察日志内容",
        )

        # 生成各格式报告
        text = generator.generate_text_report()
        md = generator.generate_markdown_report()
        html = generator.generate_html_report()

        # 验证
        assert "P001" in text
        assert "P001" in md
        assert "P001" in html

        # 验证告警排序（critical 优先）
        assert text.index("CRITICAL") < text.index("HIGH") < text.index("MEDIUM")

    def test_multiple_patients(self):
        """测试多患者报告"""
        generator = ReportGenerator()

        for patient_id in ["P001", "P002", "P003"]:
            patient_data = create_test_patient_data()
            patient_data['patient_id'] = patient_id

            generator.build_report_data(
                patient_id=patient_id,
                patient_data=patient_data,
                alerts=[],
            )

            text = generator.generate_text_report()
            assert patient_id in text


class TestIndicatorLabels:
    """测试指标标签"""

    def test_indicator_label(self):
        """测试指标标签转换"""
        generator = ReportGenerator()
        assert "体温" in generator._indicator_label("temperature")
        assert "脉搏" in generator._indicator_label("pulse")
        assert "收缩压" in generator._indicator_label("bp_sys")
        assert "舒张压" in generator._indicator_label("bp_dia")

    def test_severity_description(self):
        """测试严重程度描述"""
        generator = ReportGenerator()
        assert "危及生命" in generator._severity_description("critical")
        assert "高危" in generator._severity_description("high")
        assert "中危" in generator._severity_description("medium")
        assert "低危" in generator._severity_description("low")
