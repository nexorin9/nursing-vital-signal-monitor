"""
测试 i18n 多语言支持模块
"""

import pytest
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from i18n import get_message, get_indicator_label, get_severity_description, get_severity_label, t, SUPPORTED_LANGS


class TestGetMessage:
    def test_get_zh_message(self):
        assert get_message("report_title", "zh") == "护理生命体征分析报告"
        assert get_message("patient_id", "zh") == "患者ID"
        assert get_message("alert_total", "zh") == "告警总数"

    def test_get_en_message(self):
        assert get_message("report_title", "en") == "Nursing Vital Sign Analysis Report"
        assert get_message("patient_id", "en") == "Patient ID"
        assert get_message("alert_total", "en") == "Total Alerts"

    def test_unknown_key_returns_key(self):
        assert get_message("unknown_key", "zh") == "unknown_key"
        assert get_message("unknown_key", "en") == "unknown_key"

    def test_default_lang(self):
        from i18n import DEFAULT_LANG
        assert DEFAULT_LANG == "zh"


class TestGetIndicatorLabel:
    def test_indicator_labels_zh(self):
        assert get_indicator_label("temperature", "zh") == "体温 (°C)"
        assert get_indicator_label("pulse", "zh") == "脉搏 (次/分)"
        assert get_indicator_label("bp_sys", "zh") == "收缩压 (mmHg)"

    def test_indicator_labels_en(self):
        assert get_indicator_label("temperature", "en") == "Temperature (°C)"
        assert get_indicator_label("pulse", "en") == "Pulse (bpm)"
        assert get_indicator_label("bp_sys", "en") == "Systolic BP (mmHg)"

    def test_unknown_indicator(self):
        assert get_indicator_label("unknown", "zh") == "unknown"


class TestGetSeverityDescription:
    def test_severity_zh(self):
        assert get_severity_description("critical", "zh") == "危及生命，需立即处理"
        assert get_severity_description("high", "zh") == "高危，需密切关注"
        assert get_severity_description("medium", "zh") == "中危，建议关注"
        assert get_severity_description("low", "zh") == "低危，常规监测"

    def test_severity_en(self):
        assert get_severity_description("critical", "en") == "Life-threatening, requires immediate action"
        assert get_severity_description("high", "en") == "High-risk, requires close monitoring"


class TestGetSeverityLabel:
    def test_severity_labels_zh(self):
        assert get_severity_label("critical", "zh") == "CRITICAL"
        assert get_severity_label("high", "zh") == "HIGH"

    def test_severity_labels_en(self):
        assert get_severity_label("critical", "en") == "CRITICAL"
        assert get_severity_label("high", "en") == "HIGH"


class TestTFunction:
    def test_t_with_format(self):
        result = t("abnormal_times", "zh", count=5)
        assert "5" in result
        assert "次异常" in result

        result_en = t("abnormal_times", "en", count=3)
        assert "3" in result_en
        assert "times abnormal" in result_en

    def test_t_without_format(self):
        assert t("report_title", "zh") == get_message("report_title", "zh")


class TestSupportedLanguages:
    def test_supported_langs(self):
        assert "zh" in SUPPORTED_LANGS
        assert "en" in SUPPORTED_LANGS
