"""
NursingNarrator 单元测试
"""

import pytest
import pandas as pd
from datetime import datetime, timedelta
from unittest.mock import MagicMock
from src.nursing_narrator import (
    NursingNarrator,
    create_narrator,
    generate_observation_log,
    SYSTEM_PROMPT,
    DEFAULT_USER_PROMPT_TEMPLATE,
    MOCK_OBSERVATION_LOG,
    retry_with_backoff
)


def create_sample_patient_data() -> pd.DataFrame:
    """创建示例患者数据"""
    base_time = datetime.now() - timedelta(days=2)
    data = {
        'patient_id': ['P001'] * 10,
        'timestamp': [base_time + timedelta(hours=i*4) for i in range(10)],
        'temperature': [36.5, 36.8, 37.0, 37.2, 37.5, 38.0, 38.3, 38.6, 38.8, 39.0],
        'pulse': [72, 75, 78, 80, 85, 90, 95, 100, 110, 120],
        'respiration': [16, 17, 17, 18, 18, 19, 19, 20, 21, 22],
        'bp_sys': [120, 118, 115, 112, 110, 108, 105, 102, 98, 95],
        'bp_dia': [80, 78, 76, 75, 74, 72, 70, 68, 65, 62],
        'in_amount': [2000, 2100, 2200, 2300, 2400, 2500, 2600, 2700, 2800, 2900],
        'out_amount': [1800, 1850, 1900, 1950, 2000, 2100, 2200, 2300, 2400, 2500],
        'in_out_balance': [200, 250, 300, 350, 400, 400, 400, 400, 400, 400],
    }
    return pd.DataFrame(data)


def create_sample_alerts() -> list:
    """创建示例告警"""
    return [
        {
            'rule_id': 'rule_1',
            'rule_name': '体温过高',
            'severity': 'high',
            'triggered_at': datetime.now() - timedelta(hours=2),
            'details': {
                'indicator': 'temperature',
                'value': 38.6,
                'threshold': 38.5,
                'operator': '>'
            }
        },
        {
            'rule_id': 'rule_2',
            'rule_name': '脉搏过速',
            'severity': 'high',
            'triggered_at': datetime.now() - timedelta(hours=1),
            'details': {
                'indicator': 'pulse',
                'value': 120,
                'threshold': 120,
                'operator': '>'
            }
        }
    ]


class TestNursingNarratorInit:
    """测试 NursingNarrator 初始化"""

    def test_init_with_mock_mode(self):
        """测试 mock 模式初始化"""
        narrator = NursingNarrator(mock_mode=True)
        assert narrator.mock_mode is True
        assert narrator.client is None

    def test_init_without_api_key(self):
        """测试无 API key 时自动切换到 mock 模式"""
        narrator = NursingNarrator(api_key=None, mock_mode=False)
        # 由于没有真实的 API key，应该切换到 mock 模式
        assert narrator.mock_mode is True

    def test_init_with_custom_model(self):
        """测试自定义模型"""
        narrator = NursingNarrator(model="gpt-4o", temperature=0.5)
        assert narrator.model == "gpt-4o"
        assert narrator.temperature == 0.5


class TestNursingNarratorMockLog:
    """测试 mock 日志生成"""

    def test_generate_mock_log_with_alerts(self):
        """测试带告警的 mock 日志生成"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        log = narrator.generate_observation_log(patient_data, alerts)

        assert log is not None
        assert len(log) > 0
        assert 'P001' in log  # 患者ID
        assert '体温' in log
        assert '脉搏' in log

    def test_generate_mock_log_without_alerts(self):
        """测试无告警的 mock 日志生成"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = []

        log = narrator.generate_observation_log(patient_data, alerts)

        assert log is not None
        assert len(log) > 0
        assert 'P001' in log

    def test_last_log_tracking(self):
        """测试上次日志跟踪"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        narrator.generate_observation_log(patient_data, alerts)

        assert narrator.get_last_log() is not None
        assert narrator.get_last_log() == narrator.last_log

    def test_format_log(self):
        """测试日志格式化"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        log = narrator.generate_observation_log(patient_data, alerts)
        formatted = narrator.format_log(log)

        assert 'AI 护理观察日志' in formatted
        assert '生成时间' in formatted
        assert log in formatted

    def test_format_log_with_last_log(self):
        """测试使用上次日志的格式化"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        narrator.generate_observation_log(patient_data, alerts)
        formatted = narrator.format_log()

        assert 'AI 护理观察日志' in formatted

    def test_format_empty_log(self):
        """测试空日志格式化"""
        narrator = NursingNarrator(mock_mode=True)
        formatted = narrator.format_log("")

        assert formatted == ""


class TestNursingNarratorPromptBuilding:
    """测试 Prompt 构建"""

    def test_build_user_prompt(self):
        """测试用户 prompt 构建"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        prompt = narrator._build_user_prompt(patient_data, alerts)

        assert 'P001' in prompt
        assert '体温' in prompt
        assert '脉搏' in prompt
        assert '体温过高' in prompt  # 告警名称
        assert '脉搏过速' in prompt  # 告警名称

    def test_build_user_prompt_empty_alerts(self):
        """测试空告警的 prompt 构建"""
        narrator = NursingNarrator(mock_mode=True)
        patient_data = create_sample_patient_data()
        alerts = []

        prompt = narrator._build_user_prompt(patient_data, alerts)

        assert 'P001' in prompt
        assert '无' in prompt  # 无告警


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_create_narrator(self):
        """测试 create_narrator 便捷函数"""
        narrator = create_narrator(mock_mode=True)
        assert isinstance(narrator, NursingNarrator)
        assert narrator.mock_mode is True

    def test_generate_observation_log_function(self):
        """测试 generate_observation_log 便捷函数"""
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        log = generate_observation_log(patient_data, alerts, mock_mode=True)

        assert log is not None
        assert len(log) > 0


class TestSystemPrompt:
    """测试系统 prompt"""

    def test_system_prompt_not_empty(self):
        """测试系统 prompt 不为空"""
        assert SYSTEM_PROMPT is not None
        assert len(SYSTEM_PROMPT) > 0
        assert '护士' in SYSTEM_PROMPT


class TestMockObservationLogTemplate:
    """测试 mock 观察日志模板"""

    def test_mock_template_has_placeholders(self):
        """测试 mock 模板包含占位符"""
        assert '{patient_id}' in MOCK_OBSERVATION_LOG
        assert '{current_time}' in MOCK_OBSERVATION_LOG
        assert '{alert_count}' in MOCK_OBSERVATION_LOG


class TestApiHealthCheck:
    """测试 API 健康检查"""

    def test_check_api_health_in_mock_mode(self):
        """测试 mock 模式下的健康检查"""
        narrator = NursingNarrator(mock_mode=True)
        assert narrator.check_api_health() is False


class TestRetryWithBackoff:
    """测试 retry_with_backoff 装饰器"""

    def test_retry_success_first_attempt(self):
        """测试第一次尝试成功"""
        call_count = 0

        @retry_with_backoff(max_retries=3)
        def succeed_once():
            nonlocal call_count
            call_count += 1
            return "success"

        result = succeed_once()
        assert result == "success"
        assert call_count == 1

    def test_retry_success_after_failures(self):
        """测试失败后重试成功"""
        call_count = 0

        @retry_with_backoff(max_retries=3, initial_delay=0.01, backoff_factor=1.5)
        def fail_twice_then_succeed():
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise ConnectionError(f"Attempt {call_count} failed")
            return "success after 3 attempts"

        result = fail_twice_then_succeed()
        assert result == "success after 3 attempts"
        assert call_count == 3

    def test_retry_all_failures(self):
        """测试所有尝试都失败"""
        call_count = 0

        @retry_with_backoff(max_retries=2, initial_delay=0.01)
        def always_fail():
            nonlocal call_count
            call_count += 1
            raise ConnectionError("Always fails")

        with pytest.raises(ConnectionError, match="Always fails"):
            always_fail()
        assert call_count == 3  # 初始 + 2 次重试

    def test_retry_with_specific_exceptions(self):
        """测试特定异常类型的重试"""
        call_count = 0

        @retry_with_backoff(max_retries=2, initial_delay=0.01, exceptions=(ValueError,))
        def only_value_error_fails():
            nonlocal call_count
            call_count += 1
            if call_count == 1:
                raise ValueError("ValueError")
            return "success"

        result = only_value_error_fails()
        assert result == "success"
        assert call_count == 2

    def test_retry_with_different_exception_no_retry(self):
        """测试不在列表中的异常不重试"""
        call_count = 0

        @retry_with_backoff(max_retries=2, initial_delay=0.01, exceptions=(ValueError,))
        def different_exception():
            nonlocal call_count
            call_count += 1
            raise TypeError("TypeError")

        with pytest.raises(TypeError, match="TypeError"):
            different_exception()
        assert call_count == 1  # 立即失败，不重试


class TestFallbackToTemplate:
    """测试 fallback_to_template 方法"""

    def test_fallback_to_template_with_alerts(self):
        """测试带告警的模板降级"""
        narrator = NursingNarrator(mock_mode=False)
        # 强制设置 client 为 None，模拟 API 不可用状态
        narrator.client = None
        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        log = narrator.fallback_to_template(patient_data, alerts)

        assert log is not None
        assert len(log) > 0
        assert 'P001' in log
        assert narrator.mock_mode is True  # 确认切换到了 mock 模式

    def test_fallback_to_template_without_alerts(self):
        """测试无告警的模板降级"""
        narrator = NursingNarrator(mock_mode=False)
        narrator.client = None
        patient_data = create_sample_patient_data()
        alerts = []

        log = narrator.fallback_to_template(patient_data, alerts)

        assert log is not None
        assert len(log) > 0
        assert 'P001' in log

    def test_fallback_sets_mock_mode(self):
        """测试 fallback 会设置 mock_mode 为 True"""
        narrator = NursingNarrator(mock_mode=False, api_key="fake_key_123")
        # 手动创建 client 模拟器，避免自动 mock_mode
        narrator.client = MagicMock()
        assert narrator.mock_mode is False
        narrator.fallback_to_template(create_sample_patient_data(), [])
        assert narrator.mock_mode is True


class TestIsLlmAvailable:
    """测试 is_llm_available 方法"""

    def test_is_llm_available_mock_mode(self):
        """测试 mock 模式下返回 False"""
        narrator = NursingNarrator(mock_mode=True)
        assert narrator.is_llm_available() is False

    def test_is_llm_available_no_client(self):
        """测试无 client 时返回 False"""
        narrator = NursingNarrator(mock_mode=False)
        narrator.client = None
        assert narrator.is_llm_available() is False


class TestApiErrorScenarios:
    """测试 API 错误场景"""

    def test_generate_observation_log_api_failure_fallback(self):
        """测试 API 调用失败时自动降级到模板"""
        narrator = NursingNarrator(mock_mode=False)
        # 手动创建 client 模拟器
        narrator.client = MagicMock()
        # 模拟 API 调用抛出异常（第一次失败后降级）
        narrator.client.chat.completions.create.side_effect = ConnectionError("API 不可用")

        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        # 应该降级到模板而不是抛出异常
        log = narrator.generate_observation_log(patient_data, alerts)

        assert log is not None
        assert len(log) > 0
        assert 'P001' in log

    def test_generate_streaming_api_failure_fallback(self):
        """测试流式生成 API 失败时降级到模板"""
        narrator = NursingNarrator(mock_mode=False)
        narrator.client = MagicMock()
        narrator.client.chat.completions.create.side_effect = ConnectionError("API 不可用")

        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        chunks = []
        result = narrator.generate_streaming(patient_data, alerts, callback=lambda c: chunks.append(c))

        assert result is not None
        assert len(result) > 0
        assert len(chunks) > 0

    def test_generate_with_invalid_api_key(self):
        """测试使用无效 API key 时的行为"""
        narrator = NursingNarrator(mock_mode=False)
        narrator.client = MagicMock()
        # 模拟 API 返回认证错误
        narrator.client.chat.completions.create.side_effect = Exception("401 Authentication Error")

        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        # 应该降级到模板
        log = narrator.generate_observation_log(patient_data, alerts)

        assert log is not None
        assert len(log) > 0

    def test_generate_with_timeout(self):
        """测试 API 超时时的降级"""
        narrator = NursingNarrator(mock_mode=False)
        narrator.client = MagicMock()
        narrator.client.chat.completions.create.side_effect = TimeoutError("Request timeout")

        patient_data = create_sample_patient_data()
        alerts = create_sample_alerts()

        # 应该降级到模板
        log = narrator.generate_observation_log(patient_data, alerts)

        assert log is not None
        assert len(log) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
