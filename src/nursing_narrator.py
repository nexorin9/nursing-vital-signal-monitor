"""
LLM 观察日志生成器
调用 LLM API，将告警数据转换为第一人称 AI 护士观察日志
"""

import os
import logging
import time
from typing import Optional, Dict, Any, List, Generator, Callable
from datetime import datetime
import pandas as pd

logger = logging.getLogger(__name__)


# ============== 重试装饰器 ==============

def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    backoff_factor: float = 2.0,
    exceptions: tuple = (Exception,)
):
    """
    带指数退避的重试装饰器

    Args:
        max_retries: 最大重试次数
        initial_delay: 初始延迟（秒）
        backoff_factor: 退避因子
        exceptions: 需要捕获的异常类型
    """
    def decorator(func: Callable) -> Callable:
        def wrapper(*args, **kwargs):
            delay = initial_delay
            last_exception = None
            for attempt in range(max_retries + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as e:
                    last_exception = e
                    if attempt < max_retries:
                        logger.warning(
                            f"API 调用失败（第 {attempt + 1}/{max_retries + 1} 次）: {e}，"
                            f"{delay:.1f} 秒后重试..."
                        )
                        time.sleep(delay)
                        delay *= backoff_factor
                    else:
                        logger.error(f"API 调用最终失败，已达最大重试次数 {max_retries}")
            raise last_exception
        return wrapper
    return decorator


# ============== Prompt 模板 ==============

SYSTEM_PROMPT = """你是一位资深 ICU 护士，拥有 15 年临床护理经验。你善于观察患者的细微变化，能够从生命体征数据中识别病情恶化的早期信号，并用第一人称叙述护理观察日志。

你的观察日志具有以下特点：
1. 专业但易懂：使用临床术语但不过于晦涩
2. 关注细节：特别留意生命体征的微小变化和趋势
3. 以患者为中心：强调护理关怀和患者安全
4. 结构清晰：按照时间顺序记录观察和干预
5. 主动建议：基于数据趋势提出预防性护理建议

当给出患者数据时，你需要：
- 分析各项生命体征的当前值和变化趋势
- 识别潜在的护理风险和病情变化信号
- 以第一人称叙述护理过程和思考
- 提出具体的护理观察建议和注意事项"""

DEFAULT_USER_PROMPT_TEMPLATE = """请为以下患者生成护理观察日志：

患者信息：
- 患者ID：{patient_id}
- 记录时间范围：{time_range}
- 住院天数：{hospital_days}天

最新生命体征：
- 体温：{temperature}°C
- 脉搏：{pulse}次/分
- 呼吸：{respiration}次/分
- 血压：{bp_sys}/{bp_dia}mmHg
- 出入量：入量{in_amount}ml / 出量{out_amount}ml（平衡{in_out_balance}ml）

触发告警（{alert_count}条）：
{alerts_summary}

趋势分析：
{trend_summary}

请以第一人称生成一段护理观察日志，包含：
1. 当前病情观察和评估
2. 护理干预措施
3. 需要重点关注的指标和患者感受
4. 预防性护理建议

使用中文，保持专业但温暖的护理语气。"""


MOCK_OBSERVATION_LOG = """【护理观察日志 - {patient_id}】

时间：{current_time}

我刚查看了{patient_id}号患者的生命体征数据，让我来梳理一下目前的情况。

【病情观察】
患者目前的整体状态{overall_status}。体温{temperature_status}，脉搏{pulse_status}，呼吸{respiration_status}。血压方面，收缩压{bp_sys_status}，舒张压{bp_dia_status}。

【告警分析】
今天共触发{alert_count}条告警：
{alert_details}

【护理评估】
{assessment}

【护理建议】
{recommendations}

【交班重点】
{handover}

——责任护士 AI 辅助记录
"""


# ============== NursingNarrator 类 ==============

class NursingNarrator:
    """LLM 观察日志生成器"""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gpt-4o-mini",
        temperature: float = 0.7,
        base_url: Optional[str] = None,
        mock_mode: bool = False
    ):
        """
        Args:
            api_key: OpenAI API 密钥，若为 None 则从环境变量 OPENAI_API_KEY 获取
            model: 模型名称
            temperature: 生成温度
            base_url: API 基础 URL（支持代理或兼容 API）
            mock_mode: 是否使用 mock 模式（不需要真实 API key）
        """
        self.model = model
        self.temperature = temperature
        self.mock_mode = mock_mode or not bool(api_key or os.getenv("OPENAI_API_KEY"))
        self.client: Any = None  # OpenAI client, typed as Any to avoid import issues
        self.last_log: Optional[str] = None

        # 初始化 API 客户端
        if not self.mock_mode:
            try:
                from openai import OpenAI
                self.client = OpenAI(
                    api_key=api_key or os.getenv("OPENAI_API_KEY"),
                    base_url=base_url or os.getenv("OPENAI_BASE_URL")
                )
            except ImportError:
                logger.warning("openai 包未安装，切换到 mock 模式")
                self.mock_mode = True
                self.client = None

    def check_api_health(self) -> bool:
        """检查 API 是否可用"""
        if self.mock_mode or self.client is None:
            return False

        try:
            self.client.models.list()
            return True
        except Exception as e:
            logger.warning(f"API 健康检查失败: {e}")
            return False

    def fallback_to_template(
        self,
        patient_data: pd.DataFrame,
        alerts: List[Dict[str, Any]]
    ) -> str:
        """
        降级到模板生成观察日志（当 API 不可用时调用）

        Args:
            patient_data: 患者时序数据
            alerts: 触发的告警列表

        Returns:
            模板生成的观察日志文本
        """
        logger.info("触发 fallback，使用模板生成观察日志")
        self.mock_mode = True
        return self._generate_mock_log(patient_data, alerts)

    def is_llm_available(self) -> bool:
        """检查 LLM API 是否可用（通过健康检查）"""
        return self.check_api_health()

    def _build_user_prompt(
        self,
        patient_data: pd.DataFrame,
        alerts: List[Dict[str, Any]]
    ) -> str:
        """构建用户 prompt"""
        # 获取患者ID
        patient_id = patient_data['patient_id'].iloc[0] if len(patient_data) > 0 else "未知"

        # 时间范围
        if 'timestamp' in patient_data.columns:
            timestamps = patient_data['timestamp'].dropna()
            if len(timestamps) > 0:
                time_range = f"{timestamps.min()} 至 {timestamps.max()}"
            else:
                time_range = "未知"
        else:
            time_range = "未知"

        # 计算住院天数（假设第一条记录为入院时间）
        hospital_days = 1
        if 'timestamp' in patient_data.columns and len(patient_data) > 1:
            try:
                days = (patient_data['timestamp'].max() - patient_data['timestamp'].min()).days
                hospital_days = max(1, days + 1)
            except:
                pass

        # 最新生命体征
        latest: Any = patient_data.iloc[-1] if len(patient_data) > 0 else {}

        def safe_get(val: Any, default: str = "未知") -> str:
            if pd.isna(val):
                return default
            return str(val)

        def safe_get_num(val: Any, default: float = 0.0) -> float:
            if pd.isna(val):
                return default
            try:
                return float(val)
            except:
                return default

        # 格式化告警摘要
        alerts_summary = []
        for i, alert in enumerate(alerts[:5], 1):
            alerts_summary.append(
                f"{i}. [{alert.get('severity', 'medium')}] {alert.get('rule_name', '未知告警')}: "
                f"{alert.get('triggered_at', '未知时间')}"
            )
        if len(alerts) > 5:
            alerts_summary.append(f"... 还有 {len(alerts) - 5} 条告警")

        # 趋势分析（简化版）
        trend_parts = []
        for col in ['temperature', 'pulse', 'respiration', 'bp_sys', 'bp_dia']:
            if col in patient_data.columns and len(patient_data) > 1:
                try:
                    recent = patient_data[col].dropna().tail(6)
                    if len(recent) >= 2:
                        slope = (recent.iloc[-1] - recent.iloc[0]) / len(recent)
                        if abs(slope) > 0.5:
                            direction = "上升" if slope > 0 else "下降"
                            trend_parts.append(f"{col}略有{direction}趋势")
                except:
                    pass

        trend_summary = "；".join(trend_parts) if trend_parts else "各指标基本稳定"

        return DEFAULT_USER_PROMPT_TEMPLATE.format(
            patient_id=patient_id,
            time_range=time_range,
            hospital_days=hospital_days,
            temperature=safe_get(latest.get('temperature')),
            pulse=safe_get(latest.get('pulse')),
            respiration=safe_get(latest.get('respiration')),
            bp_sys=safe_get(latest.get('bp_sys')),
            bp_dia=safe_get(latest.get('bp_dia')),
            in_amount=safe_get(latest.get('in_amount', 0)),
            out_amount=safe_get(latest.get('out_amount', 0)),
            in_out_balance=safe_get(latest.get('in_out_balance', 0)),
            alert_count=len(alerts),
            alerts_summary="\n".join(alerts_summary) if alerts_summary else "无",
            trend_summary=trend_summary
        )

    def _generate_mock_log(
        self,
        patient_data: pd.DataFrame,
        alerts: List[Dict[str, Any]]
    ) -> str:
        """使用模板生成 mock 观察日志"""
        patient_id = patient_data['patient_id'].iloc[0] if len(patient_data) > 0 else "未知"
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M")

        latest: Any = patient_data.iloc[-1] if len(patient_data) > 0 else {}

        def get_status(col: str, val: Any, high_thresh: float, low_thresh: float) -> str:
            if pd.isna(val):
                return "数据缺失"
            v = float(val)
            if v > high_thresh:
                return f"偏高({v})"
            elif v < low_thresh:
                return f"偏低({v})"
            return "正常范围"

        temp = safe_get_num(latest.get('temperature'), 0)
        pulse = safe_get_num(latest.get('pulse'), 0)
        bp_sys = safe_get_num(latest.get('bp_sys'), 0)
        bp_dia = safe_get_num(latest.get('bp_dia'), 0)

        temp_status = get_status('temperature', temp, 38.5, 36.0)
        pulse_status = get_status('pulse', pulse, 120, 60)
        resp_status = get_status('respiration', safe_get_num(latest.get('respiration'), 0), 24, 12)
        bp_sys_status = get_status('bp_sys', bp_sys, 140, 90)
        bp_dia_status = get_status('bp_dia', bp_dia, 90, 60)

        # 判断整体状态
        if len(alerts) == 0:
            overall_status = "相对平稳，继续常规监测"
        elif len(alerts) <= 2:
            overall_status = "有轻度异常，需要加强观察"
        else:
            overall_status = "存在多项异常，需密切监护"

        # 告警详情
        alert_details = []
        for i, alert in enumerate(alerts[:3], 1):
            alert_details.append(
                f"  {i}. {alert.get('rule_name', '未知')} - {alert.get('severity', 'medium')}级别"
            )
        if len(alerts) > 3:
            alert_details.append(f"  ... 其他{len(alerts) - 3}条告警")

        # 评估
        if len(alerts) > 0:
            assessment = f"患者存在{len(alerts)}条告警需要关注。根据数据分析，"
            if temp > 38.5:
                assessment += "体温偏高可能存在感染风险，"
            if pulse > 120:
                assessment += "心率偏快需要警惕心功能异常，"
            if bp_sys < 90:
                assessment += "血压偏低可能存在循环不稳定，"
            assessment = assessment.rstrip("，") + "。建议加强生命体征监测频率。"
        else:
            assessment = "患者各项生命体征在正常范围内，无告警触发。继续执行常规护理计划，注意持续监测生命体征变化。"

        # 建议
        recommendations = []
        if temp > 38.0:
            recommendations.append("密切监测体温变化，每4小时测量一次，必要时给予物理降温")
        if pulse > 100:
            recommendations.append("关注心率变化，记录心律失常情况，必要时做心电图")
        if bp_sys < 100 or bp_dia < 60:
            recommendations.append("注意体位变化时血压监测，防止体位性低血压")
        if len(alerts) > 0:
            recommendations.append("加强巡视，密切观察病情变化，发现异常及时报告")
        if not recommendations:
            recommendations.append("继续常规护理，注意患者休息和营养支持")

        # 交班重点
        handover = []
        if len(alerts) > 0:
            handover.append(f"重点关注{len(alerts)}条告警相关指标")
        if temp > 38.5:
            handover.append("体温异常需交班")
        if bp_sys < 90:
            handover.append("血压偏低需重点交接")
        if not handover:
            handover.append("患者病情稳定，常规交接")

        return MOCK_OBSERVATION_LOG.format(
            patient_id=patient_id,
            current_time=current_time,
            overall_status=overall_status,
            temperature_status=temp_status,
            pulse_status=pulse_status,
            respiration_status=resp_status,
            bp_sys_status=bp_sys_status,
            bp_dia_status=bp_dia_status,
            alert_count=len(alerts),
            alert_details="\n".join(alert_details) if alert_details else "无",
            assessment=assessment,
            recommendations="\n".join(f"{i}. {r}" for i, r in enumerate(recommendations, 1)),
            handover="\n".join(f"- {h}" for h in handover)
        )

    def generate_observation_log(
        self,
        patient_data: pd.DataFrame,
        alerts: List[Dict[str, Any]],
        stream: bool = False
    ) -> str:
        """
        生成护理观察日志

        Args:
            patient_data: 患者时序数据
            alerts: 触发的告警列表
            stream: 是否使用流式输出

        Returns:
            生成的观察日志文本
        """
        if self.mock_mode:
            logger.info("使用 mock 模式生成观察日志")
            self.last_log = self._generate_mock_log(patient_data, alerts)
            return self.last_log

        # 构建 prompt
        user_prompt = self._build_user_prompt(patient_data, alerts)

        try:
            if stream:
                return self._stream_generate(user_prompt)
            else:
                return self._sync_generate(user_prompt)
        except Exception as e:
            logger.warning(f"LLM API 调用失败: {e}，切换到模板生成")
            return self.fallback_to_template(patient_data, alerts)

    def _sync_generate(self, user_prompt: str) -> str:
        """同步调用 LLM 生成（带重试）"""
        if self.client is None:
            raise RuntimeError("API client not initialized")

        @retry_with_backoff(max_retries=3, initial_delay=1.0, backoff_factor=2.0)
        def _call_api():
            return self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=2000
            )

        response = _call_api()
        self.last_log = response.choices[0].message.content
        return self.last_log

    def _stream_generate(self, user_prompt: str) -> str:
        """流式调用 LLM 生成（带重试）"""
        if self.client is None:
            raise RuntimeError("API client not initialized")

        @retry_with_backoff(max_retries=3, initial_delay=1.0, backoff_factor=2.0)
        def _stream_call():
            return self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=self.temperature,
                max_tokens=2000,
                stream=True
            )

        full_content = ""
        for chunk in _stream_call():
            if chunk.choices[0].delta.content:
                full_content += chunk.choices[0].delta.content

        self.last_log = full_content
        return self.last_log

    def generate_streaming(
        self,
        patient_data: pd.DataFrame,
        alerts: List[Dict[str, Any]],
        callback: Callable[[str], None]
    ) -> str:
        """
        生成护理观察日志（流式，带回调）

        Args:
            patient_data: 患者时序数据
            alerts: 触发的告警列表
            callback: 接收每个文本块的回调函数

        Returns:
            完整的观察日志文本
        """
        if self.mock_mode:
            result = self._generate_mock_log(patient_data, alerts)
            callback(result)
            return result

        user_prompt = self._build_user_prompt(patient_data, alerts)

        try:
            if self.client is None:
                raise RuntimeError("API client not initialized")

            @retry_with_backoff(max_retries=3, initial_delay=1.0, backoff_factor=2.0)
            def _streaming_api_call():
                return self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt}
                    ],
                    temperature=self.temperature,
                    max_tokens=2000,
                    stream=True
                )

            full_content = ""
            for chunk in _streaming_api_call():
                if chunk.choices[0].delta.content:
                    content = chunk.choices[0].delta.content
                    full_content += content
                    callback(content)

            self.last_log = full_content
            return self.last_log
        except Exception as e:
            logger.warning(f"LLM API 调用失败: {e}，切换到模板生成")
            result = self.fallback_to_template(patient_data, alerts)
            callback(result)
            self.last_log = result
            return result

    def format_log(self, log: Optional[str] = None) -> str:
        """
        格式化观察日志

        Args:
            log: 要格式化的日志，若为 None 则使用上次生成的日志

        Returns:
            格式化后的日志
        """
        target = log or self.last_log
        if not target:
            return ""

        # 添加日志边框和时间戳
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        formatted = f"{'='*60}\n"
        formatted += f"AI 护理观察日志 | 生成时间: {timestamp}\n"
        formatted += f"{'='*60}\n\n"
        formatted += target
        formatted += f"\n\n{'='*60}\n"
        formatted += f"注：此日志由 AI 辅助生成，仅供参考，请结合临床判断\n"

        return formatted

    def get_last_log(self) -> Optional[str]:
        """获取上次生成的日志"""
        return self.last_log


# ============== 便捷函数 ==============

def create_narrator(
    api_key: Optional[str] = None,
    mock_mode: bool = False
) -> NursingNarrator:
    """
    创建 NursingNarrator 实例

    Args:
        api_key: API 密钥
        mock_mode: 是否使用 mock 模式

    Returns:
        NursingNarrator 实例
    """
    return NursingNarrator(api_key=api_key, mock_mode=mock_mode)


def generate_observation_log(
    patient_data: pd.DataFrame,
    alerts: List[Dict[str, Any]],
    api_key: Optional[str] = None,
    mock_mode: bool = False
) -> str:
    """
    便捷函数：生成护理观察日志

    Args:
        patient_data: 患者时序数据
        alerts: 告警列表
        api_key: API 密钥
        mock_mode: 是否使用 mock 模式

    Returns:
        观察日志文本
    """
    narrator = NursingNarrator(api_key=api_key, mock_mode=mock_mode)
    return narrator.generate_observation_log(patient_data, alerts)


def safe_get_num(val: Any, default: float = 0.0) -> float:
    """安全获取数值"""
    if pd.isna(val):
        return default
    try:
        return float(val)
    except:
        return default
