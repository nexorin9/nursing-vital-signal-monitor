"""
告警规则引擎
配置化的多指标告警规则引擎，支持阈值规则、持续时间规则、变化率规则
"""

import pandas as pd
import numpy as np
from typing import Optional, Dict, Any, List, Tuple
from datetime import datetime, timedelta
from abc import ABC, abstractmethod
import logging
import yaml
from pathlib import Path

logger = logging.getLogger(__name__)


# ============== 告警规则配置结构 ==============

DEFAULT_ALERT_RULES = """
# 默认告警规则配置

rules:
  - id: rule_1
    name: 体温过高
    description: 体温超过38.5°C且持续2小时以上
    type: duration
    indicator: temperature
    operator: ">"
    threshold: 38.5
    duration_hours: 2
    severity: high

  - id: rule_2
    name: 脉搏过速
    description: 脉搏超过120次/分且持续1小时以上
    type: duration
    indicator: pulse
    operator: ">"
    threshold: 120
    duration_hours: 1
    severity: high

  - id: rule_3
    name: 舒张压异常
    description: 舒张压超过100mmHg或低于60mmHg
    type: threshold
    indicator: bp_dia
    operator: "or"
    conditions:
      - operator: ">"
        threshold: 100
      - operator: "<"
        threshold: 60
    severity: medium

  - id: rule_4
    name: 出入量负平衡
    description: 24小时出入量负平衡超过1000ml
    type: threshold
    indicator: in_out_balance
    operator: "<"
    threshold: -1000
    severity: medium

  - id: rule_5
    name: 收缩压急剧下降
    description: 收缩压在1小时内下降超过20mmHg
    type: rate_of_change
    indicator: bp_sys
    change: -20
    direction: decrease
    time_window_hours: 1
    severity: high
"""


# ============== 告警规则基类 ==============

class AlertRule(ABC):
    """告警规则基类"""

    def __init__(self, rule_id: str, name: str, description: str, severity: str = "medium"):
        self.rule_id = rule_id
        self.name = name
        self.description = description
        self.severity = severity  # low, medium, high, critical

    @abstractmethod
    def evaluate(self, patient_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        评估规则是否触发

        Args:
            patient_data: 患者时序数据（按时间排序）

        Returns:
            触发的告警列表，每条告警包含:
            - rule_id: 规则ID
            - rule_name: 规则名称
            - severity: 严重程度
            - triggered_at: 触发时间
            - details: 详细信息
        """
        pass

    def _create_alert(
        self,
        triggered_at: datetime,
        details: Dict[str, Any]
    ) -> Dict[str, Any]:
        """创建告警对象"""
        return {
            'rule_id': self.rule_id,
            'rule_name': self.name,
            'severity': self.severity,
            'triggered_at': triggered_at,
            'details': details
        }


class ThresholdRule(AlertRule):
    """阈值告警规则 - 单指标超过/低于阈值时触发"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        description: str,
        indicator: str,
        operator: str,
        threshold: float,
        severity: str = "medium",
        conditions: Optional[List[Dict[str, float]]] = None
    ):
        """
        Args:
            indicator: 指标名称 (temperature, pulse, bp_dia, etc.)
            operator: ">", "<", ">=", "<=", "or"
            threshold: 阈值
            conditions: 额外条件列表（用于 "or" 运算符）
        """
        super().__init__(rule_id, name, description, severity)
        self.indicator = indicator
        self.operator = operator
        self.threshold = threshold
        self.conditions = conditions

    def evaluate(self, patient_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """评估阈值规则"""
        alerts: List[Dict[str, Any]] = []

        if self.indicator not in patient_data.columns:
            return alerts

        df = patient_data.sort_values('timestamp').copy()

        if self.operator == "or" and self.conditions:
            # 多条件 OR 评估（如：舒张压>100 或 <60）
            triggered = pd.Series([False] * len(df))
            for cond in self.conditions:
                cond_op = cond['operator']
                cond_threshold = cond['threshold']
                if cond_op == ">":
                    triggered = triggered | (df[self.indicator] > cond_threshold)
                elif cond_op == "<":
                    triggered = triggered | (df[self.indicator] < cond_threshold)
                elif cond_op == ">=":
                    triggered = triggered | (df[self.indicator] >= cond_threshold)
                elif cond_op == "<=":
                    triggered = triggered | (df[self.indicator] <= cond_threshold)

            triggered_indices = df[triggered].index
            for idx in triggered_indices:
                triggered_time = df.loc[idx, 'timestamp']
                value = df.loc[idx, self.indicator]
                alerts.append(self._create_alert(
                    triggered_at=triggered_time,
                    details={
                        'indicator': self.indicator,
                        'value': float(value) if pd.notna(value) else None,
                        'conditions': self.conditions
                    }
                ))
        else:
            # 单条件评估
            if self.operator == ">":
                triggered = df[self.indicator] > self.threshold
            elif self.operator == "<":
                triggered = df[self.indicator] < self.threshold
            elif self.operator == ">=":
                triggered = df[self.indicator] >= self.threshold
            elif self.operator == "<=":
                triggered = df[self.indicator] <= self.threshold
            else:
                return alerts

            triggered_indices = df[triggered].index
            for idx in triggered_indices:
                triggered_time = df.loc[idx, 'timestamp']
                value = df.loc[idx, self.indicator]
                alerts.append(self._create_alert(
                    triggered_at=triggered_time,
                    details={
                        'indicator': self.indicator,
                        'value': float(value) if pd.notna(value) else None,
                        'threshold': self.threshold,
                        'operator': self.operator
                    }
                ))

        return alerts


class DurationRule(AlertRule):
    """持续时间告警规则 - 指标持续异常超过指定时间才触发"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        description: str,
        indicator: str,
        operator: str,
        threshold: float,
        duration_hours: float,
        severity: str = "high"
    ):
        """
        Args:
            indicator: 指标名称
            operator: ">", "<", etc.
            threshold: 阈值
            duration_hours: 持续时间（小时）
        """
        super().__init__(rule_id, name, description, severity)
        self.indicator = indicator
        self.operator = operator
        self.threshold = threshold
        self.duration_hours = duration_hours

    def evaluate(self, patient_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """评估持续时间规则"""
        alerts: List[Dict[str, Any]] = []

        if self.indicator not in patient_data.columns:
            return alerts

        df = patient_data.sort_values('timestamp').copy()

        # 判断是否异常
        if self.operator == ">":
            is_abnormal = df[self.indicator] > self.threshold
        elif self.operator == "<":
            is_abnormal = df[self.indicator] < self.threshold
        elif self.operator == ">=":
            is_abnormal = df[self.indicator] >= self.threshold
        elif self.operator == "<=":
            is_abnormal = df[self.indicator] <= self.threshold
        else:
            return alerts

        # 标记异常连续段
        df['is_abnormal'] = is_abnormal
        df['group'] = (df['is_abnormal'] != df['is_abnormal'].shift()).cumsum()

        # 分析每个连续异常段
        for group_id, group_df in df.groupby('group'):
            if not group_df['is_abnormal'].iloc[0]:  # 只处理异常段
                continue

            # 检查持续时间
            start_time = group_df['timestamp'].min()
            end_time = group_df['timestamp'].max()
            duration = (end_time - start_time).total_seconds() / 3600

            if duration >= self.duration_hours:
                # 获取触发时刻（持续时间满足的那一刻）
                trigger_time = start_time + timedelta(hours=self.duration_hours)
                # 如果数据中没有精确时刻，使用最后一条异常记录
                if trigger_time > end_time:
                    trigger_time = end_time

                value_at_trigger = group_df[group_df['timestamp'] <= trigger_time][self.indicator].iloc[-1]

                alerts.append(self._create_alert(
                    triggered_at=trigger_time,
                    details={
                        'indicator': self.indicator,
                        'value': float(value_at_trigger) if pd.notna(value_at_trigger) else None,
                        'threshold': self.threshold,
                        'operator': self.operator,
                        'duration_hours': round(duration, 2),
                        'start_time': start_time,
                        'end_time': end_time,
                        'required_duration_hours': self.duration_hours
                    }
                ))

        return alerts


class RateOfChangeRule(AlertRule):
    """变化率告警规则 - 指标在时间窗口内变化超过指定幅度时触发"""

    def __init__(
        self,
        rule_id: str,
        name: str,
        description: str,
        indicator: str,
        change: float,
        direction: str,  # "increase" or "decrease"
        time_window_hours: float = 1,
        severity: str = "high"
    ):
        """
        Args:
            indicator: 指标名称
            change: 变化量（正值表示增加，负值表示减少）
            direction: "increase" 或 "decrease"
            time_window_hours: 时间窗口（小时）
        """
        super().__init__(rule_id, name, description, severity)
        self.indicator = indicator
        self.change = change
        self.direction = direction
        self.time_window_hours = time_window_hours

    def evaluate(self, patient_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """评估变化率规则"""
        alerts: List[Dict[str, Any]] = []

        if self.indicator not in patient_data.columns:
            return alerts

        df = patient_data.sort_values('timestamp').copy()
        df = df.dropna(subset=[self.indicator])

        if len(df) < 2:
            return alerts

        # 滑动窗口检查变化率
        for i in range(len(df)):
            current_time = df.iloc[i]['timestamp']
            current_value = df.iloc[i][self.indicator]

            # 查找时间窗口内的起始点
            window_start_time = current_time - timedelta(hours=self.time_window_hours)
            earlier_records = df[df['timestamp'] <= window_start_time]

            if len(earlier_records) == 0:
                continue

            start_value = earlier_records.iloc[-1][self.indicator]
            value_change = current_value - start_value

            # 检查是否满足变化条件
            if self.direction == "decrease":
                if value_change <= self.change:  # change 是负数，如 -20
                    alerts.append(self._create_alert(
                        triggered_at=current_time,
                        details={
                            'indicator': self.indicator,
                            'start_value': float(start_value),
                            'end_value': float(current_value),
                            'change': float(value_change),
                            'required_change': self.change,
                            'direction': self.direction,
                            'time_window_hours': self.time_window_hours
                        }
                    ))
            elif self.direction == "increase":
                if value_change >= self.change:  # change 是正数
                    alerts.append(self._create_alert(
                        triggered_at=current_time,
                        details={
                            'indicator': self.indicator,
                            'start_value': float(start_value),
                            'end_value': float(current_value),
                            'change': float(value_change),
                            'required_change': self.change,
                            'direction': self.direction,
                            'time_window_hours': self.time_window_hours
                        }
                    ))

        return alerts


# ============== 告警引擎 ==============

class AlertEngine:
    """告警规则引擎"""

    def __init__(self):
        self.rules: Dict[str, AlertRule] = {}
        self.active_alerts: List[Dict[str, Any]] = []

    def load_rules_from_yaml(self, yaml_content: str) -> None:
        """从 YAML 内容加载规则"""
        config = yaml.safe_load(yaml_content)

        if not config or 'rules' not in config:
            logger.warning("YAML 配置中未找到 rules 字段")
            return

        for rule_config in config['rules']:
            rule = self._create_rule(rule_config)
            if rule:
                self.rules[rule.rule_id] = rule

        logger.info(f"成功加载 {len(self.rules)} 条告警规则")

    def load_rules_from_file(self, file_path: str) -> None:
        """从 YAML 文件加载规则"""
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"规则配置文件不存在: {file_path}")

        with open(file_path, 'r', encoding='utf-8') as f:
            yaml_content = f.read()

        self.load_rules_from_yaml(yaml_content)

    def _create_rule(self, config: Dict[str, Any]) -> Optional[AlertRule]:
        """根据配置创建规则对象"""
        rule_type = config.get('type')
        rule_id = config.get('id', '')
        name = config.get('name', '')
        description = config.get('description', '')
        severity = config.get('severity', 'medium')

        if rule_type == 'threshold':
            return ThresholdRule(
                rule_id=rule_id,
                name=name,
                description=description,
                indicator=config['indicator'],
                operator=config['operator'],
                threshold=config.get('threshold', 0),  # 对于 operator="or" 的情况可能没有顶层 threshold
                severity=severity,
                conditions=config.get('conditions')
            )
        elif rule_type == 'duration':
            return DurationRule(
                rule_id=rule_id,
                name=name,
                description=description,
                indicator=config['indicator'],
                operator=config['operator'],
                threshold=config['threshold'],
                duration_hours=config['duration_hours'],
                severity=severity
            )
        elif rule_type == 'rate_of_change':
            return RateOfChangeRule(
                rule_id=rule_id,
                name=name,
                description=description,
                indicator=config['indicator'],
                change=config['change'],
                direction=config['direction'],
                time_window_hours=config.get('time_window_hours', 1),
                severity=severity
            )
        else:
            logger.warning(f"未知的规则类型: {rule_type}")
            return None

    def load_default_rules(self) -> None:
        """加载默认告警规则"""
        self.load_rules_from_yaml(DEFAULT_ALERT_RULES)

    def get_rule(self, rule_id: str) -> Optional[AlertRule]:
        """获取指定规则"""
        return self.rules.get(rule_id)

    def get_all_rules(self) -> Dict[str, AlertRule]:
        """获取所有规则"""
        return self.rules.copy()

    def evaluate(self, patient_data: pd.DataFrame) -> List[Dict[str, Any]]:
        """
        评估所有规则在患者数据上的表现

        Args:
            patient_data: 患者时序数据

        Returns:
            所有触发的告警列表
        """
        self.active_alerts = []

        for rule_id, rule in self.rules.items():
            alerts = rule.evaluate(patient_data)
            self.active_alerts.extend(alerts)

        # 按触发时间排序
        self.active_alerts.sort(key=lambda x: x['triggered_at'])

        logger.info(f"评估完成: 共触发 {len(self.active_alerts)} 条告警")
        return self.active_alerts

    def get_active_alerts(self) -> List[Dict[str, Any]]:
        """获取当前活跃告警"""
        return self.active_alerts.copy()

    def get_alerts_by_severity(self, severity: str) -> List[Dict[str, Any]]:
        """按严重程度筛选告警"""
        return [a for a in self.active_alerts if a['severity'] == severity]

    def get_alerts_summary(self) -> Dict[str, Any]:
        """获取告警摘要统计"""
        if not self.active_alerts:
            return {
                'total': 0,
                'by_severity': {},
                'by_rule': {}
            }

        summary: Dict[str, Any] = {
            'total': len(self.active_alerts),
            'by_severity': dict(),
            'by_rule': dict()
        }

        for alert in self.active_alerts:
            # 按严重程度统计
            severity: str = alert['severity']
            by_severity: Dict[str, int] = summary['by_severity']
            by_severity[severity] = by_severity.get(severity, 0) + 1

            # 按规则统计
            rule_id: str = alert['rule_id']
            by_rule: Dict[str, int] = summary['by_rule']
            by_rule[rule_id] = by_rule.get(rule_id, 0) + 1

        return summary


# ============== 便捷函数 ==============

def create_default_engine() -> AlertEngine:
    """创建带有默认规则的告警引擎"""
    engine = AlertEngine()
    engine.load_default_rules()
    return engine


def evaluate_patient_alerts(
    patient_data: pd.DataFrame,
    rules_config: Optional[str] = None
) -> List[Dict[str, Any]]:
    """
    便捷函数：评估患者告警

    Args:
        patient_data: 患者时序数据
        rules_config: 规则配置（YAML 字符串），若为 None 则使用默认规则

    Returns:
        触发的告警列表
    """
    engine = AlertEngine()
    if rules_config:
        engine.load_rules_from_yaml(rules_config)
    else:
        engine.load_default_rules()

    return engine.evaluate(patient_data)