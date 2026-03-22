"""
配置管理系统
从 YAML 文件和环境变量加载配置，支持命令行参数覆盖

优先级（从低到高）：
1. YAML 配置文件（默认值）
2. 环境变量
3. 命令行参数
"""

import os
import yaml
import logging
from pathlib import Path
from typing import Any, Dict, Optional, List
from copy import deepcopy

logger = logging.getLogger(__name__)


class ConfigManager:
    """配置管理器，支持多层配置覆盖"""

    def __init__(self, config_dir: Optional[str] = None):
        """
        初始化配置管理器

        Args:
            config_dir: 配置文件目录，默认使用项目根目录的 config/ 目录
        """
        self._config: Dict[str, Any] = {}
        self._config_dir = config_dir
        self._env_prefix = "NURSING_MONITOR_"
        self._loaded_files: List[str] = []

    def _get_config_dir(self) -> Path:
        """获取配置文件目录"""
        if self._config_dir:
            return Path(self._config_dir)
        # 默认使用项目根目录的 config/
        return Path(__file__).parent.parent / "config"

    def load_yaml(self, file_path: Optional[str] = None) -> None:
        """
        从 YAML 文件加载配置

        Args:
            file_path: 配置文件路径，若为 None 则加载 config_dir 下的所有 YAML 文件
        """
        if file_path:
            # 加载指定文件
            path = Path(file_path)
            if not path.exists():
                logger.warning(f"配置文件不存在: {file_path}")
                return
            self._load_yaml_file(path)
        else:
            # 加载 config_dir 下的所有 YAML 文件
            config_dir = self._get_config_dir()
            if not config_dir.exists():
                logger.warning(f"配置目录不存在: {config_dir}")
                return

            for yaml_file in config_dir.glob("*.yaml"):
                self._load_yaml_file(yaml_file)
            for yaml_file in config_dir.glob("*.yml"):
                self._load_yaml_file(yaml_file)

    def _load_yaml_file(self, path: Path) -> None:
        """加载单个 YAML 文件"""
        try:
            with open(path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                if data:
                    self._deep_update(self._config, data)
                    self._loaded_files.append(str(path))
                    logger.debug(f"已加载配置文件: {path}")
        except Exception as e:
            logger.error(f"加载配置文件失败 {path}: {e}")

    def _deep_update(self, base: Dict, update: Dict) -> None:
        """深度合并字典"""
        for key, value in update.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._deep_update(base[key], value)
            else:
                base[key] = deepcopy(value)

    def get(self, key: str, default: Any = None) -> Any:
        """
        获取配置值

        支持点号分隔的嵌套键，如 "model.name"

        Args:
            key: 配置键
            default: 默认值

        Returns:
            配置值，若不存在则返回默认值
        """
        keys = key.split('.')
        value = self._config

        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default

        return value

    def set(self, key: str, value: Any) -> None:
        """
        设置配置值

        支持点号分隔的嵌套键，如 "model.name"

        Args:
            key: 配置键
            value: 配置值
        """
        keys = key.split('.')
        config = self._config

        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]

        config[keys[-1]] = deepcopy(value)

    def env_override(self) -> None:
        """
        用环境变量覆盖配置

        环境变量命名规则: NURSING_MONITOR_{SECTION}_{KEY}
        例如: NURSING_MONITOR_MODEL_NAME=gpt-4o
              NURSING_MONITOR_LLM_CONFIG_MODEL_NAME=gpt-4o

        对于嵌套配置，使用双下划线 __ 替代点号
        例如: NURSING_MONITOR_MODEL__NAME=gpt-4o
        """
        for env_key, env_value in os.environ.items():
            if not env_key.startswith(self._env_prefix):
                continue

            # 移除前缀，转换为配置键
            config_key = env_key[len(self._env_prefix):]

            # 将双下划线替换为点号
            config_key = config_key.lower().replace('__', '.')

            # 尝试解析值类型
            parsed_value = self._parse_env_value(env_value)

            # 设置配置值
            self.set(config_key, parsed_value)
            logger.debug(f"环境变量覆盖配置: {config_key} = {parsed_value}")

    def _parse_env_value(self, value: str) -> Any:
        """解析环境变量值为合适的 Python 类型"""
        # 布尔值
        if value.lower() in ('true', 'yes', '1', 'on'):
            return True
        if value.lower() in ('false', 'no', '0', 'off'):
            return False

        # 数值
        try:
            if '.' in value:
                return float(value)
            return int(value)
        except ValueError:
            pass

        # JSON 解析
        if value.startswith('{') or value.startswith('['):
            try:
                import json
                return json.loads(value)
            except Exception:
                pass

        # 字符串
        return value

    def arg_override(self, args: Dict[str, Any]) -> None:
        """
        用命令行参数覆盖配置

        Args:
            args: 命令行参数字典
        """
        # 定义命令行参数到配置键的映射
        arg_to_config_map = {
            'verbose': 'logging.verbose',
            'quiet': 'logging.quiet',
            'log_file': 'logging.log_file',
            'input': 'input.path',
            'output': 'output.path',
            'format': 'output.format',
            'patient_id': 'analysis.patient_id',
            'batch': 'analysis.batch',
            'summary_output': 'output.summary_path',
            'top_n': 'analysis.top_n',
            'rules_config': 'alert.rules_config',
            'no_llm': 'llm.enabled',
            'no_llm_fallback': 'llm.fallback_to_template',
            'export_alerts': 'export.alerts_path',
            'export_alerts_format': 'export.alerts_format',
            'export_json': 'export.json_path',
            'lang': 'i18n.language',
        }

        for arg_key, config_key in arg_to_config_map.items():
            if arg_key in args and args[arg_key] is not None:
                value = args[arg_key]
                # 处理布尔值的反转（如 --no-llm 应该是 llm.enabled = False）
                if arg_key == 'no_llm':
                    value = False
                elif arg_key == 'no_llm_fallback':
                    value = True

                self.set(config_key, value)
                logger.debug(f"命令行参数覆盖配置: {config_key} = {value}")

    def load(self, config_path: Optional[str] = None) -> None:
        """
        加载配置的完整流程

        1. 从 YAML 文件加载默认配置
        2. 用环境变量覆盖
        3. （可选）立即用命令行参数覆盖

        Args:
            config_path: 配置文件路径
        """
        # 1. 从 YAML 加载
        self.load_yaml(config_path)

        # 2. 环境变量覆盖
        self.env_override()

    def get_all(self) -> Dict[str, Any]:
        """获取所有配置"""
        return deepcopy(self._config)

    def to_dict(self) -> Dict[str, Any]:
        """获取所有配置（别名）"""
        return self.get_all()

    def __repr__(self) -> str:
        return f"ConfigManager(loaded_files={self._loaded_files}, config={self._config})"

    def __str__(self) -> str:
        return yaml.dump(self._config, allow_unicode=True, default_flow_style=False)


def create_config_manager(
    config_dir: Optional[str] = None,
    config_path: Optional[str] = None,
    env_override: bool = True,
    args: Optional[Dict[str, Any]] = None
) -> ConfigManager:
    """
    创建并初始化配置管理器的便捷函数

    Args:
        config_dir: 配置文件目录
        config_path: 特定配置文件路径
        env_override: 是否应用环境变量覆盖
        args: 命令行参数字典

    Returns:
        配置管理器实例
    """
    manager = ConfigManager(config_dir=config_dir)

    # 加载 YAML 配置
    if config_path:
        manager.load_yaml(config_path)
    else:
        manager.load_yaml()

    # 应用环境变量覆盖
    if env_override:
        manager.env_override()

    # 应用命令行参数覆盖
    if args:
        manager.arg_override(args)

    return manager
