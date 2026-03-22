"""
配置管理模块单元测试
"""

import pytest
import os
import tempfile
from pathlib import Path
import sys
import importlib.util

# 动态加载 config_manager 模块
def load_module_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

# 获取项目根目录
PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_MANAGER_PATH = PROJECT_ROOT / 'src' / 'config_manager.py'

config_manager_module = load_module_from_path('config_manager', str(CONFIG_MANAGER_PATH))
ConfigManager = config_manager_module.ConfigManager
create_config_manager = config_manager_module.create_config_manager


class TestConfigManager:
    """ConfigManager 测试类"""

    @pytest.fixture
    def temp_config_dir(self):
        """创建临时配置目录"""
        with tempfile.TemporaryDirectory() as tmpdir:
            yield Path(tmpdir)

    @pytest.fixture
    def sample_yaml_file(self, temp_config_dir):
        """创建示例 YAML 配置文件"""
        yaml_content = """
model:
  name: gpt-4o-mini
  temperature: 0.7
  max_tokens: 2000

logging:
  verbose: false
  quiet: false
  log_file: null

alert:
  rules_config: config/alert_rules.yaml
"""
        yaml_path = temp_config_dir / "test_config.yaml"
        yaml_path.write_text(yaml_content, encoding='utf-8')
        return yaml_path

    def test_init_empty(self):
        """测试初始化空配置"""
        manager = ConfigManager()
        assert manager.get_all() == {}

    def test_init_with_config_dir(self, temp_config_dir):
        """测试使用配置目录初始化"""
        manager = ConfigManager(config_dir=str(temp_config_dir))
        assert manager._get_config_dir() == temp_config_dir

    def test_load_yaml_file(self, temp_config_dir):
        """测试加载 YAML 文件"""
        yaml_content = """
model:
  name: gpt-4o
  temperature: 0.5
"""
        yaml_path = temp_config_dir / "model.yaml"
        yaml_path.write_text(yaml_content, encoding='utf-8')

        manager = ConfigManager()
        manager.load_yaml(str(yaml_path))

        assert manager.get('model.name') == 'gpt-4o'
        assert manager.get('model.temperature') == 0.5

    def test_load_yaml_directory(self, temp_config_dir, sample_yaml_file):
        """测试加载配置目录"""
        manager = ConfigManager(config_dir=str(temp_config_dir))
        manager.load_yaml()

        assert manager.get('model.name') == 'gpt-4o-mini'
        assert manager.get('logging.verbose') is False

    def test_get_simple_key(self, sample_yaml_file):
        """测试获取简单键"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        assert manager.get('model.name') == 'gpt-4o-mini'
        assert manager.get('model.temperature') == 0.7

    def test_get_nested_key(self, sample_yaml_file):
        """测试获取嵌套键（使用点号分隔）"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        assert manager.get('model.name') == 'gpt-4o-mini'
        assert manager.get('alert.rules_config') == 'config/alert_rules.yaml'

    def test_get_default_value(self, sample_yaml_file):
        """测试获取不存在的键时返回默认值"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        assert manager.get('nonexistent.key', 'default') == 'default'
        assert manager.get('model.nonexistent', 42) == 42

    def test_set_simple_key(self):
        """测试设置简单键"""
        manager = ConfigManager()
        manager.set('model.name', 'claude-3-5-sonnet')

        assert manager.get('model.name') == 'claude-3-5-sonnet'

    def test_set_nested_key(self):
        """测试设置嵌套键"""
        manager = ConfigManager()
        manager.set('model.temperature', 0.9)

        assert manager.get('model.temperature') == 0.9

    def test_set_creates_intermediate_dicts(self):
        """测试设置键时自动创建中间字典"""
        manager = ConfigManager()
        manager.set('a.b.c.d', 42)

        assert manager.get('a.b.c.d') == 42
        assert isinstance(manager.get('a.b.c'), dict)
        assert isinstance(manager.get('a.b'), dict)

    def test_env_override_basic(self):
        """测试基本环境变量覆盖（使用双下划线表示嵌套）"""
        manager = ConfigManager()
        manager.set('model.name', 'original-model')

        # 使用 __ 表示嵌套层级，如 MODEL__NAME -> model.name
        os.environ['NURSING_MONITOR_MODEL__NAME'] = 'env-model'
        try:
            manager.env_override()
            assert manager.get('model.name') == 'env-model'
        finally:
            del os.environ['NURSING_MONITOR_MODEL__NAME']

    def test_env_override_nested(self):
        """测试嵌套配置的环境变量覆盖"""
        manager = ConfigManager()
        manager.set('model.temperature', 0.5)

        os.environ['NURSING_MONITOR_MODEL__TEMPERATURE'] = '0.9'
        try:
            manager.env_override()
            assert manager.get('model.temperature') == 0.9
        finally:
            del os.environ['NURSING_MONITOR_MODEL__TEMPERATURE']

    def test_env_override_boolean(self):
        """测试布尔值环境变量解析"""
        manager = ConfigManager()
        manager.set('logging.verbose', False)

        os.environ['NURSING_MONITOR_LOGGING__VERBOSE'] = 'true'
        try:
            manager.env_override()
            assert manager.get('logging.verbose') is True
        finally:
            del os.environ['NURSING_MONITOR_LOGGING__VERBOSE']

    def test_env_override_integer(self):
        """测试整数值环境变量解析"""
        manager = ConfigManager()
        manager.set('model.max_tokens', 1000)

        os.environ['NURSING_MONITOR_MODEL__MAX_TOKENS'] = '2000'
        try:
            manager.env_override()
            assert manager.get('model.max_tokens') == 2000
        finally:
            del os.environ['NURSING_MONITOR_MODEL__MAX_TOKENS']

    def test_env_override_float(self):
        """测试浮点数值环境变量解析"""
        manager = ConfigManager()
        manager.set('model.temperature', 0.5)

        os.environ['NURSING_MONITOR_MODEL__TEMPERATURE'] = '0.8'
        try:
            manager.env_override()
            assert manager.get('model.temperature') == 0.8
        finally:
            del os.environ['NURSING_MONITOR_MODEL__TEMPERATURE']

    def test_arg_override_basic(self):
        """测试基本命令行参数覆盖"""
        manager = ConfigManager()
        manager.set('logging.verbose', False)

        args = {'verbose': True}
        manager.arg_override(args)

        assert manager.get('logging.verbose') is True

    def test_arg_override_input_path(self):
        """测试输入路径参数覆盖"""
        manager = ConfigManager()
        manager.set('input.path', 'default.csv')

        args = {'input': '/path/to/data.csv'}
        manager.arg_override(args)

        assert manager.get('input.path') == '/path/to/data.csv'

    def test_arg_override_no_llm(self):
        """测试 --no-llm 参数覆盖"""
        manager = ConfigManager()
        manager.set('llm.enabled', True)

        args = {'no_llm': True}
        manager.arg_override(args)

        assert manager.get('llm.enabled') is False

    def test_arg_override_no_llm_fallback(self):
        """测试 --no-llm-fallback 参数覆盖"""
        manager = ConfigManager()
        manager.set('llm.fallback_to_template', False)

        args = {'no_llm_fallback': True}
        manager.arg_override(args)

        assert manager.get('llm.fallback_to_template') is True

    def test_arg_override_batch(self):
        """测试批量分析参数覆盖"""
        manager = ConfigManager()
        manager.set('analysis.batch', False)

        args = {'batch': True}
        manager.arg_override(args)

        assert manager.get('analysis.batch') is True

    def test_priority_yaml_then_env(self, sample_yaml_file):
        """测试优先级：YAML < 环境变量"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        # 初始值
        assert manager.get('model.name') == 'gpt-4o-mini'

        # 设置环境变量（使用双下划线表示嵌套）
        os.environ['NURSING_MONITOR_MODEL__NAME'] = 'env-model'
        try:
            manager.env_override()
            assert manager.get('model.name') == 'env-model'
        finally:
            del os.environ['NURSING_MONITOR_MODEL__NAME']

    def test_priority_yaml_then_arg(self, sample_yaml_file):
        """测试优先级：YAML < 命令行参数"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        # 初始值
        assert manager.get('model.name') == 'gpt-4o-mini'

        # 命令行参数覆盖
        args = {'input': '/new/path.csv'}
        manager.arg_override(args)

        assert manager.get('input.path') == '/new/path.csv'

    def test_priority_env_then_arg(self, sample_yaml_file):
        """测试优先级：环境变量 < 命令行参数"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        # 设置环境变量（使用双下划线表示嵌套）
        os.environ['NURSING_MONITOR_INPUT__PATH'] = '/env/path.csv'
        try:
            manager.env_override()

            # 环境变量已覆盖
            assert manager.get('input.path') == '/env/path.csv'

            # 命令行参数再次覆盖
            args = {'input': '/arg/path.csv'}
            manager.arg_override(args)

            assert manager.get('input.path') == '/arg/path.csv'
        finally:
            del os.environ['NURSING_MONITOR_INPUT__PATH']

    def test_get_all(self, sample_yaml_file):
        """测试获取所有配置"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        all_config = manager.get_all()
        assert isinstance(all_config, dict)
        assert 'model' in all_config
        assert 'logging' in all_config
        assert 'alert' in all_config

    def test_to_dict(self, sample_yaml_file):
        """测试 to_dict 方法"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        config_dict = manager.to_dict()
        assert config_dict == manager.get_all()

    def test_deep_update(self):
        """测试深度合并字典"""
        manager = ConfigManager()

        base = {'model': {'name': 'gpt-4o', 'temperature': 0.5}}
        update = {'model': {'max_tokens': 2000}, 'logging': {'verbose': True}}

        manager._deep_update(base, update)

        assert base['model']['name'] == 'gpt-4o'
        assert base['model']['temperature'] == 0.5
        assert base['model']['max_tokens'] == 2000
        assert base['logging']['verbose'] is True

    def test_deep_update_nested(self):
        """测试嵌套字典深度合并"""
        manager = ConfigManager()

        base = {
            'model': {
                'name': 'gpt-4o',
                'config': {'temperature': 0.5, 'max_tokens': 1000}
            }
        }
        update = {
            'model': {
                'config': {'temperature': 0.9}  # 只更新 temperature
            }
        }

        manager._deep_update(base, update)

        assert base['model']['name'] == 'gpt-4o'
        assert base['model']['config']['temperature'] == 0.9
        assert base['model']['config']['max_tokens'] == 1000  # 保留未更新的值

    def test_parse_env_value_boolean(self):
        """测试环境变量值解析 - 布尔值"""
        manager = ConfigManager()

        assert manager._parse_env_value('true') is True
        assert manager._parse_env_value('True') is True
        assert manager._parse_env_value('TRUE') is True
        assert manager._parse_env_value('yes') is True
        assert manager._parse_env_value('1') is True
        assert manager._parse_env_value('on') is True

        assert manager._parse_env_value('false') is False
        assert manager._parse_env_value('False') is False
        assert manager._parse_env_value('no') is False
        assert manager._parse_env_value('0') is False
        assert manager._parse_env_value('off') is False

    def test_parse_env_value_integer(self):
        """测试环境变量值解析 - 整数值"""
        manager = ConfigManager()

        assert manager._parse_env_value('42') == 42
        assert manager._parse_env_value('-10') == -10
        assert manager._parse_env_value('0') == 0

    def test_parse_env_value_float(self):
        """测试环境变量值解析 - 浮点数值"""
        manager = ConfigManager()

        assert manager._parse_env_value('3.14') == 3.14
        assert manager._parse_env_value('-0.5') == -0.5
        assert manager._parse_env_value('0.0') == 0.0

    def test_parse_env_value_string(self):
        """测试环境变量值解析 - 字符串"""
        manager = ConfigManager()

        assert manager._parse_env_value('hello') == 'hello'
        assert manager._parse_env_value('gpt-4o-mini') == 'gpt-4o-mini'
        assert manager._parse_env_value('') == ''

    def test_create_config_manager_default(self):
        """测试 create_config_manager 便捷函数 - 默认参数"""
        manager = create_config_manager()

        assert isinstance(manager, ConfigManager)
        # 默认应该加载 config 目录
        assert manager._get_config_dir().name == 'config'

    def test_create_config_manager_with_config_path(self, temp_config_dir, sample_yaml_file):
        """测试 create_config_manager 便捷函数 - 指定配置文件"""
        manager = create_config_manager(config_path=str(sample_yaml_file))

        assert manager.get('model.name') == 'gpt-4o-mini'

    def test_create_config_manager_with_args(self, sample_yaml_file):
        """测试 create_config_manager 便捷函数 - 命令行参数"""
        manager = create_config_manager(
            config_path=str(sample_yaml_file),
            args={'verbose': True}
        )

        assert manager.get('logging.verbose') is True

    def test_create_config_manager_with_env(self, sample_yaml_file):
        """测试 create_config_manager 便捷函数 - 环境变量"""
        os.environ['NURSING_MONITOR_MODEL__NAME'] = 'env-model-from-test'
        try:
            manager = create_config_manager(
                config_path=str(sample_yaml_file),
                env_override=True
            )

            assert manager.get('model.name') == 'env-model-from-test'
        finally:
            del os.environ['NURSING_MONITOR_MODEL__NAME']

    def test_load_method(self, sample_yaml_file):
        """测试 load 方法"""
        manager = ConfigManager()
        manager.load(config_path=str(sample_yaml_file))

        assert manager.get('model.name') == 'gpt-4o-mini'

    def test_repr(self, sample_yaml_file):
        """测试 __repr__ 方法"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        repr_str = repr(manager)
        assert 'ConfigManager' in repr_str
        assert 'loaded_files' in repr_str

    def test_str(self, sample_yaml_file):
        """测试 __str__ 方法"""
        manager = ConfigManager()
        manager.load_yaml(str(sample_yaml_file))

        str_output = str(manager)
        assert 'model' in str_output
        assert 'gpt-4o-mini' in str_output


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
