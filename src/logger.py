"""
统一日志系统
支持文件日志和控制台输出，可配置日志级别
"""

import logging
import sys
from pathlib import Path
from typing import Optional


# 默认日志格式
DEFAULT_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
DEFAULT_DATE_FORMAT = '%Y-%m-%d %H:%M:%S'


def setup_logger(
    name: Optional[str] = None,
    level: int = logging.INFO,
    log_file: Optional[str] = None,
    format_string: Optional[str] = None,
    date_format: Optional[str] = None
) -> logging.Logger:
    """
    配置日志系统

    Args:
        name: logger 名称，None 则配置根 logger
        level: 日志级别 (logging.DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: 日志文件路径，None 则只输出到控制台
        format_string: 日志格式字符串，None 则使用默认格式
        date_format: 日期格式字符串，None 则使用默认格式

    Returns:
        配置好的 logger 实例
    """
    # 获取或创建 logger
    if name is None:
        logger = logging.getLogger()  # 根 logger
    else:
        logger = logging.getLogger(name)

    # 设置日志级别
    logger.setLevel(level)

    # 清除已有的 handlers（避免重复）
    logger.handlers.clear()

    # 设置格式
    if format_string is None:
        format_string = DEFAULT_FORMAT
    if date_format is None:
        date_format = DEFAULT_DATE_FORMAT
    formatter = logging.Formatter(format_string, datefmt=date_format)

    # 控制台 handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # 文件 handler（如果指定了日志文件）
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)

        file_handler = logging.FileHandler(
            log_file,
            encoding='utf-8',
            mode='a'
        )
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """
    获取指定名称的 logger

    Args:
        name: logger 名称

    Returns:
        logger 实例
    """
    return logging.getLogger(name)


def set_level(logger_name: str, level: int) -> None:
    """
    动态设置 logger 的日志级别

    Args:
        logger_name: logger 名称
        level: 日志级别
    """
    logger = logging.getLogger(logger_name)
    logger.setLevel(level)
    for handler in logger.handlers:
        handler.setLevel(level)


class LogContext:
    """日志上下文管理器，用于临时更改日志级别"""

    def __init__(self, logger_name: str, level: int):
        self.logger_name = logger_name
        self.new_level = level
        self.old_level: Optional[int] = None

    def __enter__(self):
        logger = logging.getLogger(self.logger_name)
        self.old_level = logger.level
        logger.setLevel(self.new_level)
        return logger

    def __exit__(self, exc_type, exc_val, exc_tb):
        logger = logging.getLogger(self.logger_name)
        if self.old_level is not None:
            logger.setLevel(self.old_level)
        return False
