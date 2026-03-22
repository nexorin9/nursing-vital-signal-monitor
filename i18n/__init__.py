"""
Internationalization (i18n) module for multilingual support.
"""

from typing import Optional, Dict, Any

from i18n.messages_zh import MESSAGES as MESSAGES_ZH, INDICATOR_LABELS as LABELS_ZH
from i18n.messages_en import MESSAGES as MESSAGES_EN, INDICATOR_LABELS as LABELS_EN

# Language to module mapping
_MESSAGES_MAP = {
    "zh": MESSAGES_ZH,
    "en": MESSAGES_EN,
}

_INDICATOR_LABELS_MAP = {
    "zh": LABELS_ZH,
    "en": LABELS_EN,
}

# Supported languages
SUPPORTED_LANGS = ["zh", "en"]

# Default language
DEFAULT_LANG = "zh"


def get_message(key: str, lang: str = DEFAULT_LANG) -> str:
    """
    Get a localized message string.

    Args:
        key: Message key
        lang: Language code ('zh' or 'en')

    Returns:
        Localized message string, or the key itself if not found
    """
    messages = _MESSAGES_MAP.get(lang, MESSAGES_ZH)
    return messages.get(key, key)


def get_indicator_label(indicator: str, lang: str = DEFAULT_LANG) -> str:
    """
    Get a localized indicator label.

    Args:
        indicator: Indicator key (e.g., 'temperature', 'pulse')
        lang: Language code ('zh' or 'en')

    Returns:
        Localized indicator label
    """
    labels = _INDICATOR_LABELS_MAP.get(lang, LABELS_ZH)
    return labels.get(indicator, indicator)


def get_severity_description(severity: str, lang: str = DEFAULT_LANG) -> str:
    """
    Get a localized severity description.

    Args:
        severity: Severity level ('critical', 'high', 'medium', 'low')
        lang: Language code ('zh' or 'en')

    Returns:
        Localized severity description
    """
    from i18n.messages_zh import SEVERITY_DESCRIPTIONS as DESC_ZH
    from i18n.messages_en import SEVERITY_DESCRIPTIONS as DESC_EN

    desc_map = {"zh": DESC_ZH, "en": DESC_EN}
    descs = desc_map.get(lang, DESC_ZH)
    return descs.get(severity, severity)


def get_severity_label(severity: str, lang: str = DEFAULT_LANG) -> str:
    """
    Get a localized severity label.

    Args:
        severity: Severity level
        lang: Language code

    Returns:
        Localized severity label (e.g., 'CRITICAL' or '严重')
    """
    from i18n.messages_zh import SEVERITY_LABELS as LABELS_ZH
    from i18n.messages_en import SEVERITY_LABELS as LABELS_EN

    label_map = {"zh": LABELS_ZH, "en": LABELS_EN}
    labels = label_map.get(lang, LABELS_ZH)
    return labels.get(severity, severity.upper())


def t(key: str, lang: str = DEFAULT_LANG, **kwargs) -> str:
    """
    Translate a message key with optional formatting.

    Args:
        key: Message key
        lang: Language code
        **kwargs: Format arguments

    Returns:
        Formatted localized message
    """
    msg = get_message(key, lang)
    if kwargs:
        msg = msg.format(**kwargs)
    return msg
