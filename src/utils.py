"""Утилиты: clamp, фильтры, загрузка конфигурации."""

import yaml
import numpy as np


def clamp(value: float, lo: float, hi: float) -> float:
    """Ограничить значение в диапазоне [lo, hi]."""
    return max(lo, min(hi, value))


def ema_filter(new_val: float, prev_filtered: float, alpha: float) -> float:
    """Экспоненциальный скользящий средний (EMA) фильтр первого порядка.

    alpha ближе к 0 — сильная фильтрация (медленная реакция).
    alpha ближе к 1 — слабая фильтрация (быстрая реакция).
    """
    return alpha * new_val + (1.0 - alpha) * prev_filtered


def load_config(path: str) -> dict:
    """Загрузить YAML-конфигурацию."""
    with open(path, "r") as f:
        return yaml.safe_load(f)


def wrap_angle(angle: float) -> float:
    """Нормализовать угол в [-pi, pi]."""
    return (angle + np.pi) % (2 * np.pi) - np.pi
