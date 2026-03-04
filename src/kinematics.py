"""Кинематика двузвенного манипулятора с неидеальным параллелограммом.

Система координат:
  - Начало: ось центрального тела робота
  - X: радиальная ось (от оси трубы к стенке) для данного манипулятора
  - Y: осевая ось (вдоль трубы) — здесь не используется (2D задача в плоскости)
  - Углы q1, q2 измеряются от радиальной оси

Манипулятор крепится на радиусе base_radius от оси тела.
Шарнир 1 (q1) вращает звено 1 от основания.
Шарнир 2 (q2) вращает звено 2 от локтя.

Параллелограммный механизм: ориентация каретки = q1 + K * q2,
где K — коэффициент неидеальности (0 = идеальный, 1 = простой двузвенник).
"""

import numpy as np
from dataclasses import dataclass


@dataclass
class ArmParams:
    """Параметры геометрии одного манипулятора."""
    L1: float           # длина звена 1, м
    L2: float           # длина звена 2, м
    base_radius: float  # радиус крепления к телу, м
    carriage_length: float  # длина каретки, м
    parallelogram_K: float  # коэффициент параллелограмма
    q1_min: float
    q1_max: float
    q2_min: float
    q2_max: float

    @classmethod
    def from_config(cls, cfg: dict) -> "ArmParams":
        kin = cfg["kinematics"]
        jl = cfg["joint_limits"]
        return cls(
            L1=kin["L1"],
            L2=kin["L2"],
            base_radius=kin["base_radius"],
            carriage_length=kin["carriage_length"],
            parallelogram_K=kin["parallelogram_K"],
            q1_min=jl["q1_min"],
            q1_max=jl["q1_max"],
            q2_min=jl["q2_min"],
            q2_max=jl["q2_max"],
        )


def forward_kinematics(q1: float, q2: float, params: ArmParams) -> dict:
    """Прямая кинематика: (q1, q2) -> позиция и ориентация каретки.

    Returns:
        dict с ключами:
          - elbow: (x, y) позиция локтя
          - contact: (x, y) позиция точки контакта каретки
          - ee_angle: ориентация каретки (угол нормали к каретке)
          - r: радиальное расстояние точки контакта от оси тела
    """
    # Позиция основания манипулятора (на радиусе base_radius по радиальной оси)
    x_base = params.base_radius
    y_base = 0.0

    # Позиция локтя
    x_elbow = x_base + params.L1 * np.cos(q1)
    y_elbow = y_base + params.L1 * np.sin(q1)

    # Абсолютный угол звена 2 = q1 + q2 (q2 — относительный угол в локте)
    abs_angle_link2 = q1 + q2

    # Позиция точки контакта каретки (конец звена 2 + каретка)
    L_total = params.L2 + params.carriage_length
    x_contact = x_elbow + L_total * np.cos(abs_angle_link2)
    y_contact = y_elbow + L_total * np.sin(abs_angle_link2)

    # Ориентация каретки (нормаль) с учётом параллелограмма
    # Для идеального параллелограмма (K=0): ee_angle = q1
    # Для простого двузвенника (K=1): ee_angle = q1 + q2
    ee_angle = q1 + params.parallelogram_K * q2

    # Радиальное расстояние от оси тела
    r = np.sqrt(x_contact**2 + y_contact**2)

    return {
        "elbow": (x_elbow, y_elbow),
        "contact": (x_contact, y_contact),
        "ee_angle": ee_angle,
        "r": r,
    }


def jacobian(q1: float, q2: float, params: ArmParams) -> np.ndarray:
    """Якобиан манипулятора: отображение (dq1, dq2) -> (dx, dy).

    Для точки контакта каретки.

    Returns:
        J: матрица 2x2 [[dx/dq1, dx/dq2], [dy/dq1, dy/dq2]]
    """
    L_total = params.L2 + params.carriage_length
    abs2 = q1 + q2

    # dx/dq1 = -L1*sin(q1) - L_total*sin(q1+q2)
    # dx/dq2 = -L_total*sin(q1+q2)
    # dy/dq1 = L1*cos(q1) + L_total*cos(q1+q2)
    # dy/dq2 = L_total*cos(q1+q2)
    J = np.array([
        [-params.L1 * np.sin(q1) - L_total * np.sin(abs2),
         -L_total * np.sin(abs2)],
        [params.L1 * np.cos(q1) + L_total * np.cos(abs2),
         L_total * np.cos(abs2)],
    ])
    return J


def radial_jacobian(q1: float, q2: float, params: ArmParams,
                    radial_direction: np.ndarray) -> np.ndarray:
    """Якобиан в радиальном направлении: (dq1, dq2) -> dr.

    Проецируем полный якобиан на единичный вектор радиального направления.

    Args:
        radial_direction: единичный вектор радиальной оси [nx, ny]

    Returns:
        Jr: вектор 1x2 — производная радиальной позиции по углам шарниров
    """
    J = jacobian(q1, q2, params)
    Jr = radial_direction @ J  # (1x2) = (1x2) @ (2x2)
    return Jr


def inverse_kinematics(r_target: float, theta_radial: float,
                       params: ArmParams) -> tuple[float, float] | None:
    """Обратная кинематика: (r_target, theta_radial) -> (q1, q2).

    Находим (q1, q2) такие, что:
      1) Радиальное расстояние точки контакта = r_target
      2) Ориентация каретки (ee_angle) ≈ theta_radial (перпендикулярность к стенке)

    Упрощение: манипулятор работает в плоскости, точка контакта на радиальной оси.
    Задача сводится к 2D IK для точки на прямой.

    Args:
        r_target: целевое радиальное расстояние от оси тела, м
        theta_radial: целевой угол радиальной оси (от горизонтали), рад
        params: параметры манипулятора

    Returns:
        (q1, q2) или None если недостижимо
    """
    L_total = params.L2 + params.carriage_length

    # Целевая точка контакта в локальной СК манипулятора
    # (манипулятор закреплён на base_radius по радиальной оси)
    # Точка контакта должна быть на расстоянии r_target от оси тела,
    # по радиальному направлению theta_radial.
    # В локальной СК (основание манипулятора):
    x_target = r_target * np.cos(theta_radial) - params.base_radius
    y_target = r_target * np.sin(theta_radial)

    # Расстояние от основания до целевой точки
    d = np.sqrt(x_target**2 + y_target**2)

    # Проверка достижимости
    L1 = params.L1
    if d > L1 + L_total or d < abs(L1 - L_total):
        return None

    # Стандартная IK для двузвенника
    cos_q2 = (d**2 - L1**2 - L_total**2) / (2 * L1 * L_total)
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)

    # Выбираем "локоть вверх" (q2 > 0) для лучшей манипулируемости
    q2_abs = np.arccos(cos_q2)

    # Угол до целевой точки
    phi = np.arctan2(y_target, x_target)

    # Угол треугольника
    beta = np.arctan2(L_total * np.sin(q2_abs),
                      L1 + L_total * np.cos(q2_abs))

    q1 = phi - beta
    q2 = q2_abs  # относительный угол в локте

    # Проверка условия перпендикулярности с учётом параллелограмма
    # ee_angle = q1 + K * q2 должен быть ≈ theta_radial
    # Если не совпадает — итеративная коррекция
    K = params.parallelogram_K
    ee_angle = q1 + K * q2
    angle_error = theta_radial - ee_angle

    # Простая итеративная коррекция (до 10 итераций)
    for _ in range(10):
        if abs(angle_error) < 1e-4:
            break
        # Корректируем q1 для достижения нужной ориентации
        # ee_angle = q1 + K*q2 → нужен q1 = theta_radial - K*q2
        q1_corrected = theta_radial - K * q2

        # Пересчитываем q2 для нового q1 (чтобы дотянуться до r_target)
        x_rel = x_target - L1 * np.cos(q1_corrected)
        y_rel = y_target - L1 * np.sin(q1_corrected)
        d_rel = np.sqrt(x_rel**2 + y_rel**2)

        if d_rel > L_total + 1e-6:
            break  # не дотягиваемся — используем предыдущее приближение

        # q2 — относительный угол, пересчитанный из нового положения
        abs_angle2 = np.arctan2(y_rel, x_rel)
        q2 = abs_angle2 - q1_corrected
        q1 = q1_corrected

        ee_angle = q1 + K * q2
        angle_error = theta_radial - ee_angle

    # Проверка лимитов
    if not (params.q1_min <= q1 <= params.q1_max):
        return None
    if not (params.q2_min <= q2 <= params.q2_max):
        return None

    return (q1, q2)


def ee_orientation(q1: float, q2: float, K: float) -> float:
    """Ориентация каретки с учётом неидеального параллелограмма."""
    return q1 + K * q2
