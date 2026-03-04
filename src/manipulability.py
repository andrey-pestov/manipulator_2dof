"""Анализ манипулируемости и ограничения по моменту/току.

Манипулируемость показывает, насколько эффективно шарниры могут создавать
радиальную силу в текущей конфигурации. В плохих конфигурациях (полное
выпрямление, сильное складывание) механическое преимущество падает.
"""

import numpy as np
from .kinematics import ArmParams, jacobian


def compute_manipulability(q1: float, q2: float, params: ArmParams) -> float:
    """Вычислить меру манипулируемости (Ёсикава).

    w = sqrt(det(J * J^T))

    Чем больше w, тем лучше манипулятор может создавать силу/скорость
    в произвольном направлении.

    Returns:
        w: мера манипулируемости (>=0, 0 = сингулярность)
    """
    J = jacobian(q1, q2, params)
    w = np.sqrt(max(0.0, np.linalg.det(J @ J.T)))
    return w


def max_radial_force(q1: float, q2: float,
                     radial_direction: np.ndarray,
                     params: ArmParams,
                     max_torque_q1: float,
                     max_torque_q2: float) -> float:
    """Максимальная радиальная сила при текущих токовых лимитах.

    Используем связь F = J^{-T} * tau для оценки максимальной силы.

    Args:
        radial_direction: единичный вектор радиального направления [nx, ny]
        max_torque_q1: макс. момент шарнира 1, Н·м
        max_torque_q2: макс. момент шарнира 2, Н·м

    Returns:
        F_max: максимальная радиальная сила, Н
    """
    J = jacobian(q1, q2, params)

    det_J = np.linalg.det(J)
    if abs(det_J) < 1e-10:
        return 0.0

    # J^{-T} = inv(J)^T
    J_inv_T = np.linalg.inv(J).T

    # Для каждой комбинации предельных моментов — вычислить радиальную силу
    # и взять максимум
    best_force = 0.0
    for s1 in [-1, 1]:
        for s2 in [-1, 1]:
            tau = np.array([s1 * max_torque_q1, s2 * max_torque_q2])
            F_cartesian = J_inv_T @ tau
            F_radial = np.dot(F_cartesian, radial_direction)
            if F_radial > best_force:
                best_force = F_radial

    return best_force


def optimal_q2_for_manipulability(params: ArmParams,
                                  n_samples: int = 100) -> float:
    """Найти q2, при котором манипулируемость максимальна (при q1=pi/4).

    Returns:
        q2_optimal: оптимальный угол q2, рад
    """
    q1_test = np.pi / 4  # фиксируем q1 для поиска
    q2_range = np.linspace(params.q2_min, params.q2_max, n_samples)

    best_w = 0.0
    best_q2 = params.q2_min

    for q2 in q2_range:
        w = compute_manipulability(q1_test, q2, params)
        if w > best_w:
            best_w = w
            best_q2 = q2

    return best_q2
