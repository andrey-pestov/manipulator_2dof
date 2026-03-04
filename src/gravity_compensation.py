"""Компенсация гравитации на тензодатчике и оценка контактной силы.

Тензодатчик стоит у локтя (шарнир 2). Он измеряет суммарный момент:
  tau_measured = F_contact * L_arm + tau_gravity + tau_inertial + tau_friction

Гравитационный момент зависит от:
  - Конфигурации (q1, q2)
  - Ориентации робота в трубе
  - Позиции манипулятора по окружности (arm_angle)
"""

import numpy as np
from dataclasses import dataclass
from .kinematics import ArmParams


@dataclass
class DynamicsParams:
    """Массово-инерционные параметры для компенсации гравитации."""
    m_link2: float       # масса звена 2 + каретка, кг
    carriage_length: float  # длина каретки, м
    L2: float            # длина звена 2, м
    gravity: float       # ускорение свободного падения, м/с^2

    @classmethod
    def from_config(cls, cfg: dict) -> "DynamicsParams":
        dyn = cfg["dynamics"]
        kin = cfg["kinematics"]
        return cls(
            m_link2=dyn["m_link2"],
            carriage_length=kin["carriage_length"],
            L2=kin["L2"],
            gravity=dyn["gravity"],
        )


def gravity_torque_at_elbow(q1: float, q2: float,
                            arm_angle: float,
                            robot_pitch: float,
                            dyn: DynamicsParams) -> float:
    """Оценка гравитационного момента на тензодатчике у локтя.

    Args:
        q1: угол шарнира 1, рад
        q2: угол шарнира 2, рад (относительный)
        arm_angle: угол установки манипулятора по окружности тела, рад
            (0 = верх, pi = низ)
        robot_pitch: наклон робота вдоль оси трубы, рад
            (0 = горизонтально, pi/2 = вертикально вверх)
        dyn: массово-инерционные параметры

    Returns:
        tau_gravity: гравитационный момент на тензодатчике, Н·м
    """
    # Абсолютный угол звена 2 в глобальной СК
    abs_angle_link2 = q1 + q2

    # Расстояние от тензодатчика до центра масс (приближение: середина звена2+каретка)
    L_cg = (dyn.L2 + dyn.carriage_length) / 2.0

    # Угол вектора гравитации в плоскости манипулятора
    # Зависит от ориентации манипулятора на окружности и наклона робота
    # Для горизонтальной трубы (pitch=0): гравитация направлена "вниз"
    # Компонента гравитации в плоскости манипулятора:
    g_planar = dyn.gravity * np.cos(robot_pitch)

    # Угол гравитации в системе координат манипулятора
    # arm_angle=0 (верх) → гравитация тянет ЦМ "к оси" (уменьшает момент)
    # arm_angle=pi (низ) → гравитация тянет ЦМ "от оси" (увеличивает момент)
    grav_angle_in_arm_frame = arm_angle

    # Момент от гравитации:
    # tau = m * g_planar * L_cg * sin(abs_angle_link2 + grav_angle_in_arm_frame)
    # sin — потому что момент = сила * плечо, плечо = L_cg * sin(угол между звеном и вертикалью)
    tau_gravity = (dyn.m_link2 * g_planar * L_cg
                   * np.sin(abs_angle_link2 + grav_angle_in_arm_frame))

    return tau_gravity


def estimate_contact_force(tau_measured: float,
                           q1: float, q2: float,
                           arm_angle: float,
                           robot_pitch: float,
                           arm_params: ArmParams,
                           dyn: DynamicsParams) -> float:
    """Оценка контактной силы из показаний тензодатчика.

    F_contact = (tau_measured - tau_gravity) / L_arm_effective

    Args:
        tau_measured: показание тензодатчика, Н·м
        q1, q2: углы шарниров, рад
        arm_angle: угол установки манипулятора, рад
        robot_pitch: наклон робота, рад
        arm_params: параметры геометрии
        dyn: параметры динамики

    Returns:
        F_contact: оценённая контактная сила, Н (положительная = прижим)
    """
    tau_grav = gravity_torque_at_elbow(q1, q2, arm_angle, robot_pitch, dyn)
    L_arm_effective = arm_params.L2 + arm_params.carriage_length

    F_contact = (tau_measured - tau_grav) / L_arm_effective
    return F_contact


class GravityCalibrator:
    """Калибровка гравитационной модели по экспериментальным данным.

    Процедура калибровки:
    1. Двигать манипулятор БЕЗ контакта со стенкой
    2. Записывать (q1, q2, tau_measured) для разных конфигураций
    3. Подогнать параметры гравитационной модели
    """

    def __init__(self):
        self.samples: list[tuple[float, float, float]] = []  # (q1, q2, tau)

    def add_sample(self, q1: float, q2: float, tau_measured: float):
        """Добавить измерение без контакта."""
        self.samples.append((q1, q2, tau_measured))

    def calibrate(self, arm_angle: float, robot_pitch: float,
                  L2: float, carriage_length: float,
                  gravity: float = 9.81) -> tuple[float, float]:
        """Подогнать m_link2 и смещение по МНК.

        Модель: tau = m * g_planar * L_cg * sin(q1 + q2 + arm_angle) + offset

        Returns:
            (m_estimated, offset): масса и смещение нуля датчика
        """
        if len(self.samples) < 2:
            raise ValueError("Нужно минимум 2 измерения для калибровки")

        g_planar = gravity * np.cos(robot_pitch)
        L_cg = (L2 + carriage_length) / 2.0

        # МНК: tau = A * [m, offset]^T
        # A[:,0] = g_planar * L_cg * sin(q1+q2+arm_angle)
        # A[:,1] = 1
        A = np.zeros((len(self.samples), 2))
        b = np.zeros(len(self.samples))

        for i, (q1, q2, tau) in enumerate(self.samples):
            A[i, 0] = g_planar * L_cg * np.sin(q1 + q2 + arm_angle)
            A[i, 1] = 1.0
            b[i] = tau

        result, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        m_estimated = result[0]
        offset = result[1]

        return m_estimated, offset
