"""Admittance-контроллер для управления прижимом манипулятора.

Admittance control: вход — сила (с тензодатчика), выход — коррекция позиции.
Базовое уравнение (демпфер): D * dr/dt = F_desired - F_measured
→ dr = ((F_desired - F_measured) / D) * dt
"""

import numpy as np
from dataclasses import dataclass, field
from .utils import clamp, ema_filter


@dataclass
class AdmittanceParams:
    """Параметры admittance-контроллера."""
    D: float = 5000.0           # виртуальное демпфирование, Н·с/м
    F_desired: float = 50.0     # целевая сила прижима, Н
    dr_max: float = 0.001       # макс. коррекция за такт, м
    r_min: float = 0.05         # мин. радиальная позиция, м
    r_max: float = 0.40         # макс. радиальная позиция, м
    alpha: float = 0.05         # коэффициент EMA-фильтра
    predictor_gain: float = 0.3 # коэффициент предиктора задержки
    tau_delay: float = 0.050    # оценка задержки CAN, с
    dt: float = 0.01            # период контура, с

    @classmethod
    def from_config(cls, cfg: dict) -> "AdmittanceParams":
        adm = cfg["admittance"]
        flt = cfg["filtering"]
        com = cfg["communication"]
        return cls(
            D=adm["D"],
            F_desired=adm["F_desired"],
            dr_max=adm["dr_max"],
            r_min=adm["r_min"],
            r_max=adm["r_max"],
            alpha=flt["alpha"],
            predictor_gain=flt["predictor_gain"],
            tau_delay=com["tau_delay"],
            dt=com["dt"],
        )


class AdmittanceController:
    """Admittance-контроллер: управление радиальной позицией по силе прижима."""

    def __init__(self, params: AdmittanceParams, r_initial: float):
        self.p = params
        self.r_target = r_initial
        self.F_filtered = 0.0
        self.F_prev = 0.0
        self.F_desired_effective = params.F_desired

    def reset(self, r_initial: float):
        """Сбросить состояние контроллера."""
        self.r_target = r_initial
        self.F_filtered = 0.0
        self.F_prev = 0.0
        self.F_desired_effective = self.p.F_desired

    def set_desired_force(self, F_desired: float):
        """Установить целевую силу прижима."""
        self.F_desired_effective = F_desired

    def update(self, F_contact_estimated: float,
               manipulability: float = 1.0,
               manip_threshold: float = 0.01) -> float:
        """Один шаг admittance-контроллера.

        Args:
            F_contact_estimated: оценённая контактная сила (после компенсации
                гравитации), Н
            manipulability: текущая манипулируемость (0..1+)
            manip_threshold: порог снижения силы

        Returns:
            r_target: новая целевая радиальная позиция, м
        """
        # --- Фильтрация ---
        self.F_filtered = ema_filter(
            F_contact_estimated, self.F_filtered, self.p.alpha
        )

        # --- Предиктор Смита (линейная экстраполяция) ---
        dF = self.F_filtered - self.F_prev
        prediction_steps = self.p.tau_delay / self.p.dt
        F_predicted = (self.F_filtered
                       + dF * prediction_steps * self.p.predictor_gain)

        # --- Снижение силы при плохой манипулируемости ---
        F_desired = self.F_desired_effective
        if manipulability < manip_threshold and manip_threshold > 0:
            F_desired = F_desired * (manipulability / manip_threshold)

        # --- Admittance: D * v = F_desired - F_predicted ---
        e_f = F_desired - F_predicted
        dr = (e_f / self.p.D) * self.p.dt

        # --- Ограничение скорости коррекции ---
        dr = clamp(dr, -self.p.dr_max, self.p.dr_max)

        # --- Обновление целевой позиции ---
        self.r_target += dr
        self.r_target = clamp(self.r_target, self.p.r_min, self.p.r_max)

        # --- Сохранить для следующего шага ---
        self.F_prev = self.F_filtered

        return self.r_target

    @property
    def force_error(self) -> float:
        """Текущая ошибка силы."""
        return self.F_desired_effective - self.F_filtered

    @property
    def filtered_force(self) -> float:
        """Текущая отфильтрованная сила."""
        return self.F_filtered
