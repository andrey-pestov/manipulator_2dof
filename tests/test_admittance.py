"""Тесты admittance-контроллера."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.admittance_controller import AdmittanceController, AdmittanceParams


@pytest.fixture
def params():
    return AdmittanceParams(
        D=5000.0, F_desired=50.0, dr_max=0.001,
        r_min=0.05, r_max=0.40, alpha=0.05,
        predictor_gain=0.3, tau_delay=0.05, dt=0.01,
    )


class TestAdmittanceController:
    def test_no_contact_moves_outward(self, params):
        """Без контакта (F=0): контроллер двигает каретку к стенке."""
        ctrl = AdmittanceController(params, r_initial=0.20)
        r_prev = 0.20
        for _ in range(100):
            r = ctrl.update(0.0)
            assert r >= r_prev  # движется наружу
            r_prev = r

    def test_excessive_force_moves_inward(self, params):
        """Избыточная сила: контроллер отводит каретку от стенки."""
        ctrl = AdmittanceController(params, r_initial=0.30)
        # Подаём постоянную силу больше целевой
        for _ in range(50):
            ctrl.update(100.0)  # F > F_desired

        # r_target должен уменьшиться
        assert ctrl.r_target < 0.30

    def test_at_desired_force_stable(self, params):
        """При F=F_desired: r_target не меняется (после сходимости фильтра)."""
        ctrl = AdmittanceController(params, r_initial=0.25)
        # Подаём точно целевую силу много раз
        for _ in range(500):
            ctrl.update(50.0)

        r_stable = ctrl.r_target
        # Ещё несколько шагов — не должно измениться
        for _ in range(10):
            ctrl.update(50.0)
            assert abs(ctrl.r_target - r_stable) < 1e-8

    def test_dr_max_limits_rate(self, params):
        """Ограничение dr_max: за один такт не более dr_max."""
        ctrl = AdmittanceController(params, r_initial=0.20)
        r_before = ctrl.r_target
        ctrl.update(0.0)  # большая ошибка (F_desired=50, F=0)
        dr = abs(ctrl.r_target - r_before)
        assert dr <= params.dr_max + 1e-10

    def test_r_min_r_max_limits(self, params):
        """r_target не выходит за пределы [r_min, r_max]."""
        ctrl = AdmittanceController(params, r_initial=0.05)
        for _ in range(1000):
            ctrl.update(200.0)  # сильная сила — отводит назад
        assert ctrl.r_target >= params.r_min

        ctrl2 = AdmittanceController(params, r_initial=0.40)
        for _ in range(1000):
            ctrl2.update(0.0)  # нет силы — двигает к стенке
        assert ctrl2.r_target <= params.r_max

    def test_manipulability_reduces_force(self, params):
        """Плохая манипулируемость снижает эффективную целевую силу."""
        ctrl = AdmittanceController(params, r_initial=0.25)
        # При хорошей манипулируемости
        ctrl.update(0.0, manipulability=0.1, manip_threshold=0.01)
        r_good = ctrl.r_target

        ctrl2 = AdmittanceController(params, r_initial=0.25)
        # При плохой манипулируемости (ниже порога)
        ctrl2.update(0.0, manipulability=0.005, manip_threshold=0.01)
        r_bad = ctrl2.r_target

        # При плохой манипулируемости r_target растёт медленнее
        assert r_bad <= r_good

    def test_reset(self, params):
        """reset() сбрасывает состояние."""
        ctrl = AdmittanceController(params, r_initial=0.25)
        for _ in range(100):
            ctrl.update(30.0)

        ctrl.reset(0.20)
        assert ctrl.r_target == 0.20
        assert ctrl.F_filtered == 0.0
        assert ctrl.F_prev == 0.0

    def test_force_error_property(self, params):
        """force_error показывает разницу F_desired - F_filtered."""
        ctrl = AdmittanceController(params, r_initial=0.25)
        ctrl.update(30.0)
        assert abs(ctrl.force_error - (params.F_desired - ctrl.filtered_force)) < 1e-10


class TestAdmittanceConvergence:
    def test_converges_to_desired_force(self, params):
        """При постоянной жёсткости стенки контроллер сходится к F_desired."""
        ctrl = AdmittanceController(params, r_initial=0.20)
        wall_r = 0.30
        wall_stiffness = 50000.0  # Н/м (жёсткая стенка)

        for _ in range(5000):
            # Модель контакта: F = k * max(0, r - wall_r)
            # Но мы моделируем наоборот: каретка давит на стенку
            penetration = ctrl.r_target - wall_r
            if penetration > 0:
                F_contact = wall_stiffness * penetration
            else:
                F_contact = 0.0
            ctrl.update(F_contact)

        # Проверяем, что сила близка к целевой (с допуском 20%)
        assert abs(ctrl.filtered_force - params.F_desired) < params.F_desired * 0.2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
