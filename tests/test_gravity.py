"""Тесты компенсации гравитации и оценки контактной силы."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.gravity_compensation import (
    DynamicsParams, gravity_torque_at_elbow, estimate_contact_force, GravityCalibrator,
)
from src.kinematics import ArmParams


@pytest.fixture
def dyn():
    return DynamicsParams(m_link2=0.8, carriage_length=0.04, L2=0.12, gravity=9.81)


@pytest.fixture
def arm_params():
    return ArmParams(
        L1=0.15, L2=0.12, base_radius=0.05, carriage_length=0.04,
        parallelogram_K=0.2, q1_min=0.1, q1_max=2.5, q2_min=0.3, q2_max=2.8,
    )


class TestGravityTorque:
    def test_vertical_pipe_no_gravity_torque(self, dyn):
        """В вертикальной трубе (pitch=pi/2) гравитационный момент в плоскости = 0."""
        tau = gravity_torque_at_elbow(0.5, 1.0, arm_angle=0.0,
                                      robot_pitch=np.pi / 2, dyn=dyn)
        assert abs(tau) < 1e-10

    def test_horizontal_top_arm(self, dyn):
        """Горизонтальная труба, верхний манипулятор (arm_angle=0)."""
        tau = gravity_torque_at_elbow(0.0, 0.0, arm_angle=0.0,
                                      robot_pitch=0.0, dyn=dyn)
        # При q1=0, q2=0: sin(0+0+0) = 0, момент = 0
        assert abs(tau) < 1e-10

    def test_horizontal_arm_angle_pi_half(self, dyn):
        """Горизонтальная труба, манипулятор сбоку (arm_angle=pi/2): максимальный момент."""
        tau = gravity_torque_at_elbow(0.0, 0.0, arm_angle=np.pi / 2,
                                      robot_pitch=0.0, dyn=dyn)
        L_cg = (dyn.L2 + dyn.carriage_length) / 2.0
        expected = dyn.m_link2 * dyn.gravity * L_cg * np.sin(np.pi / 2)
        assert abs(tau - expected) < 1e-10

    def test_symmetry(self, dyn):
        """Симметрия: arm_angle = pi (низ) даёт противоположный знак к pi/2."""
        tau1 = gravity_torque_at_elbow(0.0, 0.0, arm_angle=np.pi / 4,
                                       robot_pitch=0.0, dyn=dyn)
        tau2 = gravity_torque_at_elbow(0.0, 0.0, arm_angle=-np.pi / 4,
                                       robot_pitch=0.0, dyn=dyn)
        assert abs(tau1 + tau2) < 1e-10


class TestContactForceEstimation:
    def test_no_contact_no_gravity(self, arm_params, dyn):
        """Без контакта и без гравитации → F=0."""
        F = estimate_contact_force(
            tau_measured=0.0, q1=0.0, q2=0.0,
            arm_angle=0.0, robot_pitch=np.pi / 2,  # вертикальная — нет гравитации
            arm_params=arm_params, dyn=dyn,
        )
        assert abs(F) < 1e-10

    def test_known_force(self, arm_params, dyn):
        """Известная сила → правильная оценка."""
        F_true = 50.0
        L_eff = arm_params.L2 + arm_params.carriage_length
        tau_from_force = F_true * L_eff
        # Вертикальная труба → нет гравитации
        F_est = estimate_contact_force(
            tau_measured=tau_from_force, q1=0.5, q2=1.0,
            arm_angle=0.0, robot_pitch=np.pi / 2,
            arm_params=arm_params, dyn=dyn,
        )
        assert abs(F_est - F_true) < 1e-6


class TestGravityCalibrator:
    def test_calibration(self, dyn):
        """Калибровка восстанавливает массу из синтетических данных."""
        cal = GravityCalibrator()
        arm_angle = 0.0
        robot_pitch = 0.0
        g_planar = dyn.gravity
        L_cg = (dyn.L2 + dyn.carriage_length) / 2.0

        # Генерируем данные без контакта
        np.random.seed(42)
        for _ in range(20):
            q1 = np.random.uniform(0.1, 2.0)
            q2 = np.random.uniform(0.3, 2.5)
            tau = dyn.m_link2 * g_planar * L_cg * np.sin(q1 + q2 + arm_angle)
            tau += np.random.normal(0, 0.01)  # шум
            cal.add_sample(q1, q2, tau)

        m_est, offset = cal.calibrate(arm_angle, robot_pitch, dyn.L2,
                                       dyn.carriage_length, dyn.gravity)
        assert abs(m_est - dyn.m_link2) < 0.05  # 50г точность
        assert abs(offset) < 0.1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
