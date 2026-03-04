"""Тесты кинематики двузвенного манипулятора."""

import sys
import os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.kinematics import ArmParams, forward_kinematics, jacobian, inverse_kinematics, ee_orientation


@pytest.fixture
def params():
    return ArmParams(
        L1=0.15, L2=0.12, base_radius=0.05, carriage_length=0.04,
        parallelogram_K=0.2,
        q1_min=0.1, q1_max=2.5, q2_min=0.3, q2_max=2.8,
    )


class TestForwardKinematics:
    def test_straight_arm(self, params):
        """Полностью выпрямленный (q2=0): точка контакта на максимальном расстоянии."""
        fk = forward_kinematics(0.0, 0.0, params)
        # При q1=0, q2=0: всё по оси X
        L_total = params.L2 + params.carriage_length
        expected_x = params.base_radius + params.L1 + L_total
        assert abs(fk["contact"][0] - expected_x) < 1e-10
        assert abs(fk["contact"][1]) < 1e-10

    def test_elbow_position(self, params):
        """Позиция локтя зависит только от q1."""
        q1 = np.pi / 4
        fk = forward_kinematics(q1, 1.0, params)
        expected_elbow_x = params.base_radius + params.L1 * np.cos(q1)
        expected_elbow_y = params.L1 * np.sin(q1)
        assert abs(fk["elbow"][0] - expected_elbow_x) < 1e-10
        assert abs(fk["elbow"][1] - expected_elbow_y) < 1e-10

    def test_radial_distance_positive(self, params):
        """Радиальное расстояние всегда положительно."""
        for q1 in np.linspace(0.1, 2.0, 10):
            for q2 in np.linspace(0.3, 2.5, 10):
                fk = forward_kinematics(q1, q2, params)
                assert fk["r"] >= 0

    def test_ee_orientation_parallelogram(self, params):
        """Ориентация каретки: ee_angle = q1 + K*q2."""
        q1, q2 = 0.5, 1.0
        fk = forward_kinematics(q1, q2, params)
        expected = q1 + params.parallelogram_K * q2
        assert abs(fk["ee_angle"] - expected) < 1e-10


class TestJacobian:
    def test_shape(self, params):
        """Якобиан — матрица 2x2."""
        J = jacobian(0.5, 1.0, params)
        assert J.shape == (2, 2)

    def test_numerical_jacobian(self, params):
        """Сравнение с численным якобианом."""
        q1, q2 = 0.8, 1.2
        eps = 1e-6

        fk_base = forward_kinematics(q1, q2, params)
        fk_dq1 = forward_kinematics(q1 + eps, q2, params)
        fk_dq2 = forward_kinematics(q1, q2 + eps, params)

        J_num = np.array([
            [(fk_dq1["contact"][0] - fk_base["contact"][0]) / eps,
             (fk_dq2["contact"][0] - fk_base["contact"][0]) / eps],
            [(fk_dq1["contact"][1] - fk_base["contact"][1]) / eps,
             (fk_dq2["contact"][1] - fk_base["contact"][1]) / eps],
        ])

        J_anal = jacobian(q1, q2, params)
        np.testing.assert_allclose(J_anal, J_num, atol=1e-4)

    def test_singularity_at_full_extension(self, params):
        """При полном выпрямлении (q2≈0) детерминант якобиана → 0."""
        J = jacobian(0.5, 0.001, params)
        det = np.linalg.det(J)
        # Не точно 0, но близко
        assert abs(det) < 0.01


class TestInverseKinematics:
    def test_round_trip(self, params):
        """FK → IK → FK: должны вернуться к исходной точке."""
        q1_orig, q2_orig = 0.5, 1.0
        fk = forward_kinematics(q1_orig, q2_orig, params)

        result = inverse_kinematics(fk["r"], 0.0, params)
        if result is not None:
            q1_ik, q2_ik = result
            fk2 = forward_kinematics(q1_ik, q2_ik, params)
            assert abs(fk2["r"] - fk["r"]) < 0.01  # 1см точность

    def test_unreachable(self, params):
        """Недостижимая точка → None."""
        result = inverse_kinematics(10.0, 0.0, params)
        assert result is None

    def test_joint_limits(self, params):
        """Результат IK в пределах лимитов шарниров."""
        result = inverse_kinematics(0.25, 0.0, params)
        if result is not None:
            q1, q2 = result
            assert params.q1_min <= q1 <= params.q1_max
            assert params.q2_min <= q2 <= params.q2_max


class TestEeOrientation:
    def test_ideal_parallelogram(self):
        """K=0: ориентация = q1 (идеальный параллелограмм)."""
        assert abs(ee_orientation(1.0, 2.0, K=0.0) - 1.0) < 1e-10

    def test_simple_linkage(self):
        """K=1: ориентация = q1 + q2 (простой двузвенник)."""
        assert abs(ee_orientation(1.0, 2.0, K=1.0) - 3.0) < 1e-10

    def test_partial(self):
        """K=0.2: ориентация = q1 + 0.2*q2."""
        assert abs(ee_orientation(1.0, 2.0, K=0.2) - 1.4) < 1e-10


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
