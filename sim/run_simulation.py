"""Симуляция admittance control для двузвенного манипулятора в трубе (MuJoCo).

Запуск:
  python -m sim.run_simulation              # headless с записью данных
  python -m sim.run_simulation --viewer     # с визуализацией MuJoCo viewer
  python -m sim.run_simulation --plot       # headless + графики после симуляции

Скрипт:
1. Загружает MJCF-модель трубы с 3 манипуляторами
2. Запускает admittance-контроллер на каждом манипуляторе
3. Логирует силу, позицию, углы, ошибки
"""

import sys
import os
import argparse
import time
import numpy as np

# Добавляем корень проекта в path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import mujoco

from src.admittance_controller import AdmittanceController, AdmittanceParams
from src.utils import clamp


# ─── Параметры симуляции ───────────────────────────────────────────────

PIPE_RADIUS = 0.30        # м
BASE_RADIUS = 0.05        # м
L1 = 0.15                 # м
L2 = 0.12                 # м
CARRIAGE_LEN = 0.04       # м (~ размер каретки + колесо)
NUM_ARMS = 3

# Admittance параметры
D = 3000.0                # Н·с/м — демпфирование
F_DESIRED = 30.0          # Н — целевая сила прижима
DR_MAX = 0.0005           # м — макс. коррекция за такт контроллера
ALPHA = 0.05              # EMA-фильтр
CTRL_DT = 0.01            # с — период контроллера (100 Гц)
SIM_DURATION = 10.0       # с — длительность симуляции

# Начальные углы (примерно "раскрытая" конфигурация)
Q1_INIT = 0.6             # рад
Q2_INIT = 1.2             # рад


class ArmController:
    """Контроллер одного манипулятора с admittance control."""

    def __init__(self, arm_idx: int, admittance_params: AdmittanceParams):
        self.arm_idx = arm_idx
        self.admittance = AdmittanceController(
            admittance_params,
            r_initial=PIPE_RADIUS - 0.05,  # начинаем чуть дальше от стенки
        )
        self.q1_cmd = Q1_INIT
        self.q2_cmd = Q2_INIT
        self.r_target = PIPE_RADIUS - 0.05

        # Логирование
        self.log_time = []
        self.log_force = []
        self.log_force_filtered = []
        self.log_r_target = []
        self.log_q1 = []
        self.log_q2 = []
        self.log_contact_force = []

    def update(self, t: float, q1: float, q2: float,
               tau_q2: float, contact_force: float):
        """Один шаг контроллера.

        Args:
            t: текущее время, с
            q1, q2: текущие углы шарниров
            tau_q2: момент на шарнире 2 (эмуляция тензодатчика)
            contact_force: реальная контактная сила (для логирования)
        """
        # --- Оценка контактной силы из момента на шарнире 2 ---
        # Упрощение: F_contact ≈ tau_q2 / L_arm_effective
        L_arm_eff = L2 + CARRIAGE_LEN
        F_est = abs(tau_q2) / L_arm_eff if L_arm_eff > 0 else 0.0

        # --- Admittance control ---
        self.r_target = self.admittance.update(F_est)

        # --- Простая обратная кинематика ---
        # Целевое расстояние от основания до точки контакта
        r_from_base = self.r_target - BASE_RADIUS
        L_total = L1 + L2 + CARRIAGE_LEN

        # Ограничение достижимости
        r_from_base = clamp(r_from_base, abs(L1 - (L2 + CARRIAGE_LEN)) + 0.01,
                            L_total - 0.01)

        # IK для двузвенника (в плоскости, цель на радиальной оси)
        cos_q2 = ((r_from_base ** 2 - L1 ** 2 - (L2 + CARRIAGE_LEN) ** 2)
                   / (2 * L1 * (L2 + CARRIAGE_LEN)))
        cos_q2 = np.clip(cos_q2, -1.0, 1.0)
        q2_ik = np.arccos(cos_q2)

        beta = np.arctan2((L2 + CARRIAGE_LEN) * np.sin(q2_ik),
                          L1 + (L2 + CARRIAGE_LEN) * np.cos(q2_ik))
        q1_ik = -beta  # цель на радиальной оси (угол 0)

        # Ограничения шарниров
        self.q1_cmd = clamp(q1_ik, 0.1, 2.5)
        self.q2_cmd = clamp(q2_ik, 0.3, 2.8)

        # --- Логирование ---
        self.log_time.append(t)
        self.log_force.append(F_est)
        self.log_force_filtered.append(self.admittance.filtered_force)
        self.log_r_target.append(self.r_target)
        self.log_q1.append(q1)
        self.log_q2.append(q2)
        self.log_contact_force.append(contact_force)


def get_sensor_data(model, data, name: str) -> float:
    """Получить значение сенсора по имени."""
    sensor_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    if sensor_id < 0:
        return 0.0
    adr = model.sensor_adr[sensor_id]
    return data.sensordata[adr]


def run_simulation(use_viewer: bool = False, show_plot: bool = False):
    """Запуск симуляции."""
    # Загрузка модели
    xml_path = os.path.join(os.path.dirname(__file__), "manipulator_in_pipe.xml")
    model = mujoco.MjModel.from_xml_path(xml_path)
    data = mujoco.MjData(model)

    # Настройка начальных углов
    for i in range(NUM_ARMS):
        q1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"arm{i}_q1")
        q2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"arm{i}_q2")
        if q1_id >= 0:
            data.qpos[model.jnt_qposadr[q1_id]] = Q1_INIT
        if q2_id >= 0:
            data.qpos[model.jnt_qposadr[q2_id]] = Q2_INIT

    mujoco.mj_forward(model, data)

    # Создание контроллеров
    adm_params = AdmittanceParams(
        D=D, F_desired=F_DESIRED, dr_max=DR_MAX,
        r_min=BASE_RADIUS + 0.05, r_max=PIPE_RADIUS - 0.01,
        alpha=ALPHA, predictor_gain=0.3, tau_delay=0.05, dt=CTRL_DT,
    )
    controllers = [ArmController(i, adm_params) for i in range(NUM_ARMS)]

    # Установка начальных команд на актуаторы
    for i in range(NUM_ARMS):
        ctrl_q1_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm{i}_pos_q1")
        ctrl_q2_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm{i}_pos_q2")
        if ctrl_q1_id >= 0:
            data.ctrl[ctrl_q1_id] = Q1_INIT
        if ctrl_q2_id >= 0:
            data.ctrl[ctrl_q2_id] = Q2_INIT

    # Счётчик для контроллера (работает на CTRL_DT, физика на model.opt.timestep)
    ctrl_steps = int(CTRL_DT / model.opt.timestep)
    step_count = 0

    print(f"Симуляция: {SIM_DURATION}с, dt_phys={model.opt.timestep}с, "
          f"dt_ctrl={CTRL_DT}с ({ctrl_steps} физ. шагов на 1 контр.)")
    print(f"Admittance: D={D}, F_desired={F_DESIRED}Н, dr_max={DR_MAX}м")
    print()

    if use_viewer:
        _run_with_viewer(model, data, controllers, ctrl_steps)
    else:
        _run_headless(model, data, controllers, ctrl_steps)

    if show_plot:
        _plot_results(controllers)


def _run_headless(model, data, controllers, ctrl_steps):
    """Headless-симуляция."""
    total_steps = int(SIM_DURATION / model.opt.timestep)
    step_count = 0

    t_start = time.time()

    for step in range(total_steps):
        # Контроллер работает каждые ctrl_steps физических шагов
        if step % ctrl_steps == 0:
            t = data.time
            _update_controllers(model, data, controllers, t)

        mujoco.mj_step(model, data)
        step_count += 1

        # Прогресс
        if step % (total_steps // 10) == 0:
            t = data.time
            f0 = controllers[0].log_force_filtered[-1] if controllers[0].log_force_filtered else 0
            print(f"  t={t:.1f}s  F_filt[0]={f0:.1f}Н  "
                  f"r_target[0]={controllers[0].r_target:.4f}м")

    elapsed = time.time() - t_start
    print(f"\nСимуляция завершена за {elapsed:.1f}с (реальное время)")
    print(f"Всего шагов: {step_count}, время симуляции: {data.time:.2f}с")


def _run_with_viewer(model, data, controllers, ctrl_steps):
    """Симуляция с MuJoCo viewer."""
    try:
        import mujoco.viewer
    except ImportError:
        print("mujoco.viewer недоступен (нужен дисплей). Запускаю headless.")
        _run_headless(model, data, controllers, ctrl_steps)
        return

    step_count = 0

    with mujoco.viewer.launch_passive(model, data) as viewer:
        while viewer.is_running() and data.time < SIM_DURATION:
            if step_count % ctrl_steps == 0:
                _update_controllers(model, data, controllers, data.time)

            mujoco.mj_step(model, data)
            step_count += 1
            viewer.sync()

    print(f"Симуляция завершена. Время: {data.time:.2f}с")


def _update_controllers(model, data, controllers, t):
    """Обновить все контроллеры и записать команды."""
    for i, ctrl in enumerate(controllers):
        # Чтение сенсоров
        q1 = get_sensor_data(model, data, f"arm{i}_q1_pos")
        q2 = get_sensor_data(model, data, f"arm{i}_q2_pos")
        tau_q2 = get_sensor_data(model, data, f"arm{i}_q2_torque")
        touch = get_sensor_data(model, data, f"arm{i}_touch")

        # Обновление контроллера
        ctrl.update(t, q1, q2, tau_q2, touch)

        # Запись команд на актуаторы
        ctrl_q1_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm{i}_pos_q1")
        ctrl_q2_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_ACTUATOR, f"arm{i}_pos_q2")

        if ctrl_q1_id >= 0:
            data.ctrl[ctrl_q1_id] = ctrl.q1_cmd
        if ctrl_q2_id >= 0:
            data.ctrl[ctrl_q2_id] = ctrl.q2_cmd


def _plot_results(controllers):
    """Построить графики результатов симуляции."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib недоступен для построения графиков")
        return

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), sharex=True)

    colors = ["tab:blue", "tab:orange", "tab:green"]

    for i, ctrl in enumerate(controllers):
        if not ctrl.log_time:
            continue
        t = np.array(ctrl.log_time)
        # Сила
        axes[0].plot(t, ctrl.log_force_filtered,
                     color=colors[i], label=f"arm{i} F_filtered")
        axes[0].plot(t, ctrl.log_contact_force,
                     color=colors[i], linestyle="--", alpha=0.5,
                     label=f"arm{i} F_contact (real)")

    axes[0].axhline(y=F_DESIRED, color="red", linestyle=":", label="F_desired")
    axes[0].set_ylabel("Сила, Н")
    axes[0].legend(fontsize=8)
    axes[0].set_title("Admittance Control: сила прижима")
    axes[0].grid(True, alpha=0.3)

    for i, ctrl in enumerate(controllers):
        if not ctrl.log_time:
            continue
        t = np.array(ctrl.log_time)
        axes[1].plot(t, np.array(ctrl.log_r_target) * 1000,
                     color=colors[i], label=f"arm{i} r_target")

    axes[1].axhline(y=PIPE_RADIUS * 1000, color="red", linestyle=":",
                    label="Стенка трубы")
    axes[1].set_ylabel("r_target, мм")
    axes[1].legend(fontsize=8)
    axes[1].set_title("Радиальная позиция")
    axes[1].grid(True, alpha=0.3)

    for i, ctrl in enumerate(controllers):
        if not ctrl.log_time:
            continue
        t = np.array(ctrl.log_time)
        axes[2].plot(t, np.degrees(ctrl.log_q1),
                     color=colors[i], label=f"arm{i} q1")
        axes[2].plot(t, np.degrees(ctrl.log_q2),
                     color=colors[i], linestyle="--", label=f"arm{i} q2")

    axes[2].set_ylabel("Углы, °")
    axes[2].set_xlabel("Время, с")
    axes[2].legend(fontsize=8)
    axes[2].set_title("Углы шарниров")
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), "..", "results_plot.png")
    plt.savefig(plot_path, dpi=150)
    print(f"Графики сохранены: {plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="MuJoCo симуляция admittance control")
    parser.add_argument("--viewer", action="store_true",
                        help="Запуск с визуализацией MuJoCo viewer")
    parser.add_argument("--plot", action="store_true",
                        help="Построить графики после симуляции")
    parser.add_argument("--duration", type=float, default=SIM_DURATION,
                        help=f"Длительность симуляции, с (default: {SIM_DURATION})")
    parser.add_argument("--force", type=float, default=F_DESIRED,
                        help=f"Целевая сила прижима, Н (default: {F_DESIRED})")
    parser.add_argument("--damping", type=float, default=D,
                        help=f"Демпфирование D, Н·с/м (default: {D})")
    args = parser.parse_args()

    SIM_DURATION = args.duration
    F_DESIRED = args.force
    D = args.damping

    run_simulation(use_viewer=args.viewer, show_plot=args.plot)
