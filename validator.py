import numpy as np
import mujoco
from dataclasses import dataclass, field
import matplotlib.pyplot as plt

@dataclass
class TestResults:
    theoretical_inertia: list = field(default_factory=lambda: [0.0]*3)
    simulated_inertia: list = field(default_factory=lambda: [0.0]*3)
    inertia_error_pct: list = field(default_factory=lambda: [0.0]*3)

    theoretical_com_offset: list = field(default_factory=lambda: [0.0]*3)
    simulated_com_offset: list = field(default_factory=lambda: [0.0]*3)
    com_error_pct: list = field(default_factory=lambda: [0.0]*3)

    time_data: list = field(default_factory=list)
    torque_data: list = field(default_factory=list)
    accel_data: list = field(default_factory=list)
    velocity_data: list = field(default_factory=list)
    position_data: list = field(default_factory=list)


class PhysicsValidator:
    """
    Виконує фізичні тести валідатора: інерція та гравітація для 3 осей (X, Y, Z).
    """

    def __init__(self, model, data, obj_params, test_settings):
        self.model = model
        self.data = data
        self.params = obj_params
        self.settings = test_settings
        self.results = TestResults()
        
        self._compute_theoretical_values()

    def _compute_theoretical_values(self):
        mass = self.params["mass"]
        com = np.array(self.params["com_pos"])
        I_cm = np.array(self.params["inertia"])
        
        # Parallel Axis Theorem in 3D: I_axis = I_cm_axis + m * (sum of squares of other axes offsets)
        I_xx = I_cm[0] + mass * (com[1]**2 + com[2]**2)
        I_yy = I_cm[1] + mass * (com[0]**2 + com[2]**2)
        I_zz = I_cm[2] + mass * (com[0]**2 + com[1]**2)
        
        self.results.theoretical_inertia = [I_xx, I_yy, I_zz]
        self.results.theoretical_com_offset = [com[0], com[1], com[2]]
        
        print("\n[ТЕОРІЯ] Інерція відносно осей обертання (3D Паралельна вісь):")
        print(f"  I_xx = {I_xx:.6f} kg*m^2 | CoM_x = {com[0]:.6f} m")
        print(f"  I_yy = {I_yy:.6f} kg*m^2 | CoM_y = {com[1]:.6f} m")
        print(f"  I_zz = {I_zz:.6f} kg*m^2 | CoM_z = {com[2]:.6f} m")

    def run_inertia_test(self, visualizer=None, viewer=None):
        print("\n" + "=" * 60)
        print("  ТЕСТ 1: Вимірювання моменту інерції (T/a)")
        print("=" * 60)

        original_gravity = self.model.opt.gravity.copy()
        self.model.opt.gravity[:] = [0, 0, 0]

        axes_names = ['X', 'Y', 'Z']
        dt = self.model.opt.timestep
        duration = self.settings["inertia_test_duration"]
        settling = self.settings["settling_time"]
        n_steps = int(duration / dt)
        n_settling = int(settling / dt)

        for axis_idx in range(3):
            # Скидання стану
            mujoco.mj_resetData(self.model, self.data)
            torque = self.settings["test_torque"][axis_idx]
            
            self.results.time_data.clear()
            self.results.torque_data.clear()
            self.results.accel_data.clear()
            self.results.velocity_data.clear()
            self.results.position_data.clear()

            accel_samples = []

            for step in range(n_steps):
                self.data.ctrl[:] = 0.0 # Очистити всі мотори
                self.data.ctrl[axis_idx] = torque # Подати момент на поточну вісь

                mujoco.mj_step(self.model, self.data)

                # Зчитування даних саме для ОСІ, ЯКА ТЕСТУЄТЬСЯ
                self.results.time_data.append(self.data.time)
                self.results.torque_data.append(torque)
                self.results.accel_data.append(self.data.qacc[axis_idx])
                self.results.velocity_data.append(self.data.qvel[axis_idx])
                self.results.position_data.append(np.degrees(self.data.qpos[axis_idx]))

                if step > n_settling:
                    accel_samples.append(self.data.qacc[axis_idx])

                if viewer and step % 100 == 0:
                    viewer.sync()
                    if visualizer:
                        visualizer.update_plots(self.results, phase="inertia", 
                                                axis_name=axes_names[axis_idx], 
                                                test_torque=torque)

            mean_alpha = np.mean(accel_samples)
            I_sim = torque / mean_alpha if abs(mean_alpha) > 1e-10 else float('inf')
            self.results.simulated_inertia[axis_idx] = I_sim

            I_theor = self.results.theoretical_inertia[axis_idx]
            if abs(I_theor) > 1e-10:
                err = abs(I_sim - I_theor) / I_theor * 100
            else:
                err = 0.0
            self.results.inertia_error_pct[axis_idx] = err

            print(f"[Вісь {axes_names[axis_idx]}] I_sim = {I_sim:.6f} | I_theor = {I_theor:.6f} | err = {err:.4f}%")
            if visualizer:
                 visualizer.update_final_results(self.results)
        
        self.model.opt.gravity[:] = original_gravity

    def run_gravity_test(self, visualizer=None, viewer=None):
        print("\n" + "=" * 60)
        print("  ТЕСТ 2: Вимірювання зміщення центру мас (гравітація)")
        print("=" * 60)

        # Для пошуку CoM по певній осі:
        # Щоб знайти d_y: вісь X має бути горизонтальною, куб обертається, вимірюємо qfrc_bias[0] (момент відносно осі X).
        # Але за замовчуванням в MJCF:
        # Вісь X (hinge_x) = довкола осі [1 0 0]. Горизонтальна. Гравітація тягне масу d_y та d_z. 
        # Якщо ми встановимо qpos = 0, то момент на X буде залежати від d_y: Torque_x = -m * g * d_y.
        # Точка: (d_x, d_y, d_z). Гравітація (0, 0, -g).
        # Моменти r x F: (d_x, d_y, d_z) x (0, 0, -mg) = (-d_y*(-mg), d_x*(-mg), 0) => (mg*d_y, -mg*d_x, 0).
        # Отже:
        # qfrc_bias для hinge_x = m * g * d_y
        # qfrc_bias для hinge_y = -m * g * d_x
        # Щоб згенерувати момент довкола hinge_z, вісь Z повинна стати горизонтальною.
        # Для цього ми повернемо hinge_x на 90 градусів! (qpos[0] = pi/2).
        # Тоді вісь Z тіла стане горизонтальною (буде вказувати вздовж старої осі Y).
        # Вектор CoM повернеться: (d_x, d_y, d_z) -> (d_x, d_z, -d_y).
        # Гравітація (0,0,-g). Момент навколо нової осі Z (яка зараз спрямована вздовж глобальної -Y, оскільки Z обертається разом в гіроскопічній системі):
        # Насправді MuJoCo qfrc_bias вже повертається в локальних координатах суглобу.
        # Давайте просто проведемо 3 симуляції у різних орієнтаціях і запишемо bias.

        orientations = [
            # (qpos_x, qpos_y, qpos_z, вимірювана_ось, цільовий_зсув_CoM, множник)
            (0.0, 0.0, 0.0, 0, 1, 1.0),            # Орієнтація 1: qpos=0, qfrc_bias[0] = m*g*d_y -> d_y
            (0.0, 0.0, 0.0, 1, 0, -1.0),           # Орієнтація 2: qpos=0, qfrc_bias[1] = -m*g*d_x -> d_x
            (0.0, np.pi/2, 0.0, 1, 2, -1.0),       # Орієнтація 3: Y=90deg. Тепер гравітація тягне вздовж -X тіла, і qfrc_bias[1] (Y-суглоб) замеряє -d_z!
        ]
        
        axes_names = ['X (вимірювання d_y)', 'Y (вимірювання d_x)', 'Z (вимірювання d_z)']
        mass = self.params["mass"]
        g = 9.81
        dt = self.model.opt.timestep
        duration = self.settings["gravity_test_duration"]
        n_steps = int(duration / dt)

        for test_idx, (q_x, q_y, q_z, joint_idx, target_com_idx, multiplier) in enumerate(orientations):
            mujoco.mj_resetData(self.model, self.data)
            self.model.opt.gravity[:] = [0, 0, -9.81]
            self.data.qpos[:] = [q_x, q_y, q_z]
            self.data.qvel[:] = 0.0
            
            grav_time, grav_torque, grav_velocity, grav_position = [], [], [], []
            torque_samples = []

            for step in range(n_steps):
                self.data.ctrl[:] = 0.0
                # Замість повноцінного симуляційного кроку з рухом просто оновлюємо фізичні сили в цій позиції!
                # Це усуває нестабільність і шалене обертання під дією гравітації (якщо CoM змінений).
                mujoco.mj_forward(self.model, self.data)

                # Штучно просуваємо час для графіків
                self.data.time += dt
                t = self.data.time
                current_bias = self.data.qfrc_bias[joint_idx]

                grav_time.append(t)
                grav_torque.append(current_bias)
                grav_velocity.append(self.data.qvel[joint_idx])
                grav_position.append(np.degrees(self.data.qpos[joint_idx]))

                if step < int(0.1 / dt): # Беремо зразки коли система ще майже не рухається
                    torque_samples.append(current_bias)

                if viewer and step % 100 == 0:
                    self.results.time_data = grav_time
                    self.results.torque_data = grav_torque
                    self.results.velocity_data = grav_velocity
                    self.results.position_data = grav_position
                    self.results.accel_data = [0] * len(grav_time)
                    viewer.sync()
                    if visualizer:
                        # Ми тимчасово передаємо ім'я вимірюваного зміщення як ім'я осі на графіку
                        c_name = ['CoM_X', 'CoM_Y', 'CoM_Z'][target_com_idx]
                        visualizer.update_plots(self.results, phase="gravity", axis_name=c_name)

            mean_grav_torque = np.mean(torque_samples) if torque_samples else 0.0
            
            # Розрахунок: d = (tau * multiplier) / (m*g)
            d_com_sim = (mean_grav_torque * multiplier) / (mass * g)
            self.results.simulated_com_offset[target_com_idx] = d_com_sim

            d_theor = self.results.theoretical_com_offset[target_com_idx]
            if abs(d_theor) > 1e-10:
                err = abs(d_com_sim - d_theor) / abs(d_theor) * 100
            else:
                err = abs(d_com_sim) * 100
            self.results.com_error_pct[target_com_idx] = err

            c_name = ['X', 'Y', 'Z'][target_com_idx]
            print(f"[Зміщення CoM {c_name}] sim = {d_com_sim:.6f} m | theor = {d_theor:.6f} m | err = {err:.4f}%")
            if visualizer:
                 visualizer.update_final_results(self.results)
