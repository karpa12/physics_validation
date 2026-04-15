import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

class ValidatorDashboard:
    """Керує всіма аспектами візуалізації 3-осьових графіків у реальному часі."""

    def __init__(self):
        self.fig = None
        self.ax_torque = None
        self.ax_accel = None
        self.ax_vel = None
        self.ax_pos = None
        self.ax_text = None

        self.line_torque = None
        self.line_accel = None
        self.line_vel = None
        self.line_pos = None
        self.result_text = None

        self._setup_plots()

    def _setup_plots(self):
        plt.ion()

        self.fig = plt.figure(figsize=(14, 9), facecolor='#1a1a2e')
        self.fig.canvas.manager.set_window_title('MuJoCo Gimbal Validator 3-DOF — Real-Time Dashboard')

        gs = GridSpec(2, 2, figure=self.fig, hspace=0.35, wspace=0.3,
                      left=0.08, right=0.95, top=0.92, bottom=0.08)

        text_color = '#e0e0e0'
        grid_color = '#2a2a4a'
        bg_color = '#16213e'

        # --- Панель 1: Крутний момент та Прискорення ---
        self.ax_torque = self.fig.add_subplot(gs[0, 0])
        self.ax_torque.set_facecolor(bg_color)
        self.ax_torque.set_title('Torque & Angular Acceleration', color=text_color, fontsize=12, fontweight='bold')
        self.ax_torque.set_xlabel('Time [s]', color=text_color, fontsize=10)
        self.ax_torque.set_ylabel('Torque [N*m]', color='#ff6b6b', fontsize=10)
        self.ax_torque.tick_params(colors=text_color)
        self.ax_torque.grid(True, color=grid_color, alpha=0.3)
        for spine in self.ax_torque.spines.values():
            spine.set_color(grid_color)

        self.ax_accel = self.ax_torque.twinx()
        self.ax_accel.set_ylabel('Acceleration [rad/s^2]', color='#4ecdc4', fontsize=10)
        self.ax_accel.tick_params(colors='#4ecdc4')

        self.line_torque, = self.ax_torque.plot([], [], color='#ff6b6b', linewidth=2, label='Torque')
        self.line_accel, = self.ax_accel.plot([], [], color='#4ecdc4', linewidth=1.5, alpha=0.8, label='Acceleration')

        lines = [self.line_torque, self.line_accel]
        self.ax_torque.legend(lines, [l.get_label() for l in lines], loc='upper right',
                              facecolor=bg_color, edgecolor=grid_color, labelcolor=text_color, fontsize=9)

        # --- Панель 2: Швидкість та Позиція ---
        self.ax_vel = self.fig.add_subplot(gs[0, 1])
        self.ax_vel.set_facecolor(bg_color)
        self.ax_vel.set_title('Velocity & Position', color=text_color, fontsize=12, fontweight='bold')
        self.ax_vel.set_xlabel('Time [s]', color=text_color, fontsize=10)
        self.ax_vel.set_ylabel('Velocity [rad/s]', color='#ffd93d', fontsize=10)
        self.ax_vel.tick_params(colors=text_color)
        self.ax_vel.grid(True, color=grid_color, alpha=0.3)
        for spine in self.ax_vel.spines.values():
            spine.set_color(grid_color)

        self.ax_pos = self.ax_vel.twinx()
        self.ax_pos.set_ylabel('Position [deg]', color='#6bcb77', fontsize=10)
        self.ax_pos.tick_params(colors='#6bcb77')

        self.line_vel, = self.ax_vel.plot([], [], color='#ffd93d', linewidth=2, label='Velocity')
        self.line_pos, = self.ax_pos.plot([], [], color='#6bcb77', linewidth=1.5, alpha=0.8, label='Position')

        lines2 = [self.line_vel, self.line_pos]
        self.ax_vel.legend(lines2, [l.get_label() for l in lines2], loc='upper right',
                           facecolor=bg_color, edgecolor=grid_color, labelcolor=text_color, fontsize=9)

        # --- Панель 3: Текстові результати ---
        self.ax_text = self.fig.add_subplot(gs[1, :])
        self.ax_text.set_facecolor(bg_color)
        self.ax_text.axis('off')
        self.ax_text.set_title('Validation Results [3-Axes]', color=text_color, fontsize=12, fontweight='bold')

        self.result_text = self.ax_text.text(
            0.5, 0.5, 'Очікування запуску тестів...',
            transform=self.ax_text.transAxes,
            fontsize=11, color=text_color,
            verticalalignment='center',
            horizontalalignment='center',
            fontfamily='monospace',
            bbox=dict(boxstyle='round,pad=0.8', facecolor='#0f3460', edgecolor='#533483', alpha=0.9))

        self.fig.canvas.draw()
        plt.pause(0.01)

    def update_plots(self, r, phase: str = "inertia", axis_name: str = "X", test_torque: float = 0.0):
        if not r.time_data:
            return

        t = r.time_data
        n = len(t)

        self.line_torque.set_data(t, r.torque_data[:n])
        self.line_accel.set_data(t, r.accel_data[:n])
        self.line_vel.set_data(t, r.velocity_data[:n])
        self.line_pos.set_data(t, r.position_data[:n])

        for ax in [self.ax_torque, self.ax_accel, self.ax_vel, self.ax_pos]:
            ax.relim()
            ax.autoscale_view()

        result_str = f"=== ПОТОЧНИЙ ТЕСТ: {phase.upper()} По осі: {axis_name} ===\n\n"
        result_str += "Оновлюються графіки в реальному часі...\n"

        self.result_text.set_text(result_str)

        try:
            self.fig.canvas.draw_idle()
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        except Exception:
            pass

    def update_final_results(self, r):
        def stat(err):
             if err < 1.0: return "[OK   ]"
             elif err < 10.0: return "[WARN ]"
             else: return "[ERROR]"

        result_str = (
            f"{'=' * 75}\n"
            f"  ЗВЕДЕНИЙ ЗВІТ ВАЛІДАЦІЇ ІЗ ТРЬОХ ОСЕЙ (X, Y, Z)\n"
            f"{'=' * 75}\n"
            f"  ІНЕРЦІЯ (kg*m^2):   I_theor      | I_sim        | Err(%)   | Status\n"
            f"  ─────────────────────────────────────────────────────────────────────────\n"
            f"  ОСЬ X:              {r.theoretical_inertia[0]:12.6f} | {r.simulated_inertia[0]:12.6f} | {r.inertia_error_pct[0]:8.4f} | {stat(r.inertia_error_pct[0])}\n"
            f"  ОСЬ Y:              {r.theoretical_inertia[1]:12.6f} | {r.simulated_inertia[1]:12.6f} | {r.inertia_error_pct[1]:8.4f} | {stat(r.inertia_error_pct[1])}\n"
            f"  ОСЬ Z:              {r.theoretical_inertia[2]:12.6f} | {r.simulated_inertia[2]:12.6f} | {r.inertia_error_pct[2]:8.4f} | {stat(r.inertia_error_pct[2])}\n"
            f"\n"
            f"  ЗМІЩЕННЯ CoM (m):   d_theor      | d_sim        | Err(%)   | Status\n"
            f"  ─────────────────────────────────────────────────────────────────────────\n"
            f"  ЗСУВ ПО X:          {r.theoretical_com_offset[0]:12.6f} | {r.simulated_com_offset[0]:12.6f} | {r.com_error_pct[0]:8.4f} | {stat(r.com_error_pct[0])}\n"
            f"  ЗСУВ ПО Y:          {r.theoretical_com_offset[1]:12.6f} | {r.simulated_com_offset[1]:12.6f} | {r.com_error_pct[1]:8.4f} | {stat(r.com_error_pct[1])}\n"
            f"  ЗСУВ ПО Z:          {r.theoretical_com_offset[2]:12.6f} | {r.simulated_com_offset[2]:12.6f} | {r.com_error_pct[2]:8.4f} | {stat(r.com_error_pct[2])}\n"
            f"{'=' * 75}"
        )

        self.result_text.set_text(result_str)
        self.fig.canvas.draw_idle()
        plt.pause(0.01)
