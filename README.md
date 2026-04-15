# MuJoCo 3-DOF Physical Parameter Validator

![MuJoCo](https://img.shields.io/badge/Physics-MuJoCo-blue.svg)
![Python](https://img.shields.io/badge/Python-3.12-green.svg)

A high-fidelity physical parameter validation engine for 3-DOF (Gimbal) systems. This tool allows users to verify measured or CAD-derived physical properties (Mass, Inertia Tensor, Center of Mass) against simulated ground truth in the MuJoCo physics engine.

## 🚀 Key Features

- **3-Axis Validation**: Full 3-DOF cascaded gimbal system with zero-mass links for unbiased physics testing.
- **Real-Time Dashboard**: Interactive Matplotlib GUI showing Live Torque, Acceleration, Velocity, and Position metrics.
- **Huygens-Steiner Theorem Integration**: Correct 3D Parallel Axis Theorem calculations for theoretical inertia benchmarking.
- **Theoretical vs. Actual Logic**: Support for simulating real-world manufacturing deviations by separating "Entered" (User Input) from "Actual" (Physical Reality) parameters.
- **Predefined Calibration Scenarios**:
  - `IDEAL`: 0.00% error baseline.
  - `SLIGHT_ERROR`: ~5-10% deviation (simulating measurement noise).
  - `BAD`: Spectacular failure (~100% error) to test validation limits.

## 🛠 Project Structure

- `main.py`: Entry point for the application.
- `config.py`: Central configuration hub for physical properties and test settings.
- `validator.py`: Core physics engine performing torque-step and gravity-offset tests.
- `model.py`: Dynamic MJCF (MuJoCo XML) generation for customized payloads.
- `visualization.py`: Real-time GUI dashboard implementation.
- `INSTRUCTIONS.md`: Detailed user guide on calibration and customization.

## 📦 Installation & Setup

1. **Clone the repository**:
   ```bash
   git clone https://github.com/karpa12/physics_validation.git
   cd physics_validation
   ```

2. **Setup virtual environment** (Recommended):
   ```bash
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. **Install dependencies**:
   ```bash
   pip install mujoco matplotlib numpy
   ```

## 🎮 How to Use

Run the validator using the main entry point:
```powershell
python main.py
```

Upon launching, choose a test configuration:
1. `IDEAL CUBE`: Verify the mathematical stability of the engine.
2. `SLIGHT ERROR`: See how small physical deviations (weight/CoM) reflect in validation errors.
3. `BAD CONFIG`: Observe a failed validation with high-error reports.
4. `RUN ALL`: Run a sequential validation suite.

## 📐 Physics Methodology

### Inertia Test (Diag)
Applies a constant torque $\tau$ on each axis while locking the others. 
$$I_{sim} = \frac{\tau}{\alpha}$$
Where $\alpha$ is the angular acceleration measured by the MuJoCo solver.

### Center of Mass (CoM) Test
Orientates the payload at specific angles and measures the gravitational bias torque ($\tau_{bias}$) via `qfrc_bias`.
$$d = \frac{\tau_{bias}}{m \cdot g}$$

## 📜 License
MIT License. Feel free to use and modify for your robotics/simulation projects.
