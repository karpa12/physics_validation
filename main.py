import sys
import time
import matplotlib.pyplot as plt
import mujoco.viewer

if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

from config import CONFIG_IDEAL, CONFIG_SLIGHT_ERROR, CONFIG_BAD, TEST_SETTINGS
from model import load_model
from visualization import ValidatorDashboard
from validator import PhysicsValidator

def run_simulation(config_dict, config_name):
    print("\n" + "╔" + "=" * 58 + "╗")
    print(f"║   MuJoCo 3-DOF Validator: {config_name:<26} ║")
    print("╚" + "=" * 58 + "╝")

    # Розділяємо "введені" користувачем параметри і "реальні" симуляційні
    params_entered = config_dict.get("entered", config_dict)
    params_actual = config_dict.get("actual", params_entered)

    model, data = load_model(params_actual)
    validator = PhysicsValidator(model, data, params_entered, TEST_SETTINGS)
    visualizer = ValidatorDashboard()

    with mujoco.viewer.launch_passive(model, data) as viewer:
        time.sleep(0.5)

        validator.run_inertia_test(visualizer, viewer)
        
        print("\n[INFO] Пауза 1с перед тестом гравітації...")
        start_wait = time.time()
        while time.time() - start_wait < 1.0 and viewer.is_running():
             viewer.sync()
             time.sleep(0.05)

        if viewer.is_running():
            validator.run_gravity_test(visualizer, viewer)

        if viewer.is_running():
             print(f"\n[INFO] Завершено {config_name}. Закрийте 3D viewer щоб продовжити.")
             while viewer.is_running():
                 viewer.sync()
                 try:
                     plt.pause(0.05)
                 except Exception:
                     pass
                 time.sleep(0.02)
    plt.ioff()
    plt.close('all')


def main():
    configs = [
        ("IDEAL CUBE", CONFIG_IDEAL),
        ("SLIGHT ERROR", CONFIG_SLIGHT_ERROR),
        ("BAD CONFIG", CONFIG_BAD)
    ]
    
    print("\nВиберіть конфігурацію для тестування:")
    for i, (name, _) in enumerate(configs):
        print(f"{i+1}. {name}")
    print("4. Запустити всі чергою")
    
    # In interactive environments we use input, but here we just run them all for demonstration if no piped input
    try:
        if sys.stdin.isatty():
             choice = input("Ваш вибір (1-4, default 4): ").strip()
        else:
             choice = "4"
    except EOFError:
        choice = "4"
        
    choice = choice if choice else "4"
    
    if choice in ['1', '2', '3']:
        idx = int(choice) - 1
        run_simulation(configs[idx][1], configs[idx][0])
    else:
        for name, cfg in configs:
            run_simulation(cfg, name)
            print("-" * 60)

if __name__ == '__main__':
    main()
