"""
Генерація та завантаження MJCF (MuJoCo XML) моделей.
Налаштовано для 3-осьового невагомого підвісу (Gimbal).
"""
import os
import mujoco

def build_mjcf(params: dict) -> str:
    """
    Генерує MJCF XML для 3-DOF підвісу.

    Args:
        params: Словник з параметрами об'єкта.

    Returns:
        str: MJCF XML-рядок.
    """
    mass = params["mass"]
    inertia = params["inertia"]
    com = params["com_pos"]
    size = params["cube_size"]
    damping = params["friction_viscous"]
    frictionloss = params["friction_static"]

    inertia_str = f'diaginertia="{inertia[0]} {inertia[1]} {inertia[2]}"'
    com_str = f'pos="{com[0]} {com[1]} {com[2]}"'

    xml = f"""
<mujoco model="3axis_gimbal_validator">
    <option timestep="0.001" gravity="0 0 -9.81" integrator="RK4"/>
    <compiler angle="radian" autolimits="true"/>

    <visual>
        <global offwidth="1280" offheight="720"/>
        <quality shadowsize="2048"/>
        <headlight ambient="0.4 0.4 0.4" diffuse="0.8 0.8 0.8"/>
    </visual>

    <asset>
        <texture type="skybox" builtin="gradient" rgb1="0.1 0.15 0.3" rgb2="0.02 0.02 0.05" width="512" height="512"/>
        <texture name="grid_tex" type="2d" builtin="checker" rgb1="0.3 0.3 0.35" rgb2="0.25 0.25 0.3" width="512" height="512"/>
        <material name="grid_mat" texture="grid_tex" texrepeat="8 8" reflectance="0.1"/>
        <material name="mount_mat" rgba="0.4 0.4 0.5 1"/>
        <material name="gimbal_mat" rgba="0.6 0.6 0.6 0.2" specular="0.5"/>
        <material name="payload_mat" rgba="0.2 0.6 0.9 0.85" specular="0.8" shininess="0.9"/>
        <material name="com_mat" rgba="1 0.2 0.2 1"/>
    </asset>

    <worldbody>
        <geom type="plane" size="2 2 0.01" material="grid_mat"/>

        <!-- Фіксована опора -->
        <body name="mount" pos="0 0 0.5">
            <geom type="cylinder" size="0.015 0.2" name="mount_geom" material="mount_mat"/>

            <!-- Підвіс Ось X -->
            <body name="gimbal_x" pos="0 0 0">
                <inertial mass="1e-5" pos="0 0 0" diaginertia="1e-5 1e-5 1e-5"/>
                <joint name="hinge_x" type="hinge" axis="1 0 0" damping="{damping}" frictionloss="{frictionloss}"/>
                <!-- Кільце осі X (візуалізація) -->
                <geom type="cylinder" size="0.18 0.005" euler="0 1.5708 0" material="gimbal_mat" contype="0" conaffinity="0"/>

                <!-- Підвіс Ось Y -->
                <body name="gimbal_y" pos="0 0 0">
                    <inertial mass="1e-5" pos="0 0 0" diaginertia="1e-5 1e-5 1e-5"/>
                    <joint name="hinge_y" type="hinge" axis="0 1 0" damping="{damping}" frictionloss="{frictionloss}"/>
                    <!-- Кільце осі Y -->
                    <geom type="cylinder" size="0.16 0.005" euler="1.5708 0 0" material="gimbal_mat" contype="0" conaffinity="0"/>

                    <!-- Корисне навантаження (Ось Z) -->
                    <body name="payload" pos="0 0 0">
                        <joint name="hinge_z" type="hinge" axis="0 0 1" damping="{damping}" frictionloss="{frictionloss}"/>
                        
                        <!-- Фізичні інерційні параметри самого об'єкту -->
                        <inertial mass="{mass}" {com_str} {inertia_str}/>

                        <!-- Геометрія -->
                        <geom type="box" size="{size} {size} {size}" material="payload_mat" mass="{mass}"/>

                        <!-- Маркер центру мас -->
                        <geom type="sphere" size="0.008" pos="{com[0]} {com[1]} {com[2]}" material="com_mat" contype="0" conaffinity="0"/>
                    </body>
                </body>
            </body>
        </body>
    </worldbody>

    <actuator>
        <motor name="motor_x" joint="hinge_x" gear="1" ctrllimited="false"/>
        <motor name="motor_y" joint="hinge_y" gear="1" ctrllimited="false"/>
        <motor name="motor_z" joint="hinge_z" gear="1" ctrllimited="false"/>
    </actuator>

    <sensor>
        <!-- Сенсори по всім трьом осях -->
        <!-- Для зчитування позиції, швидкості, прискорення та моментів з Data -->
    </sensor>
</mujoco>
    """
    return xml


def load_model(params: dict) -> tuple[mujoco.MjModel, mujoco.MjData]:
    """
    Завантажує MuJoCo модель з зовнішнього файлу або генерує стандартну.
    """
    xml_string = build_mjcf(params)
    model = mujoco.MjModel.from_xml_string(xml_string)
    data = mujoco.MjData(model)
    return model, data
