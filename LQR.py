import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import solve_continuous_are, eigvals

def boat_control_driver():
    """
    LQR регулятор для задачи авторулевого (Пример E.1 и E.3 из лекций)
    """
    # --------------------------------------------------------------------
    # Параметры моделирования
    # --------------------------------------------------------------------
    TIME = 10.0
    count = 201
    t_span = np.linspace(0, TIME, count)

    # --------------------------------------------------------------------
    # 1. Идеальная система (Пример E.1)
    # --------------------------------------------------------------------
    
    A_ideal = np.array([[0.0,  1.0],
                        [0.0,  1.0]])
    B_ideal = np.array([[0.0],
                        [1.0]])
    Q_ideal = np.array([[1.0, 0.0],
                        [0.0,  0.0]])
    R_ideal = np.array([[1.0]])

    nx_ideal = A_ideal.shape[0]

    # Решение уравнения Риккати
    X_ideal = solve_continuous_are(A_ideal, B_ideal, Q_ideal, R_ideal)
    
    # Матрица усиления G = R^(-1) * B^T * X
    G_ideal = np.linalg.inv(R_ideal) @ B_ideal.T @ X_ideal
    
    # !!! Собственные значения замкнутой системы (аналог L из MATLAB) !!!
    A_cl_ideal = A_ideal - B_ideal @ G_ideal
    L_ideal = eigvals(A_cl_ideal)

    print("=== Идеальная система (E.1) ===")
    print("Матрица X:")
    print(X_ideal)
    print("\nМатрица усиления G:")
    print(G_ideal)
    print("\nСобственные значения L (матрица A - BG):")
    print(L_ideal)
    print("Ожидаемое из PDF: -0.8660 ± 0.5000i")
    print()

    # Начальные условия
    X0_ideal = np.zeros(nx_ideal)
    X0_ideal[0] = 0.2

    # Замкнутая система: dX/dt = (A - B*G) * X
    def ideal_sys(t, x):
        return A_cl_ideal @ x

    from scipy.integrate import solve_ivp
    sol_ideal = solve_ivp(ideal_sys, [0, TIME], X0_ideal, t_eval=t_span, 
                          method='RK45', rtol=1e-5, atol=1e-5)
    
    xticks_ideal = sol_ideal.y.T
    tticks_ideal = sol_ideal.t

    # Управление u = -G * X
    uticks_ideal = np.zeros(count)
    for k in range(count):
        uticks_ideal[k] = - (G_ideal @ xticks_ideal[k])[0]

    # --------------------------------------------------------------------
    # 2. Система с инерцией (Пример E.3)
    # --------------------------------------------------------------------    
    
    A_inertia = np.array([[0.0,  1.0,  0.0],
                          [0.0,  1.0,  1.0],
                          [0.0,  0.0,  0.0]])
    B_inertia = np.array([[0.0],
                          [0.0],
                          [1.0]])
    Q_inertia = np.array([[1.0,  0.0,  0.0],
                          [0.0,  0.0,  0.0],
                          [0.0,  0.0,  1.0]])
    R_inertia = np.array([[1.0]])

    nx_inertia = A_inertia.shape[0]

    # Решение уравнения Риккати
    X_inertia = solve_continuous_are(A_inertia, B_inertia, Q_inertia, R_inertia)
    G_inertia = np.linalg.inv(R_inertia) @ B_inertia.T @ X_inertia
    
    # !!! Собственные значения замкнутой системы !!!
    A_cl_inertia = A_inertia - B_inertia @ G_inertia
    L_inertia = eigvals(A_cl_inertia)

    print("=== Система с инерцией (E.3) ===")
    print("Матрица X:")
    print(X_inertia)
    print("\nМатрица усиления G:")
    print(G_inertia)
    print("\nСобственные значения L (матрица A - BG):")
    print(L_inertia)
    print("Ожидаемое G из PDF: [1.0, 6.159, 3.649]")
    print()

    # Начальные условия
    X0_inertia = np.zeros(nx_inertia)
    X0_inertia[0] = 0.6

    # Замкнутая система
    def inertia_sys(t, x):
        return A_cl_inertia @ x

    sol_inertia = solve_ivp(inertia_sys, [0, TIME], X0_inertia, t_eval=t_span, 
                            method='RK45', rtol=1e-5, atol=1e-5)
    
    xticks_inertia = sol_inertia.y.T
    tticks_inertia = sol_inertia.t

    # --------------------------------------------------------------------
    # 3. Построение графиков
    # --------------------------------------------------------------------  

    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    # График 1: x(t)
    axes[0].plot(tticks_ideal, xticks_ideal[:, 0], 'b', linewidth=2.0, label='Идеальный')
    axes[0].plot(tticks_inertia, xticks_inertia[:, 0], 'r', linewidth=2.0, label='Инерционный')
    axes[0].grid(True)
    axes[0].legend()
    axes[0].set_xlabel('t', fontsize=12, fontweight='bold')
    axes[0].set_ylabel('x(t)', fontsize=12, fontweight='bold')

    # График 2: ẋ(t)
    axes[1].plot(tticks_ideal, xticks_ideal[:, 1], 'b', linewidth=2.0, label='Идеальный')
    axes[1].plot(tticks_inertia, xticks_inertia[:, 1], 'r', linewidth=2.0, label='Инерционный')
    axes[1].grid(True)
    axes[1].legend()
    axes[1].set_xlabel('t', fontsize=12, fontweight='bold')
    axes[1].set_ylabel('ẋ(t)', fontsize=12, fontweight='bold')

    # График 3: u(t)
    axes[2].plot(tticks_ideal, uticks_ideal, 'b', linewidth=2.0, label='Идеальный')
    axes[2].plot(tticks_inertia, xticks_inertia[:, 2], 'r', linewidth=2.0, label='Инерционный')
    axes[2].grid(True)
    axes[2].legend()
    axes[2].set_xlabel('t', fontsize=12, fontweight='bold')
    axes[2].set_ylabel('u(t)', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.show()

    return X_ideal, G_ideal, L_ideal, X_inertia, G_inertia, L_inertia

if __name__ == "__main__":
    boat_control_driver()