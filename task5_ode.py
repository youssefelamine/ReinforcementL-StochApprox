"""Task 5: ODE comparison

Numerical evidence that Robbins-Monro sample paths (with decreasing stepsizes)
follow the ODE dθ/dt = h(θ), where h(θ) = E[error_theta(θ)] =
expected_admitted_rate(θ) - lambda_cap.

The module simulates several RM paths, computes the corresponding SA timescale
t_n = sum_k ε_k and overlays the ODE solution (Euler integration) on the
same timescale.
"""
import numpy as np
import matplotlib.pyplot as plt

from sa_algos import robbins_monro_decreasing
from simulator import expected_admitted_rate
from config import lambda_cap


def _ode_euler(theta0, t_grid):
    """Simple Euler integrator for dθ/dt = expected_admitted_rate(θ) - λ_cap."""
    theta = np.zeros_like(t_grid)
    theta[0] = theta0
    for i in range(1, len(t_grid)):
        dt = t_grid[i] - t_grid[i-1]
        h = expected_admitted_rate(theta[i-1]) - lambda_cap
        theta[i] = theta[i-1] + dt * h
    return theta


def task5_ode(optimal_pol=None):
    """Run Task 5: simulate RM paths and compare to ODE solution.

    Parameters
    - optimal_pol: unused here (kept for API consistency)
    """
    print("\n" + "="*70)
    print("TASK 5: ODE COMPARISON")
    print("="*70)

    theta0 = 25.0
    n_iter = 5000
    eps0 = 1e-3
    gamma = 0.6

    n_paths = 5

    # Run several sample paths (stochastic)
    paths = []
    for p in range(n_paths):
        thetas, _ = robbins_monro_decreasing(theta0, eps0, gamma, n_iter)
        paths.append(thetas)

    # Compute SA timescale t_n = sum_{k=1}^n eps0 / k^gamma
    t_n = np.zeros(n_iter + 1)
    for n in range(1, n_iter + 1):
        t_n[n] = t_n[n-1] + (eps0 / (n ** gamma))

    # Integrate ODE on a fine grid up to t_n[-1]
    t_grid = np.linspace(0.0, t_n[-1], 5000)
    theta_ode = _ode_euler(theta0, t_grid)

    # Plot sample paths in timescale and ODE
    plt.figure(figsize=(10, 6))

    # Plot a subset of sample paths (thin, semi-transparent)
    for idx, thetas in enumerate(paths):
        plt.plot(t_n, thetas, color='steelblue', linewidth=0.8, alpha=0.6,
                 label='Sample path' if idx == 0 else None)

    # ODE solution (thick, black)
    plt.plot(t_grid, theta_ode, color='black', linewidth=2.2, label='ODE solution')

    plt.xlabel(r'SA timescale $t_n = \sum_k \varepsilon_k$')
    plt.ylabel(r'Threshold $\theta$')
    plt.title(r'Task 5: RM Sample Paths vs ODE')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig('task5_ode_comparison.png', dpi=150, bbox_inches='tight')
    print(f"\n✓ Saved: task5_ode_comparison.png")
    plt.show()

    print("\nObservation: Sample paths (thin lines) concentrate around the ODE")

    return paths, t_n, (t_grid, theta_ode)
