import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial import KDTree
import argparse
import os
import random


def generate_fractal_points(corners, start_point, iterations):
    
    """
    Generates a collection of points for a Sierpinski-style fractal
    """
    points = [start_point]
    for _ in range(iterations):
        new_points = []
        for point in points:
            for corner in corners:
                new_point_x = (corner[0] + point[0]) / 2
                new_point_y = (corner[1] + point[1]) / 2
                new_points.append((new_point_x, new_point_y))
        points = new_points
    return np.array(points)

def generate_mandelbrot_points(num_points=50000, max_iter=100):
    """
    It works by picking random complex numbers 'c' and iterating the
    z = z^2 + c equation. If the magnitude of 'z' doesn't exceed 2
    after 'max_iter' steps, the point 'c' is considered part of the set.
    """
    points_in_set = []
    
    # Generate random complex numbers in the typical Mandelbrot view
    random_real = np.random.uniform(-2.0, 1.0, num_points)
    random_imag = np.random.uniform(-1.5, 1.5, num_points)
    
    for c_real, c_imag in zip(random_real, random_imag):
        c = complex(c_real, c_imag)
        z = 0 + 0j
        is_in_set = True
        for _ in range(max_iter):
            if abs(z) > 2:
                is_in_set = False
                break
            z = z**2 + c
        if is_in_set:
            points_in_set.append((c_real, c_imag))
            
    return np.array(points_in_set)


def get_temperature_derivatives(u_current, points, neighbors, alpha, k_rad, ambient_temp, heater_indices):
    """
    Calculates the rate of temperature change (du/dt) for each point.
    This function is used by the RK4 integrator.
    """
    num_points = len(points)
    dudt = np.zeros(num_points)

    for i in range(num_points):
        # Conduction Term (Discrete Laplacian)
        neighbor_indices = neighbors[i]
        if len(neighbor_indices) > 1:
            avg_neighbor_temp = np.mean(u_current[neighbor_indices])
            laplacian = avg_neighbor_temp - u_current[i]
        else:
            laplacian = 0
        conduction_change = alpha * laplacian

        # Radiation Term (Stefan-Boltzmann Law)
        # k_rad will be 0 if radiation is disabled
        radiation_change = -k_rad * (u_current[i]**4 - ambient_temp**4)
        
        dudt[i] = conduction_change + radiation_change

    # Fix the heater temperature (boundary condition)
    dudt[heater_indices] = 0
    return dudt

def run_heat_simulation(points, sim_params):
    """
    Main heat simulation loop. It can use either Forward Euler or RK4 integration.
    """
    # --- Unpack simulation parameters ---
    method = sim_params['method']
    alpha = sim_params['alpha']
    k_rad = sim_params.get('k_rad', 0) # Default to 0 if not provided
    dt = sim_params['dt']
    sim_time = sim_params['sim_time']
    ambient_temp = sim_params['ambient_temp']
    heater_temp = sim_params['heater_temp']
    heater_pos = sim_params['heater_pos']
    heater_radius = sim_params['heater_radius']
    results_file = sim_params['results_file']
    
    if os.path.exists(results_file):
        print(f"Loading saved results from '{results_file}'...")
        with np.load(results_file) as data:
            points = data['points']
            u_final = data['temperature']
            sim_time_final = data['sim_time']
        return points, u_final, sim_time_final

    print(f"Starting thermal simulation ({method})...")
    
    # --- Initialization ---
    num_points = len(points)
    u = np.full(num_points, ambient_temp)
    
    # Find neighbors for all points at once
    tree = KDTree(points)
    neighbor_radius = 0.1
    neighbors_list = tree.query_ball_point(points, r=neighbor_radius)
    
    # Identify and set heater points
    distances_to_heater = np.linalg.norm(points - heater_pos, axis=1)
    heater_indices = np.where(distances_to_heater <= heater_radius)[0]
    u[heater_indices] = heater_temp

    # --- Time-evolution loop ---
    num_steps = int(sim_time / dt)
    for step in range(num_steps):
        if method == 'euler':
            u_next = u.copy()
            for i in range(num_points):
                neighbor_indices = neighbors_list[i]
                if len(neighbor_indices) > 1:
                    avg_neighbor_temp = np.mean(u[neighbor_indices])
                    laplacian = avg_neighbor_temp - u[i]
                    u_next[i] = u[i] + alpha * laplacian * dt
            u = u_next
        
        elif method == 'rk4':
            # RK4 integration steps
            k1 = get_temperature_derivatives(u, points, neighbors_list, alpha, k_rad, ambient_temp, heater_indices)
            u_mid1 = u + 0.5 * dt * k1
            k2 = get_temperature_derivatives(u_mid1, points, neighbors_list, alpha, k_rad, ambient_temp, heater_indices)
            u_mid2 = u + 0.5 * dt * k2
            k3 = get_temperature_derivatives(u_mid2, points, neighbors_list, alpha, k_rad, ambient_temp, heater_indices)
            u_end = u + dt * k3
            k4 = get_temperature_derivatives(u_end, points, neighbors_list, alpha, k_rad, ambient_temp, heater_indices)
            
            u += (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)

        # Re-apply boundary condition
        u[heater_indices] = heater_temp

        if (step + 1) % (num_steps // 10) == 0:
            progress = ((step + 1) / num_steps) * 100
            print(f"  Simulation progress: {progress:.0f}%")

    print("Simulation complete.")

    # --- Save results ---
    np.savez_compressed(results_file, points=points, temperature=u, sim_time=sim_time)
    print(f"Results saved to '{results_file}'.")
    
    return points, u, sim_time



def plot_points(points, title, filename, color='black', size=1):
    """Generic scatter plot of points."""
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(points[:, 0], points[:, 1], s=size, color=color, alpha=0.7)
    ax.set_title(title, fontsize=16)
    ax.set_xlabel('x', fontsize=12)
    ax.set_ylabel('y', fontsize=12)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(filename, format='pdf', bbox_inches='tight', pad_inches=0.1)
    print(f"Plot saved to '{filename}'")
    plt.show()

def plot_heatmap(points, temp, sim_time, title, filename, vmin, vmax):
    """Creates a heatmap & scatter plot for temperature distribution."""
    fig, ax = plt.subplots(figsize=(8, 8))
    sc = ax.scatter(points[:, 0], points[:, 1], s=5, c=temp, cmap='plasma', vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label('Temperature (K)', fontsize=12)
    
    ax.set_title(f'{title} at t = {sim_time}s', fontsize=14)
    ax.set_xlabel('x (m)', fontsize=12)
    ax.set_ylabel('y (m)', fontsize=12)
    ax.set_aspect('equal', adjustable='box')
    ax.grid(True, linestyle='--', alpha=0.5)
    
    plt.savefig(filename, format='pdf', bbox_inches='tight', pad_inches=0.1)
    print(f"Plot saved to '{filename}'")
    plt.show()


def task_sierpinski_triangle(args):
    """Plots the Sierpinski Triangle."""
    print(f"Generating Sierpinski Triangle with N={args.N} iterations...")
    corners = [(-1, 0), (1, 0), (0, 1)]
    start_point = (-0.5, 0.5)
    points = generate_fractal_points(corners, start_point, args.N)
    plot_points(points, f'Sierpinski Triangle (N={args.N})', 'sierpinski_triangle.pdf')
    
def task_sierpinski_quad(args):
    """Plots the Sierpinski Quadrilateral."""
    print(f"Generating Sierpinski Quadrilateral with N={args.N} iterations...")
    corners = [(-1, -1), (1, -1), (0.5, 1), (-0.5, 1)]
    start_point = (-1, 1)
    points = generate_fractal_points(corners, start_point, args.N)
    plot_points(points, f'Sierpinski Quadrilateral (N={args.N})', 'sierpinski_quad.pdf')

def task_mandelbrot(args):
    """Plots the Mandelbrot Set."""
    print(f"Generating Mandelbrot Set with {args.points} points...")
    points = generate_mandelbrot_points(num_points=args.points, max_iter=args.N)
    plot_points(points, f'Mandelbrot Set ({len(points)} points)', 'mandelbrot_set.pdf', size=0.5)

def task_sierpinski_heat_euler(args):
    """Runs a heat simulation on a Sierpinski Triangle."""
    print("Setting up simulation for Sierpinski Triangle (Euler Method)...")
    corners = [(-1, 0), (1, 0), (0, 1)]
    start_point = (-0.5, 0.5)
    points = generate_fractal_points(corners, start_point, args.N)
    
    params = {
        'method': 'euler',
        'alpha': 0.1,
        'dt': 5,
        'sim_time': 5000,
        'ambient_temp': 293.0,
        'heater_temp': 500.0,
        'heater_pos': np.array([0, 0.5]),
        'heater_radius': 0.05,
        'results_file': 'sierpinski_heat_euler.npz'
    }
    
    points, temp, sim_time = run_heat_simulation(points, params)
    plot_heatmap(points, temp, sim_time, "Sierpinski Heat Sim (Euler)", 'sierpinski_heat_euler.pdf', params['ambient_temp'], params['heater_temp'])

def task_trapezoid_heat_rk4(args):
    """Runs the heat sim on a fractal trapezoid using RK4."""
    print(" Simulation for Fractal Trapezoid Connector (RK4 Method) is running...")
    # Define corners for a trapezoid shape
    A, B, C, D = (0, 0), (1, 0.2), (0, 1), (1, 0.8)
    corners = np.array([A, B, C, D])
    points = generate_fractal_points(corners, (0.5, 0.5), args.N)

    params = {
        'method': 'rk4',
        'alpha': 0.01,
        'k_rad': 5e-9, # Includes radiation
        'dt': 5,
        'sim_time': 5000,
        'ambient_temp': 2.7, # Deep space temp
        'heater_temp': 500.0,
        'heater_pos': np.array([0, 0.5]),
        'heater_radius': 0.05,
        'results_file': 'trapezoid_heat_rk4.npz'
    }

    points, temp, sim_time = run_heat_simulation(points, params)
    plot_heatmap(points, temp, sim_time, "Fractal Trapezoid Heat Sim (RK4)", 'trapezoid_heat_rk4.pdf', params['ambient_temp'], params['heater_temp'])

#==============================================================================
# 5. MAIN EXECUTION BLOCK
#==============================================================================

def main():
    """
    Main function to parse command-line arguments and run the selected task
    """
    parser = argparse.ArgumentParser(
        description="A unified executable for generating various fractals and running heat simulations.",
        formatter_class=argparse.RawTextHelpFormatter # For better help text formatting
    )

    # The user chooses one of these tasks to perform.
    parser.add_argument(
        'task',
        choices=[
            'sierpinski_triangle', 
            'sierpinski_quad', 
            'mandelbrot', 
            'sierpinski_heat_euler', 
            'trapezoid_heat_rk4'
        ],
        help="""The task to perform:
    - sierpinski_triangle:  Generate and plot a Sierpinski triangle.
    - sierpinski_quad:      Generate and plot a Sierpinski quadrilateral.
    - mandelbrot:           Generate and plot the Mandelbrot set.
    - sierpinski_heat_euler: Run a heat simulation on a triangle using the Euler method.
    - trapezoid_heat_rk4:   Run a heat/radiation sim on a trapezoid using RK4."""
    )

    # Optional arguments
    parser.add_argument('-N', type=int, default=7, help="Number of iterations for fractal generation (default: 7).")
    parser.add_argument('--points', type=int, default=20000, help="Number of random points for Mandelbrot set (default: 20,000).")

    args = parser.parse_args()

    # A dictionary to map the command-line task
    tasks = {
        'sierpinski_triangle': task_sierpinski_triangle,
        'sierpinski_quad': task_sierpinski_quad,
        'mandelbrot': task_mandelbrot,
        'sierpinski_heat_euler': task_sierpinski_heat_euler,
        'trapezoid_heat_rk4': task_trapezoid_heat_rk4
    }

    # Get the function corresponding to the chosen task and call it.
    selected_task_func = tasks[args.task]
    selected_task_func(args)


if __name__ == "__main__":
    main()