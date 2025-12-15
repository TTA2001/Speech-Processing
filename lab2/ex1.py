import numpy as np
from typing import Callable, Any
import matplotlib.pyplot as plt

def check_linearity(system: Callable, x1: np.ndarray, x2: np.ndarray, 
                   a: float = 1.0, b: float = 1.0, tolerance: float = 1e-10) -> bool:
    """
    Check if a discrete-time system is linear using the superposition principle.
    
    A system T{.} is linear if it satisfies:
    T{a*x1 + b*x2} = a*T{x1} + b*T{x2}
    
    Parameters:
    -----------
    system : Callable
        The system function to test
    x1, x2 : np.ndarray
        Test input signals
    a, b : float
        Scaling constants (default: 1.0)
    tolerance : float
        Numerical tolerance for comparison (default: 1e-10)
    
    Returns:
    --------
    bool : True if system is linear, False otherwise
    """
    
    # Calculate left side: T{a*x1 + b*x2}
    combined_input = a * x1 + b * x2
    left_side = system(combined_input)
    
    # Calculate right side: a*T{x1} + b*T{x2}
    output1 = system(x1)
    output2 = system(x2)
    right_side = a * output1 + b * output2
    
    # Check if they are equal within tolerance
    difference = np.abs(left_side - right_side)
    max_difference = np.max(difference)
    
    print(f"Maximum difference: {max_difference}")
    print(f"Tolerance: {tolerance}")
    
    return max_difference < tolerance

def comprehensive_linearity_test(system: Callable, system_name: str = "System") -> bool:
    """
    Perform comprehensive linearity testing with multiple test cases.
    """
    print(f"\n{'='*50}")
    print(f"Testing linearity of: {system_name}")
    print(f"{'='*50}")
    
    # Test case 1: Simple signals
    print("\nTest Case 1: Simple signals")
    x1 = np.array([1, 2, 3, 4, 5])
    x2 = np.array([2, 1, 4, 3, 2])
    result1 = check_linearity(system, x1, x2)
    print(f"Result: {'LINEAR' if result1 else 'NON-LINEAR'}")
    
    # Test case 2: Different scaling factors
    print("\nTest Case 2: Different scaling factors (a=2, b=3)")
    result2 = check_linearity(system, x1, x2, a=2, b=3)
    print(f"Result: {'LINEAR' if result2 else 'NON-LINEAR'}")
    
    # Test case 3: Zero inputs
    print("\nTest Case 3: Zero input test")
    x_zero = np.zeros(5)
    x_nonzero = np.array([1, -1, 2, -2, 3])
    result3 = check_linearity(system, x_zero, x_nonzero)
    print(f"Result: {'LINEAR' if result3 else 'NON-LINEAR'}")
    
    # Test case 4: Negative scaling
    print("\nTest Case 4: Negative scaling (a=-1, b=2)")
    result4 = check_linearity(system, x1, x2, a=-1, b=2)
    print(f"Result: {'LINEAR' if result4 else 'NON-LINEAR'}")
    
    # Test case 5: Random signals
    print("\nTest Case 5: Random signals")
    np.random.seed(42)  # For reproducibility
    x_rand1 = np.random.randn(10)
    x_rand2 = np.random.randn(10)
    result5 = check_linearity(system, x_rand1, x_rand2)
    print(f"Result: {'LINEAR' if result5 else 'NON-LINEAR'}")
    
    # Overall result
    all_tests_pass = all([result1, result2, result3, result4, result5])
    
    print(f"\n{'='*50}")
    print(f"OVERALL RESULT: {system_name} is {'LINEAR' if all_tests_pass else 'NON-LINEAR'}")
    print(f"{'='*50}")
    
    return all_tests_pass

# Example Systems to Test

def linear_system_1(x):
    """Linear system: y[n] = 2*x[n] + 3*x[n-1]"""
    y = np.zeros(len(x))
    y[0] = 2 * x[0]
    for n in range(1, len(x)):
        y[n] = 2 * x[n] + 3 * x[n-1]
    return y

def linear_system_2(x):
    """Linear system: y[n] = x[n] - 0.5*x[n-1] + 0.25*x[n-2]"""
    y = np.zeros(len(x))
    y[0] = x[0]
    if len(x) > 1:
        y[1] = x[1] - 0.5 * x[0]
    for n in range(2, len(x)):
        y[n] = x[n] - 0.5 * x[n-1] + 0.25 * x[n-2]
    return y

def nonlinear_system_1(x):
    """Non-linear system: y[n] = x[n]^2"""
    return x**2

def nonlinear_system_2(x):
    """Non-linear system: y[n] = x[n] * x[n-1]"""
    y = np.zeros(len(x))
    y[0] = x[0] * x[0]  # Assume x[-1] = x[0] for boundary condition
    for n in range(1, len(x)):
        y[n] = x[n] * x[n-1]
    return y

def time_varying_system(x):
    """Time-varying system: y[n] = n * x[n]"""
    return np.arange(len(x)) * x

def memoryless_linear_system(x):
    """Memoryless linear system: y[n] = 5*x[n]"""
    return 5 * x

def demo_linearity_visualization(system, x1, x2, a=1, b=1, title="System Linearity Test"):
    """
    Visualize the linearity test for a given system.
    """
    # Calculate outputs
    combined_input = a * x1 + b * x2
    left_side = system(combined_input)
    
    output1 = system(x1)
    output2 = system(x2)
    right_side = a * output1 + b * output2
    
    # Create visualization
    plt.figure(figsize=(12, 8))
    
    # Plot inputs
    plt.subplot(2, 2, 1)
    plt.stem(range(len(x1)), x1, label=f'x1[n]', basefmt=" ")
    plt.stem(range(len(x2)), x2, label=f'x2[n]', basefmt=" ")
    plt.stem(range(len(combined_input)), combined_input, label=f'{a}*x1[n] + {b}*x2[n]', basefmt=" ")
    plt.title('Input Signals')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    
    # Plot outputs
    plt.subplot(2, 2, 2)
    plt.stem(range(len(left_side)), left_side, label=f'T{{{a}*x1 + {b}*x2}}', basefmt=" ")
    plt.stem(range(len(right_side)), right_side, label=f'{a}*T{{x1}} + {b}*T{{x2}}', basefmt=" ")
    plt.title('Output Comparison')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.legend()
    plt.grid(True)
    
    # Plot difference
    plt.subplot(2, 2, 3)
    difference = left_side - right_side
    plt.stem(range(len(difference)), difference, basefmt=" ")
    plt.title('Difference (Left - Right)')
    plt.xlabel('n')
    plt.ylabel('Difference')
    plt.grid(True)
    
    # Plot system characteristics
    plt.subplot(2, 2, 4)
    test_signal = np.array([1, 0, 0, 0, 0])  # Impulse
    impulse_response = system(test_signal)
    plt.stem(range(len(impulse_response)), impulse_response, basefmt=" ")
    plt.title('Impulse Response')
    plt.xlabel('n')
    plt.ylabel('h[n]')
    plt.grid(True)
    
    plt.tight_layout()
    plt.suptitle(title, y=1.02)
    plt.show()
    
    # Print numerical results
    max_diff = np.max(np.abs(difference))
    print(f"\nNumerical Results for {title}:")
    print(f"Maximum absolute difference: {max_diff}")
    print(f"System is {'LINEAR' if max_diff < 1e-10 else 'NON-LINEAR'}")

if __name__ == "__main__":
    print("Discrete-Time System Linearity Checker")
    print("=====================================")
    
    # Test all example systems
    systems = [
        (linear_system_1, "Linear System 1: y[n] = 2*x[n] + 3*x[n-1]"),
        (linear_system_2, "Linear System 2: y[n] = x[n] - 0.5*x[n-1] + 0.25*x[n-2]"),
        (memoryless_linear_system, "Memoryless Linear System: y[n] = 5*x[n]"),
        (nonlinear_system_1, "Non-linear System 1: y[n] = x[n]^2"),
        (nonlinear_system_2, "Non-linear System 2: y[n] = x[n] * x[n-1]"),
        (time_varying_system, "Time-varying System: y[n] = n * x[n]")
    ]
    
    results = {}
    for system_func, system_name in systems:
        results[system_name] = comprehensive_linearity_test(system_func, system_name)
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY OF ALL TESTS")
    print(f"{'='*70}")
    for system_name, is_linear in results.items():
        status = "LINEAR" if is_linear else "NON-LINEAR"
        print(f"{system_name}: {status}")
    
    # Demonstration with visualization
    print(f"\n{'='*70}")
    print("VISUALIZATION DEMO")
    print(f"{'='*70}")
    
    # Test signals for visualization
    x1_demo = np.array([1, 2, -1, 0, 1])
    x2_demo = np.array([0, 1, 1, -1, 2])
    
    # Demonstrate with a linear system
    print("\nVisualizing Linear System...")
    demo_linearity_visualization(linear_system_1, x1_demo, x2_demo, 
                                title="Linear System: y[n] = 2*x[n] + 3*x[n-1]")
    
    # Demonstrate with a non-linear system
    print("\nVisualizing Non-linear System...")
    demo_linearity_visualization(nonlinear_system_1, x1_demo, x2_demo,
                                title="Non-linear System: y[n] = x[n]^2")