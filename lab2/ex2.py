import numpy as np
from typing import Callable, Any
import matplotlib.pyplot as plt

def check_time_invariance(system: Callable, x: np.ndarray, n0: int, tolerance: float = 1e-10) -> bool:
    """
    Check if a discrete-time system is time-invariant.
    
    A system T{.} is time-invariant if:
    For y[n] = T{x[n]}, then T{x[n-n0]} = y[n-n0] for all n and n0
    
    Parameters:
    -----------
    system : Callable
        The system function to test
    x : np.ndarray
        Test input signal
    n0 : int
        Time shift amount
    tolerance : float
        Numerical tolerance for comparison (default: 1e-10)
    
    Returns:
    --------
    bool : True if system is time-invariant for this test, False otherwise
    """
    
    # Pad the input signal to handle boundary conditions
    padding = max(abs(n0), 10)  # Add extra padding for system memory
    x_padded = np.pad(x, (padding, padding), mode='constant', constant_values=0)
    
    # Calculate y[n] = T{x[n]}
    y_original = system(x_padded)
    
    # Create time-shifted input x[n-n0]
    if n0 >= 0:
        # Positive shift: delay the signal
        x_shifted = np.pad(x_padded, (n0, 0), mode='constant', constant_values=0)[:len(x_padded)]
    else:
        # Negative shift: advance the signal
        x_shifted = np.pad(x_padded, (0, -n0), mode='constant', constant_values=0)[-n0:]
        x_shifted = np.pad(x_shifted, (0, len(x_padded) - len(x_shifted)), mode='constant', constant_values=0)
    
    # Calculate T{x[n-n0]}
    y_shifted_input = system(x_shifted)
    
    # Calculate y[n-n0] (time-shifted version of original output)
    if n0 >= 0:
        # Positive shift: delay the output
        y_shifted_output = np.pad(y_original, (n0, 0), mode='constant', constant_values=0)[:len(y_original)]
    else:
        # Negative shift: advance the output
        y_shifted_output = np.pad(y_original, (0, -n0), mode='constant', constant_values=0)[-n0:]
        y_shifted_output = np.pad(y_shifted_output, (0, len(y_original) - len(y_shifted_output)), mode='constant', constant_values=0)
    
    # Compare T{x[n-n0]} with y[n-n0]
    # Focus on the valid region where both signals have meaningful values
    valid_start = max(padding, abs(n0))
    valid_end = len(y_shifted_input) - max(padding, abs(n0))
    
    if valid_end <= valid_start:
        print(f"Warning: Not enough valid samples for comparison with shift n0={n0}")
        return True  # Skip this test
    
    diff = y_shifted_input[valid_start:valid_end] - y_shifted_output[valid_start:valid_end]
    max_difference = np.max(np.abs(diff))
    
    print(f"Shift n0 = {n0}: Maximum difference = {max_difference:.2e}")
    
    return max_difference < tolerance

def comprehensive_time_invariance_test(system: Callable, system_name: str = "System") -> bool:
    """
    Perform comprehensive time-invariance testing with multiple test cases and shifts.
    """
    print(f"\n{'='*60}")
    print(f"Testing time-invariance of: {system_name}")
    print(f"{'='*60}")
    
    # Test signals
    test_signals = [
        ("Impulse", np.array([1, 0, 0, 0, 0, 0, 0, 0])),
        ("Step", np.array([0, 0, 1, 1, 1, 1, 1, 1])),
        ("Ramp", np.array([0, 1, 2, 3, 4, 5, 6, 7])),
        ("Sinusoidal", np.sin(2 * np.pi * 0.1 * np.arange(16))),
        ("Random", np.random.RandomState(42).randn(12))
    ]
    
    # Test different time shifts
    shifts = [-3, -2, -1, 0, 1, 2, 3, 5]
    
    all_tests_pass = True
    
    for signal_name, test_signal in test_signals:
        print(f"\nTesting with {signal_name} signal:")
        print("-" * 40)
        
        signal_tests_pass = True
        for n0 in shifts:
            try:
                result = check_time_invariance(system, test_signal, n0)
                if not result:
                    signal_tests_pass = False
                    all_tests_pass = False
                    print(f"  FAILED for shift n0 = {n0}")
            except Exception as e:
                print(f"  ERROR for shift n0 = {n0}: {e}")
                signal_tests_pass = False
                all_tests_pass = False
        
        status = "PASS" if signal_tests_pass else "FAIL"
        print(f"  {signal_name} signal result: {status}")
    
    print(f"\n{'='*60}")
    print(f"OVERALL RESULT: {system_name} is {'TIME-INVARIANT' if all_tests_pass else 'TIME-VARIANT'}")
    print(f"{'='*60}")
    
    return all_tests_pass

# Example Systems to Test

def time_invariant_example(x):
    """
    Time-invariant system: y[n] = x[n] + x[n-1]
    This is your example system - a simple moving average.
    """
    y = np.zeros(len(x))
    y[0] = x[0]  # Assume x[-1] = 0
    for n in range(1, len(x)):
        y[n] = x[n] + x[n-1]
    return y

def time_invariant_system_1(x):
    """Time-invariant system: y[n] = 2*x[n] - 0.5*x[n-1] + 0.25*x[n-2]"""
    y = np.zeros(len(x))
    y[0] = 2 * x[0]
    if len(x) > 1:
        y[1] = 2 * x[1] - 0.5 * x[0]
    for n in range(2, len(x)):
        y[n] = 2 * x[n] - 0.5 * x[n-1] + 0.25 * x[n-2]
    return y

def time_invariant_system_2(x):
    """Time-invariant memoryless system: y[n] = 3*x[n]"""
    return 3 * x

def time_variant_system_1(x):
    """Time-variant system: y[n] = n * x[n]"""
    return np.arange(len(x)) * x

def time_variant_system_2(x):
    """Time-variant system: y[n] = cos(0.1*pi*n) * x[n]"""
    n = np.arange(len(x))
    return np.cos(0.1 * np.pi * n) * x

def time_variant_system_3(x):
    """Time-variant system: y[n] = x[n] + n*x[n-1]"""
    y = np.zeros(len(x))
    y[0] = x[0]
    for n in range(1, len(x)):
        y[n] = x[n] + n * x[n-1]
    return y

def visualize_time_invariance_test(system, x, n0, title="Time-Invariance Test"):
    """
    Visualize the time-invariance test for a given system.
    """
    # Prepare signals
    padding = 10
    x_padded = np.pad(x, (padding, padding), mode='constant', constant_values=0)
    
    # Original output
    y_original = system(x_padded)
    
    # Time-shifted input
    if n0 >= 0:
        x_shifted = np.pad(x_padded, (n0, 0), mode='constant', constant_values=0)[:len(x_padded)]
    else:
        x_shifted = np.pad(x_padded, (0, -n0), mode='constant', constant_values=0)[-n0:]
        x_shifted = np.pad(x_shifted, (0, len(x_padded) - len(x_shifted)), mode='constant', constant_values=0)
    
    # Output for shifted input
    y_shifted_input = system(x_shifted)
    
    # Time-shifted output
    if n0 >= 0:
        y_shifted_output = np.pad(y_original, (n0, 0), mode='constant', constant_values=0)[:len(y_original)]
    else:
        y_shifted_output = np.pad(y_original, (0, -n0), mode='constant', constant_values=0)[-n0:]
        y_shifted_output = np.pad(y_shifted_output, (0, len(y_original) - len(y_shifted_output)), mode='constant', constant_values=0)
    
    # Create time axis
    n_axis = np.arange(len(x_padded)) - padding
    
    # Plot
    plt.figure(figsize=(15, 10))
    
    # Input signals
    plt.subplot(2, 3, 1)
    plt.stem(n_axis, x_padded, label='x[n]', basefmt=" ")
    plt.title('Original Input x[n]')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(2, 3, 2)
    plt.stem(n_axis, x_shifted, label=f'x[n-{n0}]', basefmt=" ")
    plt.title(f'Shifted Input x[n-{n0}]')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()
    
    # Output signals
    plt.subplot(2, 3, 3)
    plt.stem(n_axis, y_original, label='y[n] = T{x[n]}', basefmt=" ")
    plt.title('Original Output y[n]')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(2, 3, 4)
    plt.stem(n_axis, y_shifted_input, label=f'T{{x[n-{n0}]}}', basefmt=" ")
    plt.title(f'T{{x[n-{n0}]}} (System applied to shifted input)')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()
    
    plt.subplot(2, 3, 5)
    plt.stem(n_axis, y_shifted_output, label=f'y[n-{n0}]', basefmt=" ")
    plt.title(f'y[n-{n0}] (Shifted original output)')
    plt.xlabel('n')
    plt.ylabel('Amplitude')
    plt.grid(True)
    plt.legend()
    
    # Difference
    plt.subplot(2, 3, 6)
    difference = y_shifted_input - y_shifted_output
    plt.stem(n_axis, difference, basefmt=" ")
    plt.title(f'Difference: T{{x[n-{n0}]}} - y[n-{n0}]')
    plt.xlabel('n')
    plt.ylabel('Difference')
    plt.grid(True)
    
    plt.tight_layout()
    plt.suptitle(f'{title} (Shift n0 = {n0})', y=1.02)
    plt.show()
    
    # Print results
    valid_start = max(padding, abs(n0))
    valid_end = len(difference) - max(padding, abs(n0))
    if valid_end > valid_start:
        max_diff = np.max(np.abs(difference[valid_start:valid_end]))
        print(f"\nVisualization Results for {title} (n0 = {n0}):")
        print(f"Maximum absolute difference: {max_diff:.2e}")
        print(f"System is {'TIME-INVARIANT' if max_diff < 1e-10 else 'TIME-VARIANT'} for this test")

if __name__ == "__main__":
    print("Discrete-Time System Time-Invariance Checker")
    print("===========================================")
    
    # Test all example systems
    systems = [
        (time_invariant_example, "Example System: y[n] = x[n] + x[n-1]"),
        (time_invariant_system_1, "Time-Invariant System: y[n] = 2*x[n] - 0.5*x[n-1] + 0.25*x[n-2]"),
        (time_invariant_system_2, "Memoryless System: y[n] = 3*x[n]"),
        (time_variant_system_1, "Time-Variant System: y[n] = n * x[n]"),
        (time_variant_system_2, "Time-Variant System: y[n] = cos(0.1*pi*n) * x[n]"),
        (time_variant_system_3, "Time-Variant System: y[n] = x[n] + n*x[n-1]")
    ]
    
    results = {}
    for system_func, system_name in systems:
        results[system_name] = comprehensive_time_invariance_test(system_func, system_name)
    
    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY OF ALL TESTS")
    print(f"{'='*80}")
    for system_name, is_time_invariant in results.items():
        status = "TIME-INVARIANT" if is_time_invariant else "TIME-VARIANT"
        print(f"{system_name}: {status}")
    
    # Detailed visualization for the example system
    print(f"\n{'='*80}")
    print("DETAILED VISUALIZATION - EXAMPLE SYSTEM")
    print(f"{'='*80}")
    
    # Test signal for detailed visualization
    test_input = np.array([1, 2, -1, 1, 0])
    
    # Show time-invariant system
    print("\nVisualizing time-invariant system: y[n] = x[n] + x[n-1]")
    visualize_time_invariance_test(time_invariant_example, test_input, n0=2,
                                 title="Time-Invariant System: y[n] = x[n] + x[n-1]")
    
    # Show time-variant system for comparison
    print("\nVisualizing time-variant system: y[n] = n * x[n]")
    visualize_time_invariance_test(time_variant_system_1, test_input, n0=2,
                                 title="Time-Variant System: y[n] = n * x[n]")
    
    # Additional detailed test for the example system
    print(f"\n{'='*80}")
    print("DETAILED ANALYSIS OF EXAMPLE SYSTEM")
    print(f"{'='*80}")
    
    print("\nExample System: y[n] = x[n] + x[n-1]")
    print("This system adds the current sample with the previous sample.")
    print("It should be time-invariant because the operation doesn't depend on absolute time.")
    
    # Manual verification for small example
    print(f"\nManual Verification:")
    x_test = np.array([1, 2, 3, 0, 0, 0])
    y_test = time_invariant_example(x_test)
    print(f"Input x[n]:  {x_test}")
    print(f"Output y[n]: {y_test}")
    
    # Shift by 2
    x_shifted = np.array([0, 0, 1, 2, 3, 0])
    y_shifted_input = time_invariant_example(x_shifted)
    y_shifted_output = np.array([0, 0, y_test[0], y_test[1], y_test[2], y_test[3]])
    
    print(f"\nWith shift n0 = 2:")
    print(f"Shifted input x[n-2]:     {x_shifted}")
    print(f"T{{x[n-2]}}:              {y_shifted_input}")
    print(f"y[n-2] (shifted output):  {y_shifted_output}")
    print(f"Difference:               {y_shifted_input - y_shifted_output}")
    print(f"Max difference:           {np.max(np.abs(y_shifted_input - y_shifted_output))}")