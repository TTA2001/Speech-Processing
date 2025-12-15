import numpy as np
import matplotlib.pyplot as plt

def pulse_train(M, T0):
   
    if not isinstance(M, int) or M <= 0:
        raise ValueError("M must be a positive integer")
    if not isinstance(T0, int) or T0 <= 0:
        raise ValueError("T0 must be a positive integer")
    
    D = np.zeros(M)
    
    for n in range(0, M, T0):
        D[n] = 1.0
    
    return D

def plot_pulse_train(D, T0, title="Discrete Pulse Train"):
    n = np.arange(len(D))
    
    plt.figure(figsize=(12, 6))
    plt.stem(n, D, basefmt=" ")
    plt.xlabel('Sample index n')
    plt.ylabel('Amplitude D[n]')
    plt.title(f'{title} (Period T0 = {T0})')
    plt.grid(True, alpha=0.3)
    plt.ylim(-0.1, 1.2)
    
    for k in range(0, len(D), T0):
        plt.axvline(x=k, color='red', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()

def demonstrate_pulse_trains():
    print("Discrete Pulse Train Generator")
    print("=" * 40)
    
    print("\nExample 1: M=20, T0=5")
    D1 = pulse_train(20, 5)
    print(f"D[n] = {D1}")
    plot_pulse_train(D1, 5, "Example 1: Basic Pulse Train")
    
    print("\nExample 2: M=16, T0=3")
    D2 = pulse_train(16, 3)
    print(f"D[n] = {D2}")
    plot_pulse_train(D2, 3, "Example 2: Shorter Period")
    
    print("\nExample 3: M=25, T0=8")
    D3 = pulse_train(25, 8)
    print(f"D[n] = {D3}")
    plot_pulse_train(D3, 8, "Example 3: Longer Period")
    
    print("\nExample 4: M=10, T0=10 (single impulse)")
    D4 = pulse_train(10, 10)
    print(f"D[n] = {D4}")
    plot_pulse_train(D4, 10, "Example 4: Single Impulse")
    
    print("\nExample 5: M=12, T0=2 (alternating)")
    D5 = pulse_train(12, 2)
    print(f"D[n] = {D5}")
    plot_pulse_train(D5, 2, "Example 5: Alternating Pattern")

def analyze_pulse_train_properties(M, T0):
    D = pulse_train(M, T0)
    
    print(f"\nPulse Train Analysis (M={M}, T0={T0})")
    print("-" * 40)
    print(f"Sequence length: {len(D)}")
    print(f"Period: {T0} samples")
    print(f"Number of impulses: {int(np.sum(D))}")
    print(f"Number of complete periods: {M // T0}")
    print(f"Remaining samples: {M % T0}")
    
    impulse_locations = np.where(D == 1)[0]
    print(f"Impulse locations: {impulse_locations}")
    
    energy = np.sum(D**2)
    avg_power = energy / M
    print(f"Energy: {energy}")
    print(f"Average power: {avg_power:.4f}")
    
    return D

if __name__ == "__main__":
    demonstrate_pulse_trains()
    
    print("\n" + "="*60)
    print("DETAILED ANALYSIS")
    print("="*60)
    
    analyze_pulse_train_properties(20, 5)
    analyze_pulse_train_properties(15, 4)
    analyze_pulse_train_properties(30, 7)
