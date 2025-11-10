import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

def quantum_walk_step(qc, coin_qubit, position_qubits, step):
    # Apply Hadamard to coin
    qc.h(coin_qubit)
    
    # Controlled increment (move right if coin is |1⟩)
    # Controlled decrement (move left if coin is |0⟩)
    # We use X gate to flip coin, then controlled decrement, then flip back
    qc.x(coin_qubit)
    controlled_decrement(qc, coin_qubit, position_qubits)
    qc.x(coin_qubit)
    
    # Controlled increment when coin is |1⟩
    controlled_increment(qc, coin_qubit, position_qubits)
    
    qc.barrier()

def controlled_increment(qc, control, position_qubits):
    """Increment position register controlled by coin qubit"""
    n = len(position_qubits)
    
    # Implement binary increment with carry
    for i in range(n):
        if i == 0:
            qc.cx(control, position_qubits[i])
        else:
            # Multi-controlled X gate for carry
            controls = [control] + position_qubits[:i]
            qc.mcx(controls, position_qubits[i])

def controlled_decrement(qc, control, position_qubits):

    n = len(position_qubits)
    
    # Decrement = apply X gates, increment, apply X gates again
    for qubit in position_qubits:
        qc.x(qubit)
    
    controlled_increment(qc, control, position_qubits)
    
    for qubit in position_qubits:
        qc.x(qubit)

def simulate_quantum_walk_manual(max_steps=10):

    print("=== Quantum Walk Simulation (Manual) ===\n")
    
    # We'll track the state manually as a dictionary
    # Key: (position, coin_state), Value: amplitude (complex)
    
    # Initial state: |x=0⟩ ⊗ |0⟩
    state = {(0, 0): 1.0 + 0.0j}
    
    # Store RMS values
    rms_values = []
    
    for t in range(max_steps + 1):
        # Calculate position probabilities
        position_probs = {}
        
        for (pos, coin), amp in state.items():
            prob = abs(amp) ** 2
            if pos in position_probs:
                position_probs[pos] += prob
            else:
                position_probs[pos] = prob
        
        # Calculate RMS displacement
        mean_x2 = sum(pos**2 * prob for pos, prob in position_probs.items())
        rms = np.sqrt(mean_x2)
        rms_values.append(rms)
        
        # Print state for first few steps
        if t <= 3:
            print(f"Step {t}:")
            print(f"  Position Amplitudes:")
            # Group by position
            pos_amps = {}
            for (pos, coin), amp in state.items():
                if pos not in pos_amps:
                    pos_amps[pos] = [0, 0]
                pos_amps[pos][coin] = amp
            
            for pos in sorted(pos_amps.keys()):
                amps = pos_amps[pos]
                print(f"    |x={pos:+d}⟩: α₀={amps[0]:.4f}, α₁={amps[1]:.4f}")
            
            print(f"  Position Probabilities:")
            for pos in sorted(position_probs.keys()):
                print(f"    P(x={pos:+d}) = {position_probs[pos]:.4f}")
            print(f"  RMS Displacement: {rms:.4f}\n")
        
        # Apply one step if not at the last iteration
        if t < max_steps:
            new_state = {}
            
            for (pos, coin), amp in state.items():
                # Apply Hadamard to coin
                if coin == 0:
                    amp_0 = amp / np.sqrt(2)
                    amp_1 = amp / np.sqrt(2)
                else:  # coin == 1
                    amp_0 = amp / np.sqrt(2)
                    amp_1 = -amp / np.sqrt(2)
                
                # Shift: coin |0⟩ moves left, coin |1⟩ moves right
                left_pos = pos - 1
                right_pos = pos + 1
                
                # Add amplitude to left position with coin |0⟩
                key_left = (left_pos, 0)
                if key_left in new_state:
                    new_state[key_left] += amp_0
                else:
                    new_state[key_left] = amp_0
                
                # Add amplitude to right position with coin |1⟩
                key_right = (right_pos, 1)
                if key_right in new_state:
                    new_state[key_right] += amp_1
                else:
                    new_state[key_right] = amp_1
            
            state = new_state
    
    return rms_values

def simulate_classical_random_walk(max_steps=10, num_trials=10000):
    rms_values = []
    
    for t in range(max_steps + 1):
        positions = np.zeros(num_trials)
        
        for trial in range(num_trials):
            pos = 0
            for step in range(t):
                # Flip coin: +1 (right) or -1 (left) with equal probability
                pos += np.random.choice([-1, 1])
            positions[trial] = pos
        
        # Calculate RMS
        rms = np.sqrt(np.mean(positions**2))
        rms_values.append(rms)
    
    return rms_values

def plot_comparison(quantum_rms, classical_rms, max_steps):
    steps = np.arange(max_steps + 1)
    
    plt.figure(figsize=(12, 5))
    
    # Plot 1: RMS comparison
    plt.subplot(1, 2, 1)
    plt.plot(steps, quantum_rms, 'b-o', label='Quantum Walk', linewidth=2, markersize=6)
    plt.plot(steps, classical_rms, 'r--s', label='Classical Random Walk', linewidth=2, markersize=6)
    
    # Add theoretical scaling lines
    plt.plot(steps, steps, 'b:', label='Linear (t)', alpha=0.5)
    plt.plot(steps, np.sqrt(steps), 'r:', label='√t', alpha=0.5)
    
    plt.xlabel('Number of Steps (t)', fontsize=12)
    plt.ylabel('RMS Displacement', fontsize=12)
    plt.title('Quantum vs Classical Random Walk', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Plot 2: Log-log scale to see scaling
    plt.subplot(1, 2, 2)
    plt.loglog(steps[1:], quantum_rms[1:], 'b-o', label='Quantum Walk', linewidth=2, markersize=6)
    plt.loglog(steps[1:], classical_rms[1:], 'r--s', label='Classical Random Walk', linewidth=2, markersize=6)
    
    plt.xlabel('Number of Steps (t)', fontsize=12)
    plt.ylabel('RMS Displacement (log scale)', fontsize=12)
    plt.title('Scaling Behavior (Log-Log)', fontsize=14, fontweight='bold')
    plt.legend(fontsize=10)
    plt.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.savefig('quantum_walk_comparison.png', dpi=300, bbox_inches='tight')
    print("Plot saved as 'quantum_walk_comparison.png'")
    plt.show()

def main():
    max_steps = 20
    
    print("Simulating Quantum Walk...")
    quantum_rms = simulate_quantum_walk_manual(max_steps)
    
    print("\nSimulating Classical Random Walk...")
    classical_rms = simulate_classical_random_walk(max_steps)
    
    print("\n=== RMS Displacement Summary ===")
    print(f"{'Step':<6} {'Quantum':<12} {'Classical':<12} {'Ratio (Q/C)':<12}")
    print("-" * 50)
    for t in range(0, max_steps + 1, 2):
        ratio = quantum_rms[t] / classical_rms[t] if classical_rms[t] > 0 else 0
        print(f"{t:<6} {quantum_rms[t]:<12.4f} {classical_rms[t]:<12.4f} {ratio:<12.4f}")
    
    print("\n=== Analysis ===")
    print("The quantum walk spreads LINEARLY with time (RMS ∝ t)")
    print("The classical walk spreads as SQUARE ROOT (RMS ∝ √t)")
    print("\nThis is due to quantum interference:")
    print("- Constructive interference in certain directions")
    print("- Destructive interference cancels backtracking")
    print("- Result: ballistic spreading vs diffusive spreading")
    
    # Create visualization
    plot_comparison(quantum_rms, classical_rms, max_steps)

if __name__ == "__main__":
    main()