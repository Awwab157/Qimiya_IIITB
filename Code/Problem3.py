from qiskit import QuantumCircuit, QuantumRegister, ClassicalRegister
from qiskit_aer import AerSimulator
from qiskit.visualization import plot_histogram
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

# ============================================================================
# QUANTUM WALK ON CYCLE GRAPH
# ============================================================================

def create_increment_gate(qc, qubits, control=None):
    """
    Create modular increment gate for position qubits
    Implements |x⟩ -> |x+1 mod N⟩
    """
    n = len(qubits)
    
    if control is not None:
        # Controlled increment using ripple-carry adder
        for i in range(n-1, -1, -1):
            if i == n-1:
                qc.cx(control, qubits[i])
            else:
                # Multi-controlled NOT for carry
                controls = [control] + qubits[i+1:]
                if len(controls) == 2:
                    qc.ccx(controls[0], controls[1], qubits[i])
                else:
                    qc.mcx(controls, qubits[i])
    else:
        # Unconditional increment
        for i in range(n-1, -1, -1):
            if i == n-1:
                qc.x(qubits[i])
            else:
                controls = qubits[i+1:]
                if len(controls) == 1:
                    qc.cx(controls[0], qubits[i])
                else:
                    qc.mcx(controls, qubits[i])

def create_decrement_gate(qc, qubits, control=None):
    """
    Create modular decrement gate for position qubits
    Implements |x⟩ -> |x-1 mod N⟩
    """
    n = len(qubits)
    
    # Decrement = X gates + increment + X gates
    for q in qubits:
        qc.x(q)
    
    create_increment_gate(qc, qubits, control)
    
    for q in qubits:
        qc.x(q)

def quantum_walk_cycle(num_vertices, num_steps, start_vertex=0, coin_type='hadamard'):
    """
    Quantum walk on cycle graph using Qiskit
    
    Args:
        num_vertices: Number of vertices in cycle
        num_steps: Number of walk steps
        start_vertex: Starting vertex
        coin_type: 'hadamard' or 'balanced'
    """
    # Number of qubits needed for position
    n_pos_qubits = int(np.ceil(np.log2(num_vertices)))
    
    # Create quantum circuit: 1 coin qubit + position qubits
    coin = QuantumRegister(1, 'coin')
    position = QuantumRegister(n_pos_qubits, 'pos')
    c_pos = ClassicalRegister(n_pos_qubits, 'c_pos')
    
    qc = QuantumCircuit(coin, position, c_pos)
    
    # Initialize position to start_vertex
    if start_vertex > 0:
        binary = format(start_vertex, f'0{n_pos_qubits}b')
        for i, bit in enumerate(reversed(binary)):
            if bit == '1':
                qc.x(position[i])
    
    # Initialize coin in superposition |+⟩ = H|0⟩
    qc.h(coin[0])
    
    qc.barrier()
    
    # Perform quantum walk steps
    for step in range(num_steps):
        # Coin operation
        if coin_type == 'hadamard':
            qc.h(coin[0])
        
        # Shift operation based on coin
        # If coin = |0⟩, move left (decrement)
        # If coin = |1⟩, move right (increment)
        
        # Controlled decrement when coin is |0⟩
        qc.x(coin[0])  # Flip to make |0⟩ -> |1⟩
        create_decrement_gate(qc, position[:], control=coin[0])
        qc.x(coin[0])  # Flip back
        
        # Controlled increment when coin is |1⟩
        create_increment_gate(qc, position[:], control=coin[0])
        
        qc.barrier()
    
    # Measure position qubits
    qc.measure(position, c_pos)
    
    return qc

def simulate_quantum_walk_cycle(num_vertices, num_steps, start_vertex=0, target_vertex=None, shots=4096):
    """Simulate quantum walk and return probability distribution"""
    
    print(f"\n{'='*60}")
    print(f"Quantum Walk on {num_vertices}-Cycle Graph")
    print(f"Start: {start_vertex}, Steps: {num_steps}, Shots: {shots}")
    print(f"{'='*60}")
    
    # Create circuit
    qc = quantum_walk_cycle(num_vertices, num_steps, start_vertex)
    
    # Simulate
    simulator = AerSimulator()
    result = simulator.run(qc, shots=shots).result()
    counts = result.get_counts()
    
    # Convert to probability distribution
    probabilities = np.zeros(num_vertices)
    
    for bitstring, count in counts.items():
        vertex = int(bitstring, 2)
        if vertex < num_vertices:  # Only count valid vertices
            probabilities[vertex] += count / shots
    
    # Normalize (in case we had vertices >= num_vertices)
    total = np.sum(probabilities)
    if total > 0:
        probabilities /= total
    
    # Report results
    print(f"\nQuantum Walk Probability Distribution:")
    for v in range(num_vertices):
        print(f"  Vertex {v}: {probabilities[v]:.6f}")
    
    if target_vertex is not None:
        print(f"\nSuccess probability at target vertex {target_vertex}: {probabilities[target_vertex]:.6f}")
    
    return probabilities, qc

def classical_random_walk_cycle(num_vertices, num_steps, start_vertex=0, num_trials=10000):
    """Classical random walk on cycle for comparison"""
    
    counts = np.zeros(num_vertices)
    
    for _ in range(num_trials):
        position = start_vertex
        
        for _ in range(num_steps):
            # Randomly move left or right
            if np.random.rand() < 0.5:
                position = (position - 1) % num_vertices
            else:
                position = (position + 1) % num_vertices
        
        counts[position] += 1
    
    probabilities = counts / num_trials
    
    print(f"\nClassical Random Walk Probability Distribution:")
    for v in range(num_vertices):
        print(f"  Vertex {v}: {probabilities[v]:.6f}")
    
    return probabilities

# ============================================================================
# QUANTUM WALK ON HYPERCUBE
# ============================================================================

def quantum_walk_hypercube(dimension, num_steps, start_vertex=0):
    """
    Quantum walk on hypercube graph
    Hypercube has 2^d vertices, each vertex has d neighbors
    """
    num_vertices = 2 ** dimension
    
    # We need dimension qubits for position (each qubit = one dimension)
    # Plus dimension qubits for coin (one coin per dimension)
    
    position = QuantumRegister(dimension, 'pos')
    coin = QuantumRegister(dimension, 'coin')
    c_pos = ClassicalRegister(dimension, 'c_pos')
    
    qc = QuantumCircuit(coin, position, c_pos)
    
    # Initialize position
    if start_vertex > 0:
        binary = format(start_vertex, f'0{dimension}b')
        for i, bit in enumerate(reversed(binary)):
            if bit == '1':
                qc.x(position[i])
    
    # Initialize all coins in superposition
    for i in range(dimension):
        qc.h(coin[i])
    
    qc.barrier()
    
    # Perform walk steps
    for step in range(num_steps):
        # Apply Hadamard to all coin qubits
        for i in range(dimension):
            qc.h(coin[i])
        
        # Shift: flip bit i if coin i is |1⟩
        for i in range(dimension):
            qc.cx(coin[i], position[i])
        
        qc.barrier()
    
    # Measure position
    qc.measure(position, c_pos)
    
    return qc

def simulate_quantum_walk_hypercube(dimension, num_steps, start_vertex=0, target_vertex=None, shots=4096):
    """Simulate quantum walk on hypercube"""
    
    num_vertices = 2 ** dimension
    
    print(f"\n{'='*60}")
    print(f"Quantum Walk on {dimension}D Hypercube ({num_vertices} vertices)")
    print(f"Start: {start_vertex}, Target: {target_vertex}, Steps: {num_steps}")
    print(f"{'='*60}")
    
    # Create and simulate circuit
    qc = quantum_walk_hypercube(dimension, num_steps, start_vertex)
    
    simulator = AerSimulator()
    result = simulator.run(qc, shots=shots).result()
    counts = result.get_counts()
    
    # Convert to probabilities
    probabilities = np.zeros(num_vertices)
    for bitstring, count in counts.items():
        vertex = int(bitstring, 2)
        probabilities[vertex] += count / shots
    
    # Show top probabilities
    top_vertices = np.argsort(probabilities)[::-1][:8]
    print(f"\nTop 8 vertices by probability:")
    for v in top_vertices:
        print(f"  Vertex {v}: {probabilities[v]:.6f}")
    
    if target_vertex is not None:
        print(f"\n✓ Success probability at target vertex {target_vertex}: {probabilities[target_vertex]:.6f}")
    
    return probabilities, qc

# ============================================================================
# VISUALIZATION AND COMPARISON
# ============================================================================

def plot_walk_comparison(quantum_probs, classical_probs, num_vertices, num_steps, target_vertex=None):
    """Plot quantum vs classical walk distributions"""
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    vertices = np.arange(num_vertices)
    
    # Plot 1: Bar comparison
    x = np.arange(num_vertices)
    width = 0.35
    
    ax1.bar(x - width/2, quantum_probs, width, label='Quantum Walk', alpha=0.8)
    ax1.bar(x + width/2, classical_probs, width, label='Classical Walk', alpha=0.8)
    
    if target_vertex is not None:
        ax1.axvline(target_vertex, color='red', linestyle='--', linewidth=2, 
                   label=f'Target (v={target_vertex})')
    
    ax1.set_xlabel('Vertex', fontsize=12)
    ax1.set_ylabel('Probability', fontsize=12)
    ax1.set_title(f'Probability Distribution after {num_steps} Steps', fontsize=13, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Difference
    difference = quantum_probs - classical_probs
    colors = ['green' if d > 0 else 'red' for d in difference]
    
    ax2.bar(vertices, difference, color=colors, alpha=0.7)
    ax2.axhline(0, color='black', linewidth=1)
    
    if target_vertex is not None:
        ax2.axvline(target_vertex, color='red', linestyle='--', linewidth=2,
                   label=f'Target (v={target_vertex})')
    
    ax2.set_xlabel('Vertex', fontsize=12)
    ax2.set_ylabel('Probability Difference (Q - C)', fontsize=12)
    ax2.set_title('Quantum Advantage', fontsize=13, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    return fig

def time_evolution_analysis(num_vertices, max_steps, start_vertex=0, target_vertex=None):
    """Analyze how probabilities evolve over time"""
    
    print(f"\n{'='*60}")
    print(f"Time Evolution Analysis")
    print(f"{'='*60}")
    
    step_range = range(0, max_steps + 1, 2)
    quantum_target_probs = []
    classical_target_probs = []
    
    for steps in step_range:
        print(f"\nStep {steps}...")
        
        # Quantum
        q_probs, _ = simulate_quantum_walk_cycle(num_vertices, steps, start_vertex, 
                                                 target_vertex, shots=2048)
        quantum_target_probs.append(q_probs[target_vertex] if target_vertex else 0)
        
        # Classical
        c_probs = classical_random_walk_cycle(num_vertices, steps, start_vertex, 
                                             num_trials=5000)
        classical_target_probs.append(c_probs[target_vertex] if target_vertex else 0)
    
    # Plot evolution
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(step_range, quantum_target_probs, 'b-o', label='Quantum Walk', 
            linewidth=2, markersize=8)
    ax.plot(step_range, classical_target_probs, 'r--s', label='Classical Walk', 
            linewidth=2, markersize=8)
    
    ax.set_xlabel('Number of Steps', fontsize=12)
    ax.set_ylabel(f'Probability at Vertex {target_vertex}', fontsize=12)
    ax.set_title(f'Time Evolution: {num_vertices}-Cycle Graph\n' +
                f'Start: {start_vertex}, Target: {target_vertex}', 
                fontsize=13, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    
    return quantum_target_probs, classical_target_probs, fig

# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Run all examples"""
    
    print("\n" + "="*60)
    print("QUANTUM WALK ON GRAPHS - PROBLEM 3")
    print("="*60)
    
    # Example 1: Cycle Graph
    print("\n" + "="*60)
    print("EXAMPLE 1: 8-CYCLE GRAPH")
    print("="*60)
    
    num_vertices = 8
    num_steps = 50
    start_vertex = 0
    target_vertex = 4
    
    # Quantum walk
    q_probs, qc = simulate_quantum_walk_cycle(num_vertices, num_steps, 
                                              start_vertex, target_vertex)
    
    # Classical walk
    c_probs = classical_random_walk_cycle(num_vertices, num_steps, start_vertex)
    
    # Compare
    if target_vertex is not None:
        print(f"\n{'='*60}")
        print("COMPARISON")
        print(f"{'='*60}")
        print(f"Classical success probability: {c_probs[target_vertex]:.6f}")
        print(f"Quantum success probability:   {q_probs[target_vertex]:.6f}")
        
        if c_probs[target_vertex] > 0:
            advantage = q_probs[target_vertex] / c_probs[target_vertex]
            print(f"Quantum advantage: {advantage:.2f}x")
    
    # Visualize
    fig1 = plot_walk_comparison(q_probs, c_probs, num_vertices, num_steps, target_vertex)
    plt.savefig('cycle_walk_comparison.png', dpi=300, bbox_inches='tight')
    
    # Example 2: Hypercube
    print("\n" + "="*60)
    print("EXAMPLE 2: 3D HYPERCUBE (8 vertices)")
    print("="*60)
    
    dimension = 3
    num_steps_hyper = 10
    start_hyper = 0
    target_hyper = 7  # Opposite corner
    
    q_probs_hyper, qc_hyper = simulate_quantum_walk_hypercube(
        dimension, num_steps_hyper, start_hyper, target_hyper, shots=4096
    )
    
    # Time evolution example
    print("\n" + "="*60)
    print("EXAMPLE 3: TIME EVOLUTION ON 8-CYCLE")
    print("="*60)
    
    q_time, c_time, fig2 = time_evolution_analysis(8, 20, 0, 4)
    plt.savefig('time_evolution.png', dpi=300, bbox_inches='tight')
    
    plt.show()

if __name__ == "__main__":
    main()