import numpy as np
from scipy.optimize import minimize
from scipy.linalg import sqrtm
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import time

class QuantumStateTomography:
    
    def __init__(self, max_shots=500):
        self.max_shots = max_shots
        self.dim = 4  # 2-qubit system
        
        # Pauli matrices
        self.I = np.array([[1, 0], [0, 1]], dtype=complex)
        self.X = np.array([[0, 1], [1, 0]], dtype=complex)
        self.Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
        self.Z = np.array([[1, 0], [0, -1]], dtype=complex)
        
        # Measurement bases for 2 qubits
        self.measurement_bases = self._construct_measurement_bases()
    
    def _construct_measurement_bases(self):
        """
        Construct standard measurement bases for tomography
        We use tensor products of Pauli eigenstates
        """
        bases = {}
        
        # Standard basis (computational)
        bases['ZZ'] = [
            np.kron(np.array([1, 0]), np.array([1, 0])),  # |00⟩
            np.kron(np.array([1, 0]), np.array([0, 1])),  # |01⟩
            np.kron(np.array([0, 1]), np.array([1, 0])),  # |10⟩
            np.kron(np.array([0, 1]), np.array([0, 1])),  # |11⟩
        ]
        
        # X basis
        plus = np.array([1, 1]) / np.sqrt(2)
        minus = np.array([1, -1]) / np.sqrt(2)
        bases['XX'] = [
            np.kron(plus, plus),
            np.kron(plus, minus),
            np.kron(minus, plus),
            np.kron(minus, minus),
        ]
        
        # Y basis
        plus_y = np.array([1, 1j]) / np.sqrt(2)
        minus_y = np.array([1, -1j]) / np.sqrt(2)
        bases['YY'] = [
            np.kron(plus_y, plus_y),
            np.kron(plus_y, minus_y),
            np.kron(minus_y, plus_y),
            np.kron(minus_y, minus_y),
        ]
        
        # Mixed bases for better tomography
        bases['ZX'] = [
            np.kron(np.array([1, 0]), plus),
            np.kron(np.array([1, 0]), minus),
            np.kron(np.array([0, 1]), plus),
            np.kron(np.array([0, 1]), minus),
        ]
        
        bases['XZ'] = [
            np.kron(plus, np.array([1, 0])),
            np.kron(plus, np.array([0, 1])),
            np.kron(minus, np.array([1, 0])),
            np.kron(minus, np.array([0, 1])),
        ]
        
        bases['ZY'] = [
            np.kron(np.array([1, 0]), plus_y),
            np.kron(np.array([1, 0]), minus_y),
            np.kron(np.array([0, 1]), plus_y),
            np.kron(np.array([0, 1]), minus_y),
        ]
        
        return bases
    
    def simulate_measurement(self, true_state, measurement_basis, num_shots):
        """
        Simulate measurements on the true quantum state
        
        Args:
            true_state: True state vector |ψ⟩
            measurement_basis: List of measurement operators (projectors)
            num_shots: Number of measurement shots
        
        Returns:
            counts: Dictionary of measurement outcomes
        """
        probabilities = []
        for basis_vector in measurement_basis:
            # Probability = |⟨basis|ψ⟩|²
            prob = np.abs(np.vdot(basis_vector, true_state)) ** 2
            probabilities.append(prob)
        
        probabilities = np.array(probabilities)
        probabilities /= np.sum(probabilities)  # Normalize
        
        # Sample according to probabilities
        outcomes = np.random.choice(len(probabilities), size=num_shots, p=probabilities)
        counts = np.bincount(outcomes, minlength=len(probabilities))
        
        return counts
    
    def linear_inversion_tomography(self, measurement_results):
        """
        Linear inversion quantum state tomography
        Reconstruct density matrix from measurement statistics
        """
        # Build measurement operators
        operators = []
        frequencies = []
        
        for basis_name, counts in measurement_results.items():
            basis_vectors = self.measurement_bases[basis_name]
            total_counts = np.sum(counts)
            
            for i, basis_vector in enumerate(basis_vectors):
                # Projector |ψ⟩⟨ψ|
                projector = np.outer(basis_vector, np.conj(basis_vector))
                operators.append(projector)
                frequencies.append(counts[i] / total_counts)
        
        # Linear inversion: solve for ρ
        # We want: Tr(E_i ρ) = f_i for all measurements
        
        # Convert to linear system
        n_measurements = len(operators)
        A = np.zeros((n_measurements, self.dim * self.dim), dtype=complex)
        b = np.array(frequencies)
        
        for i, op in enumerate(operators):
            A[i, :] = op.flatten()
        
        # Solve least squares
        rho_flat, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        rho = rho_flat.reshape(self.dim, self.dim)
        
        # Make hermitian
        rho = (rho + np.conj(rho.T)) / 2
        
        # Project to valid density matrix (positive semidefinite, trace 1)
        rho = self._project_to_density_matrix(rho)
        
        return rho
    
    def maximum_likelihood_tomography(self, measurement_results, initial_state=None):
        """
        Maximum Likelihood Estimation (MLE) for quantum state tomography
        More robust than linear inversion, guarantees physical state
        """
        if initial_state is None:
            # Start from maximally mixed state
            initial_state = np.eye(self.dim) / self.dim
        
        # Parameterize density matrix using Cholesky decomposition
        # ρ = T T† where T is lower triangular
        def params_to_rho(params):
            """Convert parameter vector to density matrix"""
            # Reconstruct lower triangular matrix T
            T = np.zeros((self.dim, self.dim), dtype=complex)
            idx = 0
            for i in range(self.dim):
                for j in range(i + 1):
                    if i == j:
                        T[i, j] = params[idx]  # Real diagonal
                        idx += 1
                    else:
                        T[i, j] = params[idx] + 1j * params[idx + 1]  # Complex off-diagonal
                        idx += 2
            
            # Density matrix
            rho = T @ np.conj(T.T)
            # Normalize
            rho = rho / np.trace(rho)
            return rho
        
        def rho_to_params(rho):
            """Convert density matrix to parameter vector"""
            # Cholesky decomposition
            T = np.linalg.cholesky(rho)
            params = []
            for i in range(self.dim):
                for j in range(i + 1):
                    if i == j:
                        params.append(np.real(T[i, j]))
                    else:
                        params.append(np.real(T[i, j]))
                        params.append(np.imag(T[i, j]))
            return np.array(params)
        
        # Negative log-likelihood
        def neg_log_likelihood(params):
            rho = params_to_rho(params)
            nll = 0.0
            
            for basis_name, counts in measurement_results.items():
                basis_vectors = self.measurement_bases[basis_name]
                
                for i, basis_vector in enumerate(basis_vectors):
                    projector = np.outer(basis_vector, np.conj(basis_vector))
                    prob = np.real(np.trace(projector @ rho))
                    prob = np.clip(prob, 1e-10, 1.0)  # Avoid log(0)
                    
                    if counts[i] > 0:
                        nll -= counts[i] * np.log(prob)
            
            return nll
        
        # Initial parameters
        initial_params = rho_to_params(initial_state)
        
        # Optimize
        result = minimize(neg_log_likelihood, initial_params, method='BFGS',
                         options={'maxiter': 1000, 'disp': False})
        
        rho_mle = params_to_rho(result.x)
        
        return rho_mle
    
    def _project_to_density_matrix(self, rho):
        """Project matrix to valid density matrix space"""
        # Make hermitian
        rho = (rho + np.conj(rho.T)) / 2
        
        # Eigendecomposition
        eigenvalues, eigenvectors = np.linalg.eigh(rho)
        
        # Set negative eigenvalues to zero
        eigenvalues = np.maximum(eigenvalues, 0)
        
        # Normalize
        if np.sum(eigenvalues) > 0:
            eigenvalues /= np.sum(eigenvalues)
        
        # Reconstruct
        rho = eigenvectors @ np.diag(eigenvalues) @ np.conj(eigenvectors.T)
        
        return rho
    
    def extract_pure_state(self, rho):
        """
        Extract pure state from density matrix
        Returns the eigenvector with largest eigenvalue
        """
        eigenvalues, eigenvectors = np.linalg.eigh(rho)
        
        # Get eigenvector with largest eigenvalue
        max_idx = np.argmax(eigenvalues)
        pure_state = eigenvectors[:, max_idx]
        
        # Normalize
        pure_state /= np.linalg.norm(pure_state)
        
        # Fix global phase (make first non-zero component real and positive)
        for i in range(len(pure_state)):
            if np.abs(pure_state[i]) > 1e-10:
                phase = np.angle(pure_state[i])
                pure_state *= np.exp(-1j * phase)
                break
        
        return pure_state
    
    def estimate_state(self, true_state, method='mle', shots_per_basis=None):
        """
        Estimate quantum state using tomography
        
        Args:
            true_state: True state vector (for simulation)
            method: 'linear' or 'mle'
            shots_per_basis: Number of shots per measurement basis
        
        Returns:
            estimated_state: Estimated state vector
        """
        if shots_per_basis is None:
            # Distribute shots evenly across bases
            num_bases = len(self.measurement_bases)
            shots_per_basis = self.max_shots // num_bases
        
        # Perform measurements in different bases
        measurement_results = {}
        
        for basis_name, basis_vectors in self.measurement_bases.items():
            counts = self.simulate_measurement(true_state, basis_vectors, shots_per_basis)
            measurement_results[basis_name] = counts
        
        # Reconstruct density matrix
        if method == 'linear':
            rho_estimated = self.linear_inversion_tomography(measurement_results)
        elif method == 'mle':
            rho_estimated = self.maximum_likelihood_tomography(measurement_results)
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Extract pure state
        estimated_state = self.extract_pure_state(rho_estimated)
        
        return estimated_state, rho_estimated
    
    def fidelity(self, state1, state2):
        """
        Calculate fidelity between two pure states
        F = |⟨ψ₁|ψ₂⟩|²
        """
        inner_product = np.vdot(state1, state2)
        return np.abs(inner_product) ** 2
    
    def state_fidelity_dm(self, rho1, rho2):
        """
        Calculate fidelity between two density matrices
        F = Tr(√(√ρ₁ ρ₂ √ρ₁))²
        """
        sqrt_rho1 = sqrtm(rho1)
        product = sqrt_rho1 @ rho2 @ sqrt_rho1
        sqrt_product = sqrtm(product)
        return np.real(np.trace(sqrt_product)) ** 2


def read_input_file(filename):
    """
    Read input file containing test states
    Format:
        number_of_tests
        a b c d  // state = a|00⟩ + b|01⟩ + c|10⟩ + d|11⟩
        ...
    """
    states = []
    
    with open(filename, 'r') as f:
        lines = f.readlines()
        
        num_tests = int(lines[0].strip())
        
        for i in range(1, num_tests + 1):
            if i < len(lines):
                parts = lines[i].split('/')[0].strip().split()
                if len(parts) >= 4:
                    # Parse complex numbers
                    coeffs = []
                    for part in parts[:4]:
                        # Handle complex numbers (e.g., "0.5+0.5j")
                        try:
                            coeff = complex(part.replace('i', 'j'))
                        except:
                            coeff = float(part)
                        coeffs.append(coeff)
                    
                    state = np.array(coeffs, dtype=complex)
                    # Normalize
                    state /= np.linalg.norm(state)
                    states.append(state)
    
    return states


def generate_test_states(num_states=20):
    """
    Generate random test states for benchmarking
    """
    states = []
    
    for _ in range(num_states):
        # Random state in C^4
        real_part = np.random.randn(4)
        imag_part = np.random.randn(4)
        state = real_part + 1j * imag_part
        
        # Normalize
        state /= np.linalg.norm(state)
        
        states.append(state)
    
    return states


def benchmark_tomography(states, max_shots=500, method='mle'):
    """
    Benchmark tomography on a set of states
    """
    print(f"\n{'='*70}")
    print(f"QUANTUM STATE TOMOGRAPHY BENCHMARK")
    print(f"Method: {method.upper()}, Max shots: {max_shots}")
    print(f"{'='*70}\n")
    
    tomo = QuantumStateTomography(max_shots=max_shots)
    
    fidelities = []
    execution_times = []
    
    for i, true_state in enumerate(states):
        print(f"Test {i+1}/{len(states)}:")
        print(f"  True state: {true_state}")
        
        start_time = time.time()
        estimated_state, rho_est = tomo.estimate_state(true_state, method=method)
        exec_time = time.time() - start_time
        
        fidelity = tomo.fidelity(true_state, estimated_state)
        
        print(f"  Estimated:  {estimated_state}")
        print(f"  Fidelity:   {fidelity:.6f}")
        print(f"  Time:       {exec_time:.3f}s")
        print()
        
        fidelities.append(fidelity)
        execution_times.append(exec_time)
    
    # Statistics
    mean_fidelity = np.mean(fidelities)
    std_fidelity = np.std(fidelities)
    min_fidelity = np.min(fidelities)
    max_fidelity = np.max(fidelities)
    
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY")
    print(f"{'='*70}")
    print(f"Average Fidelity:    {mean_fidelity:.6f} ± {std_fidelity:.6f}")
    print(f"Minimum Fidelity:    {min_fidelity:.6f}")
    print(f"Maximum Fidelity:    {max_fidelity:.6f}")
    print(f"Average Time:        {np.mean(execution_times):.3f}s")
    print(f"{'='*70}\n")
    
    return fidelities, execution_times


def visualize_results(fidelities_linear, fidelities_mle):
    """Visualize comparison between methods"""
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Histogram
    ax = axes[0]
    ax.hist(fidelities_linear, bins=20, alpha=0.6, label='Linear Inversion', color='blue')
    ax.hist(fidelities_mle, bins=20, alpha=0.6, label='Maximum Likelihood', color='red')
    ax.set_xlabel('Fidelity', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Fidelity Distribution', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Plot 2: Scatter comparison
    ax = axes[1]
    ax.scatter(fidelities_linear, fidelities_mle, alpha=0.6, s=100)
    ax.plot([0, 1], [0, 1], 'k--', label='y=x')
    ax.set_xlabel('Linear Inversion Fidelity', fontsize=12)
    ax.set_ylabel('MLE Fidelity', fontsize=12)
    ax.set_title('Method Comparison', fontsize=13, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.8, 1.0])
    ax.set_ylim([0.8, 1.0])
    
    plt.tight_layout()
    plt.savefig('tomography_results.png', dpi=300, bbox_inches='tight')
    print("Results visualization saved as 'tomography_results.png'")
    
    return fig


def main():
    """Main execution"""
    
    # Try to read from file
    try:
        print("Attempting to read from 'input.txt'...")
        states = read_input_file('input.txt')
        print(f"Successfully loaded {len(states)} states from file.\n")
    except:
        print("Could not read 'input.txt', generating random test states...\n")
        states = generate_test_states(num_states=20)
    
    # Benchmark both methods
    print("\n" + "="*70)
    print("TESTING LINEAR INVERSION METHOD")
    print("="*70)
    fidelities_linear, times_linear = benchmark_tomography(states, max_shots=500, 
                                                           method='linear')
    
    print("\n" + "="*70)
    print("TESTING MAXIMUM LIKELIHOOD METHOD")
    print("="*70)
    fidelities_mle, times_mle = benchmark_tomography(states, max_shots=500, 
                                                     method='mle')
    
    # Visualize comparison
    if len(fidelities_linear) > 0 and len(fidelities_mle) > 0:
        visualize_results(fidelities_linear, fidelities_mle)
    
    # Final comparison
    print("\n" + "="*70)
    print("FINAL COMPARISON")
    print("="*70)
    print(f"Linear Inversion - Average Fidelity: {np.mean(fidelities_linear):.6f}")
    print(f"Maximum Likelihood - Average Fidelity: {np.mean(fidelities_mle):.6f}")
    print(f"\nMLE Improvement: {(np.mean(fidelities_mle) - np.mean(fidelities_linear))*100:.2f}%")
    print("="*70)
    
    plt.show()


if __name__ == "__main__":
    main()