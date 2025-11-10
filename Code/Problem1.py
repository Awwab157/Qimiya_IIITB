import matplotlib.pyplot as plt

steps = 5
position = 0
qubit_state = 0  # 0 means |0⟩, 1 means |1⟩

positions = [position]

for step in range(1, steps + 1):
    # Apply X gate (flip qubit)
    qubit_state = 1 - qubit_state

    # Shift based on qubit state
    if qubit_state == 0:
        position -= 1  # move left
    else:
        position += 1  # move right

    positions.append(position)

# Plot path
plt.figure(figsize=(6, 3))
plt.plot(range(steps + 1), positions, marker='o')
plt.xlabel("Step number")
plt.ylabel("Position (x)")
plt.title("Bob's Quantum Walk with Pauli-X 'coin'")
plt.grid(True)
plt.show()

print("Positions:", positions)
