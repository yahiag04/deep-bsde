import numpy as np
import matplotlib.pyplot as plt


rng = np.random.default_rng(42)

T = 1.0
N = 100
M = 1000

dt = T/N
times = np.linspace(0.0,T,N+1)

W = np.zeros((M,N+1))

for n in range(N):

    G = rng.normal(size = M)

    dW = np.sqrt(dt) * G

    W[:, n+1] = W[:, n] + dW

final_positions = W[:, -1]

print("Media finale:", final_positions.mean())
print("Varianza finale:", final_positions.var(ddof=1))

for m in range(5):
    plt.plot(times, W[m,:], label=f"Traiettoria {m + 1}")

plt.xlabel("Tempo")
plt.ylabel("Posizione W")
plt.legend()
plt.show()
