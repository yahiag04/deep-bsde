import numpy as np
import torch

from deep_bsde.nets import SubNetwork

rng = np.random.default_rng(42)

T = 1.0       # tempo finale
N = 20        # numero di passi temporali
M = 1000      # numero di traiettorie
d = 100       # coordinate per traiettoria

dt = T / N
times = np.linspace(0.0, T, N + 1)


def mu(t, x):
    return 0.0


def sigma(t, x):
    return np.sqrt(2.0)


def f(t, x, u, z):
    return 0.0


x0 = np.zeros(d)
X = np.zeros((M, N + 1, d))
X[:, 0, :] = x0

u0 = 5.0
u = np.full(M, u0)

net = SubNetwork(input_size=d, hidden_size=d + 10, output_size=d)

for n in range(N):
    G = rng.normal(size=(M, d))
    dW = np.sqrt(dt) * G

    x = X[:, n, :]
    X[:, n + 1, :] = x + mu(times[n], x) * dt + sigma(times[n], x) * dW

    x_torch = torch.as_tensor(x, dtype=torch.float32)
    with torch.no_grad():
        sigma_grad_u = net(x_torch).numpy()

    f_attuale = f(times[n], x, u, sigma_grad_u)
    u = u - f_attuale * dt + np.sum(sigma_grad_u * dW, axis=1)


final_positions = X[:, -1, :]
print("Forma di X:", X.shape)
print("Prime 5 medie per coordinata:", final_positions.mean(axis=0)[:5])
print("Prime 5 varianze per coordinata:", final_positions.var(axis=0, ddof=1)[:5])
print("Shape sigma_grad_u:", sigma_grad_u.shape)
