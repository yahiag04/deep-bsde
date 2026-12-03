import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(42)

T = None  # TODO: orizzonte temporale dell'esempio del paper
N = None  # TODO: numero di passi temporali dell'esempio del paper
M = 1000

dt = T/N

times = np.linspace(0.0,T,N+1)

# Definition of general coefficients mu(t, x) and sigma(t, x)
def mu(t,x):
    raise NotImplementedError  # TODO: drift dell'esempio del paper

def sigma(t,x):
    raise NotImplementedError  # TODO: diffusione dell'esempio del paper


x0 = None  # TODO: punto iniziale X_0 dell'esempio del paper
X = np.zeros((M,N+1))
X[:,0] = x0

for n in range(N):

    G = rng.normal(size=M)
    dW = np.sqrt(dt) * G

    X[:, n+1] = X[:, n] + mu(times[n], X[:,n]) * dt + sigma(times[n], X[:,n])*dW

final_positions = X[:,-1]

print("Media simulata:", final_positions.mean())
print("Varianza simulata:", final_positions.var(ddof=1))


