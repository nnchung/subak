import numpy as np

lattice = 30

def measure_relaxation_time(time_series):
    """Measure tau from autocorrelation decay."""
    x = time_series - np.mean(time_series)
    autocorr = np.correlate(x, x, mode="full")
    autocorr = autocorr[autocorr.size // 2:]
    autocorr = autocorr / autocorr[0]

    # Find 1/e crossing
    tau = np.argmax(autocorr < np.exp(-1))
    return tau


def subak_simulation(L=lattice, q=4, a=1.0, b=3.0, T=0.89, n_steps=25000, burn_in=5000):
    """Balinese subak irrigation model."""
    phases = np.random.randint(0, q, size=(L, L))
    order_parameter = []

    for step in range(n_steps):
        for _ in range(L * L):
            i, j = np.random.randint(0, L, 2)
            old_phase = phases[i, j]
            all_phase = np.arange(0, q)
            other_phase = [x for x in all_phase if x != old_phase]
            new_phase = np.random.choice(other_phase, 1)[0]

            # Pest term (local ferromagnetic)
            neighbors = [
                phases[(i + 1) % L, j],
                phases[(i - 1) % L, j],
                phases[i, (j + 1) % L],
                phases[i, (j - 1) % L]
            ]
            local_old = sum(s == old_phase for s in neighbors)
            local_new = sum(s == new_phase for s in neighbors)
            dE_pest = local_new - local_old

            # Water term (global antiferromagnetic)
            counts = np.bincount(phases.flatten(), minlength=q)
            N = L * L
            dE_water = counts[new_phase] / (N - 1.0) - counts[old_phase] / (N - 1.0)

            # Combined energy change
            dE = - a * dE_pest + b * dE_water

            if dE <= 0 or np.random.random() < np.exp(-dE / T):
                phases[i, j] = new_phase

        if step > burn_in:
            s1 = np.mean(phases == 0)
            s2 = np.mean(phases == 1)
            s3 = np.mean(phases == 2)
            s4 = np.mean(phases == 3)
            order_parameter.append((q * np.max([s1, s2, s3, s4]) - 1) / (q - 1.0))
    return np.array(order_parameter)


Nens = 50
print('Subak')
tau = []
for ens in range(Nens):
    print(ens)
    time_series = subak_simulation()
    tau.append(measure_relaxation_time(time_series))

print('Average relaxation time:')
print(np.mean(tau))
print('Standard error:')
print(np.std(tau)/np.sqrt(Nens))