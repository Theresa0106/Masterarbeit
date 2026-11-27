from os import P_WAIT

import Simulation_Linkage as sim
import Baum_Welch_LM_haploid as bwh
from itertools import product
import numpy as np
import matplotlib.pyplot as plt
import Grid_Search_Linkage as gsl
from scipy.optimize import minimize
import Simulation_MSPrime as sim_msprime



def simulate_msprime(K_true, M):
    # --- Island model parameters ---
    K = K_true
    Ne = 1000#5_000
    m = 0.01  # 1e-4
    n_diploids_per_island = 100

    N = n_diploids_per_island * K * 2

    MAX_DISTANCE = 0.1  # maximum distance between markers (in centi Morgan)
    MIN_DISTANCE = 1e-5  # minimum distance between markers (in centi Morgan)

    # You may need to increase sequence_length / mutation_rate if you get < 1000 SNPs.
    C = 1
    sequence_length = 6e8  # 1.2e8
    recombination_rate = 1e-8
    mutation_rate = 1e-8

    # ============================================================
    # Rekombinationskarte (heterogene Rekombination)
    # ============================================================

    """positions = []
    for i in range(0, int(sequence_length), int(sequence_length/10)):
        positions.append(int(i))
    positions.append(sequence_length)

    rates = 2*[
        1e-9,      # niedrige Rekombination
        5e-8,      # Hotspot
        1e-9,
        7e-8,
        5e-10
    ]

    recomb_map = msprime.RateMap(
        position=positions,
        rate=rates
    )
    """

    ############# Simulation with MSPrime #############

    chroms, ancestry_model = Simulate_msprime.simulate_island_model(
        K=K_true,
        n_diploids_per_island=n_diploids_per_island,
        C=C,
        Ne=Ne,
        m=m,
        sequence_length=sequence_length,
        recombination_rate=recombination_rate,
        # recombination_rate=recomb_map,  # heterogene anstatt konstante Rekombination
        mutation_rate=mutation_rate,
        dtwf_generations=200,  # Dtwf Modell statt Hudson
        random_seed=42
        # num_replicates=5
    )

    chrom_list = [chroms] if isinstance(chroms, tskit.TreeSequence) else list(chroms)

    gens, p, d_values = Simulate_msprime.calculate_frequencies_and_distances(
        chrom_list,
        M=M,
        N=N,
        recombination_rate=recombination_rate,
        MIN_DISTANCE=MIN_DISTANCE,
        MAX_DISTANCE=MAX_DISTANCE)

    if len(d_values) < M:
        print(len(d_values))
        raise RuntimeError("Increase sequence length to get enough marker.")

    p = np.array(p, dtype=float)
    d_values = np.array(d_values, dtype=float)
    print(d_values)

    ######### sample one Individual randomly #########
    j = np.random.choice(np.arange(0, gens.shape[1]))#, 2))
    #X = [gens[:n, j], gens[:n, j + 1]]
    X = gens[:M, j]

    return X, p, d_values


def MLE(X, K, p, d_values, theta0=None):
    """Compute the MLEs for q and r with numerical optimization of the Likelihood"""

    if theta0 is None:
        theta0 = np.append(np.ones(K) / K, 1)
    elif theta0[K]>10 or theta0[K]<0.001:
        theta0[K] = 1

    def opt(theta):
        q_opt = theta[:K]
        r_opt = theta[K]
        return -gsl.forward_log_likelihood(X, q_opt, p, d_values, r_opt)

    #theta0 = np.append(np.ones(K) / K, 1)
    cons = {'type': 'eq', 'fun': lambda theta: np.sum(theta[:K]) - 1}  # q_1,...,q_K must sum up to 1
    bounds = [(0, 1)] * K  # q_k must be between 0 and 1
    bounds.append((0, np.inf))  # r must be positive

    theta = minimize(opt, theta0, method='SLSQP', bounds=bounds, constraints=[cons])

    return theta.x[:K], theta.x[K], -theta.fun


def MLE_diploid(X, K, p, d_values, theta0=None):
    """Compute the MLEs for q and r with numerical optimization of the Likelihood"""

    if theta0 is None:
        theta0 = np.append(np.ones(K) / K, 1)
    elif theta0[K]>10 or theta0[K]<0.001:
        theta0[K] = 1

    def opt(theta):
        q_opt = theta[:K]
        r_opt = theta[K]
        return (-gsl.forward_log_likelihood(X[0], q_opt, p, d_values, r_opt)
                -gsl.forward_log_likelihood(X[1], q_opt, p, d_values, r_opt))

    #theta0 = np.append(np.ones(K) / K, 1)
    cons = {'type': 'eq', 'fun': lambda theta: np.sum(theta[:K]) - 1}  # q_1,...,q_K must sum up to 1
    bounds = [(0, 1)] * K  # q_k must be between 0 and 1
    bounds.append((0, np.inf))  # r must be positive

    theta = minimize(opt, theta0, method='SLSQP', bounds=bounds, constraints=[cons])

    q_num = theta.x[:K]
    r_num = theta.x[K]
    return q_num, r_num


def simulation(M, K, p, q, r, d_values):
    # Simulate the data
    #M = 1000 # Number of rows
    #K = 3  # Number of states

    #d_values = [(i+1) / M for i in range(M)]  # Test
    #d_values = [0.1]*M # Example time-dependent values for d_t
    X = sim.simulate_markov_chain(K, q, r, M, d_values, p)
    return X#, K, p, d_values, q, r, M


def partitions_k(elements, k):
    """Von Chatgpt: berechnet alle möglichen Partitionen von elements in k nicht-leere Teile"""
    elements = list(elements)

    if k == 1:
        yield [elements.copy()]
        return
    if len(elements) == k:
        yield [[e] for e in elements]
        return

    first = elements[0]

    # Fall 1: neues Teilset
    for rest in partitions_k(elements[1:], k - 1):
        yield [[first]] + rest

    # Fall 2: zu bestehendem Teilset hinzufügen
    for rest in partitions_k(elements[1:], k):
        for i in range(len(rest)):
            new_part = [subset.copy() for subset in rest]
            new_part[i].append(first)
            yield new_part


"""def partitions_with_empty(elements, k):
    """"""Von Chatgpt: berechnet alle möglichen Partitionen von elements in k (möglicherweise leere) Teile""""""
    elements = list(elements)
    n = len(elements)

    # jede Zuordnung: jedes Element bekommt eine Gruppe 0..k-1
    for assignment in product(range(k), repeat=n):
        groups = [[] for _ in range(k)]

        for elem, g in zip(elements, assignment):
            groups[g].append(elem)

        yield groups"""


def calculate_p(partition, p_full):
    cols = []
    for group in partition:
        if group==[]:
            cols.append(np.zeros((p_full.shape[0], 1)))
        else:
            cols.append(p_full[:, group].sum(axis=1) / len(group))
    return np.column_stack(cols)


def compute_p_max(X, p, K, K_max, d_values):
    # define when the iterations should stop
    #delta_q, delta_r = 0.005, 0.005  # the optimization stops, if the change of parameters after maximization is smaller than delta

    p_partitions = partitions_k(range(K_max), K)
    #p_partitions = partitions_with_empty(range(K_max), K)

    l_max = -np.inf
    q_max, r_max = 0, 0
    p_max = 0
    # maximize over all possible frequencies
    ind_p = None
    for cols in p_partitions:
        p_sub = calculate_p(cols, p)
        #print(p_sub)
        # print(cols, p_sub)
        q, r, log_likelihood = MLE(X, K, p_sub, d_values)
        #log_likelihood = gsl.forward_log_likelihood(X, q, p_sub, d_values, r)
        if log_likelihood > l_max:
            l_max = log_likelihood
            ind_p = cols
            p_max = p_sub
            q_max, r_max = q, r
    #print(ind_p)
    #print(q_max, r_max)
    #print("K=", K, "Log-Likelihood: ", l_max, "Populations: ", ind_p)
    return q_max, r_max, p_max, l_max


"""def compute_p_max_ohne_qr(X, p, K, K_max, d_values, q, r):
    # define when the iterations should stop
    #delta_q, delta_r = 0.005, 0.005  # the optimization stops, if the change of parameters after maximization is smaller than delta

    p_partitions = partitions_k(range(K_max), K)

    l_max = -np.inf
    p_max = 0
    # maximize over all possible frequencies
    for cols in p_partitions:
        p_sub = calculate_p(cols, p)
        # print(cols, p_sub)
        log_likelihood = gsl.forward_log_likelihood(X, q, p_sub, d_values, r)
        if log_likelihood > l_max:
            l_max = log_likelihood
            #ind_p = cols
            p_max = p_sub
            #q_max, r_max = q, r
    #print("K=", K, "Log-Likelihood: ", l_max, "Populations: ", ind_p)
    return p_max #ind_p, l_max, p_max"""


def pen_approx(N, K):
    """Approximation of the strongly consistent Penalizing Function"""
    pen = (K+1)*(K/4 + 2)*np.log(N)
    return pen


def C_KM(M, K, K_max, d_values_curr, p_curr):
    sum = 0
    X = np.array(list(product([0, 1], repeat=M)))
    for x in X:
        q_max, r_max, p_max, l_max = compute_p_max(x, p_curr, K, K_max, d_values_curr)
        sum += np.exp(l_max)
    return sum


def pen(M, K, K_max, d_values_curr, p_curr):
    sum = 0
    for k in range(1, K+1):
        sum += np.log(C_KM(M, k, K_max, d_values_curr, p_curr)) + 2*np.log(M)
    return sum


def plot_results(res, K_true):
    for K in res.keys():
        list_n = sorted(res[K].keys())
        x = list_n
        y = [res[K][n] for n in list_n]
        plt.plot(x, y, marker='.', label=f"K={K}")#label=f'LRT: K={K_true}/K={K}')

    #plt.axvline(x=K_true, linestyle='--', label='K_true')

    plt.xlabel("M")
    plt.ylabel("Penalized Likelihood (M, K)")
    plt.legend()

    plt.show()


def plot_estimator(res, K_true):
    arrays = []
    for K in res.keys():
        x = sorted(res[K].keys())
        y = [res[K][n] for n in x]
        arrays += [y]
        #plt.plot(x, y, marker='.', label=f"K={K}")#label=f'LRT: K={K_true}/K={K}')

    max_K = np.argmax(np.array(arrays), axis=0) + 2
    #print(max_K)
    plt.plot(x, max_K, marker='.')  # label=f'LRT: K={K_true}/K={K}')
    plt.axhline(y=K_true, linestyle='--', label='K_true', color="red")

    plt.xlabel("M")
    plt.ylabel("PenMLE(M)")
    plt.legend()

    plt.show()


if __name__ == "__main__":

    M_max = 20 #5000
    K_max = 5
    K_true = 3

    d_values = np.array([0.1] * M_max)

    p = sim.create_random_matrix(M_max, K_max).T
    #rng = np.random.default_rng()

    # True frequencies
    part = [[0], [1, 2], [3, 4]]
    p_true = calculate_p(part, p)

    # True parameters
    r_true = 0.5 #np.random.exponential(scale=2, size=1)[0]  # r~Exp(1/2)
    q_true = np.array([0.4, 0.1, 0.5])  #rng.dirichlet(alpha=np.ones(K_true))
    print("True parameters: ", "q=", q_true, "r=", r_true)

    # simulate the data with the true parameters
    X = simulation(M_max, K_true, p_true, q_true, r_true, d_values)

    # choose all parameters random

    # calculate the allele frequencies for the other Ks
    results = {K: {} for K in range(2, K_max+1)}

    for M in range(10, M_max, int(M_max/4)):#int(M_max/40)):
        print(f"M: {M}")

        X_curr = X[:M]
        d_values_curr = d_values[:M]
        p_curr = p[:M]
        print(p_curr)

        #q_M, r_M = MLE(X_curr, K_true, p_true[:M], d_values_curr)#, theta0)  # MLE für K^*
        #loglik_K_true = gsl.forward_log_likelihood(X_curr, q_M, p_true[:M], d_values_curr, r_M)
        #print(f"Estimated parameters: q={q_M}, r={r_M}")

        # ohne MLE
        #loglik_K_true = gsl.forward_log_likelihood(X_curr, q_true, p_true[:M], d_values_curr, r_true)

        for K in range(2, K_max+1):
            print(K)
            q_max, r_max, p_max, l_max = compute_p_max(X_curr, p_curr, K, K_max, d_values_curr)
            results[K][M] = 1/M*(l_max - pen(M, K, K_max, d_values_curr, p_curr))

    #print(results)
    plot_results(results, K_true)
    plot_estimator(results, K_true)
