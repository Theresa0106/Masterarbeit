import numpy as np
from   scipy.special import logsumexp
from   scipy.stats import multivariate_normal as mvn
from   scipy.optimize import minimize
import Simulation_Linkage as sim
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from mpl_toolkits.mplot3d import Axes3D
from scipy.interpolate import griddata
import math
import Baum_Welch_LM_diploid as bw
import time
import Grid_Search_Linkage as gsl


"""Code from https://gregorygundersen.com/blog/2020/11/28/hmms/#a1-expected-complete-log-likelihood
   adapted to the linkage model"""

np.seterr(divide='ignore')  # allow log(0)

def Q(X, log_q, r, d_values, p, gamma, log_xi):
    """Function that is maximized in (r, q) in the M-step (Equation (17)) """
    N = len(X)
    K = p.shape[1]

    log_emm_prob = bw.compute_log_emm_prob(X, p)  # weglassen weil konstant?
    trans_prob_log = bw.compute_trans_prob_log(log_q, r, d_values)

    xi = np.exp(log_xi)

    tmp = 0.0
    """for k in range(K):
        # initial state distributions
        tmp += gamma[0, k]*log_q[k]
        for l in range(N):
            # emission probabilities
            tmp += gamma[l, k]*log_emm_prob[l, k]
            for j in range(K):
                if l < N-1:
                    # transition probabilities
                    tmp += xi[l, k, j] * trans_prob_log[l][k, j]"""
    # 1) Initialverteilung
    tmp += np.dot(gamma[0], log_q)

    # 2) Emissionen
    tmp += np.sum(gamma * log_emm_prob)

    # 3) Transitionen
    tmp += np.sum(xi[:-1] * trans_prob_log[:-1])

    return tmp


def baum_welch(X, K, n_iters, p, d_values, delta_q=0.005, delta_r=0.005):
    """EM for hidden Markov models, i.e. the Baum–Welch algorithm. Numerical
    instability handled by working in log space.
    """
    N = len(X)

    # Initialize parameters \theta:
    #
    q = np.ones(K) / K
    assert np.isclose(q.sum(), 1)
    log_q = np.log(q)
    assert np.isclose(np.sum(np.exp(log_q)), 1)
    r = 1

    #print("Start parameters: ", "q: ", q, "r: ", r)


    # The n-th row is log(alpha(z_n)).
    # The k-th column is value z_n takes.
    # So (nk)-th cell is alpha(z_n = k).
    log_alpha = np.zeros((N, K))
    log_beta  = np.zeros((N, K))

    for _ in range(n_iters):

        #print("Iteration:" ,_+1)

        assert np.isclose(q.sum(), 1)

        # transition probabilities (list of (K × K)-matrices)
        trans_prob_log = bw.compute_trans_prob_log(log_q, r, d_values)

        # Initialize emission probabilities (size N × K).
        log_emm_prob = bw.compute_log_emm_prob(X, p)


        # E-step (forward-backward algorithm).
        # ------------------------------------

        # Initialization Forward Pass (Equation (34))
        for k in range(K):
            # \alpha(z_1)=p(z_1)p(x_1|z_1)
            log_alpha[0, k] = log_q[k] + log_emm_prob[0, k]

        # Forward Pass (Equation (32))
        for l in range(1, N):
            for k in range(K):
                tmp = np.empty(K)
                for j in range(K):
                    tmp[j] = log_alpha[l-1, j] + trans_prob_log[l-1][j, k]
                # \alpha(z_n)=p(x_n|z_n) \sum_z_{n-1} p(z_n|z_{n-1}) \alpha(z_{n-1})
                log_alpha[l, k] = logsumexp(tmp) + log_emm_prob[l, k]

        # Initialization Backward Pass
        log_beta[N-1] = 0  # log(1)

        # Backward Pass (Equation (33))
        for l in reversed(range(N-1)):
            for k in range(K):
                tmp = np.empty(K)
                for j in range(K):
                    tmp[j] = (log_beta[l+1, j]
                              + log_emm_prob[l+1, j]
                              + trans_prob_log[l][k, j])
                log_beta[l, k] = logsumexp(tmp)

        # Compute first posterior moment, \gamma (size N × K).
        #
        # Equation (29)
        log_gamma = log_alpha + log_beta
        log_evidence = logsumexp(log_alpha[N-1]) # log(p(X))
        gamma = np.exp(log_gamma - log_evidence)
        assert np.allclose(np.sum(gamma, axis=1), 1)

        # Compute second posterior moment, \xi (size N × K × K).
        # For the n-th sample, the (K × K) matrix A is defined such that
        # A_{kj} = E[z_{n} = k, z_{n+1} = j].
        #
        # Equation (30)
        log_xi = np.empty((N - 1, K, K))
        for l in range(N - 1):
            for k in range(K):
                for j in range(K):
                    log_xi[l, k, j] = (
                            log_alpha[l, k]
                            + log_emm_prob[l+1, j]
                            + trans_prob_log[l][k, j]
                            + log_beta[l + 1, j]
                            - log_evidence
                    )
        #print("xi sum:", np.sum(np.exp(log_xi[0])))


        # M-step.
        # ------------------------------------

        # Maximization: minimize -Q with scipy.optimize.minimize
        #
        # function to minimize
        def opt(theta):
            q_opt = theta[:K]
            r_opt = theta[K]
            q_opt_log = np.log(q_opt)
            val = -Q(X, q_opt_log, r_opt, d_values, p, gamma, log_xi)
            #print("Q-value:", val, "with q:", q_opt, "r:", r_opt)
            return val

        theta0 = np.append(q, r)
        cons = {'type': 'eq', 'fun': lambda theta: np.sum(theta[:K]) - 1} # q_1,...,q_K must sum up to 1
        bounds = [(0, 1)] * K  # q_k must be between 0 and 1
        bounds.append((0, np.inf))  # r must be positive

        # keep the old parameters to see how much the parameters changed after minimization
        q_old = q
        r_old = r

        #start = time.time()  # Startzeit erfassen

        theta = minimize(opt,theta0, method='SLSQP', bounds=bounds, constraints=[cons])

        #end = time.time()  # Endzeit erfassen
        #print(f"Ausführungszeit: {end - start} Sekunden")

        q = theta.x[:K]
        log_q = np.log(q)
        r = theta.x[K]

        #print("Current parameters: ", "q: ", q, "r: ", r)

        if abs(r_old-r) < delta_r and np.max(np.abs(q_old-q)) < delta_q:
            break

    #val = Q(X, log_q, r, d_values, p, gamma, log_xi)
    print("---------------------")
    print("Parameters: ", "q: ", q, ", r: ", r)
    #print("LogLikelihood: ", val)
    return q, r


def simulation():
    # Simulate the data
    M = 100 # Number of rows
    K = 3  # Number of states
    # Create the true allele frequencies
    p = sim.create_random_matrix(M, K).T
    #print(p)
    # Parameters
    q = np.array([0.4, 0.1, 0.5])  # Initial probabilities for the first K-1 states
    r = 0.5  # Parameter influencing transition probabilities
    #d_values = [(i+1) / (M - 1) for i in range(M - 1)]  # Test
    d_values = [0.1]*M  # Example time-dependent values for d_t
    X = sim.simulate_markov_chain(K, q, r, M, d_values, p)
    return X, K, p, d_values, q, r, M


if __name__ == "__main__":
    X, K, p, d_values, q_true, r_true, M = simulation()
    print("True parameters: ", "q: ", q_true, ", r: ", r_true)
    #X = np.array(X).T

    # define when the iterations should stop
    delta_q, delta_r = 0.005, 0.005  # the optimization stops, if the change of parameters after maximization is smaller than delta

    start = time.time()
    q, r = baum_welch(X, K, 50, p, d_values[1:], delta_q, delta_r)
    end = time.time()
    print("Dauer:", end-start)
    #print("K=", K, "Parameters: ", "q: ", q, ", r: ", r)

    # Test
    def opt_2(theta):
        q_opt = theta[:K]
        r_opt = theta[K]
        return -gsl.forward_log_likelihood(X, q_opt, p, d_values, r_opt)


    theta0 = np.append(np.ones(K) / K, 1)
    cons = {'type': 'eq', 'fun': lambda theta: np.sum(theta[:K]) - 1}  # q_1,...,q_K must sum up to 1
    bounds = [(0, 1)] * K  # q_k must be between 0 and 1
    bounds.append((0, np.inf))  # r must be positive

    start = time.time()
    theta = minimize(opt_2, theta0, method='SLSQP', bounds=bounds, constraints=[cons])
    end = time.time()
    print("Dauer:", end-start)
    q_num = theta.x[:K]
    r_num = theta.x[K]

    print("Numerical opt. parameters: ", "q: ", q_num, "r: ", r_num)


