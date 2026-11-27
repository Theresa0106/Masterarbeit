from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Generator, List, Optional, Sequence, Union, Tuple
import itertools
import math

import numpy as np
import msprime
import tskit


# This code simulates a island model with msprime
# Then, it chooses M markers based on Fst and calculates the allele frequencies of 
# them per population and the genetic distances between them in cM.
#%%


# ---------------------------
# 1) Island model: simulate C chromosomes
# ---------------------------

ChromosomeSet = List[tskit.TreeSequence]
TreeSeqOrIter = Union[
    tskit.TreeSequence,                       # C==1, num_replicates is None
    ChromosomeSet,                              # C>1,  num_replicates is None
    Generator[ChromosomeSet, None, None],       # num_replicates provided
]


def simulate_island_model(
    K: int,
    n_diploids_per_island: int,
    *,
    C: int = 1,
    Ne: float = 10_000,
    m: float = 1e-3,                            # pairwise migration rate
    sequence_length: float = 1e6,
    recombination_rate: float = 1e-8,
    mutation_rate: float = 1e-8,
    dtwf_generations: Optional[int] = None,
    num_replicates: Optional[int] = None,
    random_seed: Optional[int] = 42
) -> TreeSeqOrIter:
    """
    Simulate a symmetric K-deme island model and return C independent chromosomes.
    Diploid sampling is used via ploidy=2.
    """
    if K < 1:
        raise ValueError("K must be >= 1.")
    if n_diploids_per_island < 0:
        raise ValueError("n_diploids_per_island must be >= 0.")
    if C < 1:
        raise ValueError("C must be >= 1.")
    if Ne <= 0:
        raise ValueError("Ne must be > 0.")
    if m < 0:
        raise ValueError("m must be >= 0.")
    if sequence_length <= 0:
        raise ValueError("sequence_length must be > 0.")
    ############if recombination_rate < 0:
    ###########    raise ValueError("recombination_rate must be >= 0.")
    if mutation_rate < 0:
        raise ValueError("mutation_rate must be >= 0.")
    if dtwf_generations is not None and dtwf_generations < 0:
        raise ValueError("dtwf_generations must be >= 0 if provided.")
    if num_replicates is not None and num_replicates < 1:
        raise ValueError("num_replicates must be >= 1 if provided.")


    demography = msprime.Demography.island_model([Ne] * K, migration_rate=m)
    samples: Dict[int, int] = {pop_id: n_diploids_per_island for pop_id in range(K)}

    if dtwf_generations is None:
        ancestry_model = "hudson"
    else:
        ancestry_model = [
            msprime.DiscreteTimeWrightFisher(duration=dtwf_generations),
            msprime.StandardCoalescent(),
        ]

    total = C if num_replicates is None else num_replicates * C

    ts_iter = msprime.sim_ancestry(
        samples=samples,
        demography=demography,
        ploidy=2,
        sequence_length=sequence_length,
        recombination_rate=recombination_rate,
        model=ancestry_model,
        num_replicates=total,
        random_seed=random_seed,
    )

    base_mut_seed = None if random_seed is None else random_seed + 1

    def mutate_stream() -> Generator[tskit.TreeSequence, None, None]:
        for i, ts in enumerate(ts_iter):
            mut_seed = None if base_mut_seed is None else base_mut_seed + i
            yield msprime.sim_mutations(ts, rate=mutation_rate, random_seed=mut_seed)

    muts = mutate_stream()

    if num_replicates is None:
        chroms = list(itertools.islice(muts, C))
        if C == 1:
            return chroms[0], ancestry_model
        else:
            return chroms, ancestry_model

    def _generator() -> Generator[ChromosomeSet, None, None]:
        for _ in range(num_replicates):
            yield list(itertools.islice(muts, C))

    return _generator(), ancestry_model



# ---------------------------
# 2) Select top M markers and compute inter-marker distances
# ---------------------------

TreeSeqOrSeq = Union[tskit.TreeSequence, Sequence[tskit.TreeSequence]]


@dataclass(frozen=True)
class SNPRecord:
    chrom: int
    pos_bp: float
    ref: str
    alt: str
    # Distance to the previous selected marker *on the same chromosome*
    delta_bp: Optional[float]
    delta_cM: Optional[float]
    alt_freq_by_pop: Dict[int, float]
    score_af_range: float                       # max(AF) - min(AF)


def calculate_frequencies_and_distances(chrom_list: TreeSeqOrSeq,
                                        M: int, N: int,
                                        recombination_rate: float,
                                        #recomb_map,
                                        MIN_DISTANCE: float = 0.01,
                                        MAX_DISTANCE: float = 0.1,
                                        K_ref=3):
    p = []  # sim.create_random_matrix(M, K_true).T
    d_values = []  # [0.1]*M*C
    gens = np.zeros((M, N), dtype=int)

    pos_prev_bp = 0  # delta_cM[0] gets ignored

    for chrom_idx, ts in enumerate(chrom_list):

        samples = ts.samples()
        node_pops = ts.tables.nodes.population[samples]  # aligns with var.genotypes
        pop_ids = sorted({int(p) for p in node_pops})

        pop_masks = {pid: (node_pops == pid) for pid in pop_ids}
        pop_denoms = {pid: int(mask.sum()) for pid, mask in pop_masks.items()}

        j = 0
        for i, var in enumerate(ts.variants()):
            #print(i)

            pos_bp = float(var.site.position)
            delta_bp = pos_bp - pos_prev_bp
            delta_cM = 100.0 * recombination_rate * delta_bp  # nur für konstante Rate
            """delta_cM = 100 * (
                    recomb_map.get_cumulative_mass(pos_bp)
                    - recomb_map.get_cumulative_mass(pos_prev_bp)
            )"""
            if delta_cM < MIN_DISTANCE or delta_cM > MAX_DISTANCE:
                continue

            # Enforce biallelic sites
            if len(var.alleles) != 2:
                continue

            # SNP-like alleles
            if any(a is None or len(a) != 1 for a in var.alleles):
                continue

            g = var.genotypes

            # Enforce genotype states only in {0,1}
            if np.any(g < 0) or np.any(g > 1):
                continue

            # Enforce polymorphism
            alt_count = int(g.sum())
            n = len(g)
            if alt_count == 0 or alt_count == n:
                continue

            # Compute ALT allele frequency per population
            alt_freq_by_pop = {}
            afs = []
            for pid in pop_ids:
                denom = pop_denoms[pid]
                if denom == 0:
                    af = math.nan
                else:
                    af = float(g[pop_masks[pid]].sum()) / float(denom)
                alt_freq_by_pop[pid] = af
                afs.append(af)

            # Referenzpopulationen: die ersten K_ref (sortierte IDs), sonst alle
            ref_ids = pop_ids if K_ref is None else pop_ids[:K_ref]
            ref_afs = [alt_freq_by_pop[pid] for pid in ref_ids]

            # Marker verwerfen, wenn eine Referenz fixiert ist (0 oder 1)
            if any(math.isnan(af) or af <= 0.05 or af >= 1 - 0.05 for af in ref_afs):
                continue

            d_values.append(delta_cM)  # d_values[int(i/STEP)] = delta_cM
            p.append([alt_freq_by_pop[pid] for pid in pop_ids])  # p.append([alt_freq_by_pop[k] for k in range(K)])

            gens[j] = g

            pos_prev_bp = pos_bp

            j += 1

            if len(d_values) == M:
                print("Last position: ", pos_bp)
                break
    return gens, p, d_values



# ---------------------------
# 3) End-to-end example
# ---------------------------

if __name__ == "__main__":
    # Parameters chosen to increase differentiation:
    # pick a target FST, compute an approximate pairwise migration rate m
    K = 5
    Ne = 5_000
    target_fst = 0.25
    m = 1e-4 #pairwise_m_for_target_fst(target_fst=target_fst, Ne=Ne, K=K)

    # Simulate C chromosomes
    chroms = simulate_island_model(
        K=K,
        n_diploids_per_island=20,
        C=5,
        Ne=Ne,
        m=m,
        sequence_length=1e6,
        recombination_rate=1e-8,
        mutation_rate=1e-8,
        random_seed=123,
    )