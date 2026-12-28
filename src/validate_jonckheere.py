"""Validation script for the custom Jonckheere-Terpstra trend test."""

from typing import List, Tuple
import numpy as np
from scipy.stats import mannwhitneyu, norm

def jonckheere_terpstra_test(groups: List[np.ndarray]) -> Tuple[float, float, float, float]:
    """Perform the Jonckheere-Terpstra test for trend across ordered groups.

    Supports exact tie-handling according to Hollander & Wolfe (1999).

    Parameters
    ----------
    groups:
        List of 1D arrays representing data per group, ordered by expected trend.

    Returns
    -------
    J:
        The JT statistic.
    mean_J:
        Expected value of J under H0.
    var_J:
        Variance of J under H0 (tie-corrected).
    p_value:
        Two-sided asymptotic p-value.
    """
    k = len(groups)
    n = [len(g) for g in groups]
    N = sum(n)
    
    # Calculate JT statistic J
    J = 0.0
    for i in range(k - 1):
        for j in range(i + 1, k):
            # Sum Mann-Whitney U statistics comparing groups[j] and groups[i]
            res = mannwhitneyu(groups[j], groups[i], alternative='greater')
            J += res.statistic
            
    # Expected value under H0
    mean_J = (N**2 - sum(ni**2 for ni in n)) / 4.0
    
    # Pool all data to compute ties
    pooled = np.concatenate(groups)
    unique_vals, counts = np.unique(pooled, return_counts=True)
    ties = counts[counts > 1]
    
    # Term 1: standard variance adjusted for ties
    term1_num = N * (N - 1) * (2 * N + 5) - sum(ni * (ni - 1) * (2 * ni + 5) for ni in n)
    tie_term = sum(t * (t - 1) * (2 * t + 5) for t in ties)
    term1 = (term1_num - tie_term) / 72.0
    
    # Term 2: correction for ties
    term2_n = sum(ni * (ni - 1) * (ni - 2) for ni in n)
    term2_t = sum(t * (t - 1) * (t - 2) for t in ties)
    if N > 2:
        term2 = (term2_n * term2_t) / (36.0 * N * (N - 1) * (N - 2))
    else:
        term2 = 0.0
        
    # Term 3: correction for ties
    term3_n = sum(ni * (ni - 1) for ni in n)
    term3_t = sum(t * (t - 1) for t in ties)
    term3 = (term3_n * term3_t) / (8.0 * N * (N - 1))
    
    var_J = term1 + term2 + term3
    
    if var_J <= 0:
        z = 0.0
    else:
        # Standardize
        z = (J - mean_J) / np.sqrt(var_J)
        
    # Two-sided p-value
    p_val = 2.0 * (1.0 - norm.cdf(abs(z)))
    return J, mean_J, var_J, p_val

def validate_icu_benchmark():
    print("Validating Jonckheere-Terpstra test implementation against ICU patient stay benchmark...")
    # Reference ICU stay data
    g1 = np.array([7.0, 1.0, 2.0, 6.0, 11.0, 8.0])     # Cardiothoracic
    g2 = np.array([4.0, 7.0, 16.0, 11.0, 21.0])        # Medical
    g3 = np.array([20.0, 25.0, 13.0, 9.0, 14.0, 11.0])  # Neurosurgical
    
    J, mean_J, var_J, p_val = jonckheere_terpstra_test([g1, g2, g3])
    
    print(f"  Calculated J:      {J}")
    print(f"  Expected Mean E[J]:{mean_J}")
    print(f"  Variance Var[J]:   {var_J:.4f}")
    print(f"  P-value (two-sided):{p_val:.6f}")
    
    # Assert correct values (matching SPSS / R clinfun / statext)
    assert np.isclose(J, 77.0), f"Expected J=77.0, got {J}"
    assert np.isclose(mean_J, 48.0), f"Expected E[J]=48.0, got {mean_J}"
    assert np.isclose(p_val, 0.010411, atol=1e-5), f"Expected p-value ~0.010411, got {p_val}"
    
    print("\n[SUCCESS] Jonckheere-Terpstra implementation validated and matches standard reference results!")

if __name__ == "__main__":
    validate_icu_benchmark()
