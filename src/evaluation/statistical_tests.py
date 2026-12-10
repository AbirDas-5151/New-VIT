import numpy as np
from scipy import stats
import warnings

def calculate_confidence_interval(data, confidence_level=0.95, method='bootstrap', n_resamples=1000):
    """
    Calculates confidence interval for a given metric (e.g., AUC scores from multiple runs/folds).
    Args:
        data (array-like): A list or array of metric scores.
        confidence_level (float): The desired confidence level.
        method (str): 'bootstrap' or 't_distribution'.
                      't_distribution' assumes data is approximately normal.
        n_resamples (int): Number of bootstrap resamples (if method='bootstrap').
    Returns:
        tuple: (lower_bound, upper_bound) of the confidence interval.
               Returns (nan, nan) if calculation is not possible.
    """
    data = np.asarray(data)
    data = data[~np.isnan(data)] # Remove NaNs
    if len(data) < 2: # Not enough data points
        warnings.warn("Not enough data points to calculate confidence interval reliably.")
        return (np.nan, np.nan)

    if method == 'bootstrap':
        if len(data) < 10 and n_resamples > 100: # Reduce resamples for small N to avoid excessive warnings from scipy
             _n_resamples = max(30, len(data)*3) # Heuristic
        else:
            _n_resamples = n_resamples
        try:
            # Using scipy.stats.bootstrap (requires scipy >= 1.7.0)
            # The 'data' here is a sample of already computed metrics (e.g. list of AUCs)
            # So we bootstrap the mean of these metrics.
            res = stats.bootstrap((data,), np.mean, confidence_level=confidence_level,
                                  n_resamples=_n_resamples, method='percentile') # 'basic' or 'BCa' could also be used
            return (res.confidence_interval.low, res.confidence_interval.high)
        except Exception as e:
            warnings.warn(f"Bootstrap CI calculation failed: {e}. Falling back to t-distribution or returning NaN.")
            # Fallback to t-distribution if bootstrap fails and data is somewhat larger
            if len(data) >= 10 : method = 't_distribution' # Switch method if bootstrap fails
            else: return (np.nan, np.nan)


    if method == 't_distribution':
        if len(data) < 2: # Need at least 2 samples for std dev
            return (np.nan, np.nan)
        mean = np.mean(data)
        std_err = stats.sem(data) # Standard error of the mean
        if std_err == 0 : # All values are the same
             return (mean, mean) if not np.isnan(mean) else (np.nan, np.nan)

        degrees_freedom = len(data) - 1
        ci = stats.t.interval(confidence_level, degrees_freedom, loc=mean, scale=std_err)
        return ci
    
    warnings.warn(f"Unknown CI method: {method}")
    return (np.nan, np.nan)


def paired_t_test(scores_model1, scores_model2, alpha=0.05):
    """
    Performs a paired t-test between scores of two models.
    Args:
        scores_model1 (array-like): Metric scores for model 1 (e.g., AUC per fold/run).
        scores_model2 (array-like): Metric scores for model 2 (paired with model 1).
        alpha (float): Significance level.
    Returns:
        dict: {'t_statistic': float, 'p_value': float, 'significant': bool}
    """
    scores_model1 = np.asarray(scores_model1)
    scores_model2 = np.asarray(scores_model2)

    if len(scores_model1) != len(scores_model2):
        raise ValueError("Input score arrays must have the same length for paired t-test.")
    if len(scores_model1) < 2:
        warnings.warn("Paired t-test requires at least 2 paired samples.")
        return {'t_statistic': np.nan, 'p_value': np.nan, 'significant': False, 'message': "Not enough samples."}

    t_stat, p_value = stats.ttest_rel(scores_model1, scores_model2, nan_policy='omit')
    
    is_significant = p_value < alpha
    
    return {
        't_statistic': t_stat,
        'p_value': p_value,
        'significant_at_alpha_0.05': is_significant, # Assuming alpha is 0.05 for this key
        'alpha': alpha
    }

# Example Usage (Conceptual - needs actual scores)
# aucs_model_A = [0.85, 0.88, 0.82, 0.86, 0.84] # AUCs from 5 folds for model A
# aucs_model_B = [0.82, 0.85, 0.80, 0.83, 0.81] # AUCs from 5 folds for model B
# ci_A = calculate_confidence_interval(aucs_model_A)
# print(f"Model A - AUC 95% CI: ({ci_A[0]:.3f}, {ci_A[1]:.3f})")
# t_test_results = paired_t_test(aucs_model_A, aucs_model_B)
# print(f"Paired t-test: p-value={t_test_results['p_value']:.4f}, significant={t_test_results['significant_at_alpha_0.05']}")