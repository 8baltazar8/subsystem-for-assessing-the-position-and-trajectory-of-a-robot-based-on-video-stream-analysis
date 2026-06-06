import numpy as np
from typing import List


class MetricsEvaluator:
    """
    Evaluates the performance of the VO system.
    Focuses on trajectory accuracy metrics.
    """

    @staticmethod
    def compute_ate(estimated: List[np.ndarray], ground_truth: List[np.ndarray]) -> float:
        """
        Computes the Absolute Trajectory Error (ATE).
        Root Mean Square Error (RMSE) of the Euclidean distance between estimated and GT positions.
        """
        if not estimated or not ground_truth or len(estimated) != len(ground_truth):
            return -1.0
        
        est_arr = np.array(estimated)
        gt_arr = np.array(ground_truth)
        
        # Alignment (optional for monocular if scale is recovered perfectly, 
        # but often Umeyama alignment is used for ATE). 
        # Here we assume scale is already recovered from GT.
        
        errors = np.linalg.norm(est_arr - gt_arr, axis=1)
        rmse = np.sqrt(np.mean(errors**2))
        
        return float(rmse)

    @staticmethod
    def compute_relative_error(estimated: List[np.ndarray], ground_truth: List[np.ndarray]) -> float:
        """Computes the mean relative translation error."""
        if len(estimated) < 2:
            return 0.0
            
        rel_est = np.diff(np.array(estimated), axis=0)
        rel_gt = np.diff(np.array(ground_truth), axis=0)
        
        errors = np.linalg.norm(rel_est - rel_gt, axis=1)
        return float(np.mean(errors))
