# cilpy/solver/chm/feasibility_rules.py
from cilpy.problem import Evaluation
from cilpy.solver.chm import ConstraintHandler


def total_violation(evaluation: Evaluation, tolerance: float = 1e-6) -> float:
    """Sum of positive inequality values and of absolute equality values
    larger than `tolerance`. Zero if and only if the evaluation is feasible."""
    violation = 0.0
    for g in evaluation.constraints_inequality or []:
        if g > 0:
            violation += g
    for h in evaluation.constraints_equality or []:
        if abs(h) > tolerance:
            violation += abs(h)
    return violation


class FeasibilityRules(ConstraintHandler[float]):
    """Deb's feasibility rules (Deb, 2000).

    - A feasible solution is better than an infeasible one.
    - Of two feasible solutions, the one with the lower fitness is better.
    - Of two infeasible solutions, the one with the lower total violation is
      better.
    """

    def __init__(self, tolerance: float = 1e-6):
        """
        Args:
            tolerance: Equality constraints with |h| <= tolerance count as
                satisfied. Defaults to 1e-6.
        """
        self.tolerance = tolerance

    def is_better(self, eval_a: Evaluation[float], eval_b: Evaluation[float]) -> bool:
        va = total_violation(eval_a, self.tolerance)
        vb = total_violation(eval_b, self.tolerance)
        if va == 0.0 and vb == 0.0:
            return eval_a.fitness < eval_b.fitness
        return va < vb
