# test/solver/chm/test_feasibility_rules.py
"""Tests for FeasibilityRules (Deb's feasibility rules)."""
from cilpy.problem import Evaluation
from cilpy.solver.chm.feasibility_rules import FeasibilityRules, total_violation


def _e(fitness, g=None, h=None):
    return Evaluation(fitness=fitness, constraints_inequality=g, constraints_equality=h)


def test_total_violation():
    assert total_violation(_e(0.0, g=[-1.0, 0.0])) == 0.0
    assert total_violation(_e(0.0, g=[0.5, -1.0, 0.25])) == 0.75
    assert total_violation(_e(0.0, h=[1e-7, -0.5])) == 0.5
    assert total_violation(_e(0.0)) == 0.0


def test_feasible_beats_infeasible():
    rules = FeasibilityRules()
    feasible = _e(10.0, g=[-1.0])
    infeasible = _e(0.0, g=[0.1])
    assert rules.is_better(feasible, infeasible)
    assert not rules.is_better(infeasible, feasible)


def test_two_feasible_compare_fitness():
    rules = FeasibilityRules()
    assert rules.is_better(_e(1.0, g=[-1.0]), _e(2.0, g=[-0.1]))
    assert not rules.is_better(_e(2.0, g=[-1.0]), _e(1.0, g=[-0.1]))
    assert not rules.is_better(_e(1.0, g=[-1.0]), _e(1.0, g=[-0.1]))


def test_two_infeasible_compare_violation():
    rules = FeasibilityRules()
    assert rules.is_better(_e(5.0, g=[0.1]), _e(0.0, g=[0.2]))
    assert not rules.is_better(_e(0.0, g=[0.2]), _e(5.0, g=[0.1]))


def test_unconstrained_compares_fitness():
    rules = FeasibilityRules()
    assert rules.is_better(_e(1.0), _e(2.0))
