# test/solver/test_mgpso_pull_quantum.py
"""Tests for the MGPSO pull, quantum_share and quantum_radius settings."""
import random

import numpy as np
import pytest

from cilpy.problem import Evaluation
from cilpy.problem.counting import CountingProblem
from cilpy.problem.multi_objective import SCH1, TNK
from cilpy.solver.mgpso import MGPSO, _Archive, _Subswarm

PARAMS = {"swarm_size": 20, "w": 0.72, "c1": 1.49, "c2": 1.49, "c3": 1.49}


def _solver(problem, **kwargs):
    random.seed(3)
    np.random.seed(3)
    return MGPSO(problem=problem, name="t", **PARAMS, **kwargs)


def _run(solver, steps):
    for _ in range(steps):
        solver.step()
    return solver


@pytest.mark.parametrize("key, value", [
    ("pull", -0.1), ("quantum_share", -0.1), ("quantum_share", 1.1),
    ("quantum_radius", -1.0),
])
def test_invalid_values_raise(key, value):
    with pytest.raises(ValueError):
        MGPSO(problem=SCH1(), name="t", **PARAMS, **{key: value})


def test_explicit_zero_matches_defaults():
    a = _run(_solver(TNK()), 30).get_result()
    b = _run(_solver(TNK(), pull=0.0, quantum_share=0.0), 30).get_result()
    assert [x for x, _ in a] == [x for x, _ in b]


def test_scalar_eval_with_pull():
    lower, upper = np.zeros(2), np.ones(2)
    evaluation = Evaluation(fitness=[1.0, 2.0, 4.0], constraints_inequality=[0.5])
    plain = _Subswarm(3, lower, upper, objective_idx=1)
    pulled = _Subswarm(3, lower, upper, objective_idx=1, pull=0.1)
    assert plain._scalar_eval(evaluation).fitness == 2.0
    assert pulled._scalar_eval(evaluation).fitness == pytest.approx(2.5)
    assert pulled._scalar_eval(evaluation).constraints_inequality == [0.5]


def test_pull_breaks_ties_at_the_edge():
    lower, upper = np.zeros(2), np.ones(2)
    swarm = _Subswarm(1, lower, upper, objective_idx=0, pull=0.1)
    near = Evaluation(fitness=[0.0, 1.0])
    far = Evaluation(fitness=[0.0, 30.0])
    assert swarm._scalar_eval(near).fitness < swarm._scalar_eval(far).fitness


def test_quantum_particles_land_in_cloud():
    np.random.seed(0)
    lower, upper = np.zeros(4), np.full(4, 2.0)
    swarm = _Subswarm(10, lower, upper, objective_idx=0, n_quantum=4,
                      quantum_radius=0.2)
    archive = _Archive(capacity=10)
    centre = np.full(4, 1.0)
    archive.insert(centre, Evaluation(fitness=[0.0, 0.0]))
    swarm.update_particles(archive, 3, (0.72, 1.49, 1.49, 1.49))
    for particle in swarm.particles[:4]:
        assert np.linalg.norm(particle.x - centre) <= 0.2 + 1e-12
        assert np.all(particle.v == 0.0)


def test_quantum_cloud_uses_neighbourhood_best_when_archive_empty():
    np.random.seed(0)
    lower, upper = np.zeros(2), np.ones(2)
    swarm = _Subswarm(5, lower, upper, objective_idx=0, n_quantum=5,
                      quantum_radius=0.0)
    swarm.y_hat = np.array([0.3, 0.7])
    swarm.update_particles(_Archive(capacity=5), 3, None)
    for particle in swarm.particles:
        assert np.allclose(particle.x, [0.3, 0.7])


def test_quantum_share_sets_count_and_keeps_evaluations():
    counted = CountingProblem(TNK())
    solver = _solver(counted, quantum_share=0.5, quantum_radius=0.2, pull=0.1)
    assert all(s.n_quantum == 10 for s in solver._swarms)
    before = counted.evaluations
    solver.step()
    assert counted.evaluations - before == 2 * 20


def test_pull_and_quantum_run_and_keep_archive_nondominated():
    solver = _run(_solver(SCH1(), pull=0.1, quantum_share=0.5), 40)
    fitnesses = [e.fitness for _, e in solver.get_result()]
    assert fitnesses
    for i, fa in enumerate(fitnesses):
        for j, fb in enumerate(fitnesses):
            if i != j:
                assert not (all(a <= b for a, b in zip(fa, fb))
                            and any(a < b for a, b in zip(fa, fb)))
