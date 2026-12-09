# test/solver/test_mgpso_dynamic_options.py
"""Tests for the MGPSO change-response options (archive local search, pbest
reset, lambda re-sampling) and the self-adaptive quantum particles."""
import random

import numpy as np
import pytest

from cilpy.problem import Evaluation
from cilpy.problem.counting import CountingProblem
from cilpy.problem.dynamic_multi_objective import DTNK
from cilpy.problem.multi_objective import SCH1, TNK
from cilpy.solver.mgpso import MGPSO, _Archive, _Subswarm, _diversity

PARAMS = {"swarm_size": 20, "w": 0.72, "c1": 1.49, "c2": 1.49, "c3": 1.49,
          "sentry_mode": "archive"}


def _solver(problem, **kwargs):
    random.seed(5)
    np.random.seed(5)
    return MGPSO(problem=problem, name="t", **PARAMS, **kwargs)


def _run(solver, steps):
    for _ in range(steps):
        solver.step()
    return solver


@pytest.mark.parametrize("key, value", [
    ("quantum_mode", "other"), ("quantum_centre", "other"),
    ("archive_local_search", -1), ("local_search_rounds", -1),
    ("local_search_period", -1),
])
def test_invalid_values_raise(key, value):
    with pytest.raises(ValueError):
        MGPSO(problem=SCH1(), name="t", **PARAMS, **{key: value})


def test_explicit_defaults_match_omitted():
    a = _run(_solver(TNK()), 30).get_result()
    b = _run(_solver(TNK(), quantum_mode="fixed", quantum_centre="archive",
                     archive_local_search=0, local_search_period=0,
                     reset_pbest_on_change=False,
                     resample_lambda_on_change=False), 30).get_result()
    assert [x for x, _ in a] == [x for x, _ in b]


def test_diversity():
    assert _diversity([[0.0, 0.0]]) == 0.0
    assert _diversity([[0.0, 0.0], [2.0, 0.0]]) == pytest.approx(1.0)


class TestLocalSearch:
    def test_evaluation_count(self):
        counted = CountingProblem(TNK())
        s = _solver(counted, archive_local_search=3, local_search_rounds=2,
                    local_search_successors=4)
        _run(s, 5)
        assert len(s._archive) > 0
        before = counted.evaluations
        s._archive_local_search()
        assert counted.evaluations - before == 2 * 3 * 4

    def test_successors_on_step_lattice(self):
        s = _solver(SCH1(), archive_local_search=1, local_search_rounds=1,
                    local_search_successors=6, local_search_step=0.1)
        s._archive = _Archive(capacity=100)
        centre = np.array([0.5])
        s._archive.insert(centre, Evaluation(fitness=[0.25, 2.25]))
        seen = []
        original = s._archive.insert
        s._archive.insert = lambda x, e: (seen.append(x.copy()), original(x, e))
        s._archive_local_search()
        particle = s._swarms[0].particles[0]
        step = 0.1 * (particle.upper - particle.lower)
        assert len(seen) == 6
        for x in seen:
            assert np.all((particle.lower <= x) & (x <= particle.upper))
            assert np.allclose(np.abs(x - centre), step)

    def test_runs_only_on_environment_change(self):
        s = _solver(TNK(), archive_local_search=2)
        calls = []
        s._archive_local_search = lambda: calls.append(1)
        s.rescore()
        assert calls == []
        s.respond_to_change()
        assert calls == [1]


class TestResetAndLambda:
    def test_reset_sets_pbest_to_position(self):
        s = _run(_solver(TNK(), reset_pbest_on_change=True), 5)
        s.respond_to_change()
        for swarm in s._swarms:
            for p in swarm.particles:
                assert np.array_equal(p.y, p.x)

    def test_rescore_does_not_reset(self):
        s = _run(_solver(TNK(), reset_pbest_on_change=True), 5)
        before = [p.y.copy() for sw in s._swarms for p in sw.particles]
        s.rescore()
        after = [p.y for sw in s._swarms for p in sw.particles]
        assert all(np.array_equal(a, b) for a, b in zip(before, after))

    def test_lambda_resampled_only_on_change(self):
        s = _run(_solver(TNK(), resample_lambda_on_change=True), 3)
        lams = [p.lam for sw in s._swarms for p in sw.particles]
        s.rescore()
        assert lams == [p.lam for sw in s._swarms for p in sw.particles]
        s.respond_to_change()
        assert lams != [p.lam for sw in s._swarms for p in sw.particles]


class TestAdaptiveQuantum:
    def _swarm(self, centre_kind):
        np.random.seed(0)
        lower, upper = np.zeros(3), np.full(3, 10.0)
        return _Subswarm(10, lower, upper, objective_idx=0, n_quantum=4,
                         quantum_mode="adaptive", quantum_centre=centre_kind)

    def test_archive_centre_uses_archive_radius(self):
        sw = self._swarm("archive")
        archive = _Archive(capacity=10)
        archive.insert(np.full(3, 5.0), Evaluation(fitness=[0.0, 1.0]))
        archive.insert(np.full(3, 5.0), Evaluation(fitness=[1.0, 0.0]))
        swarm_r, archive_r = sw._adaptive_radii(archive)
        assert archive_r == 0.0 and swarm_r > 0.0
        sw.update_particles(archive, 3, (0.72, 1.49, 1.49, 1.49))
        for p in sw.particles[:4]:
            assert np.allclose(p.x, 5.0) and np.all(p.v == 0.0)

    def test_subswarm_centre(self):
        sw = self._swarm("subswarm")
        sw.y_hat = np.full(3, 2.0)
        for p in sw.particles:
            p.x = np.full(3, 2.0)
        sw.update_particles(_Archive(capacity=10), 3, (0.72, 1.49, 1.49, 1.49))
        for p in sw.particles[:4]:
            assert np.allclose(p.x, 2.0)

    def test_empty_archive_falls_back_to_subswarm(self):
        sw = self._swarm("archive")
        sw.y_hat = np.full(3, 7.0)
        for p in sw.particles:
            p.x = np.full(3, 7.0)
        sw.update_particles(_Archive(capacity=10), 3, None)
        for p in sw.particles[:4]:
            assert np.allclose(p.x, 7.0)

    @pytest.mark.parametrize("centre", ["archive", "subswarm", "both"])
    def test_dynamic_run(self, centre):
        problem = DTNK(tau_t=5, n_t=10)
        counted = CountingProblem(problem)
        s = _solver(counted, quantum_share=0.1, quantum_mode="adaptive",
                    quantum_centre=centre, archive_local_search=2,
                    reset_pbest_on_change=True, resample_lambda_on_change=True)
        for _ in range(30):
            problem.begin_iteration()
            s.step()
        assert s.n_changes_detected > 0
        assert all(sw.n_quantum == 2 for sw in s._swarms)


class TestLocalSearchPeriod:
    def _record(self, s):
        calls = []
        original = s._local_search_round
        s._local_search_round = lambda step: (
            calls.append((s._iterations_since_change, step)), original(step))[1]
        return calls

    def test_needs_archive_local_search(self):
        with pytest.raises(ValueError):
            MGPSO(problem=SCH1(), name="t", **PARAMS, local_search_period=5)

    def test_off_by_default(self):
        s = _solver(TNK(), archive_local_search=2)
        calls = self._record(s)
        _run(s, 20)
        assert calls == []

    def test_one_round_per_iteration(self):
        s = _solver(TNK(), archive_local_search=2, local_search_rounds=3,
                    local_search_step=0.1, local_search_period=4)
        calls = self._record(s)
        _run(s, 13)
        assert calls == [(4, 0.1), (5, 0.05), (6, 0.025),
                         (8, 0.1), (9, 0.05), (10, 0.025), (12, 0.1)]

    def test_evaluation_count(self):
        counted = CountingProblem(TNK())
        s = _solver(counted, archive_local_search=3, local_search_rounds=2,
                    local_search_successors=4, local_search_period=3)
        _run(s, 2)
        before = counted.evaluations
        _run(s, 1)
        plain = counted.evaluations - before
        for _ in range(2):
            before = counted.evaluations
            _run(s, 1)
            assert counted.evaluations - before == 3 * 4 + plain
        before = counted.evaluations
        _run(s, 1)
        assert counted.evaluations - before == plain

    def test_change_restarts_count_and_stops_rounds(self):
        s = _solver(TNK(), archive_local_search=2, local_search_rounds=3,
                    local_search_step=0.1, local_search_period=4)
        calls = self._record(s)
        _run(s, 5)
        s.respond_to_change()
        _run(s, 5)
        assert calls == [(4, 0.1), (0, 0.1), (0, 0.05), (0, 0.025), (4, 0.1)]

    def test_budget_skips_rounds_that_do_not_fit(self):
        s = _solver(TNK(), archive_local_search=2, local_search_rounds=3,
                    local_search_step=0.1, local_search_successors=4,
                    local_search_period=4)
        calls = self._record(s)
        budgets = {4: 8, 5: 7, 6: 100}
        s.local_search_budget = lambda: budgets.get(s._iterations_since_change, 0)
        _run(s, 7)
        assert calls == [(4, 0.1), (6, 0.025)]

    def test_budget_none_matches_default(self):
        runs = []
        for budget in (None, lambda: 10 ** 9):
            np.random.seed(7)
            s = _solver(TNK(), archive_local_search=2, local_search_period=3)
            s.local_search_budget = budget
            _run(s, 12)
            runs.append(sorted(tuple(x) for x, _ in s.get_result()))
        assert runs[0] == runs[1]

    def test_rescore_keeps_count(self):
        s = _solver(TNK(), archive_local_search=2, local_search_rounds=1,
                    local_search_period=4)
        calls = self._record(s)
        _run(s, 3)
        s.rescore()
        _run(s, 2)
        assert calls == [(4, 0.1)]
