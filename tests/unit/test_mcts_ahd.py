import math
import random
from typing import Any

import pytest

from iohblade.llm import LLM
from iohblade.mcts_node import MCTS_Node
from iohblade.methods.mcts_ahd.mcts import MCTS, safe_max, safe_min
from iohblade.methods.mcts_ahd.prompts import MCTS_Prompts
from iohblade.problem import Problem
from iohblade.solution import Solution


# region test helper functuins
def test_safemax():
    arr1 = [None, None, None, None]
    assert safe_max(arr1) is None
    arr1 += [10]
    assert safe_max(arr1) == 10
    arr1 += [15]
    assert safe_max(arr1) == 15


def test_safemin():
    arr1 = [None, None, None, None]
    assert safe_min(arr1) is None
    arr1 += [10]
    assert safe_min(arr1) == 10
    arr1 += [8]
    assert safe_min(arr1) == 8


# endregion


class DummyLLM(LLM):
    def __init__(self) -> None:
        pass

    def sample_solution(
        self,
        session_messages: list[dict[str, str]],
        parent_ids=[],
        HPO=False,
        base_code: str | None = None,
        diff_mode: bool = False,
        **kwargs,
    ) -> Solution:
        code = '''
import random

class RandomSearchMock:
    """
    Simple random search mock program.
    Each call returns a random (x, y) within given bounds.
    """

    def __call__(self, x_bounds, y_bounds, last_fitness: float = None):
        """
        Returns a random point (x, y) within the given bounds.
        
        Args:
            x_bounds (tuple): (min_x, max_x)
            y_bounds (tuple): (min_y, max_y)
            last_fitness (float): fitness of last point (ignored in this mock)
        
        Returns:
            tuple: (x, y) random point
        """
        x = random.uniform(*x_bounds)
        y = random.uniform(*y_bounds)
        return (x, y)
'''
        solution = Solution(
            code=code,
            name="Random Search",
            description="Random Seach Algorithm in 2-D Space.",
        )
        return solution

    def _query(self, session, **kwargs):
        pass

    def get_config(self) -> list[dict[str, Any]]:
        return [{}]

    def query(self, session):
        return (
            "The algorithm uses random search using uniform random number generator, within the provided bounds. It applies the random "
            "selection each time __call__ is called, and qualifies which then the framework returns fitness of last evaluation, however algorithm "
            "doesn't use that info at all."
        )


class DummyProblem(Problem):
    def __init__(self, maximise: bool = True):
        super().__init__()
        self.count = 0
        self.maximise = maximise

    def evaluate(self, solution):
        self.count += 1
        if self.count % 10 == 5:
            solution.fitness = float("-inf") if self.maximise else float("inf")
            return solution
        solution.fitness = random.random() * 100
        return solution

    def __call__(self, solution):
        return self.evaluate(solution)

    def test(self, solution):
        return self.evaluate(solution)

    def to_dict(self):
        return super().to_dict()

    def get_config(self) -> dict[str, Any]:
        return {}


def test_mcts_node_computed_properties_are_correct():
    r = MCTS_Node(Solution(), "r")

    s1 = MCTS_Node(Solution(), "i1")
    s2 = MCTS_Node(Solution(), "e1")
    s3 = MCTS_Node(Solution(), "e1")

    t1 = MCTS_Node(Solution(), "e2")
    t2 = MCTS_Node(Solution(), "m1")
    t3 = MCTS_Node(Solution(), "m2")
    t4 = MCTS_Node(Solution(), "s1")

    t5 = MCTS_Node(Solution(), "e2")
    t6 = MCTS_Node(Solution(), "m1")
    t7 = MCTS_Node(Solution(), "m2")
    t8 = MCTS_Node(Solution(), "s1")

    t9 = MCTS_Node(Solution(), "e2")
    t10 = MCTS_Node(Solution(), "m1")
    t11 = MCTS_Node(Solution(), "m2")
    t12 = MCTS_Node(Solution(), "s1")

    assert r.is_root == True
    assert r.is_leaf == True

    for next_layer in [s1, s2, s3]:
        r.add_child(next_layer)

    assert s1.is_root == False
    assert s2.is_root == False
    assert s3.is_root == False
    assert s1.is_leaf == True
    assert s2.is_leaf == True
    assert s3.is_leaf == True

    for next_layer in [t1, t2, t3, t4]:
        s1.add_child(next_layer)

    for next_layer in [t5, t6, t7, t8]:
        s2.add_child(next_layer)

    for next_layer in [t9, t10, t11, t12]:
        s3.add_child(next_layer)

    assert r.is_root == True
    assert r.is_leaf == False

    for mid_node in [s1, s2, s3]:
        assert mid_node.is_root == False
        assert mid_node.is_leaf == False

    for leaf_nodes in [t1, t2, t3, t4, t5, t6, t7, t8, t9, t10, t11, t12]:
        assert leaf_nodes.is_root == False
        assert leaf_nodes.is_leaf == True


def test_mcts_node_adds_child_correctly():
    a = MCTS_Node(Solution(), "e1")
    b = MCTS_Node(Solution(), "e2")

    a.add_child(b)
    assert a.parent == None
    assert b.parent == a

    # parent_ids is a list, like Solution.parent_ids (was None / a bare
    # string, issue #209)
    assert a.parent_ids == []
    assert b.parent_ids == [a.id]

    assert a.children == [b]
    assert b.children == []


class ValidProblem(DummyProblem):
    """Every evaluation succeeds, with a random fitness in [0, 100)."""

    def evaluate(self, solution):
        self.count += 1
        solution.fitness = random.random() * 100
        return solution


class FailingProblem(DummyProblem):
    """Every evaluation after the first ``valid`` ones fails."""

    def __init__(self, valid: int = 0, maximise: bool = True):
        super().__init__(maximise)
        self.valid = valid

    def evaluate(self, solution):
        self.count += 1
        if self.count <= self.valid:
            solution.fitness = random.random() * 100
        else:
            solution.fitness = float("-inf") if self.maximise else float("inf")
        return solution


def test_expansion_on_root_is_refuted():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 10)
    # raise on root expansion. Only initialise is applicable on root.
    with pytest.raises(ValueError):
        mcts_instance.expansion(mcts_instance.root)


def test_expansion_of_a_node_with_children_adds_more():
    # A node at the depth limit is selected although it has children, and
    # is expanded again (reference implementation).
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 100)
    mcts_instance.initialise(1)
    child = mcts_instance.root.children[0]
    mcts_instance.expansion(child)
    first = len(child.children)
    mcts_instance.expansion(child)
    assert len(child.children) == 2 * first


def test_Q_comparison():
    a = MCTS_Node(Solution(), "m1")
    b = MCTS_Node(Solution(), "m2")

    # Node Q compare always return false, if either of the comaprison values evaluates to None.
    assert a.is_less_fit_than(b) == False
    assert b.is_less_fit_than(a) == False

    a.Q = 10

    assert a.is_less_fit_than(b) == False
    assert b.is_less_fit_than(a) == False

    b.Q = 15

    assert a.is_less_fit_than(b) == True
    assert b.is_less_fit_than(a) == False


def test_initialise_works_correctly():
    """
    Paper states there should be 1 i1 and N - 1 e1 nodes.
    """
    llm = DummyLLM()
    problem = DummyProblem()

    mcts_instance = MCTS(llm, problem, budget=10)
    mcts_instance.initialise(5)
    assert len(mcts_instance.root.children) == 5

    i1_count = 0
    e1_count = 0

    for child in mcts_instance.root.children:
        if child.approach == "i1":
            i1_count += 1
        elif child.approach == "e1":
            e1_count += 1
        else:
            ValueError(
                f"Got approach {child.approach} which is not in ['i1', 'e1'], violates paper specification."
            )
    assert i1_count == 1
    assert e1_count == 4


@pytest.mark.parametrize("k", [2, 6])
def test_expansion_generates_2kp2_nodes(k):
    """
    An expansion applies e2 once, m1 and m2 k (expansion factor) times
    each and s1 once: 2k + 2 nodes, in the reference's order. At depth 1
    the s1 path holds one algorithm and s1 is skipped (reference).
    """
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 1000, expansion_factor=k)
    mcts_instance.initialise(2)
    depth_1 = mcts_instance.root.children[0]
    added = mcts_instance.expansion(depth_1)
    assert [c.approach for c in added] == ["e2"] + ["m1"] * k + ["m2"] * k

    depth_2 = depth_1.children[0]
    added = mcts_instance.expansion(depth_2)
    assert len(added) == 2 * k + 2
    assert [c.approach for c in added] == (["e2"] + ["m1"] * k + ["m2"] * k + ["s1"])
    assert all(c.parent is depth_2 and c.depth == 3 for c in added)


def test_get_node_raises_error_for_wrong_node_type():
    llm = DummyLLM()
    problem = DummyProblem()

    mcts_instance = MCTS(llm, problem, 10)

    with pytest.raises(ValueError):
        mcts_instance._get_new_node("brew", [], 10)


def test_method_crashes_when_llm_don_t_respond_5_times(monkeypatch):
    counter = 0

    def fake_sample_solution(message):
        print(message)
        nonlocal counter
        counter += 1
        print(counter)
        raise Exception("Mock error.")

    llm = DummyLLM()
    problem = DummyProblem()

    monkeypatch.setattr(llm, "sample_solution", fake_sample_solution)
    mcts_instance = MCTS(llm, problem, 10)
    with pytest.raises(Exception):
        mcts_instance._get_new_node("i1", [], 1)

    assert counter == 5


def test_get_s1_nodes_returns_correct_trace():
    llm = DummyLLM()
    problem = DummyProblem()
    mcts_instance = MCTS(llm, problem, 10)
    n1 = MCTS_Node(Solution(), "i1", 1)
    n2 = MCTS_Node(Solution(), "e2", 2)
    n3 = MCTS_Node(Solution(), "s1", 3)

    nn1 = MCTS_Node(Solution(), "e1", 1)
    nn2 = MCTS_Node(Solution(), "e2", 2)

    mcts_instance.root.add_child(n1)
    mcts_instance.root.add_child(nn1)

    n1.add_child(n2)
    n1.add_child(nn2)

    n2.add_child(n3)

    trace = mcts_instance._get_s1_nodes(n3)

    assert nn1 not in trace
    assert nn2 not in trace

    assert mcts_instance.root not in trace
    assert trace == [n1, n2, n3]


def _scored(approach, depth, fitness):
    node = MCTS_Node(Solution(), approach, depth)
    node.fitness = fitness
    return node


def test_get_e1_nodes_draws_one_node_per_root_subtree(monkeypatch):
    """Reference `expand`: one random node from each root child's
    subtree, then randint(2, m) of those with replacement."""
    mcts_instance = MCTS(DummyLLM(), DummyProblem(), 10)
    i1 = _scored("i1", 1, 1.0)
    e1 = _scored("e1", 1, 2.0)
    e11 = _scored("e1", 1, 3.0)
    deep = _scored("e2", 2, 4.0)
    for child in (i1, e1, e11):
        mcts_instance.root.add_child(child)
    e1.add_child(deep)

    # Pick the last node of each subtree; take the largest count.
    monkeypatch.setattr(random, "choice", lambda seq: seq[-1])
    monkeypatch.setattr(random, "randint", lambda a, b: b)
    drawn = []
    monkeypatch.setattr(
        random, "choices", lambda pool, k: drawn.append((list(pool), k)) or pool[:k]
    )
    result = mcts_instance._get_e1_nodes(mcts_instance.root)
    pool, k = drawn[0]
    assert pool == [i1, deep, e11]  # a descendant stands in for e1
    assert k == 3  # min(randint(2, 5), number of root children)
    assert result == [i1, deep, e11]


def test_get_e1_nodes_count_is_between_two_and_max(monkeypatch):
    mcts_instance = MCTS(DummyLLM(), DummyProblem(), 10, e1_max_parents=4)
    for f in range(8):
        mcts_instance.root.add_child(_scored("e1", 1, float(f)))
    for seed in range(30):
        random.seed(seed)
        nodes = mcts_instance._get_e1_nodes(mcts_instance.root)
        assert 2 <= len(nodes) <= 4
        assert all(n in mcts_instance.root.children for n in nodes)
    # A single root child (initialisation): just that one.
    single = MCTS(DummyLLM(), DummyProblem(), 10)
    only = _scored("i1", 1, 1.0)
    single.root.add_child(only)
    assert single._get_e1_nodes(single.root) == [only]


def test_elite_is_best_distinct_and_capped():
    mcts_instance = MCTS(DummyLLM(), DummyProblem(), 10, elite_size=3)
    a, b, c = _scored("i1", 1, 1.0), _scored("e1", 1, 5.0), _scored("m1", 2, 5.0)
    d, bad = _scored("m2", 3, 3.0), _scored("m2", 2, float("-inf"))
    e = _scored("s1", 2, 4.0)
    mcts_instance.root.add_child(a)
    mcts_instance.root.add_child(b)
    b.add_child(c)
    c.add_child(d)
    a.add_child(bad)
    a.add_child(e)
    elite = mcts_instance.elite()
    assert [n.fitness for n in elite] == [5.0, 4.0, 3.0]  # maximisation
    assert bad not in elite
    mcts_instance.maximisation = False
    assert [n.fitness for n in mcts_instance.elite()] == [1.0, 3.0, 4.0]


def test_get_e2_nodes_is_one_elite_then_the_parent(monkeypatch):
    """Reference `get_offspring` (e2): one rank-weighted node of the elite
    set other than the parent, followed by the parent."""
    mcts_instance = MCTS(DummyLLM(), DummyProblem(), 10)
    parent = _scored("i1", 1, 1.0)
    mcts_instance.root.add_child(parent)
    assert mcts_instance._get_e2_nodes(as_child_of_node=parent) == [parent]

    best, second = _scored("e1", 1, 9.0), _scored("m1", 2, 7.0)
    mcts_instance.root.add_child(best)
    best.add_child(second)
    seen = []

    def fake_choices(pool, weights, k):
        seen.append((list(pool), list(weights), k))
        return [pool[0]]

    monkeypatch.setattr(random, "choices", fake_choices)
    result = mcts_instance._get_e2_nodes(as_child_of_node=parent)
    pool, weights, k = seen[0]
    assert pool == [best, second]  # the parent is left out of the pool
    assert weights == pytest.approx([1 / 3, 1 / 4])  # 1 / (rank + 1 + n)
    assert k == 1
    assert result == [best, parent]


def test_e2_prompt_names_the_parent_last():
    mcts_instance = MCTS(DummyLLM(), DummyProblem(), 10)
    parent, elite = _scored("i1", 1, 1.0), _scored("e1", 1, 2.0)
    parent.code, elite.code = "PARENT_CODE", "ELITE_CODE"
    mcts_instance.root.add_child(parent)
    mcts_instance.root.add_child(elite)
    nodes = mcts_instance._get_e2_nodes(as_child_of_node=parent)
    prompt = MCTS_Prompts.get_prompt_e2("task", "", "", nodes)
    assert prompt.index("ELITE_CODE") < prompt.index("PARENT_CODE")
    assert "similar form to the No.2 algorithm" in prompt


# region Test get node function raises appropriate errors:
def test_m1_node_generator_raises_when_expected_parent_is_root():
    llm = DummyLLM()
    problem = DummyProblem()
    mcts_instance = MCTS(llm, problem, 10)
    with pytest.raises(ValueError):
        mcts_instance._get_m1_nodes(mcts_instance.root)


def test_m2_node_generator_raises_when_expected_parent_is_root():
    llm = DummyLLM()
    problem = DummyProblem()
    mcts_instance = MCTS(llm, problem, 10)
    with pytest.raises(ValueError):
        mcts_instance._get_m2_nodes(mcts_instance.root)


def test_s1_node_generator_raises_when_expected_parent_is_root():
    llm = DummyLLM()
    problem = DummyProblem()
    mcts_instance = MCTS(llm, problem, 10)
    with pytest.raises(ValueError):
        mcts_instance._get_s1_nodes(mcts_instance.root)


def test_e1_node_generator_raises_when_not_used_to_generate_for_root():
    llm = DummyLLM()
    problem = DummyProblem()
    mcts_instance = MCTS(llm, problem, 10)
    n1 = MCTS_Node(Solution(), "e1", 1)
    mcts_instance.root.add_child(n1)
    with pytest.raises(ValueError):
        mcts_instance._get_e1_nodes(n1)


def test_e2_node_generator_raises_when_expected_parent_is_root():
    llm = DummyLLM()
    problem = DummyProblem()
    mcts_instance = MCTS(llm, problem, 10)
    with pytest.raises(ValueError):
        mcts_instance._get_e2_nodes(mcts_instance.root)


# endregion


def _node(approach="m1", code="x = 1"):
    return MCTS_Node(Solution(code=code), approach)


def test_simulate_updates_eval_remaining():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 10)

    assert mcts_instance.eval_remain == 10
    for index in range(3):
        mcts_instance.simulate(_node())
        assert mcts_instance.eval_remain == 9 - index


@pytest.mark.parametrize("failure", [float("inf"), float("-inf"), float("nan")])
def test_simulate_updates_Q_val_appropriately(monkeypatch, failure):
    problem = ValidProblem()
    mcts_instance = MCTS(DummyLLM(), problem, 10)

    def invalid_evaluator(node: MCTS_Node):
        node.fitness = failure
        return node

    monkeypatch.setattr(problem, "evaluate", invalid_evaluator)
    for _ in range(3):
        node = mcts_instance.simulate(_node())
        assert node.Q is None
    assert mcts_instance.q_max is None
    assert mcts_instance.q_min is None


@pytest.mark.parametrize("maximise", [True, False])
def test_simulate_updates_best_fitness_values_correctly(maximise):
    mcts_instance = MCTS(
        DummyLLM(), DummyProblem(maximise=maximise), 10, maximisation=maximise
    )
    q_min = None
    q_max = None
    for _ in range(10):
        node = mcts_instance.simulate(_node())
        q_min = safe_min([q_min, node.Q])
        q_max = safe_max([q_max, node.Q])
        assert q_min == mcts_instance.q_min
        assert q_max == mcts_instance.q_max
    expected = q_max if maximise else q_min
    assert mcts_instance.best_solution.fitness == expected


def test_selection_widens_root_with_e1():
    """Progressive widening at the root: int(N ** alpha) > #children."""
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 100)
    mcts_instance.initialise()
    root = mcts_instance.root
    assert len(root.children) == 4
    assert root.visit == 4  # 0 at the start, +1 per valid child.

    root.visit = 24  # int(24 ** 0.5) = 4, not > 4 children.
    widened, _ = mcts_instance.selection()
    assert widened == [] and len(root.children) == 4

    root.visit = 25  # int(25 ** 0.5) = 5 > 4 children.
    widened, selected = mcts_instance.selection()
    assert len(widened) == 1
    assert widened[0].approach == "e1"
    assert widened[0].parent is root
    assert len(root.children) == 5
    # The child to descend to is chosen before widening (reference).
    assert selected is not widened[0]


def test_selection_widens_inner_node_with_e2():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 100)
    mcts_instance.initialise(1)
    n1 = mcts_instance.root.children[0]
    mcts_instance.expansion(n1)  # 5 children (s1 is skipped at depth 1).
    assert len(n1.children) == 5
    root_children = len(mcts_instance.root.children)
    mcts_instance.root.visit = 1  # int(1) = 1, not > 1: no root widening.

    n1.visit = 35  # int(35 ** 0.5) = 5, not > 5.
    widened, _ = mcts_instance.selection()
    assert widened == []

    n1.visit = 36  # int(36 ** 0.5) = 6 > 5.
    mcts_instance.root.visit = 1  # int(1) = 1, not > 1: no root widening.
    widened, selected = mcts_instance.selection()
    assert [w.approach for w in widened] == ["e2"]
    assert widened[0].parent is n1
    assert len(mcts_instance.root.children) == root_children
    assert selected.parent is n1


def test_selection_respects_max_children_cap():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 100, max_children=4)
    mcts_instance.initialise()
    mcts_instance.root.visit = 100
    widened, _ = mcts_instance.selection()
    assert widened == []


def test_selection_stops_at_max_depth():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 100, max_depth=3)
    parent = mcts_instance.root
    chain = []
    for depth in range(1, 7):
        node = MCTS_Node(Solution(), "m1", depth=depth, Q=1.0)
        parent.add_child(node)
        chain.append(node)
        parent = node
    mcts_instance.q_min = mcts_instance.q_max = 1.0
    mcts_instance.eval_remain = 0  # no widening
    _, selected = mcts_instance.selection()
    assert selected is chain[2]
    assert selected.depth == 3 and not selected.is_leaf


def test_selection_always_picks_better_child():
    llm = DummyLLM()
    problem = DummyProblem()

    mcts_instance = MCTS(llm, problem, 10)

    mcts_instance.initialise(10)

    [mcts_instance.simulate(node) for node in mcts_instance.root.children]

    _, selected = mcts_instance.selection()
    assert selected.Q == safe_max([node.Q for node in mcts_instance.root.children])

    problem = DummyProblem(maximise=False)

    mcts_instance = MCTS(llm, problem, 10, maximisation=False)

    mcts_instance.initialise(10)

    [mcts_instance.simulate(node) for node in mcts_instance.root.children]

    _, selected = mcts_instance.selection()
    assert selected.Q == safe_min([node.Q for node in mcts_instance.root.children])


def test_back_propagation_logs_rank_list_properly():
    mcts_instance = MCTS(DummyLLM(), DummyProblem(), 100)
    mcts_instance.initialise(10)
    assert None not in mcts_instance.rank_list
    assert len(mcts_instance.rank_list) == len(
        set([node.Q for node in mcts_instance.root.children if node.Q is not None])
    )


# region Behaviour of the reference implementation.
class RecordingLogger:
    def __init__(self):
        self.logged = []

    def log_individual(self, individual):
        self.logged.append(individual)


class FlakyLLM(DummyLLM):
    """Fails (every try) for the calls in ``fail_calls``; counts calls."""

    def __init__(self, fail_calls=()):
        super().__init__()
        self.calls = 0
        self.fail_calls = set(fail_calls)

    def sample_solution(self, session_messages, *args, **kwargs):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise RuntimeError("empty response")
        return super().sample_solution(session_messages)


def _all_nodes(node):
    for child in node.children:
        yield child
        yield from _all_nodes(child)


def test_default_initial_node_count_is_4():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 100)
    mcts_instance.initialise()
    assert [c.approach for c in mcts_instance.root.children] == [
        "i1",
        "e1",
        "e1",
        "e1",
    ]


def test_initialise_replaces_failed_candidates():
    # Evaluations 5, 15, ... fail; the failed one is not added.
    problem = DummyProblem()
    mcts_instance = MCTS(DummyLLM(), problem, 100)
    mcts_instance.initialise(5)
    assert len(mcts_instance.root.children) == 5
    assert problem.count == 6
    assert all(c.Q is not None for c in mcts_instance.root.children)


def test_exploration_constant_decays_to_zero():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 200, lambda_0=0.1)
    assert mcts_instance.exploration_constant() == pytest.approx(0.1)
    mcts_instance.eval_remain = 100
    assert mcts_instance.exploration_constant() == pytest.approx(0.05)
    mcts_instance.eval_remain = 0
    assert mcts_instance.exploration_constant() == 0


def test_uct_bonus_is_sqrt_of_log_over_visits():
    mcts_instance = MCTS(DummyLLM(), ValidProblem(), 200, lambda_0=0.1)
    mcts_instance.eval_remain = 100
    mcts_instance.q_min, mcts_instance.q_max = 0.0, 10.0
    parent = mcts_instance.root
    parent.visit = 8
    node = MCTS_Node(Solution(), "e1", depth=1, visit=4, Q=5.0)
    parent.add_child(node)
    expected = 0.5 + 0.05 * math.sqrt(math.log(9) / 4)
    assert mcts_instance.uct(node) == pytest.approx(expected)
    mcts_instance.maximisation = False
    assert mcts_instance.uct(node) == pytest.approx(expected)


def test_failed_candidates_are_not_added_to_the_tree():
    problem = DummyProblem()  # evaluations 5, 15, 25, ... fail
    mcts_instance = MCTS(DummyLLM(), problem, 60)
    mcts_instance.run()
    assert problem.count == 60
    nodes = list(_all_nodes(mcts_instance.root))
    assert nodes and all(n.Q is not None for n in nodes)
    assert len(nodes) == 60 - 6


def test_llm_failure_does_not_end_the_run():
    # Calls 20-29 fail: each of the 5 tries of two nodes fails.
    llm = FlakyLLM(fail_calls=range(20, 30))
    problem = ValidProblem()
    logger = RecordingLogger()
    problem.logger = logger
    mcts_instance = MCTS(llm, problem, 50)
    mcts_instance.run()
    assert mcts_instance.failed_generations == 2
    assert problem.count == 48
    assert mcts_instance.eval_remain == 0
    # The failed generations are logged as failed candidates.
    failed = [s for s in logger.logged if s.code == ""]
    assert len(failed) == 2
    assert all(math.isinf(s.fitness) for s in failed)


def test_llm_always_failing_uses_budget_and_ends():
    llm = FlakyLLM(fail_calls=range(1, 10_000))
    problem = ValidProblem()
    mcts_instance = MCTS(llm, problem, 20)
    mcts_instance.run()
    assert mcts_instance.eval_remain == 0
    assert mcts_instance.failed_generations == 20
    assert problem.count == 0
    assert mcts_instance.root.children == []


@pytest.mark.parametrize("valid", [0, 4, 10])
def test_all_failing_candidates_use_the_full_budget(valid):
    problem = FailingProblem(valid=valid)
    mcts_instance = MCTS(DummyLLM(), problem, 200)
    mcts_instance.run()
    assert problem.count == 200
    assert mcts_instance.eval_remain == 0
    nodes = list(_all_nodes(mcts_instance.root))
    assert len(nodes) == valid  # failed candidates are discarded


def test_run_depth_is_bounded_by_max_depth(monkeypatch):
    max_depth = 3
    problem = ValidProblem()
    mcts_instance = MCTS(DummyLLM(), problem, 300, max_depth=max_depth)
    s1_paths = []
    original = mcts_instance._get_s1_nodes

    def recording_s1_nodes(node):
        path = original(node)
        s1_paths.append(len(path))
        return path

    monkeypatch.setattr(mcts_instance, "_get_s1_nodes", recording_s1_nodes)
    mcts_instance.run()
    assert problem.count == 300
    depths = [n.depth for n in _all_nodes(mcts_instance.root)]
    # Selection stops at max_depth; that node's children are one deeper.
    assert max(depths) == max_depth + 1
    assert max(s1_paths) <= max_depth


def test_method_wrapper_logs_new_parameters():
    from iohblade.methods.mcts_ahd.mcts import MCTS_Method

    method = MCTS_Method(DummyLLM(), 10)
    config = method.get_config()["config"]
    assert config["max_depth"] == 10
    assert config["initial_node_count"] == 4
    assert config["max_children"] is None
    assert method.to_dict()["kwargs"]["max_tries"] == 3


# endregion
