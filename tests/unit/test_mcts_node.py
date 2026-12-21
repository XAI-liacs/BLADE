"""MCTS_Node trees survive copying and pickling, and the evaluation gets
the node without its tree."""

import copy
import pickle

import pytest

from iohblade.mcts_node import MCTS_Node
from iohblade.methods.mcts_ahd.mcts import MCTS
from iohblade.plots import safe_parse_parent_ids
from iohblade.solution import Solution


def _tree():
    root = MCTS_Node(Solution(code="root"), "root")
    child = MCTS_Node(Solution(code="child"), "i1", depth=1, visit=3, Q=0.5)
    grandchild = MCTS_Node(Solution(code="gc"), "m1", depth=2, Q=0.25)
    root.add_child(child)
    child.add_child(grandchild)
    return root, child, grandchild


def _check_tree(root):
    assert root.approach == "root" and root.parent is None
    (child,) = root.children
    assert child.parent is root
    assert (child.approach, child.depth, child.visit, child.Q) == ("i1", 1, 3, 0.5)
    assert child.code == "child"
    assert child.parent_ids == [root.id]
    (grandchild,) = child.children
    assert grandchild.parent is child
    assert (grandchild.approach, grandchild.depth, grandchild.Q) == ("m1", 2, 0.25)
    assert grandchild.children == []
    assert isinstance(grandchild, MCTS_Node)


@pytest.mark.parametrize(
    "clone",
    [
        copy.deepcopy,
        lambda n: pickle.loads(pickle.dumps(n)),
    ],
    ids=["deepcopy", "pickle"],
)
def test_mcts_tree_survives_copy(clone):
    root, child, _ = _tree()
    new_root = clone(root)
    assert new_root is not root
    _check_tree(new_root)
    # copying a node in the middle of the tree keeps its links both ways
    new_child = clone(child)
    assert new_child.parent.children[0] is new_child
    assert new_child.parent.id == root.id


def test_mcts_node_parent_ids_is_a_list():
    root, child, _ = _tree()
    assert root.parent_ids == []
    assert child.parent_ids == [root.id]
    node = MCTS_Node(Solution(parent_ids=["a", "b"]), "e1")
    assert node.parent_ids == ["b"]
    assert safe_parse_parent_ids(child.parent_ids) == [root.id]
    assert safe_parse_parent_ids(root.id) == [root.id]  # old logs


def test_mcts_simulate_does_not_send_the_tree_to_the_problem():
    sizes = []

    class _Recording:
        minimisation = False

        def __call__(self, solution, logger=None):
            sizes.append(len(pickle.dumps(solution)))
            assert solution.parent is None and solution.children == []
            return solution.set_scores(1.0)

    mcts = MCTS.__new__(MCTS)
    mcts.problem = _Recording()
    mcts.eval_remain = 5
    mcts.maximisation = True
    mcts.q_min = mcts.q_max = None
    root = MCTS_Node(Solution(code="x"), approach="root")
    mcts.best_solution = root
    root.fitness = float("-inf")
    parent = MCTS_Node(Solution(code="p" * 10000), approach="m1")
    root.add_child(parent)
    leaf = MCTS_Node(Solution(code="y"), approach="m1")
    parent.add_child(leaf)

    evaluated = mcts.simulate(leaf)
    assert sizes and sizes[0] < 5000  # not the 10 kB parent
    assert evaluated.parent is parent  # tree links restored
    assert evaluated.Q == 1.0
