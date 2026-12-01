import copy
import functools
import inspect
import math
import random
import traceback
import warnings
from typing import Any, Iterable, Optional

from iohblade.fitness import is_better
from iohblade.llm import LLM
from iohblade.mcts_node import MCTS_Node
from iohblade.method import Method
from iohblade.methods.mcts_ahd.prompts import MCTS_Prompts
from iohblade.methods.prompt_utils import task_context
from iohblade.problem import Problem
from iohblade.solution import Solution


# region Helper Functions:
def safe_max(values: Iterable[Optional[float]]) -> Optional[float]:
    """Return max float ignoring None; None if all are None."""
    filtered = [v for v in values if v is not None]
    return max(filtered) if filtered else None


def safe_min(values: Iterable[Optional[float]]) -> Optional[float]:
    """Return min float ignoring None; None if all are None."""
    filtered = [v for v in values if v is not None]
    return min(filtered) if filtered else None


# endregion


class MCTS:
    def __init__(
        self,
        llm: LLM,
        problem: Problem,
        budget: int,
        lambda_0: float = 0.1,
        alpha: float = 0.5,
        maximisation: bool = True,
        max_children: int | None = None,
        expansion_factor: int = 2,  # Referred to as k in (https://arxiv.org/pdf/2501.08603) algorithm 1.
        max_depth: int = 10,
        initial_node_count: int = 4,
        max_tries: int = 3,
        elite_size: int = 10,
        e1_max_parents: int = 5,
    ):
        """
        MCTS-AHD (https://arxiv.org/abs/2501.08603) for solving a given
        `Problem` using LLMs, following the reference implementation
        (https://github.com/zz1358m/MCTS-AHD-master).

        - Initialisation: `initial_node_count` (N_I = 4) valid root
          children, one from i1 and the others from e1.
        - Selection descends from the root to the child with the highest
          UCT, `(Q - q_min) / (q_max - q_min) + lambda * sqrt(ln(N_parent
          + 1) / N_child)`, with `lambda = lambda_0 * (1 - t / budget)`
          after `t` evaluations (Eq. 7), while the node has children and
          its depth is below `max_depth`.
        - Progressive widening (Eq. 4): every node passed in the selection
          with `int(N ** alpha) > #children` gets a new child, by e1 at the
          root and e2 elsewhere.
        - e1 draws one random node from the subtree of each root child,
          then 2 to `e1_max_parents` of those (with replacement). e2 gets
          the parent and one node of the elite set (the `elite_size` best
          nodes with distinct fitness, rank-weighted), as in the reference.
        - Expansion of the selected node: e2 once, m1 and m2
          `expansion_factor` (k) times each, and s1 once (2k + 2 nodes; s1
          is skipped at depth 1, where the path holds a single algorithm).
          A node at the depth limit is expanded again even if it already
          has children.
        - Each new node is evaluated and back-propagated at once. A
          candidate that fails (non-finite fitness, or an LLM error) is
          discarded from the tree, as in the reference, and the operator is
          retried up to `max_tries` times; every try costs one evaluation.

        ## Args:
        `llm:iohblade.LLM` Any LLM model from `iohblade.llm.py`.\\
        `problem: iohblade.Problem`: An iohblade problem instance with appropriate prompts, and evaluation function for solving the problem.\\
        `buget: int`: Number of evaluations allowed for the method.\\
        `lambda_0: float`: The initial exploration constant λ_0 of the UCT (0.1).\\
        `alpha: float`: Progressive-widening exponent α (0.5).\\
        `maximisation: bool`: The direction of optimisation, setting it to false will lead to arg max(f), else arg min(f).\\
        `max_children: int | None`: Optional cap on the number of children
        progressive widening may give a node; `None` (default, as in the
        paper) means no cap.\\
        `expansion_factor: int` Number of m1 and m2 mutations allowed during the expansion phase.\\
        `max_depth: int`: Depth limit of the selection (10).\\
        `initial_node_count: int`: Number of initial root children N_I (4).\\
        `max_tries: int`: Tries per operator application before it is given
        up (3 in the reference).\\
        `elite_size: int`: Size of the elite set E that e2 draws from (10).\\
        `e1_max_parents: int`: Most algorithms in an e1 prompt (5).

        ## Budget:
        `run()` makes at most `budget` calls to `problem(...)`: no node is
        generated (LLM call) or simulated once the remaining budget is used.
        An LLM failure while generating a node also uses one evaluation
        (it is logged as a failed candidate), so the search always ends.
        """
        self.llm = llm
        self.problem = problem
        self.maximisation = maximisation
        self.lambda_0 = lambda_0
        self.alpha = alpha
        self.expansion_factor = expansion_factor
        self.eval_remain = budget

        self.budget = budget

        self.max_depth = max_depth
        self.initial_node_count = initial_node_count
        self.max_tries = max_tries
        self.epsilon = 1e-10
        self.discount_factor = 1
        self.q_min = None
        self.q_max = None
        self.rank_list = []
        self.elite_size = elite_size
        self.e1_max_parents = e1_max_parents
        self.max_children = max_children
        # Nodes whose generation failed (LLM error); not part of the tree.
        self.failed_generations = 0

        # Instantiate the root node, with empty solution. The root starts
        # with 0 visits (every other node with 1), as in the reference.
        solution = Solution()
        self.root = MCTS_Node(solution, approach="root", visit=0)
        if maximisation:
            self.root.fitness = float("-inf")
        else:
            self.root.fitness = float("inf")

        self.best_solution: MCTS_Node = self.root  # Best solution found so far.

    # region Node Generators.

    def _get_new_node(
        self, approach: str, relevant_nodes: list[MCTS_Node], depth: int
    ) -> MCTS_Node:
        """
        Given a generation, approcach in {i1, e1, e2, m1, m2, s1}, get a mcts node.
        ## Note
        Diffrerent approaces require different set of relevant nodes:\\
        `i1`: Needs empty list as relevant node, (initialisation method).\\
        `e1`: Needs sibling nodes of the root node, can only be used to generate root's children.\\
        `e2`: Needs a parent and a reference (Elite) node.\\
        `m1 and m2`: Needs the parent node.\\
        `s1`: Needs all the parent node, i.e. trace for root node to leaf node.

        ## Args:
            `approach: str`: Asserted to be one of the following {i1, e1, e2, m1, m2, s1}.
            `relevant_nodes: [MCTS_Node]`: A list of relevant `MCTS_Node`s, that can are in relationship with returning nodes as decribed in notes above.
            `depth: int`: Depth at which the current node is supposed to be added.

        ## Returns:
            `MCTS_Node`: Generate with LLM, a node with the code, and re-gererated description.

        ## Raises:
            `ValueError` raised if the approach string is not in [i1, e1, e2, m1, m2, s1].
            `NoCodeException` raised when LLM fails to return code in expected format (llm.sample_solution failure.)
            `Exception` All other interaction failures with LLM.
        """
        prompt = ""
        # The task with the context the problem adds in get_prompt(); the
        # example and format are added by the prompts themselves.
        task_prompt = task_context(self.problem)
        example_prompt = self.problem.example_prompt
        format_prompt = self.problem.format_prompt

        match approach:
            case "i1":
                prompt = MCTS_Prompts.get_prompt_i1(
                    task_prompt, example_prompt, format_prompt
                )
            case "e1":
                prompt = MCTS_Prompts.get_prompt_e1(
                    task_prompt,
                    example_prompt,
                    format_prompt,
                    relevant_nodes,
                    maximisation=self.maximisation,
                )
            case "e2":
                prompt = MCTS_Prompts.get_prompt_e2(
                    task_prompt,
                    example_prompt,
                    format_prompt,
                    relevant_nodes,
                    maximisation=self.maximisation,
                )
            case "m1":
                relevant_node = relevant_nodes[-1]
                prompt = MCTS_Prompts.get_prompt_m1(
                    task_prompt, example_prompt, format_prompt, relevant_node
                )
            case "m2":
                relevant_node = relevant_nodes[-1]
                prompt = MCTS_Prompts.get_prompt_m2(
                    task_prompt, example_prompt, format_prompt, relevant_node
                )
            case "s1":
                prompt = MCTS_Prompts.get_prompt_s1(
                    task_prompt,
                    example_prompt,
                    format_prompt,
                    relevant_nodes,
                    maximisation=self.maximisation,
                )
            case _:
                error_msg = f"Error enconutered {approach} method, which is not in expected list [i1, m1, m2, e1, e2, s1]."
                raise ValueError(error_msg)
        message = [{"role": "user", "content": prompt}]

        solution = None
        for i in range(5):  # Try upto 5 times.
            try:
                solution = self.llm.sample_solution(message)
                break
            except Exception as e:
                if i == 4:
                    raise e  # Forward error.
        if solution:
            mcts_node = MCTS_Node(solution, approach, depth=depth)
            refine_description_prompt = MCTS_Prompts.get_desctiption_prompt(
                task_prompt, mcts_node
            )
            message = [{"role": "user", "content": refine_description_prompt}]
            description = self.llm.query(message)
            mcts_node.description = description
            return mcts_node
        return MCTS_Node(Solution("error"), "error")

    def _get_m1_nodes(self, as_child_of_node: MCTS_Node) -> list[MCTS_Node]:
        """
        Gathers relevant nodes for permforming M1 Mutation, which requires just the parent.
        Adheres to returning [MCTS_Node] standard.

        ## Args:
            `as_child_of_node: MCTS_Node`: A node in the tree (below root), for which m1 nodes is being added as child.\\

        ## Returns:
            `[MCTS_Node]` A list of m1 relevant nodes, in thi case the parent.
        ## Raises:
            `ValueError`: If the `as_child_of_node` is root.
        """
        if as_child_of_node.is_root:
            raise ValueError("M1 cannot be used to generate a node at depth [0, 1].")
        return [as_child_of_node]

    def _get_m2_nodes(self, as_child_of_node: MCTS_Node) -> list[MCTS_Node]:
        """
        Gathers relevant nodes for permforming M2 Mutation, which requires just the parent.
        Adheres to returning [MCTS_Node] standard.

        ## Args:
            `as_child_of_node: MCTS_Node`: A node in the tree (below root), for which m2 nodes is being added as child.\\

        ## Raises:
            `ValueError`: If the `as_child_of_node` is root.
        """
        try:
            return self._get_m1_nodes(as_child_of_node)
        except ValueError:
            raise ValueError("M2 cannot be used to generate a node at depth [0, 1].")

    def _get_s1_nodes(self, as_child_of_node: MCTS_Node) -> list[MCTS_Node]:
        """
        Gathers relevant nodes for permforming S1 Mutation which is defined as a trace from root to as_child_of_node, specifically $(root, as_child_of_node]$.
        Adheres to returning [MCTS_Node] standard.

        ## Args:
            `as_child_of_node: MCTS_Node`: A node in the tree (below root), whose s1 relevant nodes need to be returned.\\

        ## Raises:
            `ValueError`: If the `as_child_of_node` is root or one of root's children.
        """
        if as_child_of_node.is_root:
            raise ValueError("S1 cannot be used to generate children of root node.")

        return_nodes = []
        current = as_child_of_node
        while not current.is_root:
            return_nodes.append(current)
            if current.parent:
                current = current.parent
        return return_nodes[::-1]  # Return trace from root to current node.

    def _get_e1_nodes(self, as_child_of_node: MCTS_Node) -> list[MCTS_Node]:
        """
        The algorithms of an e1 prompt (reference `expand` and
        `get_offspring`): one random node from the subtree of each root
        child (the child and its descendants), then `randint(2,
        e1_max_parents)` of those, drawn with replacement (at most as many
        as there are root children).

        ## Args:
            `as_child_of_node: MCTS_Node`: Always the root node.

        ## Returns:
            `list[MCTS_Node]`: The algorithms to show in the prompt.
        ## Raises:
            ValueError: If `as_child_of_node != root`.
        """
        if not as_child_of_node.is_root:
            raise ValueError(
                "E1 Mutation is only applicable on depth = 1, i.e. for root node."
            )
        pool = [
            random.choice(self._subtree(child)) for child in as_child_of_node.children
        ]
        if not pool:
            return []
        count = min(random.randint(2, max(2, self.e1_max_parents)), len(pool))
        return random.choices(pool, k=count)

    def _get_e2_nodes(self, as_child_of_node: MCTS_Node) -> list[MCTS_Node]:
        """
        The algorithms of an e2 prompt for a child of `as_child_of_node`
        (reference `get_offspring`): one node of the elite set other than
        the parent, drawn with weight `1 / (rank + 1 + n)` (rank 0 = best),
        followed by the parent. The prompt asks for an algorithm similar to
        the last one (the parent) and inspired by the first.

        ## Args:
        `as_child_of_node: MCTS_Node`: The parent, a non-root node.

        ## Returns:
        `[MCTS_Node]`: `[elite, parent]`, or `[parent]` while the elite set
        holds no other node.

        ## Raises:
        `ValueError`: If `as_child_of_node` is the root.
        """
        if as_child_of_node.is_root:
            raise ValueError("E2 cannot be used to generate child of root node.")
        others = [node for node in self.elite() if node is not as_child_of_node]
        if not others:
            return [as_child_of_node]
        n = len(others)
        weights = [1 / (rank + 1 + n) for rank in range(n)]
        return random.choices(others, weights=weights, k=1) + [as_child_of_node]

    def _subtree(self, node: MCTS_Node) -> list[MCTS_Node]:
        """`node` and all its descendants."""
        nodes, stack = [], [node]
        while stack:
            current = stack.pop()
            nodes.append(current)
            stack.extend(current.children)
        return nodes

    def elite(self) -> list[MCTS_Node]:
        """The elite set E of the reference (`population_management`): the
        `elite_size` best nodes of the tree with distinct fitness values,
        best first. Failed candidates are not in the tree."""
        minimisation = not self.maximisation

        def compare(a: MCTS_Node, b: MCTS_Node) -> int:
            if is_better(a.fitness, b.fitness, minimisation):
                return -1
            if is_better(b.fitness, a.fitness, minimisation):
                return 1
            return 0

        nodes = [
            node
            for child in self.root.children
            for node in self._subtree(child)
            if node.fitness_is_valid()
        ]
        nodes.sort(key=functools.cmp_to_key(compare))
        elite: list[MCTS_Node] = []
        for node in nodes:
            if all(node.fitness != other.fitness for other in elite):
                elite.append(node)
                if len(elite) == self.elite_size:
                    break
        return elite

    # endregion

    # region MCTS Methods.
    def _relevant_nodes(self, approach: str, parent: MCTS_Node) -> list[MCTS_Node]:
        """The nodes the prompt of `approach` needs for a child of `parent`."""
        match approach:
            case "i1":
                return []
            case "e1":
                return self._get_e1_nodes(parent)
            case "e2":
                return self._get_e2_nodes(parent)
            case "m1":
                return self._get_m1_nodes(parent)
            case "m2":
                return self._get_m2_nodes(parent)
            case "s1":
                return self._get_s1_nodes(parent)
        raise ValueError(f"Unknown approach {approach}.")

    def _record_failed_generation(
        self, approach: str, parent: MCTS_Node, error: Exception
    ):
        """Charge one evaluation for a node the LLM failed to generate.

        The failure is logged as a failed candidate (worst fitness) when
        the problem has a logger, so the log holds one entry per
        evaluation of the budget.
        """
        self.eval_remain -= 1
        self.failed_generations += 1
        message = f"LLM failure while generating a {approach} node: {error!r}"
        print(f"\t{message}")
        failed = Solution(code="", operator=approach)
        failed.parent_ids = [] if parent.is_root else [parent.id]
        failed.set_scores(self.problem.failure_fitness(), message, message)
        logger = getattr(self.problem, "logger", None)
        if logger is not None:
            logger.log_individual(failed)

    def grow(
        self, parent: MCTS_Node, approach: str, max_tries: int | None = None
    ) -> MCTS_Node | None:
        """Generate, evaluate and add one child of `parent` by `approach`.

        As in the reference (`evolve_algorithm`), a candidate that fails is
        discarded and the operator is tried again, at most `max_tries` times
        (`self.max_tries` when None). Every try uses one evaluation, also
        when the LLM fails to produce the node. A valid child is added to
        the tree and back-propagated at once.

        ## Args:
            `parent: MCTS_Node`: The node that gets the child.
            `approach: str`: One of i1, e1, e2, m1, m2, s1.
            `max_tries: int | None`: Maximum number of tries.

        ## Returns:
            `MCTS_Node | None`: The new child, or None when all tries failed
            or the budget is used.
        """
        max_tries = self.max_tries if max_tries is None else max_tries
        for _ in range(max_tries):
            if self.eval_remain <= 0:
                return None
            relevant_nodes = self._relevant_nodes(approach, parent)
            try:
                node = self._get_new_node(
                    approach, relevant_nodes, depth=parent.depth + 1
                )
            except Exception as e:
                self._record_failed_generation(approach, parent, e)
                continue
            node.parent_ids = [] if parent.is_root else [parent.id]
            node = self.simulate(node)
            print(f"\t{approach} node {node.id}: fitness {node.fitness}")
            if node.Q is None:
                continue  # Failed candidate: not added to the tree.
            parent.add_child(node)
            self.backpropogate(node)
            return node
        return None

    def initialise(self, initial_node_count: int | None = None):
        """
        Initialises the tree with `initial_node_count` valid root children:
        the first from i1, the others from e1 on the children so far.

        As in the reference (`get_algorithm`), a failed candidate is
        replaced until the count is reached or the budget is used.

        ## Args:
            `initial_node_count: int | None` Number of initial nodes;
            `self.initial_node_count` (4) when None.

        ## Returns:
            `None`: Inline algorithm, changes the data-structure, but returns nothing.
        """
        if initial_node_count is None:
            initial_node_count = self.initial_node_count
        while len(self.root.children) < initial_node_count and self.eval_remain > 0:
            approach = "e1" if self.root.children else "i1"
            self.grow(self.root, approach, max_tries=1)

    def simulate(self, node: MCTS_Node):
        """
        Evaluate the node, and set it's fitness value based on the performance of the algorithm.

        ## Args:
        `node: MCTS_Node`: A node that is being simulated; to evaluate the performance.

        ## Returns:
            `MCTS_Node`: The evaluated node; `Q` is None if it failed.

        """
        if self.eval_remain <= 0:
            # Safety net: never evaluate beyond the budget. The node keeps
            # Q = None, so the selection treats it as least attractive.
            return node
        self.eval_remain -= 1
        # Evaluate a copy without tree links: pickling a node carries its
        # parent and children, so the whole tree would otherwise be sent to
        # the evaluation subprocess. copy_attributes restores the links.
        detached = copy.copy(node)
        detached.parent = None
        detached.children = []
        new_node = self.problem(detached)
        if new_node is detached:
            # Evaluated in place: carry the results back to the tree node.
            for key, value in vars(detached).items():
                if key not in ("parent", "children"):
                    setattr(node, key, value)
            new_node = node
        else:
            new_node.copy_attributes(node)

        if math.isnan(new_node.fitness) or math.isinf(new_node.fitness):
            new_node.Q = None
            return new_node
        new_node.Q = new_node.fitness
        self.q_min = safe_min([self.q_min, new_node.Q])
        self.q_max = safe_max([self.q_max, new_node.Q])
        if is_better(
            new_node.fitness, self.best_solution.fitness, not self.maximisation
        ):
            self.best_solution = new_node
        return new_node

    def needs_widening(self, node: MCTS_Node) -> bool:
        """Progressive widening criterion (paper Eq. 4, reference code):
        `int(N(node) ** alpha) > #children`, within `max_children` if set."""
        if self.max_children is not None and len(node.children) >= self.max_children:
            return False
        return int(node.visit**self.alpha) > len(node.children)

    def selection(self) -> tuple[list[MCTS_Node], MCTS_Node]:
        """
        Descend from the root to the child with the highest UCT while the
        node has children and its depth is below `max_depth`, widening
        every node on the path that meets the progressive widening
        criterion (e1 at the root, e2 elsewhere). As in the reference, the
        child to descend to is chosen before the node is widened.

        ## Returns:
        The function returns a tuple of [MCTS_Node], and MCTS_Node, which is to be interpreted as:\\
            `expanded_node : [MCTS_Node]`: The valid nodes added by progressive widening.\\
            `selected_node : MCTS_Node`: The node selected for expansion.
        """
        current = self.root
        expanded_nodes = []
        while current.children and current.depth < self.max_depth:
            # uct() is higher-is-better in both directions.
            best_child = max(current.children, key=self.uct)
            if self.eval_remain > 0 and self.needs_widening(current):
                approach = "e1" if current.is_root else "e2"
                node = self.grow(current, approach)
                if node is not None:
                    expanded_nodes.append(node)
            current = best_child
        return expanded_nodes, current

    def expansion(self, on_node: MCTS_Node) -> list[MCTS_Node]:
        """
        Expansion phase of MCTS-AHD: apply e2 once, m1 and m2 k times each
        and s1 once (2k + 2 operators, in the reference's order). s1 is
        skipped when the path from the root holds a single algorithm, as
        in the reference. Each node is evaluated and back-propagated
        before the next one is generated; the expansion stops when the
        budget is used.

        ## Args:
        `on_node: MCTS_Node`: A non-root node to expand (a leaf, or a node
        at the depth limit).

        ## Returns:
        `list[MCTS_Node]`: The valid children added.

        ## Raises:
        ValueError: if `on_node` is the root node.
        """
        if on_node.is_root:
            raise ValueError("Expansion does not work on the root node.")

        approaches = (
            ["e2"]
            + ["m1"] * self.expansion_factor
            + ["m2"] * self.expansion_factor
            + ["s1"]
        )
        added = []
        for approach in approaches:
            if self.eval_remain <= 0:
                break
            if approach == "s1" and len(self._get_s1_nodes(on_node)) < 2:
                continue
            node = self.grow(on_node, approach)
            if node is not None:
                added.append(node)
        return added

    def backpropogate(self, node: MCTS_Node):
        """
        Backpropagate the subtree fitness from leaf node to root node, for determining next expoloration.

        ## Args:
        `node: MCTS_Node` : A node to iteratively start score back-propagation from.

        ## Returns:
            `None`: Function is an inplace mutation on MCTS_Node objects, and returns/throws nothing.
        """
        if node.Q is not None and node.Q not in self.rank_list:
            self.rank_list.append(node.Q)
            self.rank_list.sort()

        parent = node.parent
        while parent is not None:
            child_Qs = (child.Q for child in parent.children)
            best_child_Q = (
                safe_max(child_Qs) if self.maximisation else safe_min(child_Qs)
            )
            if parent.Q is not None and best_child_Q is not None:
                parent.Q = (
                    parent.Q * (1 - self.discount_factor)
                    + best_child_Q * self.discount_factor
                )
            parent.visit += 1
            parent = parent.parent

    # endregion
    # region UCT

    def exploration_constant(self) -> float:
        """lambda = lambda_0 * (1 - t / budget) after t evaluations (Eq. 7):
        decays linearly from lambda_0 to 0 over the budget."""
        if self.budget <= 0:
            return 0.0
        return self.lambda_0 * max(self.eval_remain, 0) / self.budget

    def uct(self, node: MCTS_Node) -> float:
        """
        UCT score of a node (paper Eq. 3/5 with Eq. 7):
        `(Q - q_min) / (q_max - q_min) + lambda * sqrt(ln(N_parent + 1) / N_node)`.
        For minimisation the normalised term is `(q_max - Q) / (q_max - q_min)`.

        ## Args:
            `node: MCTS_Node`: A non-root node that needs to be scored.

        ## Returns:
            `float`: The UCT score; higher is more promising in both
            optimisation directions (``-inf`` for nodes without a valid Q).
        """
        uct = 0
        if node.Q is None or self.q_max is None or self.q_min is None:
            # Unevaluated or failed nodes are the least attractive; the
            # selection always takes the highest UCT.
            return float("-inf")
        if self.q_max > self.q_min:
            # Normalised exploitation term, higher is better in both
            # optimisation directions.
            if self.maximisation:
                uct = (node.Q - self.q_min) / (self.q_max - self.q_min)
            else:
                uct = (self.q_max - node.Q) / (self.q_max - self.q_min)
        if node.parent:
            return uct + self.exploration_constant() * math.sqrt(
                math.log(node.parent.visit + 1) / max(node.visit, 1)
            )
        return 0

    # endregion
    # region Tree Printer.
    def print_tree(
        self,
        root,
        get_label=lambda n: f"({n.approach}) Node(id:{n.id}, Q={n.Q}, N={n.visit}, depth={n.depth})",
        prefix="",
    ):
        """
        Recursively print the MCTS tree to the console in a readable text format.
        """
        print(
            prefix + "└── " + get_label(root),
            f"(uct:{self.uct(root)})",
            f"{'*' if root.is_root else ''}",
        )
        child_count = len(root.children)
        for i, child in enumerate(root.children):
            is_last = i == child_count - 1
            branch = "└── " if is_last else "├── "
            new_prefix = prefix + ("    " if is_last else "│   ")
            self.print_tree(child, get_label, new_prefix)

    # endregion

    # region Runner.
    def run(self):
        print("Started MCTS-AHD solver.")

        self.initialise()

        print(f"Initialised with {len(self.root.children)} nodes.")

        iteration = 1
        while self.eval_remain > 0:
            print(f"Q_min = {self.q_min}, Q_max = {self.q_max}.")
            self.print_tree(self.root)

            print(f"Iteratrion # {iteration}.")

            progressive_widening_nodes, selected_node = self.selection()
            print(f"Selected Node: {selected_node}")
            if self.eval_remain <= 0:
                break
            if selected_node.is_root:
                # No valid root child yet (cannot happen after a complete
                # initialisation): keep initialising.
                self.initialise()
                continue
            expanded_nodes = self.expansion(selected_node)

            print(
                f"Added {len(progressive_widening_nodes)} progressive widening nodes, {len(expanded_nodes)} expansion nodes."
            )
            print(f"\tBudget remaining {self.eval_remain}.")

            iteration += 1

        print(f"Total iterations: {iteration}.")
        print(
            "--------------------------------------------------------------------------------------------------------------"
        )
        return self.best_solution

    # endregion


# region iohblade Wrapper.
class MCTS_Method(Method):
    def __init__(
        self,
        llm: LLM,
        budget: int,
        lambda_0: float = 0.1,
        alpha: float = 0.5,
        maximisation: bool = True,
        max_children: int | None = None,
        expansion_factor: int = 2,
        max_depth: int = 10,
        initial_node_count: int = 4,
        max_tries: int = 3,
        elite_size: int = 10,
        e1_max_parents: int = 5,
    ):
        """
        MCTS-AHD method wrapper for adding it to iohblade/methods; see
        `MCTS` for the search.

        ## Args:
        `llm:iohblade.LLM` Any LLM model from `iohblade.llm.py`.\\
        `buget: int`: Number of evaluations allowed for the method.\\
        `lambda_0: float`: The initial exploration constant λ_0 of the UCT;
        it decays linearly to 0 over the budget.\\
        `alpha: float`: Progressive-widening exponent α.\\
        `maximisation: bool`: The direction of optimisation; set from the
        problem when the method runs.\\
        `max_children: int | None`: Optional cap on progressive widening;
        None (default) means no cap, as in the paper.\\
        `expansion_factor: int` Number of m1 and m2 mutations allowed during the expansion phase.\\
        `max_depth: int`: Depth limit of the selection.\\
        `initial_node_count: int`: Number of initial root children N_I.\\
        `max_tries: int`: Tries per operator application.\\
        `elite_size: int`: Size of the elite set that e2 draws from.\\
        `e1_max_parents: int`: Most algorithms in an e1 prompt.
        """
        super().__init__(llm, budget, name="MCTS_AHD")
        self.lambda_0 = lambda_0
        self.alpha = alpha
        self.maximisation = maximisation
        self.max_children = max_children
        self.expansion_factor = expansion_factor
        self.max_depth = max_depth
        self.initial_node_count = initial_node_count
        self.max_tries = max_tries
        self.elite_size = elite_size
        self.e1_max_parents = e1_max_parents
        sig = inspect.signature(self.__init__)
        self.init_params = {
            k: getattr(self, k)
            for k in sig.parameters
            if k not in ("self", "name", "budget", "llm")
        }

    def __call__(self, problem: Problem):
        """
        Executes search using MCTS_AHD optimiser.

        Returns:
            Solution: The best solution found.
        """

        # Get optimisation direction/ set default as maximisaiton.
        minimisation = getattr(problem, "minimisation", False)
        self.maximisation = not minimisation

        self.mcts_instance = MCTS(
            self.llm,
            problem,
            self.budget,
            self.lambda_0,
            self.alpha,
            self.maximisation,
            self.max_children,
            self.expansion_factor,
            max_depth=self.max_depth,
            initial_node_count=self.initial_node_count,
            max_tries=self.max_tries,
            elite_size=self.elite_size,
            e1_max_parents=self.e1_max_parents,
        )
        try:
            return self.mcts_instance.run()
        except Exception as e:
            # LLM failures are handled per node; anything else is a bug.
            # Return the best so far, but do not end the run silently.
            traceback.print_exc()
            used = self.budget - self.mcts_instance.eval_remain
            warnings.warn(
                f"MCTS-AHD stopped after {used}/{self.budget} evaluations: {e!r}"
            )
            return self.mcts_instance.best_solution

    def to_dict(self):
        """
        Returns a dictionary representation of the method including all parameters.

        Returns:
            dict: Dictionary representation of the method.
        """
        kwargs = dict(self.init_params)
        return {
            "method_name": self.name if self.name != None else "MCTS_AHD",
            "budget": self.budget,
            "kwargs": kwargs,
        }

    # endregion

    # region Database Logger:
    def get_config(self) -> dict[str, Any]:
        config = {
            "lambda_0": self.lambda_0,
            "alpha": self.alpha,
            "max_children": self.max_children,
            "expansion_factor": self.expansion_factor,
            "max_depth": self.max_depth,
            "initial_node_count": self.initial_node_count,
            "max_tries": self.max_tries,
            "budget": self.budget,
            "minimisation": not self.maximisation,
        }

        return {
            "name": "MCTS_AHD",
            "source": "https://github.com/XAI-liacs/BLADE/tree/main/iohblade/methods/mcts_ahd",
            "config": config,
        }


# endregion

if __name__ == "__main__":
    from iohblade.llm import Dummy_LLM

    llm = Dummy_LLM()
    mcts_ahd = MCTS_Method(
        llm,
        10,
    )
    config = mcts_ahd.get_config()
    for key, value in config.items():
        print(
            f"=============================={key}============================================="
        )
        print(value)
