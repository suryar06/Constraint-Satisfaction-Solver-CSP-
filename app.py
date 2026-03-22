from __future__ import annotations

import itertools
from typing import Any, Callable

from flask import Flask, jsonify, render_template, request

app = Flask(__name__)


# -----------------------------
# Generic CSP solver (Backtracking)
# -----------------------------

ConstraintFn = Callable[[str, Any, str, Any], bool]


def is_valid_assignment(
    csp: dict[str, Any],
    assignment: dict[str, Any],
    var: str,
    value: Any,
) -> bool:
    """
    Check whether assigning `var = value` violates any constraints with already-assigned neighbors.
    """
    constraint_fn: ConstraintFn = csp["constraint_fn"]
    neighbors: dict[str, list[str]] = csp["neighbors"]

    # Side-effect free: we only consult already-assigned neighbor values.
    for nb in neighbors.get(var, []):
        if nb in assignment:
            if not constraint_fn(var, value, nb, assignment[nb]):
                return False
    return True


def _select_unassigned_variable(csp: dict[str, Any], assignment: dict[str, Any]) -> str:
    """
    MRV (Minimum Remaining Values): pick the unassigned variable with the smallest feasible domain
    (based on current partial assignment).
    """
    variables: list[str] = csp["variables"]
    domain: dict[str, list[Any]] = csp["domains"]

    best_var = None
    best_count = None

    for var in variables:
        if var in assignment:
            continue

        # Count how many domain values remain consistent with current assignments
        feasible = 0
        for value in domain[var]:
            if _value_consistent(csp, assignment, var, value):
                feasible += 1

        if best_count is None or feasible < best_count:
            best_var = var
            best_count = feasible

    # In a consistent CSP, there should always be some unassigned variable.
    if best_var is None:
        raise RuntimeError("No unassigned variable found; CSP might already be complete.")

    return best_var


def _value_consistent(
    csp: dict[str, Any],
    assignment: dict[str, Any],
    var: str,
    value: Any,
) -> bool:
    """
    Helper to check consistency without mutating the caller's assignment.
    """
    return is_valid_assignment(csp=csp, assignment=assignment, var=var, value=value)


def backtracking_solver(
    csp: dict[str, Any],
    assignment: dict[str, Any] | None = None,
    *,
    steps: list[dict[str, Any]] | None = None,
    max_steps: int = 120,
    node_counter: dict[str, int] | None = None,
) -> dict[str, Any] | None:
    """
    Standard backtracking search with constraint checks before assignment.
    Returns a complete assignment if found, else None.
    """
    if assignment is None:
        assignment = {}
    if steps is None:
        steps = []
    if node_counter is None:
        node_counter = {"count": 0}

    variables: list[str] = csp["variables"]

    # Node = a state in the search tree (partial assignment).
    node_counter["count"] += 1
    if len(assignment) == len(variables):
        return dict(assignment)

    var = _select_unassigned_variable(csp, assignment)
    for value in csp["domains"][var]:
        # Constraint check before we "commit" the assignment.
        if not _value_consistent(csp, assignment, var, value):
            continue

        if len(steps) < max_steps:
            steps.append({"type": "assign", "var": var, "value": value, "partial_size": len(assignment) + 1})

        assignment[var] = value
        result = backtracking_solver(
            csp,
            assignment,
            steps=steps,
            max_steps=max_steps,
            node_counter=node_counter,
        )
        if result is not None:
            return result

        # Backtrack
        if len(steps) < max_steps:
            steps.append({"type": "backtrack", "var": var, "value": value, "partial_size": len(assignment)})
        assignment.pop(var, None)

    return None


def get_solution(problem: str, *, n_queens: int = 8) -> dict[str, Any]:
    """
    Build the CSP (variables, domains, constraints) for the selected problem, solve it,
    and return a JSON-serializable result including explainable info.
    """

    problem = (problem or "").strip().lower()
    if problem not in {
        "map",
        "map coloring",
        "map_coloring",
        "nqueens",
        "n-queens",
        "n queens",
        "n_queens",
        "sudoku",
        "sudoku4x4",
        "sudoku-4x4",
        "sudoku 4x4",
        "sudoku_4x4",
    }:
        return {"success": False, "error": "Unknown problem."}

    if "map" in problem:
        csp, meta = build_map_coloring_csp()
    elif "sudoku" in problem:
        csp, meta = build_sudoku_4x4_csp()
    else:
        csp, meta = build_n_queens_csp(n=n_queens)

    steps: list[dict[str, Any]] = []
    node_counter = {"count": 0}
    assignment = backtracking_solver(csp, steps=steps, max_steps=400, node_counter=node_counter)

    success = assignment is not None

    constraints_satisfied = success and verify_all_constraints_satisfied(csp, assignment)

    return {
        "success": success,
        "problem": meta["problem_label"],
        "variables": csp["variables"],
        "solution": assignment,
        "constraints_satisfied": constraints_satisfied,
        "constraints_list": meta["constraints_list"],
        "node_count": node_counter["count"],
        "steps": steps,
        "solution_metadata": meta["solution_metadata"],
    }


def verify_all_constraints_satisfied(csp: dict[str, Any], assignment: dict[str, Any]) -> bool:
    constraint_fn: ConstraintFn = csp["constraint_fn"]
    variables: list[str] = csp["variables"]
    neighbors: dict[str, list[str]] = csp["neighbors"]

    # Check only neighbor/constraint edges.
    for a in variables:
        for b in neighbors.get(a, []):
            # Avoid duplicate checks by enforcing an ordering.
            if str(a) < str(b):
                if not constraint_fn(a, assignment[a], b, assignment[b]):
                    return False
    return True


# -----------------------------
# Problem definitions (Variables, Domains, Constraints)
# -----------------------------


def build_map_coloring_csp() -> tuple[dict[str, Any], dict[str, Any]]:
    """
    Simple demo "map" as regions in a graph.
    Regions:
      A, B, C, D, E, F (>= 4 regions required)
    Constraints:
      Adjacent regions must have different colors.
    """
    variables = ["A", "B", "C", "D", "E", "F"]
    colors = ["Red", "Green", "Blue", "Yellow"]  # 4-color domain

    # Adjacency graph (pairs must differ).
    edges = [
        ("A", "B"),
        ("A", "C"),
        ("B", "C"),
        ("B", "D"),
        ("C", "E"),
        ("D", "E"),
        ("D", "F"),
        ("E", "F"),
        ("C", "D"),  # add more adjacency to make it non-trivial
    ]

    neighbors: dict[str, list[str]] = {v: [] for v in variables}
    for u, v in edges:
        neighbors[u].append(v)
        neighbors[v].append(u)

    def constraint_fn(v1: str, val1: Any, v2: str, val2: Any) -> bool:
        # Only enforce "not equal" if (v1,v2) are adjacent; otherwise allow.
        # Since we generate neighbors from edges, we can treat it as adjacency-based.
        return val1 != val2

    domains = {v: list(colors) for v in variables}

    constraints_list = [f"Region {u} != Region {v}" for (u, v) in edges]

    return (
        {
            "variables": variables,
            "domains": domains,
            "neighbors": neighbors,
            "constraint_fn": constraint_fn,
        },
        {
            "problem_label": "Map Coloring",
            "constraints_list": constraints_list,
            "solution_metadata": {
                "colors": colors,
                # The frontend uses these region rectangles for visualization.
                "regions_layout": {
                    "A": {"x": 40, "y": 20, "w": 120, "h": 80},
                    "B": {"x": 180, "y": 20, "w": 120, "h": 80},
                    "C": {"x": 110, "y": 110, "w": 120, "h": 90},
                    "D": {"x": 10, "y": 110, "w": 120, "h": 90},
                    "E": {"x": 250, "y": 110, "w": 120, "h": 90},
                    "F": {"x": 140, "y": 210, "w": 120, "h": 80},
                },
            },
        },
    )


def build_n_queens_csp(n: int = 8) -> tuple[dict[str, Any], dict[str, Any]]:
    """
    N-Queens:
      Variables: one per row, Var=r -> value=col.
      Domains: columns 0..n-1.
      Constraints:
        - No two queens share the same column.
        - No two queens share the same diagonal.
    """
    if n not in (4, 8):
        n = 8

    variables = [str(r) for r in range(n)]
    domains = {str(r): list(range(n)) for r in range(n)}
    neighbors: dict[str, list[str]] = {v: [] for v in variables}

    edges = [(i, j) for i in range(n) for j in range(i + 1, n)]
    for i, j in edges:
        a = str(i)
        b = str(j)
        neighbors[a].append(b)
        neighbors[b].append(a)

    def constraint_fn(v1: str, val1: Any, v2: str, val2: Any) -> bool:
        # v1 and v2 are row indices as strings.
        r1 = int(v1)
        r2 = int(v2)
        c1 = int(val1)
        c2 = int(val2)

        # Same column forbidden
        if c1 == c2:
            return False

        # Same diagonal forbidden:
        # If abs(r1-r2) == abs(c1-c2) then they share a diagonal.
        if abs(r1 - r2) == abs(c1 - c2):
            return False

        return True

    constraints_list = [
        "No two queens share the same column",
        "No two queens share the same diagonal",
        "Exactly one queen per row",
    ]

    return (
        {
            "variables": variables,
            "domains": domains,
            "neighbors": neighbors,
            "constraint_fn": constraint_fn,
        },
        {
            "problem_label": f"N-Queens ({n}x{n})",
            "constraints_list": constraints_list,
            "solution_metadata": {
                "n": n,
            },
        },
    )


def build_sudoku_4x4_csp() -> tuple[dict[str, Any], dict[str, Any]]:
    """
    4x4 Sudoku CSP demo:
      - Variables: each cell (row, col)
      - Domains: {1,2,3,4} reduced by given clues
      - Constraints: all-different for each row/column/2x2 block

    Uses a fixed puzzle to keep the UI simple for presentation.
    """
    n = 4
    block = 2
    symbols = [1, 2, 3, 4]

    # 0 means "empty".
    puzzle = [
        [1, 0, 0, 4],
        [0, 4, 0, 0],
        [0, 1, 4, 0],
        [4, 0, 0, 1],
    ]

    variables: list[str] = []
    domains: dict[str, list[int]] = {}
    neighbors: dict[str, list[str]] = {}

    for r in range(n):
        for c in range(n):
            var = f"r{r}c{c}"
            variables.append(var)
            neighbors[var] = []

            given = puzzle[r][c]
            if given in symbols:
                domains[var] = [given]
            else:
                domains[var] = list(symbols)

    # Add edges for all-different constraints within each unit.
    edges: set[tuple[str, str]] = set()

    def add_unit(cells: list[str]) -> None:
        for i in range(len(cells)):
            for j in range(i + 1, len(cells)):
                edges.add((cells[i], cells[j]))

    # Rows
    for r in range(n):
        add_unit([f"r{r}c{c}" for c in range(n)])

    # Columns
    for c in range(n):
        add_unit([f"r{r}c{c}" for r in range(n)])

    # Blocks
    for br in range(0, n, block):
        for bc in range(0, n, block):
            unit: list[str] = []
            for r in range(br, br + block):
                for c in range(bc, bc + block):
                    unit.append(f"r{r}c{c}")
            add_unit(unit)

    for a, b in edges:
        neighbors[a].append(b)
        neighbors[b].append(a)

    def constraint_fn(v1: str, val1: Any, v2: str, val2: Any) -> bool:
        # Neighbor cells must be different.
        return val1 != val2

    # Build detailed, explicit constraints like: r0c0 != r0c1
    # (Useful for the "Explainable output" section.)
    pair_set: set[tuple[str, str]] = set()
    for a, b in edges:
        x, y = (a, b) if str(a) < str(b) else (b, a)
        pair_set.add((x, y))

    constraints_list = [f"{a} != {b}" for (a, b) in sorted(pair_set, key=lambda t: (t[0], t[1]))]

    return (
        {
            "variables": variables,
            "domains": domains,
            "neighbors": neighbors,
            "constraint_fn": constraint_fn,
        },
        {
            "problem_label": "Sudoku (4x4)",
            "constraints_list": constraints_list,
            "solution_metadata": {
                "n": n,
                "block": block,
                "puzzle": puzzle,
            },
        },
    )


# -----------------------------
# Flask routes
# -----------------------------


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.post("/api/solve")
def api_solve():
    payload = request.get_json(silent=True) or {}
    problem = payload.get("problem", "")
    n_queens = payload.get("n_queens", 8)
    try:
        n_queens = int(n_queens)
    except (TypeError, ValueError):
        n_queens = 8

    result = get_solution(problem, n_queens=n_queens)
    return jsonify(result)


if __name__ == "__main__":
    # For local demo / presentation.
    app.run(host="0.0.0.0", port=5000, debug=True)

