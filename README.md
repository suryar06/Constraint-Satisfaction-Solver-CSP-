# CSP AI Solver (Flask)

This project is a small web app that solves **Constraint Satisfaction Problems** using a **backtracking** CSP solver.

## Features

- Map Coloring (regions must have different colors)
- N-Queens (no queens share row/column/diagonal)
- Explainable output: constraints list + "All constraints satisfied"
- Bonus: node count + "AI is solving..." animation + Reset button

## Run

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Start the server (from inside `csp-ai/`):
   ```bash
   python app.py
   ```
3. Open:
   - http://localhost:5000

## API

- `POST /api/solve`
  - Body: `{ "problem": "map" | "nqueens", "n_queens": 4|8 }`
  - Response: JSON with `solution`, `node_count`, and explainability fields.

