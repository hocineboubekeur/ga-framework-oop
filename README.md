# Generic Object-Oriented Genetic Algorithm Framework

Third-year engineering project, Python 3.10+.
One engine, `GeneticAlgorithm`, solves very different problems without changing a single line of its code.

## Team Roster

| # | Member | Role | Assigned Scope |
|---|---|---|---|
| **1** | **Boubekeur Hocine** *(Group Representative)* | Core Engine, Shared Contracts, D1 Architecture & UML | `ga_framework/core/`, `base.py`, `docs/D1_architecture.md`, `docs/uml/`, `ga_framework/tests/test_engine.py` |
| **2** | **Esseghir Rayan** | Chromosomes & Variation Operators | `ga_framework/chromosomes/`, `ga_framework/operators/{crossover,mutation}.py`, `ga_framework/tests/test_chromosomes.py` |
| **3** | **Bachouche Rymene** | Selection, Replacement, Local Search, Pareto, Benchmarks, Demo & Examples | `ga_framework/operators/{__init__,selection,replacement,local_search,pareto}.py`, `ga_framework/problems/{rosenbrock,tsp,feature_selection,system_id,penalty,multi_objective}.py`, `demo/live_demo.py`, `examples/`, `ga_framework/tests/{test_operators,test_problems}.py` |
| **4** | **Djemaa Moncef** | Domain A1: Classical Substitution Cipher Cryptanalysis | `ga_framework/problems/substitution_cipher.py`, `ga_framework/problems/data/reference_english.txt`, `docs/D3_scientific_application.md`, cipher studies |
| **5** | **Attallah Nada** | Statistics, Visualizations, Experimental Studies, D4/D5 & Final Report | `ga_framework/utils/`, `experiments/`, `results/`, `ga_framework/tests/test_statistics.py`, `docs/{D4_experimental_report.md,D5_defense_guide.md,GA_Framework_Report.*}` |

## Install and check

```bash
pip install -r requirements.txt
python -m pytest                  # unit tests, 161 tests, about 5 seconds
python demo/live_demo.py          # live demo, about 15 seconds
```

Run every command from this folder (the one that contains `ga_framework/`).
On Windows, write `py` (or `py -3.11`) instead of `python`.

## First example

```python
from ga_framework import GeneticAlgorithm, StagnationCriterion
from ga_framework.operators import (
    ElitistReplacement, OrderCrossover, SwapMutation, TournamentSelection,
)
from ga_framework.problems import TSPProblem

ga = GeneticAlgorithm(
    problem=TSPProblem.random_cities(20),
    population_size=120,
    selection=TournamentSelection(tournament_size=3),
    crossover=OrderCrossover(probability=0.85),
    mutation=SwapMutation(probability=0.05),
    replacement=ElitistReplacement(elitism_rate=0.05),
    stopping_criterion=StagnationCriterion(patience=50, max_generations=500),
    minimize=True,
    seed=42,
)
result = ga.run()
print(f"Optimal Tour Distance: {result.best_fitness:.2f}")
```

## Where is each deliverable?

| Deliverable | Where |
|---|---|
| D1 – Architecture, UML, design questions | `docs/D1_architecture.md`, `docs/uml/` |
| D2 – Python framework | `ga_framework/`, tests in `ga_framework/tests/` |
| D3 – Scientific application (cipher) | `docs/D3_scientific_application.md`, `ga_framework/problems/substitution_cipher.py` |
| D4 – Experimental report | `docs/D4_experimental_report.md`, `experiments/`, `results/` |
| D5 – Presentation | `demo/live_demo.py`, `docs/D5_defense_guide.md` |
| D1 + D3 + D4 in one document | `docs/GA_Framework_Report.docx` and `.pdf` |

## Project structure

```
ga_framework/
├── core/          engine.py, population.py, individual.py, stopping.py, result.py
│                  + variants.py (the 5 GA variants)
├── chromosomes/   base.py, binary.py, real.py, integer.py, permutation.py
├── operators/     selection.py, crossover.py, mutation.py, replacement.py
│                  + parameter_control.py (adaptive), local_search.py (hybrid),
│                    compatibility.py, pareto.py (NSGA-II bonus)
├── problems/      base.py, rosenbrock.py, tsp.py, feature_selection.py, system_id.py
│                  + substitution_cipher.py (main application), penalty.py, multi_objective.py
├── utils/         visualization.py, statistics.py + randomness.py
└── tests/         test_chromosomes.py, test_operators.py, test_engine.py
                   + test_problems.py, test_statistics.py
experiments/       the 6 studies: python experiments/run_all.py
results/           tables (CSV) and figures (PNG) created by the studies
examples/          4 extensions written WITHOUT touching the package
demo/              live_demo.py
docs/              D1, D3, D4, D5 and the UML diagrams
```

## In which order should I read the code?

1. `chromosomes/base.py`, then `binary.py`: what a solution is.
2. `core/individual.py`, `core/population.py`: solution + fitness, then the group.
3. `problems/base.py`, then `rosenbrock.py`: how a problem is described.
4. `operators/selection.py`, `crossover.py`, `mutation.py`, `replacement.py`.
5. `core/result.py`, `core/stopping.py`.
6. `core/engine.py`: only the method `run()` first. The 10 steps of the specification are written as comments.
7. `core/variants.py`: how the five variants are built.
8. `problems/substitution_cipher.py`: our main application.

## Reproduce the experiments

```bash
python experiments/run_all.py        # everything, 30 to 60 minutes
python experiments/run_all.py 3 4    # only studies 3 and 4
python experiments/make_slide_figure.py   # figure of the defense slides
```

All runs use the seeds 0 to 29, so the fitness values are the same at each execution. Only the execution times change.

## Sources of the data

- Language model: *Persuasion* (Jane Austen) and *Alice's Adventures in Wonderland* (Lewis Carroll), public domain, Project Gutenberg texts distributed by NLTK.
- Secret message: opening of *Moby Dick* (Herman Melville), public domain, same source.
- Feature selection: Breast Cancer Wisconsin dataset, included in scikit-learn.
