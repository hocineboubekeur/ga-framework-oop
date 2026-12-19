# Generic Object-Oriented Genetic Algorithm Framework (`ga_framework`)

OOP project built from scratch in Python (3.10+) using only the permitted scientific libraries: `numpy`, `scipy`, `matplotlib`, `scikit-learn`, and `pytest`.

- **Primary Theme:** Domain A1 — Classical Substitution Cipher Cryptanalysis *(educational only)*
- **Live-Demo Benchmarks:** Rosenbrock (`Real`), Feature Selection (`Binary`), TSP (`Permutation`)

## Team Roster & Branches

| # | Member | Role | Branch | Assigned Files |
|---|---|---|---|---|
| **1** | **Boubekeur Hocine** | Core Engine & Architect | `feat/core-engine` | `ga_framework/core/`, shared `base.py` contracts, `tests/test_engine.py` |
| **2** | **Esseghir Rayan** | Chromosomes & Variation | `feat/chromosomes-variation` | `ga_framework/chromosomes/`, `ga_framework/operators/{crossover,mutation}.py`, `tests/test_chromosomes.py` |
| **3** | **Djemaa Moncef** | Cryptography (Domain A1) | `feat/domain-cryptography` | `ga_framework/problems/cipher_cryptanalysis.py`, cipher tests in `tests/test_problems.py` |
| **4** | **Bachouche Rymene** | Selection, Replacement & Benchmarks | `feat/selection-benchmarks` | `ga_framework/operators/{selection,replacement}.py`, `ga_framework/problems/{rosenbrock,feature_selection,tsp,system_id}.py` |
| **5** | **Attallah Nada** | Experiments, Visualizations & QA | `feat/experiments-viz` | `ga_framework/utils/`, `scripts/`, `tests/test_utils.py` |

## Setup & Commands

```powershell
# Install permitted dependencies
py -3.11 -m pip install -r requirements.txt

# Run tests
py -3.11 -m pytest -v

# Create your feature branch after cloning
git checkout -b feat/<your-branch>
```
