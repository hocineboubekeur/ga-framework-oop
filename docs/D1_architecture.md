# D1 – Software Architecture

## 1. The idea in one sentence

The engine (`GeneticAlgorithm`) knows **how** to evolve a population, but it never knows **what** it is optimizing. Everything that can change is an object that we plug in from outside: the problem, the operators, the replacement strategy and the stopping criterion. This is the **Strategy pattern** with **dependency injection**.

## 2. UML class diagrams

The diagrams are generated from the code (`docs/uml/build_uml.py`), so they always match it. Abstract methods are in *italics*, class methods are underlined, `/` marks a computed property.

![Engine and abstract classes](uml/uml_1_overview.png)

**Figure 1.** The engine and the contracts it depends on. Left: the injected strategies (hollow diamond: the engine uses them but does not own them). Right: the data objects (solid diamond: composition).

![Chromosome hierarchy](uml/uml_2_chromosomes.png)

**Figure 2.** The four chromosome representations.

![Selection, crossover and mutation](uml/uml_3_operators.png)

**Figure 3.** The genetic operators: selection, crossover and mutation.

![Replacement, stopping, parameter control and local search](uml/uml_4_strategies.png)

**Figure 4.** The other interchangeable strategies: replacement, parameter control, local search and stopping.

![Problem hierarchy](uml/uml_5_problems.png)

**Figure 5.** The problems. `PenalizedProblem` also *contains* a `Problem`: it is a decorator that adds constraints to any problem.

## 3. Responsibility of each class

Each class has one reason to change.

| File | Class | Responsibility |
|---|---|---|
| `core/engine.py` | `GeneticAlgorithm` | Runs the 10 steps and delegates every decision |
| `core/population.py` | `Population` | Creates, evaluates and ranks a group of individuals; measures diversity |
| `core/individual.py` | `Individual` | One chromosome + its fitness + `clone()` |
| `core/stopping.py` | `StoppingCriterion` | Says when to stop, by reading the history only |
| `core/result.py` | `GenerationStats`, `OptimizationResult` | Statistics of one generation, final report |
| `core/variants.py` | five functions | Build the five GA variants by configuration |
| `chromosomes/` | `Chromosome` + 4 subclasses | Store the genes and guarantee their validity |
| `operators/selection.py` | `SelectionOperator` | Chooses the parents |
| `operators/crossover.py` | `CrossoverOperator` | Combines two parents |
| `operators/mutation.py` | `MutationOperator` | Modifies one child |
| `operators/replacement.py` | `ReplacementStrategy` | Chooses the survivors |
| `operators/parameter_control.py` | `ParameterControl` | Gives Pc and Pm at each generation (Adaptive GA) |
| `operators/local_search.py` | `LocalSearch` | Improves the best children (Hybrid GA) |
| `operators/pareto.py` | `ParetoReplacement` | Bonus: NSGA-II |
| `problems/base.py` | `Problem` | Creates random solutions and evaluates them |
| `problems/penalty.py` | `PenalizedProblem` | Adds constraints to any problem |
| `utils/statistics.py` | functions | Multi-seed runs, tables, statistical tests |
| `utils/visualization.py` | functions | Convergence curves, boxplots |

**Files added to the structure of the specification.** Every file requested in section 8 exists under its exact name. We added a few files next to them because the specification asks for features that have no file in its tree: the variants (`variants.py`, `parameter_control.py`, `local_search.py`), the constraints (`penalty.py`), the compatibility check (`compatibility.py`), the shared seeded generator (`randomness.py`), the main application (`substitution_cipher.py`) and the bonus (`pareto.py`, `multi_objective.py`).

## 4. Design patterns used

| Pattern | Where | Why |
|---|---|---|
| Strategy | all operators, stopping criteria | Change the behaviour without changing the engine |
| Dependency injection | constructor of `GeneticAlgorithm` | The engine depends on abstract classes only |
| Factory method | `Problem.create_random_chromosome()` | The problem chooses the representation |
| Template method | `MutationOperator.mutate()`, `LocalSearch.refine()` | The common work is written once, subclasses write one small method |
| Decorator | `PenalizedProblem` | Add constraints to an existing problem |

## 5. Answers to the design questions

### Task 1 – Architecture

**Q1.1 – Why should the problem be independent of the engine?**

Because they change for different reasons. The evolution loop is always the same, but the problem changes all the time. If they are separated, the engine can be reused, tested alone with a tiny problem (our tests use "count the ones"), and trusted: a new problem cannot introduce a bug in it. Our engine solves seven different problems with the same file.

**Q1.2 – How can abstraction define common interfaces for the operators?**

With the `abc` module. `CrossoverOperator` declares `@abstractmethod crossover(parent1, parent2)`. Python then refuses to create an object of a subclass that forgot this method (`TypeError` at creation, not in the middle of a run). The abstract class is a contract: the engine knows *what* it can call, and the subclass decides *how* it works.

**Q1.3 – How does polymorphism avoid type-checking?**

The engine always writes `self.crossover.crossover(a, b)`. Python calls the method of the real object: OX, PMX, SBX... There is no `if isinstance(...)` in the engine, and a test (`test_engine_has_no_problem_specific_code`) verifies it. Without polymorphism, each new operator would add an `elif` in the engine.

**Q1.4 – Why composition rather than inheritance?**

With inheritance we would need one class per combination: `ElitistTournamentOXGA`, `ElitistRouletteOXGA`... 4 selections × 8 crossovers × 7 mutations × 3 replacements is already 672 classes. With composition we write 4 + 8 + 7 + 3 small classes and combine them freely, even at runtime. Each part can also be tested alone. This is why our five variants are five *configurations* and not five subclasses.

**Q1.5 – How to extend without modifying the core (Open/Closed)?**

Write a new subclass in your own file and pass the object to the constructor. Proof in `examples/`: example 1 adds an integer problem, example 2 adds constraints, example 3 adds a new chromosome type and a new mutation, example 4 adds NSGA-II. None of them modifies `ga_framework/core/`.

### Task 2 – Chromosomes

**Q2.1 – Advantages and limitations of each representation**

| Representation | Advantages | Limitations |
|---|---|---|
| Binary | Simple operators, natural for yes/no choices | Limited precision for real numbers; two close numbers can have very different bits (Hamming cliff: 7 = 0111, 8 = 1000) |
| Real | Exact values, short chromosome, small steps possible | Needs bounds and special operators (SBX, BLX) |
| Integer | Natural for counts and choices from a list | "Close" has no meaning if the integers are only labels |
| Permutation | Always a valid order, the search space contains no useless solution | Classical crossovers are forbidden, needs OX or PMX |

**Q2.2 – Which one is the best for continuous optimization?**

Real-valued. The precision is that of a float, a small mutation really is a small move, and one variable = one gene. With 16 bits on [-5, 5], the binary encoding cannot be more precise than 0.00015. Study 3 in D4 measures the difference on Rosenbrock.

**Q2.3 – Why does one-point crossover corrupt permutations?**

It pastes the head of one tour on the tail of another, without checking which cities are already used. Example: `[0,1|2,3,4]` and `[4,3|2,1,0]` give `[0,1,2,1,0]`. Cities 0 and 1 are visited twice, cities 3 and 4 never. This exact example is in our tests.

**Q2.4 – How is validity guaranteed?**

Three levels: (1) the constructor refuses invalid genes; (2) OX, PMX, swap and insertion keep the bijection by construction; (3) every child passes through `repair()`: clipping for real numbers, rounding + clipping for integers, replacement of duplicates for permutations. Tests check 300 random crossovers and mutations per operator. A chromosome also owns a private **copy** of its genes, so changing the input array later cannot corrupt it.

**Q2.5 – How to add a custom representation?**

Inherit from `Chromosome`, write `copy`, `is_valid`, `repair` and `distance_to`, then provide compatible operators. `examples/03_custom_mixed_chromosome.py` does it with two real genes and one integer gene.

### Task 3 – Operators

**Q3.1 – Mathematical principle of each selection**

| Method | Probability of being selected |
|---|---|
| Roulette | p(i) = f(i) / Σ f(j). For minimization we use f(worst) − f(i) as the slice |
| SUS | Same slices, but one spin and N equally spaced pointers: the number of copies is N·p(i) rounded up or down |
| Rank | p(i) = r(i) / Σ r(j), where r = 1 for the worst and N for the best |
| Tournament | The best of k random individuals. The very best one wins with probability 1 − (1 − 1/N)^k, which is close to k/N |

**Q3.2 – Influence of selection pressure**

A large k means that a few good individuals have most of the children. Convergence is faster but diversity falls, and if they are near a local optimum the population stays there (premature convergence). A small k explores more but learns slowly: k = 1 is a pure random choice. In D4 we compare k = 3 and k = 7.

**Q3.3 – One-point versus uniform crossover**

One-point has one cut: neighbouring genes stay together, so blocks of nearby genes survive, but genes at the two ends are nearly always separated (positional bias). Uniform crossover decides gene by gene: there is no positional bias and it mixes much more, but it breaks the blocks.

**Q3.4 – Why is SBX effective for real numbers?**

It imitates what one-point crossover does on binary numbers, directly on floats: the mean of the children equals the mean of the parents, and the distance between children is controlled by η<sub>c</sub>. It is also *self-adaptive*: at the beginning the parents are far apart, so the children are spread out (exploration); at the end the parents are close, so the steps become tiny (precision). Unlike arithmetic crossover, the children can go outside the segment between the parents.

**Q3.5 – How does mutation balance exploration and exploitation?**

By its probability and its step size. A small σ (or a large η) gives small moves around a good solution: exploitation. A large σ gives long jumps: exploration. If Pm is too small, lost genes never come back. If it is too large, the GA becomes a random search.

**Q3.6 – Influence of elitism**

Elites are never lost, so the best fitness never gets worse and convergence is faster. With too many elites, the population is full of copies of the same solution, diversity disappears and the risk of a local optimum grows. In D4 we test five rates from 0 % to 50 %.

**Q3.7 – Can every operator be applied to every chromosome?**

No: a Gaussian mutation on a permutation has no meaning. Each operator declares `compatible_with = (PermutationChromosome,)`, for example. The engine calls `check_compatibility()` once before the first generation, and a wrong choice stops with a clear message: `OnePointCrossover cannot be used with PermutationChromosome (accepted: BinaryChromosome, IntegerChromosome)`.

### Task 4 – Engine

**Q4.1 – Minimization and maximization**

`Population.scores()` returns `-fitness` when we minimize and `fitness` when we maximize. So "a higher score is better" is always true, and the selections and replacements never ask which case it is.

**Q4.2 – Infeasible solutions**

In order of preference: (1) choose a representation where they cannot exist (permutation for the TSP); (2) repair them (bounds); (3) penalize them (capacity of a knapsack); (4) give the worst value when the evaluation is impossible (feature selection with zero features has an error of 1). An infinite fitness is accepted: it is ignored in the statistics and gets an empty slice in the roulette. `NaN` is refused with a clear error, because it cannot be compared.

**Q4.3 – Static and dynamic penalties**

`PenalizedProblem` wraps any problem and adds a cost to its objective. `StaticPenalty` always has the same weight. `DynamicPenalty` grows with the generation: tolerant at the beginning, severe at the end. With a dynamic penalty, old fitness values become wrong, so `Problem.update(generation)` returns `True` and the engine evaluates everybody again.

**Q4.4 – Avoiding useless evaluations**

`fitness = None` is a dirty flag. A clone keeps its fitness. Mutation puts `None` only if a gene really changed. A child identical to its parent keeps the parent's fitness. `Population.evaluate()` skips everybody who already has a value. The feature selection problem also remembers the masks already tested.

**Q4.5 – Reproducibility**

One `np.random.default_rng(seed)` is created at the start of `run()` and given to all components with `set_rng`. Nobody uses the global `np.random`. Two tests check that the same seed gives exactly the same history. Between two machines, results are identical if the versions of NumPy are the same.

**Q4.6 – Stopping criteria independent of the loop**

The engine only asks `stopping_criterion.should_stop(history, minimize)`. The criterion reads the history and has no access to the engine. Criteria can be combined with `AnyCriterion`.

## 6. Two design choices to explain

**Where is the fitness stored?**

The starter code of the specification puts `self.fitness` in `Chromosome`, while the usual object-oriented design gives the fitness to `Individual`. We satisfy both: the value is stored once in the chromosome, where it is the dirty flag, and `Individual.fitness` is a property that gives access to it. All the evolution code uses `Individual`.

**What does Pm mean?**

For bit-flip, Gaussian, uniform, polynomial and random resetting, Pm is the probability of *each gene* (as in Figure 4 of the specification). For swap and insertion it is the probability of *one move on the chromosome*, because a permutation cannot change a single gene.
