"""Draw the UML class diagrams FROM the code, so they can never be out of date.

    python docs/uml/build_uml.py        (needs Graphviz: https://graphviz.org)

Attributes and methods are read with ``inspect``. Only the relations between classes
are written by hand, at the bottom of the file.
"""

import inspect
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))

import ga_framework.chromosomes as ch
import ga_framework.core.engine as en
import ga_framework.core.stopping as st
import ga_framework.operators as op
import ga_framework.problems as pb
from ga_framework import GenerationStats, Individual, OptimizationResult, Population

NAVY, BLUE, GREEN, ORANGE, PURPLE, GREY = (
    "#1b365d", "#dbe9f8", "#dcf3ec", "#fde9dc", "#ece7fb", "#eeeeee",
)  # fmt: skip


def short(annotation) -> str:
    text = str(annotation).replace("np.ndarray", "ndarray").replace("'", "").replace('"', "")
    return text.split("[")[0] + ("[...]" if "[" in text else "")


def method_lines(cls) -> list[str]:
    """Public methods written in this class (abstract ones in italics)."""
    lines = []
    for name, member in vars(cls).items():
        if name.startswith("_") and name != "_mutated_genes":
            continue
        function = member.__func__ if isinstance(member, (classmethod, staticmethod)) else member
        if isinstance(member, property):
            lines.append(f"/ {name}")
            continue
        if not inspect.isfunction(function):
            continue
        parameters = [p for p in inspect.signature(function).parameters if p not in ("self", "cls")]
        returned = inspect.signature(function).return_annotation
        suffix = "" if returned is inspect.Signature.empty or returned == "None" else f": {short(returned)}"
        if len(parameters) > 4:
            parameters = [*parameters[:2], "..."]
        visibility = "#" if name.startswith("_") else "+"
        line = f"{visibility} {name}({', '.join(parameters)}){suffix}"
        if getattr(function, "__isabstractmethod__", False):
            line = f"<i>{line}</i>"
        elif isinstance(member, classmethod):
            line = f"<u>{line}</u>"
        lines.append(line)
    return lines


def attribute_lines(cls) -> list[str]:
    """Parameters of the constructor (or fields of a dataclass)."""
    if hasattr(cls, "__dataclass_fields__"):
        return [f"+ {name}" for name in cls.__dataclass_fields__]
    if "__init__" not in vars(cls):
        return []
    names = inspect.signature(cls.__init__).parameters
    lines = [f"+ {n}" for n in names if n not in ("self", "check", "settings", "args", "kwargs")]
    if cls is ch.Chromosome:  # created in the constructor, but not a parameter
        lines.append("+ fitness")
    return lines


def box(cls, color: str, full: bool = True) -> str:
    """One UML class box, written as a Graphviz HTML table."""
    abstract = inspect.isabstract(cls)
    title = f"<b>{cls.__name__}</b>"
    if abstract:
        title = f"<font point-size='9'>«abstract»</font><br/><i>{title}</i>"
    rows = [f"<tr><td bgcolor='{color}' cellpadding='5'>{title}</td></tr>"]
    if full:
        for lines in (attribute_lines(cls), method_lines(cls)):
            if lines:
                text = "".join(f"{line}<br align='left'/>" for line in lines)
                rows.append(f"<tr><td align='left' balign='left' cellpadding='4'>{text}</td></tr>")
    table = f"<table border='0' cellborder='1' cellspacing='0' color='{NAVY}'>{''.join(rows)}</table>"
    return f"{cls.__name__} [label=<{table}>];"


HEADER = """digraph {{
  graph [rankdir={direction}, nodesep={nodesep}, ranksep={ranksep}, splines={splines}, fontname="Helvetica"];
  node [shape=plain, fontname="Helvetica", fontsize=11];
  edge [color="#1b365d", fontname="Helvetica", fontsize=10, arrowsize=0.9];
"""
INHERITS = "[dir=back, arrowtail=empty]"  # parent -> child, hollow triangle on the parent


def render(name: str, body: str, direction="TB", nodesep=0.35, ranksep=0.6, splines="ortho") -> None:
    dot = HEADER.format(direction=direction, nodesep=nodesep, ranksep=ranksep, splines=splines)
    source = HERE / f"{name}.dot"
    source.write_text(dot + body + "\n}\n", encoding="utf-8")
    for extension in ("png", "svg"):
        subprocess.run(
            ["dot", f"-T{extension}", "-Gdpi=150", str(source), "-o", str(HERE / f"{name}.{extension}")],
            check=True,
        )


def overview() -> None:
    """Diagram 1: the engine and the abstract classes it depends on."""
    G = "GeneticAlgorithm"
    strategies = [
        (pb.Problem, GREEN), (op.SelectionOperator, ORANGE), (op.CrossoverOperator, ORANGE),
        (op.MutationOperator, ORANGE), (op.ReplacementStrategy, ORANGE),
        (st.StoppingCriterion, BLUE), (op.ParameterControl, ORANGE), (op.LocalSearch, ORANGE),
    ]  # fmt: skip
    data = [(Population, BLUE), (Individual, BLUE), (ch.Chromosome, PURPLE),
            (OptimizationResult, BLUE), (GenerationStats, BLUE)]  # fmt: skip
    lines = [box(en.GeneticAlgorithm, "#c9d8ec")]
    lines += [box(cls, color) for cls, color in strategies + data]
    names = [cls.__name__ for cls, _ in strategies]
    # Left: injected strategies. Middle: engine. Right: data objects.
    lines += [f"{name} -> {G} [dir=both, arrowhead=odiamond, arrowtail=vee];" for name in names]
    lines.append("{rank=same; " + "; ".join(names) + "}")
    lines += [
        f'{G} -> Population [arrowhead=vee, style=dashed, label="  evolves"];',
        f'{G} -> OptimizationResult [arrowhead=vee, style=dashed, label="  returns"];',
        'Population -> Individual [dir=both, arrowtail=diamond, arrowhead=vee, label="1..N               "];',
        'Individual -> Chromosome [dir=both, arrowtail=diamond, arrowhead=vee, label="1          "];',
        'OptimizationResult -> GenerationStats [dir=both, arrowtail=diamond, arrowhead=vee, label="history 1..*                          "];',
        "{rank=same; Population; Individual; Chromosome; OptimizationResult; GenerationStats}",
    ]
    render("uml_1_overview", "\n".join(lines), direction="LR", nodesep=0.18, ranksep=0.6,
           splines="polyline")


def compact_overview() -> None:
    """Diagram 0: the same relations with only the key methods (readable on a slide)."""

    def small_box(cls, color: str, methods: list[str]) -> str:
        abstract = inspect.isabstract(cls)
        style = ("<i>", "</i>") if abstract else ("", "")
        rows = [f"<tr><td bgcolor='{color}' cellpadding='4'>{style[0]}<b>{cls.__name__}</b>{style[1]}</td></tr>"]
        for method in methods:
            assert hasattr(cls, method), f"{cls.__name__} has no {method}"
            is_abstract = getattr(getattr(cls, method), "__isabstractmethod__", False)
            text = f"<i>{method}()</i>" if is_abstract else f"{method}()"
            rows.append(f"<tr><td align='left' cellpadding='3'>+ {text}</td></tr>")
        table = f"<table border='0' cellborder='1' cellspacing='0' color='{NAVY}'>{''.join(rows)}</table>"
        return f"{cls.__name__} [label=<{table}>];"

    strategies = [
        (pb.Problem, GREEN, ["evaluate"]), (op.SelectionOperator, ORANGE, ["select"]),
        (op.CrossoverOperator, ORANGE, ["crossover"]), (op.MutationOperator, ORANGE, ["mutate"]),
        (op.ReplacementStrategy, ORANGE, ["replace"]), (st.StoppingCriterion, BLUE, ["should_stop"]),
        (op.ParameterControl, ORANGE, ["probabilities"]), (op.LocalSearch, ORANGE, ["refine"]),
    ]  # fmt: skip
    others = [
        (en.GeneticAlgorithm, "#c9d8ec", ["run"]), (Population, BLUE, ["evaluate", "get_best"]),
        (Individual, BLUE, ["clone"]), (ch.Chromosome, PURPLE, ["copy", "is_valid", "repair"]),
        (OptimizationResult, BLUE, ["curve"]), (ch.BinaryChromosome, "#ffffff", []),
        (ch.RealChromosome, "#ffffff", []), (ch.IntegerChromosome, "#ffffff", []),
        (ch.PermutationChromosome, "#ffffff", []),
    ]  # fmt: skip
    lines = [small_box(*item) for item in strategies + others]
    names = [cls.__name__ for cls, _, _ in strategies]
    lines += [f"{name} -> GeneticAlgorithm [dir=both, arrowhead=odiamond, arrowtail=vee];" for name in names]
    has_a = "[dir=both, arrowtail=diamond, arrowhead=vee]"
    lines += [
        "GeneticAlgorithm -> Population [arrowhead=vee, style=dashed];",
        "GeneticAlgorithm -> OptimizationResult [arrowhead=vee, style=dashed];",
        f"Population -> Individual {has_a};",
        f"Individual -> Chromosome {has_a};",
    ]
    lines += [f"Chromosome -> {cls.__name__} {INHERITS};" for cls in
              (ch.BinaryChromosome, ch.RealChromosome, ch.IntegerChromosome, ch.PermutationChromosome)]  # fmt: skip
    render("uml_0_slide", "\n".join(lines), direction="LR", nodesep=0.1, ranksep=0.45,
           splines="polyline")


def hierarchy(name: str, parents: list, color: str, full_children: bool = True, **options) -> None:
    """Inheritance tree: ``parents`` = [(parent, [children])]."""
    lines, drawn = [], set()
    for parent, children in parents:
        for cls in [parent, *children]:
            if cls not in drawn:
                full = full_children or inspect.isabstract(cls)
                lines.append(box(cls, color if inspect.isabstract(cls) else "#ffffff", full))
                drawn.add(cls)
        lines += [f"{parent.__name__} -> {child.__name__} {INHERITS};" for child in children]
    render(name, "\n".join(lines), **options)


if __name__ == "__main__":
    compact_overview()
    overview()
    hierarchy("uml_2_chromosomes", [(ch.Chromosome, [
        ch.BinaryChromosome, ch.RealChromosome, ch.IntegerChromosome, ch.PermutationChromosome,
    ])], PURPLE, direction="LR", nodesep=0.15, ranksep=0.7)  # fmt: skip

    from ga_framework.operators.crossover import PermutationCrossover

    left_to_right = dict(direction="LR", nodesep=0.12, ranksep=0.7, full_children=False)
    hierarchy("uml_3_operators", [
        (op.SelectionOperator, [op.RouletteWheelSelection, op.StochasticUniversalSampling,
                                op.RankSelection, op.TournamentSelection]),
        (op.CrossoverOperator, [op.OnePointCrossover, op.TwoPointCrossover, op.UniformCrossover,
                                op.ArithmeticCrossover, op.BlendCrossover,
                                op.SimulatedBinaryCrossover, PermutationCrossover]),
        (PermutationCrossover, [op.OrderCrossover, op.PartiallyMappedCrossover]),
        (op.MutationOperator, [op.BitFlipMutation, op.GaussianMutation, op.UniformMutation,
                               op.PolynomialMutation, op.RandomResettingMutation,
                               op.SwapMutation, op.InsertionMutation]),
    ], ORANGE, **left_to_right)  # fmt: skip

    hierarchy("uml_4_strategies", [
        (op.ReplacementStrategy, [op.GenerationalReplacement, op.ElitistReplacement,
                                  op.SteadyStateReplacement, op.ParetoReplacement]),
        (op.ParameterControl, [op.ConstantParameters, op.AdaptiveParameters]),
        (op.LocalSearch, [op.GaussianHillClimbing, op.TwoOptSearch, op.SwapHillClimbing]),
        (st.StoppingCriterion, [st.MaxGenerationsCriterion, st.MaxEvaluationsCriterion,
                                st.TargetFitnessCriterion, st.StagnationCriterion, st.AnyCriterion]),
    ], ORANGE, **left_to_right)  # fmt: skip

    hierarchy("uml_5_problems", [
        (pb.Problem, [pb.RosenbrockProblem, pb.BinaryRosenbrockProblem, pb.TSPProblem,
                      pb.FeatureSelectionProblem, pb.SystemIdentificationProblem,
                      pb.SubstitutionCipherProblem, pb.PenalizedProblem, pb.MultiObjectiveProblem]),
        (pb.MultiObjectiveProblem, [pb.ZDT1Problem]),
        (pb.PenaltyFunction, [pb.StaticPenalty, pb.DynamicPenalty]),
    ], GREEN, **left_to_right)  # fmt: skip
