"""Frozen paired evaluation questions and retrieval routes, without answers."""

RULE = "uq.gaussian.rule"
MOMENTS = "uq.gaussian.moments"
EXPECT = "uq.gaussian.expectation"
GRADIENT = "orbit.state.sma_gradient"
ORBIT = "orbit.state.moments"

# ID, retrieval operation, facets, public question.
QUESTIONS = (
    (
        "01",
        RULE,
        "conditions capabilities",
        "I need a positive Gaussian degree-five rule in dimension 3 and I have no "
        "privileged direction. Which API fits, and which dimension and degree "
        "limits matter?",
    ),
    (
        "02",
        RULE,
        "conditions capabilities",
        "For a nonzero direction with odd line_points=5 and complement_degree=7, "
        "which rule provides a directional Gaussian construction? What are the "
        "constraints on the complement?",
    ),
    (
        "03",
        RULE,
        "conditions limitations",
        "Does the registered positive Gaussian rule support dimension 1 and degree "
        "9? Distinguish the two inputs. Give an available alternative degree.",
    ),
    (
        "04",
        RULE,
        "conditions evidence",
        "Two candidates can produce Gaussian points. Compare the scope of the "
        "registered moment checks for each. Do the results establish every possible "
        "dimension?",
    ),
    (
        "05",
        RULE,
        "equations",
        "Locate the equation-registry entries explicitly linked from the "
        "directional Gaussian rule. State their roles, give at least one exact "
        "equation ID with its registry location, and distinguish a registry ID from "
        "a published equation number.",
    ),
    (
        "06",
        MOMENTS,
        "conditions capabilities",
        "Which algorithm should I use if I have Gaussian input and want both output "
        "moments but cannot provide a model gradient? What assumptions stay "
        "unresolved?",
    ),
    (
        "07",
        MOMENTS,
        "conditions limitations",
        "My gradient is nonzero in state coordinates but its projection through the "
        "covariance factor vanishes. Can the directional transform proceed? Name "
        "the relevant condition and explain its effect.",
    ),
    (
        "08",
        MOMENTS,
        "conditions evidence",
        "Which Gaussian transform claims have a linear-fixture check? What "
        "inference about arbitrary nonlinear functions would exceed the scope?",
    ),
    (
        "09",
        MOMENTS,
        "equations",
        "Which equation registry entries for directional_cubature_transform "
        "describe direction selection or the mixed rule? Use exact registered IDs "
        "and where to read them.",
    ),
    (
        "10",
        MOMENTS,
        "conditions limitations",
        "What can the two Gaussian moment transforms tell me about a tail "
        "probability in a non-Gaussian state distribution? State the blockers or "
        "limitations in the contracts.",
    ),
    (
        "11",
        EXPECT,
        "conditions capabilities",
        "I want a vector expectation only, for a Gaussian input with PSD "
        "covariance. Which API fits, what does it output, and what condition "
        "applies to the map?",
    ),
    (
        "12",
        EXPECT,
        "evidence",
        "Which oracle and fixture support the positive cubature expectation claim, "
        "and does a pass extend to arbitrary expectation integrands?",
    ),
    (
        "13",
        EXPECT,
        "equations",
        "Find the equation IDs explicitly linked by positive_cubature_expectation "
        "and give the registry path for them. If the implementation declares none, "
        "say so.",
    ),
    (
        "14",
        GRADIENT,
        "conditions limitations",
        "Can I evaluate the semi-major-axis gradient on a hyperbolic trajectory "
        "using the pilot contract? Name the regime check and the other required "
        "assumptions relevant to a valid call.",
    ),
    (
        "15",
        GRADIENT,
        "equations",
        "Locate the semi-major-axis-gradient implementation's linked equations, "
        "including any cited registry location. Distinguish the local registry "
        "locator from the bibliography.",
    ),
    (
        "16",
        GRADIENT,
        "evidence",
        "The semi-major-axis gradient has a numerical claim and a formal claim. "
        "Identify both kinds of supporting records and state what the formal record "
        "covers.",
    ),
    (
        "17",
        GRADIENT,
        "evidence",
        "Does a passing Lean record establish correctness of the deployed Python "
        "floating-point implementation? Explain the scope and point to the separate "
        "implementation check.",
    ),
    (
        "18",
        ORBIT,
        "conditions capabilities",
        "Discover the orbital method for propagated Cartesian state moments. What "
        "is the distinguished direction, and does the method specify a complete "
        "propagation model or require the caller to supply one?",
    ),
    (
        "19",
        ORBIT,
        "evidence",
        "What evidence is recorded for collision probability and for the registered "
        "nominal two-body mean comparison? Give the scope of the two-body record "
        "and the support status of the collision claim.",
    ),
    (
        "20",
        ORBIT,
        "evidence",
        "Does the independent tensor-reference claim use a fully independent "
        "orbital dynamics model? Describe the reference's independence boundary and "
        "the registered numerical criterion.",
    ),
    (
        "21",
        ORBIT,
        "notes evidence",
        "What prior attempt addresses direct Gauss\u2013Hermite slicing of collision "
        "probability, what was its recorded outcome, and what does the evidence "
        "audit say about collision validation?",
    ),
    (
        "22",
        ORBIT,
        "notes",
        "I need drift handling beyond one revolution. What does the memory say "
        "about the wrapped-drift attempt and the open question? Cite the relevant "
        "records.",
    ),
    (
        "23",
        ORBIT,
        "notes evidence",
        "Distinguish the single-drift-direction general adequacy conjecture from "
        "the tensor-reference result on the nominal example. Which one is "
        "open-ended and what numerical scope is actually covered?",
    ),
    (
        "24",
        ORBIT,
        "conditions notes",
        "Which Gaussian-state premise in the research memory does orbital cubature "
        "use, and which parts of that premise can I assert or check before using "
        "the method? Cite the premise and contract.",
    ),
)
