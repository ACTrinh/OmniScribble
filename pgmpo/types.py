"""Closed vocabularies for PG-MPO.

Every symbol the LLM is allowed to emit, every constraint the compiler can
produce, and every verdict the replanner can reach is enumerated here. Nothing
in this module has behaviour; it exists so that the rest of the system can
dispatch on *kind* rather than on an object's name or category.

See ``docs/PG-MPO-DESIGN.md`` sections 5, 6 and 9.
"""

from __future__ import annotations

from enum import Enum


class PrimitiveType(str, Enum):
    """Motion primitives — the node labels of an Executable Motion Graph.

    Collapsed from the 22 verbs of ``mpg.types.MotionVerb``: primitives that
    differ only in which constraints they compile to are merged, because the
    distinction now lives in the constraint graph rather than in the label.
    ``ride``/``carry`` differ by an attach edge; ``roll``/``slide`` differ by
    whether :attr:`ConstraintKind.NON_SLIDING` is emitted.
    """

    REST = "rest"
    """Stay where you are. Compiles to support + zero velocity."""

    FALL = "fall"
    """Unsupported ballistic descent under gravity alone."""

    ROLL = "roll"
    """Supported motion along a surface without slipping (v_t = omega * r)."""

    SLIDE = "slide"
    """Supported motion along a surface with Coulomb friction, slipping allowed."""

    LAUNCH = "launch"
    """Impulsive takeoff followed by ballistic flight."""

    BOUNCE = "bounce"
    """Impact against a surface with restitution, then ballistic flight."""

    COLLIDE = "collide"
    """Instantaneous momentum exchange with another object."""

    PUSH = "push"
    """Sustained contact that drives another object."""

    CARRY = "carry"
    """Rigid transport of another object (attach edge for the duration)."""

    SWING = "swing"
    """Motion constrained to a circle about a fixed pivot."""

    ORBIT = "orbit"
    """Motion constrained to a circle about another object."""

    FLY = "fly"
    """Self-propelled free motion; the only primitive with a control force."""

    STOP = "stop"
    """Decelerate to rest under dissipation."""


PRIMITIVE_ALIASES: dict[str, PrimitiveType] = {
    # legacy mpg.types.MotionVerb values and common English variants
    "rolling": PrimitiveType.ROLL,
    "falling": PrimitiveType.FALL,
    "drop": PrimitiveType.FALL,
    "dropping": PrimitiveType.FALL,
    "sliding": PrimitiveType.SLIDE,
    "flying": PrimitiveType.FLY,
    "flutter": PrimitiveType.FLY,
    "fluttering": PrimitiveType.FLY,
    "hover": PrimitiveType.FLY,
    "hovering": PrimitiveType.FLY,
    "approach": PrimitiveType.FLY,
    "approaching": PrimitiveType.FLY,
    "retreat": PrimitiveType.FLY,
    "retreating": PrimitiveType.FLY,
    "swinging": PrimitiveType.SWING,
    "sway": PrimitiveType.SWING,
    "swaying": PrimitiveType.SWING,
    "oscillate": PrimitiveType.SWING,
    "oscillating": PrimitiveType.SWING,
    "rotate": PrimitiveType.SWING,
    "rotating": PrimitiveType.SWING,
    "spin": PrimitiveType.SWING,
    "orbiting": PrimitiveType.ORBIT,
    "revolve": PrimitiveType.ORBIT,
    "bouncing": PrimitiveType.BOUNCE,
    "colliding": PrimitiveType.COLLIDE,
    "collision": PrimitiveType.COLLIDE,
    "hit": PrimitiveType.COLLIDE,
    "strike": PrimitiveType.COLLIDE,
    "impact": PrimitiveType.COLLIDE,
    "pushing": PrimitiveType.PUSH,
    "shove": PrimitiveType.PUSH,
    "carrying": PrimitiveType.CARRY,
    "ride": PrimitiveType.CARRY,
    "riding": PrimitiveType.CARRY,
    "grasp": PrimitiveType.CARRY,
    "grab": PrimitiveType.CARRY,
    "land": PrimitiveType.BOUNCE,
    "landing": PrimitiveType.BOUNCE,
    "launching": PrimitiveType.LAUNCH,
    "throw": PrimitiveType.LAUNCH,
    "jump": PrimitiveType.LAUNCH,
    "stopping": PrimitiveType.STOP,
    "halt": PrimitiveType.STOP,
    "decelerate": PrimitiveType.STOP,
    "release": PrimitiveType.FALL,
    "releasing": PrimitiveType.FALL,
    "static": PrimitiveType.REST,
    "stationary": PrimitiveType.REST,
    "idle": PrimitiveType.REST,
    "still": PrimitiveType.REST,
    "deform": PrimitiveType.REST,
}


def coerce_primitive(raw: str) -> PrimitiveType | None:
    """Map a free-form verb onto the closed primitive vocabulary.

    Returns ``None`` when the verb has no principled mapping, so that callers
    reject rather than silently guess.
    """
    if not raw:
        return None
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return PrimitiveType(key)
    except ValueError:
        pass
    return PRIMITIVE_ALIASES.get(key)


class Predicate(str, Enum):
    """State predicates usable as pre/postconditions on a motion primitive.

    Each predicate is evaluable against an :class:`~pgmpo.contracts.WorldState`
    by ``pgmpo.motion_graph``; this is what makes the Motion Graph *executable*
    rather than merely symbolic.
    """

    SUPPORTED = "supported"
    """Object rests on a surface with non-negative normal force."""

    AIRBORNE = "airborne"
    """Object has no support contact."""

    IN_CONTACT = "in_contact"
    """Object touches its interaction target (requires a target)."""

    SEPARATED = "separated"
    """Object does not touch its interaction target."""

    MOVING = "moving"
    """Speed above the motion threshold."""

    AT_REST = "at_rest"
    """Speed below the motion threshold."""

    HAS_MOMENTUM = "has_momentum"
    """Non-zero linear momentum directed at the interaction target."""

    ATTACHED = "attached"
    """Rigidly linked to the interaction target."""

    ON_PIVOT = "on_pivot"
    """Constrained to a circle about a fixed pivot."""

    ON_ORBIT = "on_orbit"
    """Constrained to a circle about another object."""

    COLLISION_POSSIBLE = "collision_possible"
    """Moving, and on a path whose forward cone contains the target."""

    TARGET_MOVING = "target_moving"
    """The interaction target's speed is above the motion threshold."""


class VelocityProfile(str, Enum):
    """Qualitative shape of a primitive's speed over its window.

    The planner picks a shape; the compiler turns it into bounds on the control
    parameters. No numbers cross the LLM boundary.
    """

    BALLISTIC = "ballistic"
    """Determined entirely by gravity and initial conditions; no control."""

    CONSTANT = "constant"
    ACCELERATE = "accelerate"
    DECELERATE = "decelerate"
    ACCELERATE_THEN_DECELERATE = "accelerate_then_decelerate"
    IMPULSIVE = "impulsive"
    """A single impulse at the start of the window, free thereafter."""


class InteractionKind(str, Enum):
    """What a primitive does to its target, if it has one."""

    NONE = "none"
    COLLIDE = "collide"
    PUSH = "push"
    CARRY = "carry"
    ORBIT = "orbit"
    SUPPORT = "support"


class EdgeKind(str, Enum):
    """Motion-graph edge types (node-to-node)."""

    SEQUENCE = "sequence"
    """Same object, consecutive phases. Implies end(a) == start(b)."""

    CAUSAL = "causal"
    """a's event enables b. Implies event(a) <= start(b)."""

    SYNC = "sync"
    """a and b denote the same physical event seen from two objects."""


class ContactMode(str, Enum):
    """Label of the active constraint subset acting on an object.

    Derived, never authored: ``constraint_graph.active_set`` computes it. It
    exists for reporting and for the interaction graph, not for dispatch.
    """

    FREE = "free"
    SUPPORTED = "supported"
    PIVOTED = "pivoted"
    ORBITING = "orbiting"
    ATTACHED = "attached"
    ACTUATED = "actuated"


class InteractionEdgeType(str, Enum):
    """Interaction-graph edge types (object-to-object or object-to-surface)."""

    SUPPORT = "support"
    CONTACT = "contact"
    COLLISION = "collision"
    PUSH = "push"
    ATTACH = "attach"
    PIVOT = "pivot"


class ConstraintKind(str, Enum):
    """The compiled physics vocabulary.

    Grouped by :class:`ConstraintLayer`. Each kind owns a residual function, a
    Jacobian, and optionally a closed-form projection; see
    ``pgmpo/constraint_graph.py``.
    """

    # --- kinematic / geometric (projectable) ---
    CONTINUOUS_SUPPORT = "continuous_support"
    STAY_ON_SEGMENT = "stay_on_segment"
    INSIDE_CANVAS = "inside_canvas"
    ATTACH = "attach"
    PIVOT = "pivot"
    ORBIT = "orbit"
    NO_PENETRATE = "no_penetrate"

    # --- dynamic ---
    GRAVITY_LOAD = "gravity_load"
    NON_SLIDING = "non_sliding"
    FRICTION_CONE = "friction_cone"
    MOMENTUM_TRANSFER = "momentum_transfer"
    RESTITUTION_LAW = "restitution_law"
    ENERGY_NON_INCREASE = "energy_non_increase"

    # --- temporal / causal ---
    EVENT_ORDER = "event_order"
    PRE_CONTACT_REST = "pre_contact_rest"
    CONTACT_MAINTAINED = "contact_maintained"
    AIRBORNE = "airborne"
    REACH_AT = "reach_at"

    # --- semantic (from postconditions) ---
    DISPLACEMENT = "displacement"
    TARGET_VELOCITY = "target_velocity"
    AT_REST = "at_rest"


class ConstraintLayer(str, Enum):
    """Which body of knowledge a constraint came from.

    ``RENDER`` marks the only constraints that legitimately live in image space
    (the canvas bounds). Tagging them keeps criticism 5 answered: nothing else
    in the constraint graph knows what a pixel is.
    """

    KINEMATIC = "kinematic"
    DYNAMIC = "dynamic"
    TEMPORAL = "temporal"
    SEMANTIC = "semantic"
    RENDER = "render"


class Relation(str, Enum):
    """Sense of a constraint residual."""

    EQ = "eq"
    """Satisfied when ``g == 0``."""

    GEQ = "geq"
    """Satisfied when ``g >= 0``."""


class Hardness(str, Enum):
    HARD = "hard"
    """Enforced inside the rollout; a residual here means the model failed."""

    SOFT = "soft"
    """Penalised by the optimizer; a residual here means the plan is imperfect."""


class Status(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


class VerdictClass(str, Enum):
    """Triage outcome. Determines which repair path runs (design section 9.2)."""

    CLEAN = "clean"
    GEOMETRIC = "geometric"
    PHYSICAL = "physical"
    SEMANTIC_CONFLICT = "semantic_conflict"


class DetectorKind(str, Enum):
    """Which infeasibility detector produced a verdict's certificate."""

    NONE = "none"
    STN_NEGATIVE_CYCLE = "stn_negative_cycle"
    PREDICATE_CONFLICT = "predicate_conflict"
    IIS = "iis"


class EditOp(str, Enum):
    """Graph edits the replanner may apply. Any other op is rejected."""

    RETIME = "retime"
    SET_FIELD = "set_field"
    INSERT_NODE = "insert_node"
    DELETE_NODE = "delete_node"
    ADD_EDGE = "add_edge"
    REMOVE_EDGE = "remove_edge"


class SurfaceKind(str, Enum):
    """Support-surface classification, by measured incline only."""

    GROUND = "ground"
    RAMP = "ramp"
    WALL = "wall"
    UNKNOWN = "unknown"


# --- primitive properties -------------------------------------------------
# These sets are structural facts about the vocabulary, not physics. Physics
# lives in the compiler rule table (pgmpo/constraint_compiler.py).

INSTANTANEOUS: frozenset[PrimitiveType] = frozenset({PrimitiveType.COLLIDE})
"""Primitives that occupy a single event rather than a window."""

REQUIRES_TARGET: frozenset[PrimitiveType] = frozenset(
    {PrimitiveType.COLLIDE, PrimitiveType.PUSH, PrimitiveType.CARRY, PrimitiveType.ORBIT}
)
"""Primitives that are ill-typed without an interaction target."""

REQUIRES_SUPPORT: frozenset[PrimitiveType] = frozenset(
    {PrimitiveType.ROLL, PrimitiveType.SLIDE, PrimitiveType.REST, PrimitiveType.STOP}
)
"""Primitives that are ill-typed without a support surface."""

SELF_PROPELLED: frozenset[PrimitiveType] = frozenset({PrimitiveType.FLY})
"""The only primitives permitted a control force. Everything else is passive."""
