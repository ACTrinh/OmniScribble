"""Closed vocabularies for the motion-program pipeline.

Every enum here is a *closed set the code may branch on*. Object names are
deliberately absent: nothing downstream is allowed to compare an object's name
to a literal, because that is the one thing that would stop the system
generalizing to a scene nobody anticipated.

The split that makes this work:

* ``DynamicType`` (3 values) is what **physics** dispatches on. It answers "where
  does this object's motion come from" — nothing else. Three answers cover every
  scene we know of, so the dispatch table stays closed and total.
* ``MotionVerb`` is what **shape priors** are keyed on. It is a knowledge
  bottleneck, and openly so: a scene needing an unlisted verb degrades to its
  ``DynamicType`` default rather than failing. Adding a verb is a one-line data
  change, never a code change.
* ``ObjectCategory`` describes *shape and material*, never identity. "rigid
  compact" covers a ball, an apple and a cannonball equally, which is the point.
"""
from __future__ import annotations

from enum import Enum


class DynamicType(str, Enum):
    """Where an object's motion comes from. The physics dispatch key.

    PASSIVE     -- no internal power source. Every change in its motion must be
                   caused by gravity, contact, or velocity it already had.
    ACTIVE      -- self-propelled. May accelerate toward a goal on its own.
    CONSTRAINED -- confined to a manifold (pivot, rail, surface, orbit, or rigid
                   attachment to another object) regardless of what drives it.
    """

    PASSIVE = "PASSIVE"
    ACTIVE = "ACTIVE"
    CONSTRAINED = "CONSTRAINED"


class MotionVerb(str, Enum):
    """Motion semantics. Keys the shape-prior registry; never branched on directly."""

    REST = "rest"
    FALL = "fall"
    ROLL = "roll"
    SLIDE = "slide"
    LAUNCH = "launch"
    FLY = "fly"
    BOUNCE = "bounce"
    SWING = "swing"
    ROTATE = "rotate"
    ORBIT = "orbit"
    APPROACH = "approach"
    RETREAT = "retreat"
    HOVER = "hover"
    LAND = "land"
    COLLIDE = "collide"
    PUSH = "push"
    CARRY = "carry"
    RIDE = "ride"
    GRASP = "grasp"
    RELEASE = "release"
    STOP = "stop"
    DEFORM = "deform"


#: Tolerated spellings from the LLM, folded onto the canonical verb.
VERB_ALIASES: dict[str, MotionVerb] = {
    "rolling": MotionVerb.ROLL,
    "falling": MotionVerb.FALL,
    "dropping": MotionVerb.FALL,
    "drop": MotionVerb.FALL,
    "sliding": MotionVerb.SLIDE,
    "flying": MotionVerb.FLY,
    "flutter": MotionVerb.FLY,
    "fluttering": MotionVerb.FLY,
    "hovering": MotionVerb.HOVER,
    "swinging": MotionVerb.SWING,
    "oscillate": MotionVerb.SWING,
    "oscillating": MotionVerb.SWING,
    "orbiting": MotionVerb.ORBIT,
    "revolve": MotionVerb.ORBIT,
    "bouncing": MotionVerb.BOUNCE,
    "colliding": MotionVerb.COLLIDE,
    "collision": MotionVerb.COLLIDE,
    "hit": MotionVerb.COLLIDE,
    "strike": MotionVerb.COLLIDE,
    "impact": MotionVerb.COLLIDE,
    "pushing": MotionVerb.PUSH,
    "shove": MotionVerb.PUSH,
    "carrying": MotionVerb.CARRY,
    "riding": MotionVerb.RIDE,
    "landing": MotionVerb.LAND,
    "stopping": MotionVerb.STOP,
    "halt": MotionVerb.STOP,
    "decelerate": MotionVerb.STOP,
    "static": MotionVerb.REST,
    "stationary": MotionVerb.REST,
    "idle": MotionVerb.REST,
    "still": MotionVerb.REST,
    "approaching": MotionVerb.APPROACH,
    "retreating": MotionVerb.RETREAT,
    "launching": MotionVerb.LAUNCH,
    "throw": MotionVerb.LAUNCH,
    "jump": MotionVerb.LAUNCH,
    "spin": MotionVerb.ROTATE,
    "rotating": MotionVerb.ROTATE,
    "grabbing": MotionVerb.GRASP,
    "grab": MotionVerb.GRASP,
    "releasing": MotionVerb.RELEASE,
    "deforming": MotionVerb.DEFORM,
    "sway": MotionVerb.SWING,
    "swaying": MotionVerb.SWING,
}


def coerce_verb(raw: str) -> MotionVerb | None:
    """Best-effort fold of an LLM string onto a canonical verb, else ``None``.

    Returning ``None`` rather than guessing matters: an unrecognized verb should
    fall back to the DynamicType default, not be silently mapped to a plausible
    neighbour that would produce confidently wrong motion.
    """
    if not raw:
        return None
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return MotionVerb(key)
    except ValueError:
        pass
    return VERB_ALIASES.get(key)


#: Verbs that are instantaneous events rather than sustained motion. They are
#: allowed a 1-frame window; everything else needs room to show a difference.
INSTANTANEOUS_VERBS: frozenset[MotionVerb] = frozenset(
    {MotionVerb.COLLIDE, MotionVerb.RELEASE, MotionVerb.GRASP}
)

#: Verbs whose shape is defined by an acceleration, so they need at least three
#: frames for a second difference to exist at all.
SECOND_ORDER_VERBS: frozenset[MotionVerb] = frozenset(
    {MotionVerb.FALL, MotionVerb.ROLL, MotionVerb.SWING, MotionVerb.ORBIT,
     MotionVerb.BOUNCE, MotionVerb.LAUNCH, MotionVerb.SLIDE}
)


class ObjectCategory(str, Enum):
    """Shape/material class. Describes how a thing moves, never what it is."""

    RIGID_COMPACT = "rigid_compact"
    RIGID_ELONGATED = "rigid_elongated"
    ARTICULATED = "articulated"
    DEFORMABLE = "deformable"
    SURFACE = "surface"
    STRUCTURE = "structure"
    UNKNOWN = "unknown"


class SurfaceKind(str, Enum):
    """Classified from incline angle alone — never from what the strokes depict."""

    GROUND = "ground"
    RAMP = "ramp"
    WALL = "wall"
    RAIL = "rail"
    UNKNOWN = "unknown"


class ConstraintKind(str, Enum):
    """Geometric constraint vocabulary.

    ``hard`` kinds are enforced by projection inside the optimizer's rollout;
    ``soft`` kinds are costs. Which is which is a property of the instance, not
    of the kind, so both live in one enum.
    """

    ON_SURFACE = "on_surface"
    ABOVE_SURFACE = "above_surface"
    INSIDE_CANVAS = "inside_canvas"
    PIVOT = "pivot"
    RAIL = "rail"
    ORBIT = "orbit"
    ATTACH = "attach"
    NO_PENETRATE = "no_penetrate"
    CONTACT_AT = "contact_at"
    REACH = "reach"
    HALF_PLANE = "half_plane"


class ExpectedOutcome(str, Enum):
    """What a phase is supposed to achieve. Stage 8 checks these, so the set is
    closed: a free-text outcome could not be mechanically verified."""

    CONTACT = "contact"
    SEPARATION = "separation"
    REST = "rest"
    REVERSAL = "reversal"
    APEX = "apex"
    LANDING = "landing"
    DISPLACEMENT = "displacement"
    CYCLE_COMPLETE = "cycle_complete"
    ATTACHMENT = "attachment"
    DETACHMENT = "detachment"
    NONE = "none"


#: Phase-boundary outcomes where a velocity discontinuity is *correct*. The C1
#: continuity penalty is suppressed at these seams so impacts stay sharp instead
#: of being smoothed into a gentle curve.
SHARP_OUTCOMES: frozenset[ExpectedOutcome] = frozenset(
    {ExpectedOutcome.CONTACT, ExpectedOutcome.LANDING, ExpectedOutcome.REVERSAL}
)


class EventKind(str, Enum):
    """Event-anchor vocabulary shared by Stage 4 (predicted) and Stage 8 (detected)."""

    CONTACT = "contact"
    LANDING = "landing"
    PEAK = "peak"
    HOVER = "hover"
    RELEASE = "release"
    GRASP = "grasp"
    ORBIT_COMPLETION = "orbit_completion"
    SEPARATION = "separation"
    REST = "rest"


class Severity(str, Enum):
    INFO = "info"
    WARN = "warn"
    ERROR = "error"


class VerdictLevel(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"
