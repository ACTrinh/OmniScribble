
from __future__ import annotations

from enum import Enum

class DynamicType(str, Enum):

    PASSIVE = "PASSIVE"
    ACTIVE = "ACTIVE"
    CONSTRAINED = "CONSTRAINED"

class MotionVerb(str, Enum):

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

    if not raw:
        return None
    key = str(raw).strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return MotionVerb(key)
    except ValueError:
        pass
    return VERB_ALIASES.get(key)

INSTANTANEOUS_VERBS: frozenset[MotionVerb] = frozenset(
    {MotionVerb.COLLIDE, MotionVerb.RELEASE, MotionVerb.GRASP}
)

SECOND_ORDER_VERBS: frozenset[MotionVerb] = frozenset(
    {MotionVerb.FALL, MotionVerb.ROLL, MotionVerb.SWING, MotionVerb.ORBIT,
     MotionVerb.BOUNCE, MotionVerb.LAUNCH, MotionVerb.SLIDE}
)

class ObjectCategory(str, Enum):

    RIGID_COMPACT = "rigid_compact"
    RIGID_ELONGATED = "rigid_elongated"
    ARTICULATED = "articulated"
    DEFORMABLE = "deformable"
    SURFACE = "surface"
    STRUCTURE = "structure"
    UNKNOWN = "unknown"

class SurfaceKind(str, Enum):

    GROUND = "ground"
    RAMP = "ramp"
    WALL = "wall"
    RAIL = "rail"
    UNKNOWN = "unknown"

class ConstraintKind(str, Enum):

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

SHARP_OUTCOMES: frozenset[ExpectedOutcome] = frozenset(
    {ExpectedOutcome.CONTACT, ExpectedOutcome.LANDING, ExpectedOutcome.REVERSAL}
)

class EventKind(str, Enum):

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
