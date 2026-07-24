
from __future__ import annotations

from enum import Enum

class DynamicType(str, Enum):

    PASSIVE = "PASSIVE"
    ACTIVE = "ACTIVE"
    CONSTRAINED = "CONSTRAINED"

class MotionVerb(str, Enum):

    # State
    REST = "rest"
    STOP = "stop"

    # Generic translation
    MOVE = "move"

    # Gravity / airborne
    FALL = "fall"
    LAUNCH = "launch"
    FLY = "fly"
    LAND = "land"
    BOUNCE = "bounce"

    # Surface motion
    ROLL = "roll"
    SLIDE = "slide"

    # Rotational / constrained
    SWING = "swing"
    ROTATE = "rotate"
    ORBIT = "orbit"

    # Directed motion
    APPROACH = "approach"
    RETREAT = "retreat"
    HOVER = "hover"

    # Interactions
    COLLIDE = "collide"
    PUSH = "push"
    GRASP = "grasp"
    RELEASE = "release"

    # Carrier relationships
    CARRY = "carry"
    RIDE = "ride"

    # Shape change
    DEFORM = "deform"

VERB_ALIASES: dict[str, MotionVerb] = {
    # ---------------------------------------------------------
    # Generic movement
    # ---------------------------------------------------------
    "move": MotionVerb.MOVE,
    "moves": MotionVerb.MOVE,
    "moving": MotionVerb.MOVE,
    "travel": MotionVerb.MOVE,
    "travels": MotionVerb.MOVE,
    "traveling": MotionVerb.MOVE,
    "travelling": MotionVerb.MOVE,

    # Powered ground vehicles
    "drive": MotionVerb.MOVE,
    "drives": MotionVerb.MOVE,
    "driving": MotionVerb.MOVE,
    "accelerate": MotionVerb.MOVE,
    "accelerates": MotionVerb.MOVE,
    "accelerating": MotionVerb.MOVE,

    # ---------------------------------------------------------
    # Surface
    # ---------------------------------------------------------
    "rolling": MotionVerb.ROLL,
    "rolls": MotionVerb.ROLL,

    "sliding": MotionVerb.SLIDE,
    "slides": MotionVerb.SLIDE,
    "slip": MotionVerb.SLIDE,
    "slips": MotionVerb.SLIDE,

    # ---------------------------------------------------------
    # Gravity
    # ---------------------------------------------------------
    "falling": MotionVerb.FALL,
    "falls": MotionVerb.FALL,
    "dropping": MotionVerb.FALL,
    "drop": MotionVerb.FALL,
    "drops": MotionVerb.FALL,

    # ---------------------------------------------------------
    # Airborne
    # ---------------------------------------------------------
    "flying": MotionVerb.FLY,
    "flies": MotionVerb.FLY,
    "flutter": MotionVerb.FLY,
    "fluttering": MotionVerb.FLY,

    "launching": MotionVerb.LAUNCH,
    "launched": MotionVerb.LAUNCH,
    "throw": MotionVerb.LAUNCH,
    "throws": MotionVerb.LAUNCH,
    "thrown": MotionVerb.LAUNCH,
    "jump": MotionVerb.LAUNCH,

    # ---------------------------------------------------------
    # Rotation
    # ---------------------------------------------------------
    "swinging": MotionVerb.SWING,
    "swings": MotionVerb.SWING,
    "oscillate": MotionVerb.SWING,
    "oscillating": MotionVerb.SWING,
    "sway": MotionVerb.SWING,
    "swaying": MotionVerb.SWING,

    "spin": MotionVerb.ROTATE,
    "spins": MotionVerb.ROTATE,
    "rotating": MotionVerb.ROTATE,

    "orbiting": MotionVerb.ORBIT,
    "revolve": MotionVerb.ORBIT,

    # ---------------------------------------------------------
    # Collision
    # ---------------------------------------------------------
    "colliding": MotionVerb.COLLIDE,
    "collision": MotionVerb.COLLIDE,
    "hit": MotionVerb.COLLIDE,
    "hits": MotionVerb.COLLIDE,
    "strike": MotionVerb.COLLIDE,
    "strikes": MotionVerb.COLLIDE,
    "struck": MotionVerb.COLLIDE,
    "impact": MotionVerb.COLLIDE,

    # ---------------------------------------------------------
    # Push
    # ---------------------------------------------------------
    "pushing": MotionVerb.PUSH,
    "pushes": MotionVerb.PUSH,
    "shove": MotionVerb.PUSH,

    # ---------------------------------------------------------
    # Carrier semantics
    # ---------------------------------------------------------
    "carrying": MotionVerb.CARRY,
    "carries": MotionVerb.CARRY,

    "riding": MotionVerb.RIDE,
    "rides": MotionVerb.RIDE,

    # ---------------------------------------------------------
    # State transitions
    # ---------------------------------------------------------
    "releasing": MotionVerb.RELEASE,
    "releases": MotionVerb.RELEASE,
    "released": MotionVerb.RELEASE,

    "landing": MotionVerb.LAND,
    "lands": MotionVerb.LAND,

    "bouncing": MotionVerb.BOUNCE,
    "bounces": MotionVerb.BOUNCE,

    "stopping": MotionVerb.STOP,
    "stops": MotionVerb.STOP,
    "halt": MotionVerb.STOP,
    "decelerate": MotionVerb.STOP,

    # ---------------------------------------------------------
    # Static
    # ---------------------------------------------------------
    "static": MotionVerb.REST,
    "stationary": MotionVerb.REST,
    "idle": MotionVerb.REST,
    "still": MotionVerb.REST,

    # ---------------------------------------------------------
    # Other
    # ---------------------------------------------------------
    "hovering": MotionVerb.HOVER,
    "approaching": MotionVerb.APPROACH,
    "retreating": MotionVerb.RETREAT,

    "grabbing": MotionVerb.GRASP,
    "grab": MotionVerb.GRASP,

    "deforming": MotionVerb.DEFORM,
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
