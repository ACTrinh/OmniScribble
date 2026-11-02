import importlib.util
from pathlib import Path


def _load_parsers():
    path = Path(__file__).parents[1] / "utils" / "parsers.py"
    spec = importlib.util.spec_from_file_location("pipeline_parsers", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_segment_output_uses_cells_to_disambiguate_coordinate_order():
    parsers = _load_parsers()
    raw = """The reasoning process: a ball in the upper-left.
identified cells:
ball [(1,2), (2,2), (1,3), (2,3)]
bounding box:
ball [125,62.5,250,187.5]
"""

    parsed = parsers.parse_segment_output(raw)

    assert parsed["ball"]["bbox"] == [16.0, 32.0, 32.0, 32.0]


def test_strokes_are_assigned_to_the_matching_gemini_boxes():
    parsers = _load_parsers()
    svg = """<svg viewBox="0 0 256 256">
      <path d="M 10 10 L 20 20"/>
      <path d="M 200 200 L 220 220"/>
    </svg>"""

    assignments = parsers.assign_strokes_to_segment_boxes(
        svg, {"left": [0, 0, 50, 50], "right": [180, 180, 70, 70]}
    )

    assert assignments == {"left": [0], "right": [1]}


def test_trajectory_file_coordinates_are_top_left_xywh():
    parsers = _load_parsers()

    parsed = parsers._parse_traj("ball\t[10,20,30,40],[12,22,30,40]")

    assert parsed["ball"][0] == {
        "frame": 0,
        "x": 10.0,
        "y": 20.0,
        "w": 30.0,
        "h": 40.0,
        "cx": 25.0,
        "cy": 40.0,
    }
