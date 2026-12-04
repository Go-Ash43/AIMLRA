import numpy as np

from edgeslide_ext.bound_geometry import _setup, threshold
from rotation_filter import rotation_rate_bound
from env.safety import edge_geometry


def test_threshold_brackets_sign_change_of_original_bound():
    env, parameters, envelope = _setup()
    row = threshold(0.05, 0.0, env=env, parameters=parameters, envelope=envelope)
    # Known value from the adopted calibration (just below the 30 mm success band edge).
    assert 29.0 < row["overhang_threshold_mm"] < 30.0
    half = np.asarray(env["slab"]["half_size"][:2], float)
    xe, c = env["counter"]["x_max"], env["params"]["limits"]["com_offset_abs"]
    for shift, positive in ((-1e-4, True), (1e-4, False)):
        x = xe - half[0] + row["overhang_threshold_mm"] / 1000 + shift
        g = edge_geometry(np.array([x, 0.0, 0.0]), half, xe, c)
        b = rotation_rate_bound(g["d"], env["safety"]["delta"], env["task"]["max_tip_speed"], 0.05, parameters, envelope)
        assert (b is not None and b > 0) == positive


def test_threshold_monotone_in_friction():
    env, parameters, envelope = _setup()
    values = [threshold(mu, 0.0, env=env, parameters=parameters, envelope=envelope)["overhang_threshold_mm"]
              for mu in (0.05, 0.1, 0.35)]
    assert values[0] < values[1] < values[2]
