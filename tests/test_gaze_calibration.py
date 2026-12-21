import pytest

from sightline.perception.gaze_calibration import fit_gaze_calibration


def _known_points():
    points = []
    for yaw in (-20.0, 0.0, 20.0):
        for pitch in (-15.0, 0.0, 15.0):
            x = 0.45 + 0.009 * yaw + 0.006 * pitch + 0.0002 * yaw * yaw
            y = 0.54 - 0.003 * yaw + 0.012 * pitch + 0.0001 * pitch * pitch
            points.append((yaw, pitch, x, y))
    return points


def test_quadratic_calibration_maps_gaze_angles_to_screen_targets():
    points = _known_points()
    calibration = fit_gaze_calibration(points)

    for yaw, pitch, target_x, target_y in points:
        mapped_x, mapped_y = calibration.predict(yaw, pitch)
        assert mapped_x == pytest.approx(target_x, abs=1e-8)
        assert mapped_y == pytest.approx(target_y, abs=1e-8)
    assert len(calibration.to_dict()["coefficients_xy"]) == 2


def test_calibration_rejects_too_few_or_degenerate_samples():
    with pytest.raises(ValueError, match="at least 9"):
        fit_gaze_calibration(_known_points()[:8])

    points = [(1.0, 2.0, index / 8, index / 8) for index in range(9)]
    with pytest.raises(ValueError, match="did not vary enough"):
        fit_gaze_calibration(points)
