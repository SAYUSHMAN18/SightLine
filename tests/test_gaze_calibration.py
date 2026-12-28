import numpy as np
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


def test_dense_sixteen_point_grid_generalizes_to_held_out_targets():
    coordinates = (0.1, 0.37, 0.63, 0.9)
    points = [
        ((x - 0.5) * 36.0, (y - 0.5) * 24.0, x, y)
        for y in coordinates
        for x in coordinates
    ]
    calibration = fit_gaze_calibration(points)

    for target_x, target_y in ((0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75), (0.5, 0.25)):
        mapped = calibration.predict((target_x - 0.5) * 36.0, (target_y - 0.5) * 24.0)
        assert mapped == pytest.approx((target_x, target_y), abs=1e-8)


def test_serpentine_five_by_five_grid_fits_quadratic_mapping():
    coordinates = (0.1, 0.3, 0.5, 0.7, 0.9)
    points = [
        ((x - 0.5) * 36.0, (y - 0.5) * 24.0, x, y)
        for row, y in enumerate(coordinates)
        for x in (coordinates[::-1] if row % 2 else coordinates)
    ]
    calibration = fit_gaze_calibration(points)

    for target_x, target_y in ((0.2, 0.2), (0.8, 0.2), (0.2, 0.8), (0.8, 0.8)):
        mapped = calibration.predict((target_x - 0.5) * 36.0, (target_y - 0.5) * 24.0)
        assert mapped == pytest.approx((target_x, target_y), abs=1e-8)


def test_five_point_linear_calibration_maps_targets_and_generalizes():
    points = [
        (-20.0, -15.0, 0.1, 0.1),
        (20.0, -15.0, 0.9, 0.1),
        (0.0, 0.0, 0.5, 0.5),
        (-20.0, 15.0, 0.1, 0.9),
        (20.0, 15.0, 0.9, 0.9),
    ]
    calibration = fit_gaze_calibration(points, model_type="linear")

    for yaw, pitch, target_x, target_y in points:
        assert calibration.predict(yaw, pitch) == pytest.approx((target_x, target_y), abs=1e-8)
    assert calibration.model_type == "linear"
    assert len(calibration.to_dict()["coefficients_xy"][0]) == 3
    assert calibration.predict(10.0, -7.5) == pytest.approx((0.7, 0.3), abs=1e-8)


def test_continuous_lissajous_samples_fit_full_quadratic_mapping():
    points = []
    for index in range(90):
        phase = 2 * np.pi * index / 89
        target_x = 0.5 + 0.4 * np.sin(3 * phase)
        target_y = 0.5 + 0.4 * np.sin(2 * phase)
        points.append(((target_x - 0.5) * 36, (target_y - 0.5) * 24, target_x, target_y))

    calibration = fit_gaze_calibration(points)
    for yaw, pitch, target_x, target_y in points:
        assert calibration.predict(yaw, pitch) == pytest.approx((target_x, target_y), abs=1e-8)


def test_simple_grid_prefers_affine_and_preserves_six_term_api():
    points = [(a, b, .5 + a * .01, .5 - b * .02) for a,b,_,_ in _known_points()]
    mapping = fit_gaze_calibration(points)
    assert mapping.fit_method == "affine"
    assert mapping.coefficients_xy[0][3:] == (0., 0., 0.)
    assert mapping.predict(-10., 5.) == pytest.approx((.4, .4))
    assert mapping.to_dict()["cv_error"] < 1e-8


def test_calibration_rejects_too_few_or_degenerate_samples():
    with pytest.raises(ValueError, match="at least 9"):
        fit_gaze_calibration(_known_points()[:8])

    points = [(1.0, 2.0, index / 8, index / 8) for index in range(9)]
    with pytest.raises(ValueError, match="did not vary enough"):
        fit_gaze_calibration(points)
    with pytest.raises(ValueError, match="at least 5"):
        fit_gaze_calibration(_known_points()[:4], model_type="linear")
    with pytest.raises(ValueError, match="must be linear or quadratic"):
        fit_gaze_calibration(_known_points(), model_type="lissajous")


def test_calibration_rejects_bad_center_and_nearly_collinear_angles():
    points = _known_points()
    points[4] = (0.0, 0.0, 0.99, 0.01)
    with pytest.raises(ValueError, match="inconsistent targets"):
        fit_gaze_calibration(points)
    correlated = [(a, a + b * .001, x, y) for a, b, x, y in _known_points()]
    with pytest.raises(ValueError, match="unstable"):
        fit_gaze_calibration(correlated)
