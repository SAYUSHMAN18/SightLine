from sightline.perception.activity import ActivityTracker


def face(*, status="estimated", yaw=0, pose=(0, 0, 0)):
    return {"gaze_status": status, "gaze_angles_deg": [yaw, 0], "head_pose_deg": list(pose)}


def eyes(left, right):
    return [{"openness": left}, {"openness": right}]


def test_activity_labels_are_confidence_gated_and_directional():
    tracker = ActivityTracker()

    assert tracker.update([face(yaw=-18)], 100) == ["gaze_left"]
    assert tracker.update([face(yaw=18)], 133) == ["gaze_right"]
    assert tracker.update([face(status="eyes_closed", yaw=0)], 166) == ["eyes_closed"]
    assert tracker.update([face(status="eyes_uncertain", yaw=-50)], 199) == []


def test_head_movement_requires_a_recent_pose_change_and_expires():
    tracker = ActivityTracker()

    assert tracker.update([face(pose=(0, 0, 0))], 100) == []
    assert tracker.update([face(pose=(6, 0, 0))], 200) == ["head_moving"]
    assert tracker.update([face(pose=(6, 0, 0))], 700) == []


def test_head_tracking_gap_resets_motion_comparison():
    tracker = ActivityTracker()

    tracker.update([face(pose=(0, 0, 0))], 100)
    assert tracker.update([face(pose=(6, 0, 0))], 200) == ["head_moving"]
    assert tracker.update([], 250) == []
    assert tracker.update([face(pose=(6, 0, 0))], 300) == []


def test_blink_uses_per_eye_open_baseline_and_emits_once_on_reopening():
    tracker = ActivityTracker()
    opened = face()
    opened["eyes"] = eyes(.32, .24)
    closed = face(status="eyes_closed")
    closed["eyes"] = eyes(.14, .10)

    assert tracker.update([opened], 100) == []
    assert tracker.update([opened], 200) == []
    assert tracker.update([opened], 300) == []
    assert tracker.update([closed], 350) == ["eyes_closed"]
    assert tracker.update([closed], 400) == ["eyes_closed"]
    assert tracker.update([opened], 450) == ["blink"]
    assert tracker.update([opened], 500) == []


def test_blink_can_use_an_observed_reopen_across_slow_cpu_sampling():
    tracker = ActivityTracker()
    opened = face()
    opened["eyes"] = eyes(.32, .24)
    closed = face(status="eyes_closed")
    closed["eyes"] = eyes(.12, .09)

    for timestamp in (100, 200, 300):
        tracker.update([opened], timestamp)
    tracker.update([closed], 400)
    assert tracker.update([opened], 1000) == ["blink"]


def test_blink_tracker_rejects_winks_long_closures_and_tracking_gaps():
    tracker = ActivityTracker()
    opened = face()
    opened["eyes"] = eyes(.32, .24)
    wink = face(status="eyes_uncertain")
    wink["eyes"] = eyes(.05, .24)
    closed = face(status="eyes_closed")
    closed["eyes"] = eyes(.10, .08)

    for timestamp in (100, 200, 300):
        tracker.update([opened], timestamp)
    assert "blink" not in tracker.update([wink], 350)
    assert "blink" not in tracker.update([opened], 450)

    for timestamp in (550, 650, 750):
        tracker.update([opened], timestamp)
    tracker.update([closed], 800)
    tracker.update([closed], 1200)
    tracker.update([closed], 1600)
    assert "blink" not in tracker.update([opened], 1700)

    for timestamp in (1800, 1900, 2000):
        tracker.update([opened], timestamp)
    tracker.update([closed], 2050)
    assert tracker.update([], 2150) == []
    assert "blink" not in tracker.update([opened], 2250)
    tracker.update([closed], 2300)
    tracker.update([closed], 3100)
    assert "blink" not in tracker.update([opened], 3200)
