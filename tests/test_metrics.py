from final_warning.metrics import MetricObject, alarm_f1, joint_object_location_success_at_1m


def test_alarm_f1() -> None:
    assert alarm_f1([1, 1, 0, 0], [1, 0, 1, 0]) == 0.5


def test_joint_penalizes_false_positive_and_class_mismatch() -> None:
    target = [[MetricObject("PERSON", (0.0, 0.0, 0.0))]]
    pred = [[MetricObject("PERSON", (0.2, 0.0, 0.0)), MetricObject("CAR", (4.0, 0.0, 0.0))]]
    assert joint_object_location_success_at_1m(target, pred) == 0.5

