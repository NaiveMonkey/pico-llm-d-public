from pico_llm_d.scheduler.picker import MaxScorePicker


def test_pick_highest_score():
    picker = MaxScorePicker()

    scores = {
        "w1": 0.5,
        "w2": 1.8,
        "w3": 1.2,
    }

    for _ in range(5):
        assert picker.pick(scores) == "w2"


def test_round_robin_among_tied_workers():
    picker = MaxScorePicker()

    scores = {
        "w2": 1.8,
        "w3": 0.6,
        "w1": 1.8,
    }

    selected = [
        picker.pick(scores)
        for _ in range(6)
    ]

    assert selected == [
        "w1", "w2",
        "w1", "w2",
        "w1", "w2",
    ]


def test_empty_scores():
    picker = MaxScorePicker()

    assert picker.pick({}) is None
