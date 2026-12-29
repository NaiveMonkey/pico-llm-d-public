from pico_llm_d.data_layer.kv_events.sequence_tracker import SequenceTracker, SequenceStatus


def test_first_sequence():
    sequence_tracker = SequenceTracker()

    status = sequence_tracker.observe(0)
    assert status == SequenceStatus.FIRST


def test_first_sequence_non_zero():
    sequence_tracker = SequenceTracker()

    status = sequence_tracker.observe(100)
    assert status == SequenceStatus.FIRST


def test_contiguous_sequence():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(0)
    status = sequence_tracker.observe(1)
    assert status == SequenceStatus.CONTIGUOUS


def test_duplicate_sequence():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(5)
    status = sequence_tracker.observe(5)
    assert status == SequenceStatus.DUPLICATE


def test_sequence_gap():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(5)
    status = sequence_tracker.observe(8)
    assert status == SequenceStatus.GAP


def test_contiguous_after_gap():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(5)
    sequence_tracker.observe(8)
    status = sequence_tracker.observe(9)
    assert status == SequenceStatus.CONTIGUOUS


def test_sequence_reset():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(100)
    status = sequence_tracker.observe(0)
    assert status == SequenceStatus.RESET


def test_contiguous_after_reset():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(100)
    sequence_tracker.observe(0)
    status = sequence_tracker.observe(1)
    assert status == SequenceStatus.CONTIGUOUS


def test_explicit_reset():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(100)
    sequence_tracker.reset()
    status = sequence_tracker.observe(50)
    assert status == SequenceStatus.FIRST


def test_contiguous_after_duplicate():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(5)
    sequence_tracker.observe(5)
    status = sequence_tracker.observe(6)
    assert status == SequenceStatus.CONTIGUOUS


def test_sequence_reset_to_non_zero():
    sequence_tracker = SequenceTracker()

    sequence_tracker.observe(100)
    status = sequence_tracker.observe(30)
    assert status == SequenceStatus.RESET
