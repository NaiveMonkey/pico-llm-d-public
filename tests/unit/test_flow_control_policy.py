from pico_llm_d.flow_control.entry import FlowKey
from pico_llm_d.flow_control.policies.fairness import FairnessPolicy
from pico_llm_d.flow_control.policies.priority import PriorityPolicy


def test_priority_burst_limit():
    policy = PriorityPolicy(max_interactive_burst=5)

    interactive = FlowKey(0, "tenant-a")
    batch = FlowKey(1, "tenant-b")

    candidates = [interactive, batch]

    for _ in range(5):
        assert policy.select(candidates) == [interactive]
        policy.record_release(0)

    assert policy.select(candidates) == [batch]

    policy.record_release(1)

    assert policy.interactive_streak == 0
    assert policy.select(candidates) == [interactive]


def test_priority_single_workload():
    policy = PriorityPolicy(max_interactive_burst=5)

    interactive = FlowKey(0, "tenant-a")
    batch = FlowKey(1, "tenant-b")

    assert policy.select([batch]) == [batch]

    for _ in range(5):
        policy.record_release(0)

    assert policy.select([interactive]) == [interactive]
    policy.record_release(0)
    assert policy.select([interactive]) == [interactive]

    policy.record_release(1)

    for _ in range(5):
        policy.record_release(0)
    assert policy.select([interactive, batch]) == [batch]


def test_fairness_round_robin():
    policy = FairnessPolicy()

    interactive1 = FlowKey(0, "tenant-a")
    interactive2 = FlowKey(0, "tenant-b")
    interactive3 = FlowKey(0, "tenant-c")

    candidates = [interactive1, interactive2, interactive3]

    assert policy.select(candidates) == interactive1
    assert policy.select(candidates) == interactive2
    assert policy.select(candidates) == interactive3
    assert policy.select(candidates) == interactive1


def test_fairness_dynamic_flows():
    policy = FairnessPolicy()

    a = FlowKey(0, "tenant-a")
    b = FlowKey(0, "tenant-b")
    c = FlowKey(0, "tenant-c")
    d = FlowKey(1, "tenant-a")
    e = FlowKey(1, "tenant-b")

    assert policy.select([a, b, c]) == a
    assert policy.select([a, b, c]) == b
    assert policy.select([a, c]) == c

    assert policy.select([d, e]) == d
    assert policy.select([d, e]) == e

    assert policy.select([a, c]) == a
    assert policy.select([a, b, c]) == b
