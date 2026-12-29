from .models import WorkloadSpec

"""
Scenario	    Workload	Input	Output	Priority
Unique	    Unique Prefix	512	    128	    0
Shared	    Shared Prefix	512	    128	    0
Mixed	    RAG	            1,024	64	    1
Mixed	    Code Generation	128	    512	    1
Mixed	    Interactive	    128	    64	    0
Overload    Long Decode	    128	    512	    0
"""


def specs(name: str, count: int, scale: int = 1) -> list[WorkloadSpec]:
    if name == 'unique':
        return [WorkloadSpec('unique', 512 * scale, 128)] * count
    if name == 'shared':
        return [
            WorkloadSpec('shared', 512 * scale, 128, prefix_group='shared', shared_prefix_tokens=384 * scale)] * count
    if name == 'mixed':
        mix = [WorkloadSpec('rag', 1024 * scale, 64, 1), WorkloadSpec('code', 128 * scale, 512, 1),
               WorkloadSpec('interactive', 128 * scale, 64, 0)]
        return [mix[i % len(mix)] for i in range(count)]
    if name == 'overload':
        return [WorkloadSpec('overload', 128 * scale, 512)] * count
    raise ValueError(name)
