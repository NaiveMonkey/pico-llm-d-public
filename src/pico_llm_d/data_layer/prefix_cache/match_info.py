from dataclasses import dataclass


@dataclass(frozen=True)
class PrefixCacheMatchInfo:
    matched_blocks: int
    total_blocks: int
    block_size: int
