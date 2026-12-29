import hashlib

import msgspec


class TokenProcessor:

    def __init__(self, block_size: int = 16):
        if block_size <= 0:
            raise ValueError("block_size must be positive")

        self._block_size = block_size

    def compute_block_keys(
            self,
            token_ids: tuple[int, ...],
            model_name: str,
            parent_key: str | None = None,
    ) -> tuple[str, ...]:
        if parent_key is None:
            current_key = hashlib.sha256(model_name.encode("utf-8")).hexdigest()
        else:
            current_key = parent_key

        request_keys: list[str] = []
        num_blocks = len(token_ids) // self._block_size

        for i in range(num_blocks):
            block_tokens = token_ids[i * self._block_size: (i + 1) * self._block_size]
            payload = msgspec.msgpack.encode(
                [current_key, block_tokens]
            )
            current_key = hashlib.sha256(payload).hexdigest()
            request_keys.append(current_key)

        return tuple(request_keys)
