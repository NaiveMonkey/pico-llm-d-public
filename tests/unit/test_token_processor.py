import pytest

from pico_llm_d.data_layer.prefix_cache.token_processor import (
    TokenProcessor,
)


def test_invalid_block_size():
    with pytest.raises(ValueError):
        TokenProcessor(block_size=0)


def test_empty_tokens():
    processor = TokenProcessor(block_size=4)

    assert processor.compute_block_keys(
        (), "model-a"
    ) == ()


def test_partial_block_only():
    processor = TokenProcessor(block_size=4)

    assert processor.compute_block_keys(
        (1, 2, 3), "model-a"
    ) == ()


def test_full_blocks():
    processor = TokenProcessor(block_size=4)

    keys = processor.compute_block_keys(
        (1, 2, 3, 4, 5, 6, 7, 8),
        "model-a",
    )

    assert len(keys) == 2
    assert keys[0] != keys[1]


def test_ignore_partial_block():
    processor = TokenProcessor(block_size=4)

    full_keys = processor.compute_block_keys(
        (1, 2, 3, 4, 5, 6, 7, 8),
        "model-a",
    )

    partial_keys = processor.compute_block_keys(
        (1, 2, 3, 4, 5, 6, 7, 8, 9, 10),
        "model-a",
    )

    assert full_keys == partial_keys


def test_deterministic_keys():
    processor = TokenProcessor(block_size=4)
    tokens = (1, 2, 3, 4, 5, 6, 7, 8)

    assert (
            processor.compute_block_keys(tokens, "model-a")
            == processor.compute_block_keys(tokens, "model-a")
    )


def test_different_models():
    processor = TokenProcessor(block_size=4)
    tokens = (1, 2, 3, 4, 5, 6, 7, 8)

    keys_a = processor.compute_block_keys(tokens, "model-a")
    keys_b = processor.compute_block_keys(tokens, "model-b")

    assert keys_a[0] != keys_b[0]
    assert keys_a[1] != keys_b[1]


def test_shared_prefix():
    processor = TokenProcessor(block_size=4)

    keys_a = processor.compute_block_keys(
        (1, 2, 3, 4, 5, 6, 7, 8),
        "model-a",
    )

    keys_b = processor.compute_block_keys(
        (1, 2, 3, 4, 9, 10, 11, 12),
        "model-a",
    )

    assert keys_a[0] == keys_b[0]
    assert keys_a[1] != keys_b[1]


def test_same_tokens_with_different_parents():
    processor = TokenProcessor(block_size=4)

    keys_a = processor.compute_block_keys(
        (1, 2, 3, 4, 9, 10, 11, 12),
        "model-a",
    )

    keys_b = processor.compute_block_keys(
        (5, 6, 7, 8, 9, 10, 11, 12),
        "model-a",
    )

    assert keys_a[0] != keys_b[0]
    assert keys_a[1] != keys_b[1]


def test_incremental_block_keys():
    processor = TokenProcessor(block_size=4)

    all_keys = processor.compute_block_keys(
        (1, 2, 3, 4, 5, 6, 7, 8),
        "model-a",
    )

    first_keys = processor.compute_block_keys(
        (1, 2, 3, 4),
        "model-a",
    )

    second_keys = processor.compute_block_keys(
        (5, 6, 7, 8),
        "model-a",
        parent_key=first_keys[-1],
    )

    assert all_keys == first_keys + second_keys
