"""Check global checkpoint scales against sharded/replicated runtime heads."""
import pytest

from vllm_ascend_hif8.kv_runtime import _partition_static_kv_scales


KEY = (0.125, 0.25, 0.5, 1.0)
VALUE = (2.0, 4.0, 8.0, 16.0)


def select(size, rank, local, key=KEY, value=VALUE):
    return _partition_static_kv_scales(
        key, value, tp_size=size, tp_rank=rank, local_num_kv_heads=local
    )


def test_qwen27b_tp2_heads_reconstruct_the_checkpoint_without_rescaling():
    rank0 = select(2, 0, 2)
    rank1 = select(2, 1, 2)
    assert rank0 == ((0.125, 0.25), (2.0, 4.0))
    assert rank1 == ((0.5, 1.0), (8.0, 16.0))
    assert rank0[0] + rank1[0] == KEY
    assert rank0[1] + rank1[1] == VALUE


def test_tp1_preserves_existing_spark_and_qwen_scales():
    assert select(1, 0, 4) == (KEY, VALUE)


def test_kv_replication_uses_qkv_loader_rank_groups():
    expected = [0, 0, 1, 1, 2, 2, 3, 3]
    for rank, head in enumerate(expected):
        assert select(8, rank, 1) == ((KEY[head],), (VALUE[head],))


@pytest.mark.parametrize('size,rank,local,key,value', [
    (0, 0, 4, KEY, VALUE),
    (2, -1, 2, KEY, VALUE),
    (2, 2, 2, KEY, VALUE),
    (2, 0, 4, KEY, VALUE),
    (2, 0, 1, KEY[:3], VALUE[:3]),
    (6, 0, 1, KEY, VALUE),
    (1, 0, 4, KEY, VALUE[:2]),
    (1, 0, 0, (), ()),
])
def test_invalid_topology_or_head_counts_fail_closed(size, rank, local, key, value):
    with pytest.raises(ValueError):
        select(size, rank, local, key, value)
