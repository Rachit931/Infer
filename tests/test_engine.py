from types import SimpleNamespace

import pytest

from infer.engine import (
    Config,
    KVCacheManager,
    Request,
    SamplingParams,
    ScheduledRequest,
    Scheduler,
)


def make_request(request_id, num_prompt_tokens):
    return Request(request_id, list(range(num_prompt_tokens)), SamplingParams())


def make_kv(num_blocks=8, block_size=4, enable_caching=True):
    return KVCacheManager(num_blocks, block_size, enable_caching)


def make_scheduler(kv, max_num_batched_tokens=8, max_num_seqs=8):
    cfg = SimpleNamespace(
        block_size=kv.block_size,
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=max_num_seqs,
    )
    return Scheduler(cfg, kv)


def test_new_request_only_holds_its_prompt():
    req = make_request("r1", 5)

    assert req.num_tokens == 5
    assert req.num_computed_tokens == 0
    assert req.num_cached_tokens == 0
    assert req.block_ids == []
    assert req.block_hashes == []
    assert req.finished is False
    assert req.finished_reason is None


def test_request_copies_prompt_ids():
    prompt = [1, 2, 3]
    req = Request("r1", prompt, SamplingParams())

    prompt.append(4)

    assert req.token_ids == [1, 2, 3]


def test_output_ids_skips_prompt():
    req = make_request("r1", 3)
    req.token_ids.extend([11, 12])

    assert req.num_tokens == 5
    assert req.output_ids == [11, 12]


def test_torch_backend_uses_16_token_blocks_without_cuda_graphs():
    cfg = Config(model="dummy", attention_backend="torch")

    assert cfg.block_size == 16
    assert cfg.use_cuda_graphs is False


def test_explicit_block_size_survives_config_defaults():
    cfg = Config(model="dummy", attention_backend="torch", block_size=8)

    assert cfg.block_size == 8


@pytest.mark.parametrize(
    "num_tokens, num_computed, num_new, expected",
    [
        (6, 0, 6, True),  # prefill finishes in one step
        (6, 0, 4, False),  # chunked prefill stops mid prompt
        (6, 4, 2, True),  # last chunk finishes the prompt
        (6, 4, 1, False),
        (7, 6, 1, True),  # decode step
    ],
)
def test_completes_prompt(num_tokens, num_computed, num_new, expected):
    scheduled = ScheduledRequest(make_request("r1", num_tokens), num_computed, num_new)

    assert scheduled.completes_prompt is expected


def test_allocate_takes_blocks_from_the_free_list():
    kv = make_kv(num_blocks=4, block_size=4)
    req = make_request("r1", 8)

    assert kv.allocate(req, 8) is True

    assert len(req.block_ids) == 2
    assert kv.num_free == 2
    assert all(kv.ref_cnt[b] == 1 for b in req.block_ids)


def test_allocate_fails_cleanly_when_blocks_run_out():
    kv = make_kv(num_blocks=1, block_size=4)
    req = make_request("r1", 8)

    assert kv.allocate(req, 8) is False

    assert req.block_ids == []
    assert kv.num_free == 1
    assert kv.ref_cnt == [0]


def test_free_request_puts_blocks_back():
    kv = make_kv(num_blocks=4, block_size=4)
    req = make_request("r1", 8)
    kv.allocate(req, 8)
    allocated = list(req.block_ids)

    kv.free_request(req)

    assert req.block_ids == []
    assert kv.num_free == 4
    assert all(b in kv.free for b in allocated)
    assert all(kv.ref_cnt[b] == 0 for b in allocated)


def test_prefix_lookup_ignores_incomplete_blocks():
    kv = make_kv(num_blocks=8, block_size=4)
    first = make_request("r1", 6)
    kv.allocate(first, 6)

    hits = kv.find_cached_prefix(make_request("r2", 6))

    assert hits == [first.block_ids[0]]


def test_prefix_lookup_leaves_the_last_prompt_block_to_compute():
    kv = make_kv(num_blocks=8, block_size=4)
    first = make_request("r1", 8)
    kv.allocate(first, 8)

    hits = kv.find_cached_prefix(make_request("r2", 8))

    assert hits == first.block_ids[:1]


def test_prefix_lookup_misses_different_prompts():
    kv = make_kv(num_blocks=8, block_size=4)
    kv.allocate(make_request("r1", 8), 8)

    other = Request("r2", [99] * 8, SamplingParams())

    assert kv.find_cached_prefix(other) == []


def test_prefix_reuse_shares_blocks_between_requests():
    kv = make_kv(num_blocks=8, block_size=4)
    first = make_request("r1", 8)
    kv.allocate(first, 8)

    second = make_request("r2", 8)
    cached = kv.find_cached_prefix(second)
    assert kv.allocate(second, 8 - len(cached) * kv.block_size, cached) is True

    assert second.block_ids[: len(cached)] == cached
    assert kv.ref_cnt[cached[0]] == 2


def test_disabled_caching_stores_no_hashes():
    kv = make_kv(num_blocks=8, block_size=4, enable_caching=False)
    req = make_request("r1", 8)
    kv.allocate(req, 8)

    assert kv.find_cached_prefix(make_request("r2", 8)) == []
    assert all(h is None for h in kv.block_hash)


def test_schedules_a_full_prefill_in_one_step():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=8)
    req = make_request("r1", 8)
    sched.add(req)

    batch = sched.schedule()

    assert [s.req for s in batch] == [req]
    assert (batch[0].num_computed, batch[0].num_new) == (0, 8)
    assert batch[0].completes_prompt
    assert req.num_computed_tokens == 8
    assert len(req.block_ids) == 2


def test_long_prompt_is_split_across_steps():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=4)
    req = make_request("r1", 10)
    sched.add(req)

    steps = []
    for _ in range(3):
        batch = sched.schedule()
        steps.append([(s.num_computed, s.num_new, s.completes_prompt) for s in batch])

    assert steps == [
        [(0, 4, False)],
        [(4, 4, False)],
        [(8, 2, True)],
    ]
    assert req.num_computed_tokens == 10


def test_token_budget_is_shared_between_waiting_requests():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=8)
    first = make_request("r1", 4)
    second = make_request("r2", 4)
    sched.add(first)
    sched.add(second)

    batch = sched.schedule()

    assert [s.req.request_id for s in batch] == ["r1", "r2"]
    assert [s.num_new for s in batch] == [4, 4]
    assert list(sched.waiting) == []


def test_budget_left_over_keeps_second_request_waiting():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=8)
    first = make_request("r1", 8)
    second = make_request("r2", 8)
    sched.add(first)
    sched.add(second)

    batch = sched.schedule()

    assert [s.req.request_id for s in batch] == ["r1"]
    assert list(sched.waiting) == [second]
    assert sched.has_work()


def test_max_num_seqs_limits_admission():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=32, max_num_seqs=1)
    first = make_request("r1", 4)
    second = make_request("r2", 4)
    sched.add(first)
    sched.add(second)

    batch = sched.schedule()

    assert [s.req.request_id for s in batch] == ["r1"]
    assert list(sched.waiting) == [second]


def test_decode_step_processes_the_new_token():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv)
    req = make_request("r1", 4)
    sched.add(req)
    sched.schedule()

    req.token_ids.append(99)
    batch = sched.schedule()

    assert [(s.num_computed, s.num_new) for s in batch] == [(4, 1)]
    assert batch[0].completes_prompt
    assert req.num_computed_tokens == 5


def test_cached_prompt_skips_past_prefill():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=8)
    first = make_request("r1", 8)
    sched.add(first)
    sched.schedule()
    sched.finish(first, "stop")

    second = make_request("r2", 8)
    sched.add(second)
    batch = sched.schedule()

    assert [(s.num_computed, s.num_new) for s in batch] == [(4, 4)]
    assert second.num_cached_tokens == 4


def test_preempts_the_last_running_request_when_out_of_blocks():
    kv = make_kv(num_blocks=2, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=8, max_num_seqs=2)
    first = make_request("r1", 4)
    second = make_request("r2", 4)
    sched.add(first)
    sched.add(second)
    sched.schedule()

    first.token_ids.append(7)
    batch = sched.schedule()

    assert [s.req for s in batch] == [first]
    assert second.block_ids == []
    assert second.num_computed_tokens == 0
    assert list(sched.waiting) == [second]
    assert second.finished is False


def test_preempted_request_goes_back_to_waiting_empty_handed():
    kv = make_kv(num_blocks=3, block_size=4)
    sched = make_scheduler(kv, max_num_batched_tokens=8)
    req = make_request("r1", 8)
    sched.add(req)
    sched.schedule()

    req.token_ids.extend([7] * 5)
    batch = sched.schedule()

    assert batch == []
    assert sched.running == []
    assert list(sched.waiting) == [req]
    assert req.num_computed_tokens == 0
    assert req.block_ids == []
    assert kv.num_free == 3


def test_finish_marks_request_and_releases_its_blocks():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv)
    req = make_request("r1", 4)
    sched.add(req)
    sched.schedule()

    sched.finish(req, "length")

    assert req.finished is True
    assert req.finished_reason == "length"
    assert req.block_ids == []
    assert sched.running == []
    assert not sched.has_work()
    assert kv.num_free == 8


def test_finish_drops_request_that_never_started():
    kv = make_kv(num_blocks=8, block_size=4)
    sched = make_scheduler(kv)
    req = make_request("r1", 4)
    sched.add(req)

    sched.finish(req, "abort")

    assert list(sched.waiting) == []
    assert not sched.has_work()


def test_new_scheduler_has_no_work():
    sched = make_scheduler(make_kv())

    assert sched.has_work() is False
    assert sched.schedule() == []
