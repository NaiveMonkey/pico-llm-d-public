import asyncio

from pico_llm_d.flow_control.entry import QueueEntry, FlowKey


def test_queue_entry_creation():
    async def run():
        entry = QueueEntry.create(
            request_id="request-001",
            tenant_id="tenant-a",
            priority=1,
            timeout_seconds=10,
        )

        assert entry.request_id == "request-001"
        assert entry.tenant_id == "tenant-a"
        assert entry.priority == 1

        assert isinstance(entry.flow_key, FlowKey)
        assert entry.flow_key == FlowKey(
            priority=1,
            tenant_id="tenant-a",
        )

        assert entry.deadline is not None
        assert not entry.release_future.done()

        entry.release_future.set_result(None)

        assert entry.release_future.done()

    asyncio.run(run())
