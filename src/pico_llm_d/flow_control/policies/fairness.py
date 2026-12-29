# Select between tenants.
from pico_llm_d.flow_control.entry import FlowKey


class FairnessPolicy:
    def __init__(self):
        self._last_selected: dict[int, str] = {}

    def select(self, flow_keys: list[FlowKey]) -> FlowKey | None:
        if not flow_keys:
            return None

        sorted_keys = sorted(flow_keys, key=lambda k: k.tenant_id)
        priority = sorted_keys[0].priority
        last_tenant_id = self._last_selected.get(priority)

        selected_key = sorted_keys[0]

        if last_tenant_id is not None:
            for key in sorted_keys:
                if key.tenant_id > last_tenant_id:
                    selected_key = key
                    break

        self._last_selected[priority] = selected_key.tenant_id
        return selected_key
