import {appendFileSync} from "node:fs";
import {resolve} from "node:path";

export default function (pi) {
    const allowed = new Set(JSON.parse(process.env.PICO_READ_FILES).map(path => resolve(path)));
    const record = value => appendFileSync(process.env.PICO_TRACE, JSON.stringify(value) + "\n");
    pi.on("after_provider_response", event => record({status: event.status}));
    let seen = false;
    pi.on("message_update", event => {
        if (!seen && event.assistantMessageEvent?.type === "text_delta" && event.assistantMessageEvent.delta) {
            seen = true;
            record({first_text: Date.now()});
        }
    });
    let calls = 0;
    pi.on("tool_call", async event => {
        if (++calls > allowed.size || event.toolName !== "read" ||
            !allowed.has(resolve(event.input.path))) {
            return {block: true, reason: "Stop reading and answer with available evidence."};
        }
    });
}
