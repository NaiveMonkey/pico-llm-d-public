"""Standalone Pi smoke test against a loopback-only fake SSE server."""

import json
import sys
import threading
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import StringIO

import run


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        assert (
                self.headers["X-Priority"] == "1" and self.headers["X-Tenant-Id"] == "demo"
        )
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        tool = not any(m["role"] == "tool" for m in data["messages"])
        delta = {"role": "assistant", "content": "OK"}
        if tool:
            delta = {
                "role": "assistant",
                "tool_calls": [
                    {
                        "index": 0,
                        "id": "call_example",
                        "type": "function",
                        "function": {"name": "read", "arguments": '{"path":"note.md"}'},
                    }
                ],
            }
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        for part, stop in [(delta, None), ({}, "tool_calls" if tool else "stop")]:
            chunk = {
                "id": "chatcmpl-demo",
                "object": "chat.completion.chunk",
                "created": 1,
                "model": run.MODEL,
                "choices": [{"index": 0, "delta": part, "finish_reason": stop}],
            }
            self.wfile.write(("data: " + json.dumps(chunk) + "\n\n").encode())
        self.wfile.write(b"data: [DONE]\n\n")


if __name__ == "__main__":
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        run.PORT = server.server_port
        sys.argv = [
            "run.py",
            "queue/study",
            "--tenant",
            "demo",
            "--priority",
            "1",
            "--execute",
        ]
        output = StringIO()
        with redirect_stdout(output):
            try:
                run.main()
            except SystemExit as exc:
                assert exc.code == 0, output.getvalue()
        summary = json.loads(output.getvalue())
        assert summary["reads"] == ["note.md"] and summary["http_statuses"] == [
            200,
            200,
        ]
        assert 0 < summary["first_text_s"] <= summary["elapsed_s"]
        print(output.getvalue().strip())
