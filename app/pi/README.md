# Pi study turns

Use Python 3.12 and the Pi coding agent CLI on the client. Run from the repository root:

```sh
python3 app/pi/run.py queue/study                 # preview; no model call
(cd app/pi && python3 -m unittest test_study)
python3 app/pi/test_local.py                      # real Pi CLI, mock SSE on an ephemeral loopback port
python3 app/pi/run.py queue/study --tenant demo --priority 0 --execute
```

For live runs forward **only the gateway** to localhost:9000 for Pi. The isolated
provider uses /v1 and the GLM served name from cluster/nvidia/env.example.
Priority 0 is interactive, 1 is batch. Each turn starts a fresh temporary
agent directory with no saved session, private configuration or ambient API keys.
Keep the CLI version and source revision fixed and record them with the run.

Choose one topic (lifecycle, admission, routing, queue, cache, split) and one mode:

- explain: no tools; a comparison baseline, not tool-use evidence.
- study: read one original study note.
- investigate: inspect two fixed source files in either order.

Pi uses a 1,024-token output budget per call. Keep it at or below the
gateway's configured maximum (4,096 in the experiment) and leave room for
input within the 16,384-token context. See [output limits and the measured builds](../../DESIGN.md#output-limits-and-the-measured-builds)
for the post-experiment guard correction.

The guard allows only the listed temporary copies via read. It blocks additional
reads but does not sandbox the operating system or guarantee that the model will
follow the protocol. Use only these trusted inputs. A 180-second timeout limits
the turn. Nonzero exit denotes a failed run; retain failures. A successful stop
and matching reads do not grade answer quality.

The final JSON line records wall time including startup and tools. first_text_s
measures time from launching Pi to the first nonempty assistant text delta,
not engine TTFT. HTTP statuses include observed retries. Token counts are
Pi-reported per step; zeros may mean missing streaming usage. Verify against
engine counters. Ordinary runs omit answer text. For the matched validation only,
`--review-samples` in [the Mac checklist](../../cluster/stages.md#answer-review)
requests final text from three Pi subprocesses via private stdout. Keep
`review.json` and the worksheet local. Full transcripts are discarded.
