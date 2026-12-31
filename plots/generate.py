"""Render the submission figures offline with python -m plots.generate."""

import csv
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from cluster.capacity_report import capacity_rows
from metrics.verify import main as verify

OUT = Path(__file__).resolve().parent
DATA = OUT.parent / "metrics"
INK, MUTED, LINE = "#142F45", "#475F71", "#DBE4EA"
TEAL, BLUE, RUST = "#00796F", "#345CAB", "#B64326"
MODES = {"colocated": "Colocated", "pd": "P/D"}
STYLE = {
    "font.size": 11,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
    "axes.edgecolor": LINE,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "xtick.major.pad": 8,
    "ytick.major.pad": 7,
    "axes.axisbelow": True,
    "grid.color": LINE,
    "legend.frameon": False,
}


def read(path):
    return json.loads((DATA / path).read_text())


def samples(run, metric, job):
    with (DATA / run / "series.csv").open() as stream:
        rows = sorted(
            (float(r["timestamp"]), float(r["value"]))
            for r in csv.DictReader(stream)
            if r["job"] == job and r["metric"] == metric
        )
    if not rows or len({t for t, _ in rows}) != len(rows):
        raise ValueError(f"Expected one series for {run} {job} {metric}")
    return zip(*rows)


def canvas(number, section, title, subtitle, note, *, height=6.1):
    fig = plt.figure(figsize=(12, height))
    fig.text(
        0.055,
        0.934,
        f"PICO-LLM-D     /     {number:02}     {section.upper()}",
        color=TEAL,
        size=10,
        weight="bold",
    )
    fig.text(
        0.945,
        0.934,
        "2 × RTX A6000     •     GLM-4.7-Flash-AWQ",
        ha="right",
        color=MUTED,
        size=10,
    )
    fig.text(0.055, 0.84, title, size=21, weight="bold")
    fig.text(0.055, 0.78, subtitle, size=11.5, color=MUTED)
    fig.add_artist(plt.Line2D([0.055, 0.945], [0.108, 0.108], color=LINE))
    fig.text(0.055, 0.048, note, size=10.5, color=MUTED)
    fig.subplots_adjust(left=0.105, right=0.945, top=0.64, bottom=0.22, wspace=0.22)
    return fig


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=160, metadata={"Software": "Matplotlib"})
    plt.close(fig)


def key(fig, entries):
    entries = list(entries)
    fig.legend(
        handles=[Patch(color=c, label=s) for c, s in entries],
        ncol=len(entries),
        loc="center left",
        bbox_to_anchor=(0.046, 0.72),
        handlelength=1.1,
        fontsize=10.5,
    )


def turns(run):
    return [
        json.loads(line)
        for line in (DATA / run / "turns.jsonl").read_text().splitlines()
    ]


def validation():
    fig = canvas(
        1,
        "Pi validation",
        "Investigate succeeded on all 96 attempts across four runs",
        "Each run offered 24 turns per class at 0.60 turns/s overall. Timing columns show medians for successful turns.",
        "Both clocks start at Pi launch. First text ends at the first nonempty text delta. Turn E2E includes tools and retries.",
        height=7.8,
    )
    fig.subplots_adjust(
        left=0.055, right=0.945, top=0.735, bottom=0.145, wspace=0.10, hspace=0.25
    )
    classes = ("explain", "study", "investigate", "batch")
    for row, version in zip(fig.subplots(2, 2), ("initial", "revised")):
        for ax, (mode, label) in zip(row, MODES.items()):
            records = turns(f"{mode}-steady-{version}")
            ax.set(xlim=(0, 1), ylim=(3.55, -1.9))
            ax.axis("off")
            ax.text(
                0, -1.46, f"{version.title()}   /   {label}", weight="bold", size=13
            )
            columns = (0.37, 0.62, 0.88)
            for x, header in zip(
                columns, ("Success", "First text (s)", "Turn E2E (s)")
            ):
                ax.text(
                    x, -0.81, header, ha="center", color=MUTED, weight="bold", size=10
                )
            for i, name in enumerate(classes):
                group = [
                    t
                    for t in records
                    if ("batch" if t["priority"] else t["task"].split("/")[-1]) == name
                ]
                successful = [t for t in group if t["ok"]]
                ax.text(0, i, name.title(), va="center", weight="bold")
                ax.barh(i, 0.20, left=0.27, height=0.85, color="#E6EEF4")
                ax.barh(
                    i,
                    0.20 * len(successful) / len(group),
                    left=0.27,
                    height=0.85,
                    color="#B3E3DB",
                )
                ax.text(
                    columns[0],
                    i,
                    f"{len(successful)}/{len(group)}",
                    ha="center",
                    va="center",
                    weight="bold",
                )
                for x, metric in zip(columns[1:], ("first_text_s", "elapsed_s")):
                    seconds = median(t[metric] for t in successful)
                    ax.text(x, i, f"{seconds:.2f}", ha="center", va="center", size=12)
    save(fig, "validation")


def sweep():
    fig = canvas(
        2,
        "Pi burst",
        "More Pi turns succeeded at higher dispatch limits",
        "20 simultaneous Study turns per run, split evenly between interactive and batch.",
        "One burst per setting in the initial build. A failed turn can include successful HTTP responses.",
    )
    colors = [TEAL, "#D9E1E9"]
    key(fig, zip(colors, ["Succeeded", "Failed"]))
    for ax, (mode, label) in zip(fig.subplots(1, 2), MODES.items()):
        ax.set_title(label)
        for i, slots in enumerate([2, 4, 8, 16]):
            burst = turns(f"{mode}-sweep-{slots}")
            good = sum(t["ok"] for t in burst)
            bottom = 0
            for n, c in zip([good, len(burst) - good], colors):
                ax.bar(i, n, bottom=bottom, width=0.66, color=c)
                if n:
                    ax.text(
                        i,
                        bottom + n / 2,
                        str(n),
                        ha="center",
                        va="center",
                        color="white" if c == TEAL else INK,
                        weight="bold",
                        size=10,
                    )
                bottom += n
        ax.set(
            xticks=range(4),
            xticklabels=[2, 4, 8, 16],
            xlabel="Global dispatch slots",
            yticks=range(0, 21, 5),
            ylim=(0, 20),
        )
        ax.grid(axis="y")
    fig.axes[0].set_ylabel("Pi turns")
    save(fig, "concurrency")


def queue():
    fig = canvas(
        3,
        "Pi overload",
        "Both dispatch slots filled and ten requests queued",
        "16 simultaneous batch turns per run. The gateway queues requests before placement. In P/D, worker 0 prefills and worker 1 decodes.",
        "Initial build. Targets were scraped independently about every 2 s. Brief waits or short prefill work can fall between samples.",
        height=8.6,
    )
    gateway = read("evidence/gateway.json")["runs"]
    grid = fig.subplots(4, 2, sharex="col", sharey="row")
    fig.subplots_adjust(left=0.204, top=0.642, bottom=0.19, hspace=0.28, wspace=0.14)
    for i, (mode, label) in enumerate(MODES.items()):
        run = f"{mode}-overload-2"
        start = read(f"{run}/window.json")["start"]
        events = gateway[run]["outcomes"]
        queue_ax, slots, running, waiting = grid[:, i]
        queue_ax.set_title(
            f"{label}   /   {events['queue_full']} full + {events['queue_timeout']} expired",
            size=12,
        )
        for ax, metric in [
            (queue_ax, "pico_llm_d_queue_depth"),
            (slots, "pico_llm_d_global_dispatch_slots_in_use"),
        ]:
            t, v = samples(run, metric, "gateway")
            x = [a - start for a in t]
            ax.fill_between(x, v, step="post", color="#D4EFEB")
            ax.step(x, v, where="post", color=TEAL, marker="o", ms=3, lw=2)
        queue_ax.set(yticks=[0, 5, 10], ylim=(-0.6, 10.8))
        for ax, state in [(running, "running"), (waiting, "waiting")]:
            for j, c in enumerate((BLUE, RUST)):
                t, v = samples(run, f"vllm:num_requests_{state}", f"worker{j}")
                ax.plot(
                    [a - start for a in t],
                    v,
                    color=c,
                    marker="o" if j == 0 else "x",
                    ms=8 if j == 0 else 5,
                    fillstyle="none",
                    lw=0,
                    label=f"Worker {j}",
                )
        waiting.set(xlim=(-0.6, 56), xlabel="Seconds from capture start")
        for ax in (slots, running, waiting):
            ax.set(yticks=[0, 1, 2], ylim=(-0.28, 2.28))
        for ax in grid[:, i]:
            ax.grid(axis="y")
    labels = ("Queue depth", "Slots in use", "vLLM running", "vLLM waiting")
    for ax, label in zip(grid[:, 0], labels):
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=10)
    fig.legend(
        [grid[0, 0].lines[0], *grid[2, 0].lines],
        ["Gateway", "Worker 0", "Worker 1"],
        loc="center left",
        bbox_to_anchor=(0.046, 0.729),
        ncol=3,
    )
    save(fig, "queue")


def capacity():
    fig = canvas(
        4,
        "Capacity",
        "The final KV pools fit 25 or 27 full-length sequences",
        "Independent sequences per GPU, rounded to 16-token blocks. Each role in P/D has its own pool.",
        "Planning uses 90% of final blocks. The validation gateway had 16 global slots. Actual occupancy depends on the workload.",
    )
    keys = ["paper_sequences", "kv_sequences", "planning_sequences"]
    colors = ["#ACBFD3", BLUE, TEAL]
    key(
        fig, zip(colors, ["Paper estimate", "Final KV pool capacity", "Planning bound"])
    )
    for ax, (mode, label) in zip(fig.subplots(1, 2), MODES.items()):
        rows = [r for r in capacity_rows(mode) if r["worker"] == 0]
        ax.set_title(label)
        for j, (k, c) in enumerate(zip(keys, colors)):
            bars = ax.bar(
                [i + (j - 1) * 0.26 for i in range(3)],
                [r[k] for r in rows],
                width=0.235,
                color=c,
            )
            ax.bar_label(bars, padding=3, fontsize=10)
        ax.set(
            xticks=range(3),
            xticklabels=[
                f"{s}\n{r['tokens']:,} tokens"
                for s, r in zip(["Context", "Matrix peak", "Budget"], rows)
            ],
            ylim=(0, 118),
        )
        ax.grid(axis="y")
    fig.axes[0].set_ylabel("Sequences per GPU")
    save(fig, "capacity")


def routing():
    data = read("evidence/supplement.json")
    fig = canvas(
        5,
        "Synthetic routing",
        "With prefix scoring, all 16 pairs reused their first worker",
        "Eight sequential pairs per seed and policy. Each pair shared a long prefix and ended with different text.",
        "Revised colocated gateway. Policy order was reversed for the second seed. This serial test does not measure throughput.",
    )
    key(fig, [(BLUE, "Seed 601"), (TEAL, "Seed 602")])
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": [1.5, 1]})
    fig.subplots_adjust(left=0.21, wspace=0.18)
    left.set_title("Median second-request TTFT (ms)", size=12)
    for i, policy in enumerate(("load", "headroom", "prefix")):
        pair = [data[f"synthetic-{policy}{n}"] for n in (1, 2)]
        for j, (r, c) in enumerate(zip(pair, (BLUE, TEAL))):
            bar = left.barh(i - 0.17 + j * 0.34, r["second_ms"], height=0.29, color=c)
            left.bar_label(bar, fmt="%.1f", padding=5, fontsize=10)
        vals = [
            f"{sum(r['same'] for r in pair)}/16",
            f"{sum(r['hits'] for r in pair):,.0f}",
        ]
        for x, s in enumerate(vals):
            right.text(
                x,
                i,
                s,
                ha="center",
                va="center",
                size=16,
                color=TEAL if i == 2 else INK,
                weight="bold",
            )
    left.set(
        yticks=range(3),
        yticklabels=["Load", "Load + KV", "Load + KV + prefix"],
        xlim=(0, 350),
        ylim=(2.5, -0.5),
    )
    left.grid(axis="x")
    right.set(ylim=left.get_ylim(), xlim=(-0.5, 1.5))
    right.axis("off")
    for x, s in enumerate(("Same worker", "Hit tokens")):
        right.text(x, -0.65, s, weight="bold", ha="center", size=11)
    save(fig, "routing")


def pressure():
    data = read("evidence/supplement.json")
    rows = [data[f"synthetic-pressure{n}"] for n in (4, 8, 16)]
    fig = canvas(
        6,
        "Synthetic pressure",
        "Throughput flattened as client latency rose",
        "Unique prompts with about 8,180 input and 32 output tokens. The client measured time to first text and to completion.",
        "Revised colocated gateway. One run per setting with 16, 32 and 80 requests respectively. The cache persisted across runs.",
    )
    axes = fig.subplots(1, 4)
    fig.subplots_adjust(wspace=0.35, top=0.653)
    for ax, values, title, color, fmt in zip(
        axes,
        [
            [r["tps"] for r in rows],
            [r["median_ms"] / 1000 for r in rows],
            [r["e2e_median_ms"] / 1000 for r in rows],
            [max(r["peak_kv"]) * 100 for r in rows],
        ],
        ["Input tokens/s", "Median TTFT (s)", "Median E2E (s)", "Peak active KV (%)"],
        [TEAL, BLUE, "#594786", RUST],
        ["{:,.0f}", "{:.2f}", "{:.2f}", "{:.2f}"],
    ):
        ax.set_title(title, size=12)
        bars = ax.bar(range(3), values, color=color, width=0.62)
        ax.bar_label(bars, labels=[fmt.format(x) for x in values], padding=4)
        ax.set(
            xticks=range(3),
            xticklabels=[r["concurrency"] for r in rows],
            ylim=(0, max(values) * 1.22),
            xlabel="Concurrency",
        )
        ax.grid(axis="y")
    save(fig, "pressure")


def eviction():
    run = "synthetic-pressure16"
    s = read("evidence/supplement.json")[run]
    with (DATA / run / "evictions.csv").open() as stream:
        events = list(csv.DictReader(stream))
    x = [int(r["unix_second"]) - s["start"] for r in events]
    removed = [int(r["observed_blocks"]) for r in events]
    deleted = [int(r["indexed_blocks_removed"]) for r in events]
    fig = canvas(
        7,
        "Synthetic eviction",
        f"{sum(removed):,} block removals matched {sum(deleted):,} index deletions",
        "Colocated, concurrency 16. The engines recycled cached blocks while sampled active KV stayed below 16%.",
        "Gateway index deletions track routing metadata. They do not quantify physical memory released. Neither engine preempted.",
    )
    top, low = fig.subplots(2, 1, sharex=True)
    fig.subplots_adjust(left=0.15, top=0.70, bottom=0.217, hspace=0.19)
    for j, c in enumerate((BLUE, TEAL)):
        t, v = samples(run, "vllm:kv_cache_usage_perc", f"worker{j}")
        top.plot(
            [a - s["start"] for a in t],
            [100 * a for a in v],
            marker="o" if j == 0 else "x",
            ms=4,
            color=c,
            label=f"Worker {j}",
            lw=1.5,
        )
    top.set(ylabel="Active KV (%)", ylim=(0, 19), yticks=[0, 5, 10, 15])
    low.bar(x, removed, color="#AEC3DA", width=0.86, label="Engine removals")
    low.scatter(x, deleted, color=RUST, s=16, label="Index deletions")
    low.set(
        ylabel="Blocks per second",
        xlabel="Seconds from capture start",
        xlim=(0, s["end"] - s["start"]),
        ylim=(0, 1000),
    )
    for ax in (top, low):
        ax.grid(axis="y")
        ax.legend(loc="upper left", ncol=2, fontsize=9)
    save(fig, "evictions")


def hops():
    rows = [r for r in read("evidence/hops.json")["runs"] if r["decode_nixl"]]
    counter = "nixl_xfer_time_seconds_count"
    initial = sum(r[counter] for r in read("evidence/pd-initial.json").values())
    _, counts = samples("pd-steady-revised", f"vllm:{counter}", "worker1")
    revised = counts[-1] - counts[0]
    fig = canvas(
        8,
        "Pi transfer",
        "Decode pulled fewer bytes on the two cache hits",
        f"Pi P/D recorded {initial + revised:g} NIXL transfers ({initial:g} initial, {revised:g} revised). Four isolated initial requests let us verify bytes per transfer.",
        "Request 4 followed a cache reset and gateway restart. Output lengths varied. These observations cannot isolate warmup effects.",
    )
    left, right = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.14, wspace=0.26)
    for ax, values, title, fmt, color in [
        (
            left,
            [r["decode_nixl"]["bytes"] for r in rows],
            "Decode transfer (bytes)",
            "{:,.0f}",
            TEAL,
        ),
        (
            right,
            [r["workers"][r["dst"]]["engine_ttft_ms"] for r in rows],
            "Decode engine TTFT (ms)",
            "{:.1f}",
            BLUE,
        ),
    ]:
        ax.set_title(title)
        bars = ax.barh(range(len(rows)), values, color=color, height=0.58)
        ax.bar_label(
            bars, labels=[fmt.format(v) for v in values], padding=6, fontsize=10.5
        )
        ax.set(
            ylim=(3.55, -0.55), xlim=(0, max(values) * 1.4), xticks=[], yticks=range(4)
        )
        ax.spines["bottom"].set_visible(False)
    left.set_yticklabels([f"Request {i}" for i in range(1, 5)])
    right.set_yticklabels(
        [
            f"{r['workers'][r['dst']]['prefix_hit_tokens']:.0f} / {r['prompt_tokens']}\nhit tokens"
            for r in rows
        ],
        size=10,
    )
    save(fig, "nixl")


def recovery():
    rec = read("evidence/gateway.json")["recovery"]
    fig = canvas(
        9,
        "Pi recovery",
        "The gateway stayed reachable through two outages",
        "A single worker stopped first. When both stopped, the gateway rejected the probe with HTTP 503 before assignment.",
        "Recovery required three healthy scrapes and refreshed gateway observations. The first Pi probe after full recovery still failed.",
    )
    ax = fig.subplots()
    fig.subplots_adjust(left=0.155, top=0.68, bottom=0.23)
    key(fig, [(TEAL, "Scrape up"), (RUST, "Scrape down")])
    # Align the first observed worker-1 outage to the command log's time origin.
    times, up = samples("recovery", "up", "worker1")
    start = times[up.index(0)] - rec["up_transitions"]["worker1"][0][0]
    for i, job in enumerate(("gateway", "worker0", "worker1")):
        t, v = samples("recovery", "up", job)
        edges = [0] + [j for j in range(1, len(v)) if v[j] != v[j - 1]] + [len(v) - 1]
        for a, b in pairwise(edges):
            ax.barh(
                i,
                t[b] - t[a],
                left=t[a] - start,
                height=0.48,
                color=TEAL if v[a] else RUST,
            )
    for stage in rec["commands_and_checks"].values():
        a, b = stage["start_command_s"], stage["recovered_s"]
        ax.annotate(
            "",
            xy=(a, -0.65),
            xytext=(b, -0.65),
            arrowprops={"arrowstyle": "<->", "color": INK},
        )
        ax.text((a + b) / 2, -0.86, f"{b - a} s", weight="bold", ha="center")
        for t, label in [(a, "Restart"), (b, "Ready checks")]:
            ax.vlines(t, -0.58, 2.44, colors=INK, ls="--", lw=1)
            ax.text(t, 2.77, label, ha="center", size=10)
    ax.set(
        yticks=[0, 1, 2],
        yticklabels=["Gateway", "Worker 0", "Worker 1"],
        ylim=(3, -1.2),
        xlim=(0, 330),
        xlabel="Seconds from capture start",
    )
    save(fig, "recovery")


def prefix():
    data = read("evidence/prefix.json")
    fig = canvas(
        10,
        "Synthetic cache reuse",
        "Only shared prompts produced prefix hits",
        "Six requests per condition, each with 512 input and 128 output tokens. The shared condition ran first.",
        "Initial build. Engine prefix caching was active while gateway KV events were disconnected. P/D stages see the same prompt.",
    )
    key(fig, [(TEAL, "Shared prefix"), (BLUE, "Unique prompts")])
    left, right = fig.subplots(1, 2)
    left.set_title("Engine hit tokens per 3,072 queried", size=12)
    right.set_title("Mean client TTFT (ms)", size=12)
    for i, (kind, color) in enumerate([("shared", TEAL), ("unique", BLUE)]):
        colocated, split = [data[f"{mode}-{kind}"] for mode in MODES]
        groups = [colocated["workers"], *([w] for w in split["workers"])]
        hits = [sum(w["prefix_cache_hits_total"] for w in group) for group in groups]
        ttft = [r["client_ttft_ms"] for r in (colocated, split)]
        for ax, values, fmt in [(left, hits, "{:,.0f}"), (right, ttft, "{:.1f}")]:
            bars = ax.bar(
                [j + (i - 0.5) * 0.34 for j in range(len(values))],
                values,
                width=0.31,
                color=color,
            )
            ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=4)
            ax.grid(axis="y")
    left.set(
        xticks=range(3),
        xticklabels=["Colocated", "P/D prefill", "P/D decode"],
        ylim=(0, 3072),
    )
    right.set(xticks=range(2), xticklabels=list(MODES.values()), ylim=(0, 575))
    save(fig, "prefix")


if __name__ == "__main__":
    verify()
    with plt.rc_context(STYLE):
        for render in (
            validation,
            sweep,
            queue,
            capacity,
            routing,
            pressure,
            eviction,
            hops,
            recovery,
            prefix,
        ):
            render()
