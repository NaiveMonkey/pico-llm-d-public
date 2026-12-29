# Local experiment monitoring

Use Docker Desktop on macOS. Compose publishes the dashboards on loopback and reaches the Mac through
host.docker.internal. Run from this folder. Keep remote ports private. In a dedicated terminal set GPU_HOST to your SSH
destination and run:

```sh
ssh -NT -o ExitOnForwardFailure=yes -o ServerAliveInterval=15 \
  -L 127.0.0.1:9000:127.0.0.1:9000 \
  -L 127.0.0.1:18000:127.0.0.1:8000 \
  -L 127.0.0.1:18001:127.0.0.1:8001 "$GPU_HOST"
```

Use localhost:9000 for Pi. No KV event forwarding is needed when the gateway runs beside both workers. If Pi already
forwards the gateway, share the same tunnel rather than binding the same port twice.

```sh
export GRAFANA_PASSWORD="$(openssl rand -hex 16)"
docker compose up -d
open http://127.0.0.1:9090/targets
open http://127.0.0.1:3000/d/pico
```

Log in as admin with the generated password. Require all three targets UP before loading the system. Check that each
current target has remained UP for at least three consecutive scrapes before starting a window. If a target fails, check
the tunnel from the Mac and then from the Prometheus container with
`docker compose exec prometheus wget -qO- http://host.docker.internal:9000/health`. Keep SSH binds on loopback. The
queue is global and unassigned. Worker labels identify engine queues, not gateway reservations. NIXL panels may be empty
in colocated mode. Record the worker role mapping from the generated profile.

```sh
start=$(date +%s)
# Run a workload in a separate terminal, allowing several scrapes before and after.
end=$(date +%s)
python3 export.py colocated-01 "$start" "$end"
```

Each run ID must be new. Export writes private artifacts/<run>/series.csv at repository root: timestamp (Unix seconds),
job, metric, labels (JSON), value. Range is (start, end]. Check up values and sample gaps for each target; a successful
export only verifies at least one good scrape per job. Two-second samples can miss short queues. Compare counter deltas
within a single process lifetime; separate restarts. Do not publish raw labels without review. Keep remote snapshots as
backup. Stop with docker compose down (retain the volume).
