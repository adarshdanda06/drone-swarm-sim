"""Every run gets its own folder (config, metrics, time series, media) and a line in runs/index.jsonl."""
import json, os, platform, sys, time, uuid

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def new_run(kind, config):
    run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + kind + "-" + uuid.uuid4().hex[:6]
    path = os.path.join(ROOT, "runs", run_id)
    os.makedirs(path, exist_ok=True)
    json.dump({"run_id": run_id, "kind": kind, "config": config,
               "env": {"python": sys.version.split()[0], "platform": platform.platform(), "argv": sys.argv},
               "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
              open(os.path.join(path, "run.json"), "w"), indent=2, default=str)
    return run_id, path


def save_json(path, obj):
    json.dump(obj, open(path, "w"), indent=2, default=str)


def index_add(row):
    with open(os.path.join(ROOT, "runs", "index.jsonl"), "a") as f:
        f.write(json.dumps(row, default=str) + "\n")
