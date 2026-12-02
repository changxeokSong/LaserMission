"""Try a stage-6 curriculum teacher, then check the single-policy regression."""
import argparse
import csv
import json
from pathlib import Path

import torch

from algos.common import load_policy
from iterate import partition, save_json, total
from laser.campaign_eval import evaluate_campaign
from laser.env import LaserEnv


def best_saved(run):
    with (run/"metrics.csv").open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    step = int(max(rows[1:], key=lambda r: (float(r["success_l6"]), int(r["step"])))["step"])
    final = json.loads((run/"config.json").read_text(encoding="utf-8"))["common"]["total_steps"]
    return run/("model.pt" if step == final else f"ckpt_{step:09d}.pt")


def select_teacher(a):
    scores = {}
    hashes = None
    choices = {"prior": a.expert}
    for name in ("normal", "gap_decay"):
        choices[name] = best_saved(a.root/f"stage6_{name}")
    for name, ckpt in choices.items():
        env = LaserEnv(n_areas=10, seed=920060, worker_id=2458, level=6, build=a.build)
        try:
            score = evaluate_campaign(env, load_policy(ckpt), [6], 20, max_attempts=1, layout_seed=921600)
        finally:
            env.close()
        starts = score["start_hashes_by_batch"]
        assert hashes is None or hashes == starts
        hashes = starts
        scores[name] = {"checkpoint": str(ckpt), "score": score}
    selected = max(choices, key=lambda name: scores[name]["score"]["completed"])
    save_json(a.root/"stage6_teacher_evaluation.json", {"selected": selected, "results": scores})
    print("Stage6 teacher test", {k:v["score"]["completed"] for k,v in scores.items()},
          "selected", selected, flush=True)
    return choices[selected]


def summarize(raw):
    return {side: {
        "one": [total(raw, side, "one", i) for i in range(10)],
        "three": [total(raw, side, "three", i) for i in range(10)],
        "l6": total(raw, side, "level6", 0),
        "by_seed": [r[side]["three"]["completed"] for r in raw],
    } for side in ("base","candidate")}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "build", "expert"):
        p.add_argument(f"--{name}", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    original = [Path(path) for path in json.loads((a.root/"progress.json").read_text(
        encoding="utf-8"))["final"]["recommended_models"]]
    expert = select_teacher(a)
    trial = summarize(partition(a, "round6", 6, original, [expert]*3))
    old, new = trial["base"], trial["candidate"]
    advances = (new["l6"] > old["l6"] and new["three"][5] >= old["three"][5]
                and new["three"][-1] >= old["three"][-1] and new["one"][-1] >= old["one"][-1])
    data = {"trial": trial, "qualified": advances, "confirmed": False,
            "recommended_models": list(map(str, original))}
    save_json(a.root/"stage6_progress.json", data)
    print("Stage6 trial", json.dumps(data), flush=True)
    if advances:
        options = [a.root/"round6"/f"candidate{i}.pt" for i in range(3)]
        data["confirm"] = summarize(partition(a, "confirm6", 6, original, options))
        old, new = data["confirm"]["base"], data["confirm"]["candidate"]
        data["confirmed"] = (new["three"][-1] > old["three"][-1] and new["three"][5] >= old["three"][5]
                             and new["one"][-1] >= old["one"][-1])
        if data["confirmed"]:
            data["recommended_models"] = list(map(str, options))
        save_json(a.root/"stage6_progress.json", data)
        print("Stage6 confirmation", json.dumps(data), flush=True)


if __name__ == "__main__":
    main()

