"""One-stage corrections with paired Unity regression and fresh campaign confirmation."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from algos.common import FrozenPolicy, load_policy
from laser.campaign_eval import evaluate_campaign
from laser.env import LEVEL_INDEX, LaserEnv


def policy(net):
    return FrozenPolicy(net, "ppo", range(27), greedy=True)


class Correction(nn.Module):
    def __init__(self, base, stage):
        super().__init__()
        self.base = base.eval()
        self.stage = stage / 4
        self.head = nn.Sequential(nn.Linear(93, 192), nn.Tanh(), nn.Linear(192, 192),
                                  nn.Tanh(), nn.Linear(192, 27))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, obs):
        logits = self.base(obs)
        correction = self.head(torch.cat((obs, logits), dim=-1))
        target = obs[:, LEVEL_INDEX:LEVEL_INDEX + 1] == self.stage
        return torch.where(target, logits + correction, logits)


def save_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


@torch.no_grad()
def collect(env, teacher, student, stage, beta, rng):
    obs, warmup = env.evaluation_reset(stage)
    use_teacher = rng.random(env.n) < beta
    rows = []
    for _ in range(900):
        rows.append(obs[~warmup])
        moves = np.where(use_teacher, teacher.act(obs), student.act(obs))
        result = env.evaluation_step(moves, warmup)
        obs = result["obs"]
        for slot, _, _ in result["results"]:
            use_teacher[slot] = rng.random() < beta
    x = torch.from_numpy(np.concatenate(rows))
    assert len(x) > 0 and torch.all(x[:, LEVEL_INDEX] == stage / 4)
    return x, teacher.net(x)


def fit(base, teacher, stage, seed, build, worker, output):
    torch.manual_seed(7100 + seed + stage * 10)
    rng = np.random.default_rng(7100 + seed + stage * 10)
    frozen = torch.jit.load(str(base))
    actor = Correction(frozen, stage)
    optimizer = torch.optim.Adam(actor.head.parameters(), lr=0.001)
    target = load_policy(teacher, greedy=True)
    assert target.table.tolist() == list(range(27))
    env = LaserEnv(n_areas=16, seed=170000 + stage * 100 + seed, worker_id=worker,
                   level=stage, build=build)
    data, trace = [], []
    try:
        student = policy(actor)
        for beta in (1.0, 0.5, 0.0):
            data.append(collect(env, target, student, stage, beta, rng))
            x, y = (torch.cat(part) for part in zip(*data))
            probs = F.softmax(y, dim=-1)
            for _ in range(10):
                for batch in torch.from_numpy(rng.permutation(len(x))).split(512):
                    estimate = actor(x[batch])
                    loss = F.kl_div(F.log_softmax(estimate, dim=-1), probs[batch], reduction="batchmean")
                    assert torch.isfinite(loss)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            trace.append({"teacher_probability": beta, "samples": len(x), "last_kl": loss.item()})
    finally:
        env.close()
    compiled = torch.jit.trace(actor.eval(), x[:16])
    sample = torch.rand(360, 66)
    levels = torch.tensor([i for i in range(11) if i != stage])
    sample[:, LEVEL_INDEX] = levels[torch.arange(len(sample)) % len(levels)] / 4
    with torch.no_grad():
        torch.testing.assert_close(compiled(sample), frozen(sample), atol=0, rtol=0)
        torch.testing.assert_close(compiled(x[:300]), actor(x[:300]), atol=0, rtol=0)
    compiled.save(str(output))
    save_json(output.with_suffix(".json"), {"base": str(base), "teacher": str(teacher),
                                            "stage": stage, "seed": seed, "rounds": trace})
    return compiled


def compare(build, worker, seed, split, stage, models):
    # Every cycle and the confirmation receive fresh layout numbers.
    labels = {"round9": 865000, "round10": 883000, "confirm": 902000, "round6": 930000, "confirm6": 952000}
    anchor = labels[split] + seed * 2000
    tests = [("one", range(1, 11), 1, 10), ("three", range(1, 11), 3, 10)]
    for i in ((9, 10) if split == "confirm" else (stage,)):
        tests.append((f"level{i}", [i], 1, 10))
    matches, result = {}, {}
    for name, net in models.items():
        env = LaserEnv(n_areas=10, seed=anchor, worker_id=worker, level=1, build=build)
        try:
            scores = {}
            for i, (key, levels, attempts, rounds) in enumerate(tests):
                score = evaluate_campaign(env, policy(net), levels, rounds, attempts,
                                          layout_seed=anchor + i * 120)
                for field in ("start_hashes_by_batch", "retry_start_hashes"):
                    for entry, digest in score[field].items():
                        k = key, field, entry
                        assert matches.setdefault(k, digest) == digest, (split, seed, name, k)
                scores[key] = score
            result[name] = scores
        finally:
            env.close()
    if split != "confirm":
        for mode in ("one", "three"):
            assert result["base"][mode]["cleared"][:stage-1] == result["candidate"][mode]["cleared"][:stage-1]
    return result


def total(items, side, mode, idx):
    return sum(item[side][mode]["cleared"][idx] for item in items)


def worker_job(a):
    torch.set_num_threads(1)
    w = 2420 + a.seed * 3
    base = torch.jit.load(str(a.model))
    if a.split in ("confirm", "confirm6"):
        new = torch.jit.load(str(a.teacher))
    else:
        new = fit(a.model, a.teacher, a.stage, a.seed, a.build, w,
                  a.output / f"candidate{a.seed}.pt")
    result = compare(a.build, w, a.seed, a.split, a.stage, {"base": base, "candidate": new})
    save_json(a.output / f"seed{a.seed}.json", result)
    print(f"{a.split} seed {a.seed}: " + str({m: s["three"]["cleared"] for m, s in result.items()}), flush=True)


def partition(a, split, stage, starting, targets):
    folder = a.root / split
    folder.mkdir(exist_ok=False)
    jobs = []
    for i in range(3):
        command = [sys.executable, "-u", __file__, "worker", "--split", split, "--stage", str(stage),
                   "--seed", str(i), "--model", str(starting[i]), "--teacher", str(targets[i]),
                   "--build", str(a.build), "--output", str(folder)]
        log = (folder / f"seed{i}.log").open("w", encoding="utf-8")
        jobs.append((subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT), log, command))
    save_json(folder / "commands.json", [command for _, _, command in jobs])
    codes = []
    for p, log, _ in jobs:
        codes.append(p.wait())
        log.close()
    if any(codes):
        raise RuntimeError(f"{split} failed: {codes}; see {folder}")
    return [json.loads((folder / f"seed{i}.json").read_text(encoding="utf-8")) for i in range(3)]


def orchestrate(a):
    original = [a.previous / f"adapter67_seed{i}/model.pt" for i in range(3)]
    original = [m.resolve(strict=True) for m in original]
    chosen = original
    teachers = json.loads(a.teachers.read_text(encoding="utf-8"))
    progress = {}
    for stage in (9, 10):
        split = f"round{stage}"
        teacher = Path(teachers[str(stage)]).resolve(strict=True)
        result = partition(a, split, stage, chosen, [teacher] * 3)
        metrics = {
            side: {"one": [total(result, side, "one", i) for i in range(10)],
                   "three": [total(result, side, "three", i) for i in range(10)],
                   "solo": total(result, side, f"level{stage}", 0)}
            for side in ("base", "candidate")}
        base, new = metrics["base"], metrics["candidate"]
        promotes = (new["solo"] > base["solo"] and new["three"][stage-1] >= base["three"][stage-1]
                    and new["three"][-1] >= base["three"][-1] and new["one"][-1] >= base["one"][-1])
        if promotes:
            chosen = [a.root / split / f"candidate{i}.pt" for i in range(3)]
        progress[split] = {"promoted": promotes, "result": metrics, "models_after": list(map(str, chosen))}
        save_json(a.root / "progress.json", progress)
        print(split, progress[split], flush=True)

    output = partition(a, "confirm", 0, original, chosen)
    progress["confirm"] = {
        side: {"one": [total(output, side, "one", i) for i in range(10)],
               "three": [total(output, side, "three", i) for i in range(10)],
               "l9": total(output, side, "level9", 0), "l10": total(output, side, "level10", 0),
               "three_by_seed": [s[side]["three"]["completed"] for s in output]}
        for side in ("base", "candidate")}
    for mode in ("one", "three"):
        assert progress["confirm"]["base"][mode][:8] == progress["confirm"]["candidate"][mode][:8]
    base, new = progress["confirm"]["base"], progress["confirm"]["candidate"]
    confirmed = new["three"][-1] > base["three"][-1] and new["one"][-1] >= base["one"][-1]
    progress["final"] = {"confirmation_improved": confirmed,
                         "candidate_models": list(map(str, chosen)),
                         "recommended_models": list(map(str, chosen if confirmed else original))}
    save_json(a.root / "progress.json", progress)
    print(json.dumps(progress["confirm"]), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    for arg in ("root", "previous", "teachers", "build"):
        run.add_argument(f"--{arg}", type=Path, required=True)
    worker = sub.add_parser("worker")
    for arg in ("model", "teacher", "build", "output"):
        worker.add_argument(f"--{arg}", type=Path, required=True)
    worker.add_argument("--split", choices=("round9", "round10", "confirm", "round6", "confirm6"), required=True)
    worker.add_argument("--stage", type=int, required=True)
    worker.add_argument("--seed", type=int, required=True)
    args = p.parse_args()
    if args.command == "worker":
        worker_job(args)
    else:
        orchestrate(args)


if __name__ == "__main__":
    main()

