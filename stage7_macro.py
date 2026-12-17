#!/usr/bin/env python3
"""A20H Ironclad | paired card/relic search -> macro distillation -> held-out A/B.
Run from the training repository. This launcher never overwrites the PPO checkpoint.
Train: CUDA_VISIBLE_DEVICES=1 python stage7_macro.py --out runs_macro_a20h/stage7_cards_v1 --tensorboard
Attach to an older run: python stage7_macro.py --out runs_macro_a20h/stage7_cards_v1 --tensorboard-only --port 6007
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from collections import Counter
from contextlib import contextmanager

HERE = Path(__file__).resolve()
sys.path.insert(0, str(Path.cwd()))
BASE = "runs_a20/kaiwu6L_a20h_stage7_heart/latest.pt"
# The previous launcher (66a3342, LF/CRLF) used identical workers and experiment settings.
PRE_TENSORBOARD_HASHES = {
    "8e1c91d8507c38f88a89c3952ada9ca09cf1d58d1f9ff854bef0e770d4402225",
    "5fecfb6b5736419db11d9c8f13710142127a9b175e3edb920236012929569dab",
}


def write(path, obj):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for buf in iter(lambda: f.read(1048576), b""):
            h.update(buf)
    return h.hexdigest()


def settings():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, default=Path(BASE))
    p.add_argument("--out", type=Path, required=True, help="New directory. Same configuration can resume completed stages.")
    p.add_argument("--gpus", default=None, help="Physical IDs, e.g. 1,2. Omit for a single already-visible GPU.")
    p.add_argument("--runs", type=int, default=128, help="Total root runs across all shards")
    p.add_argument("--shard", type=int, default=32, help="Completed shards are reusable")
    p.add_argument("--k", type=int, default=6, help="Paired determinizations per candidate")
    p.add_argument("--batch", type=int, default=512, help="Per-GPU search batch")
    p.add_argument("--threads", type=int, default=4, help="Environment threads per GPU")
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--eval-episodes", type=int, default=512)
    p.add_argument("--seed", type=int, default=730001)
    p.add_argument("--eval-seed", type=int, default=910001)
    p.add_argument("--tensorboard", action=argparse.BooleanOptionalAction, default=True,
                   help="Write live events to OUT/tensorboard (default: enabled)")
    p.add_argument("--tensorboard-only", action="store_true",
                   help="Import existing logs and follow the run without launching any workers")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--once", action="store_true", help="With --tensorboard-only, import once and exit")
    mode.add_argument("--port", type=int, help="Also serve TensorBoard on localhost while running")
    p.add_argument("--smoke", action="store_true", help="Tiny end-to-end test, not an experiment")
    p.add_argument("--cpu", action="store_true", help="CPU testing only")
    p.add_argument("--worker", type=str, help=argparse.SUPPRESS)
    a = p.parse_args()
    if not a.tensorboard and (a.tensorboard_only or a.port is not None):
        p.error("--no-tensorboard conflicts with --tensorboard-only or --port")
    if a.tensorboard_only:
        if a.worker or not (a.out / "settings.json").is_file():
            p.error("--tensorboard-only needs an existing Stage 7 --out with settings.json")
        return a
    if a.once:
        p.error("--once requires --tensorboard-only")
    if a.smoke:
        a.runs, a.shard, a.k, a.batch, a.epochs, a.eval_episodes = 2, 2, 2, 32, 1, 2
    if min(a.runs, a.shard, a.batch, a.threads, a.epochs, a.eval_episodes) < 1 or a.k < 2:
        p.error("Counts must be positive, k >= 2")
    if not a.checkpoint.is_file():
        p.error(f"Missing checkpoint {a.checkpoint}. Run in the slaythespire_Rl repository.")
    if not Path("experiments/kaiwu_sts1/macro_search.py").is_file():
        p.error("Missing experiments/kaiwu_sts1/macro_search.py in current directory")
    return a


def setup(a):
    global np, torch, N, S, D, StsVecEnv, run_seed, device
    import numpy as np
    import torch
    from sts_rl import native as N, StsVecEnv, run_seed
    from experiments.kaiwu_sts1 import macro_search as S, macro_distill as D
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not hasattr(N.Env, "reseed") or not all(hasattr(N, k) for k in ("batch_observe","batch_step")):
        raise RuntimeError("Rebuild the current slaythespire_env with Env.reseed, batch_observe, batch_step. Do not use --no-reseed.")
    if not a.cpu and not torch.cuda.is_available():
        raise RuntimeError("GPU unavailable. Check CUDA_VISIBLE_DEVICES and --gpus.")
    device = torch.device("cpu" if a.cpu else "cuda")
    if a.cpu:
        # CPU smoke tests use the dense inference path.
        original = S.load_checkpoint
        def dense(*args, **kwargs):
            net, cfg, step = original(*args, **kwargs)
            net._use_packed = False
            return net, cfg, step
        S.load_checkpoint = D.load_checkpoint = dense
    saved = D.read_checkpoint(a.checkpoint)
    conf = saved["config"]
    if not (conf["ascension"] == 20 and conf["final_act"] and conf["character"] == "ironclad" and saved.get("ema")):
        raise ValueError("Expected an A20H Ironclad EMA checkpoint.")
    print("Source step", saved["step"], "device", device, "CUDA_VISIBLE_DEVICES", os.getenv("CUDA_VISIBLE_DEVICES"))


def eligible(obs, mask):
    # Only a clean card offer with skip, or the boss relic pick. Exclude potion/other choices.
    start, n, w = S.LAYOUT["choices"]
    options = mask[:, N.ACT_CHOOSE:N.ACT_CONFIRM].astype(bool)
    kinds = obs[:, start:start+n*w:w]
    cards = (kinds == S.CHOICE["CARD"]) & options
    skip = (kinds == S.CHOICE["SKIP"]) & options
    count = mask.sum(axis=1)
    offer = ((obs[:, S.SCREEN_COL] == S.SCREEN["REWARDS"]) & cards.any(axis=1)
             & skip.any(axis=1) & ((cards | skip).sum(axis=1) == count))
    relic = obs[:, S.SCREEN_COL] == S.SCREEN["BOSS_RELIC"]
    return (obs[:, S.BATTLE_COL] == 0) & (count >= 2) & (offer | relic)


def score(env, obs):
    # Search labels only. No change to PPO rewards. Pay for the Heart only if actually defeated.
    floor = int(env.floor)
    act = int(obs[4])
    a4 = act == 4
    heart = bool(a4 and env.won)
    return (0.02 * min(56, floor) + 0.15 * (act >= 2) + 0.8 * (act >= 3)
            + 1.8 * (floor >= 51) + 2.5 * (a4 or (act == 3 and env.won))
            + 0.5 * a4 + 1.0 * (a4 and floor >= 56) + 4.0 * heart)


def collect(a, index):
    # Scoped hooks in this shard's process; no changes to modules on disk.
    select = S.select_macro_branches
    def filtered(o, m, *rest):
        return select(o, m, *rest) if eligible(o[None], m[None])[0] else []
    S.select_macro_branches = filtered
    S.branch_score = score
    first = a.shard * index
    size = min(a.shard, a.runs - first)
    path = a.out / "labels" / f"part_{index:03d}.pt"
    tmp = path.with_suffix(".partial")
    S.main(["--checkpoint", str(a.checkpoint), "--out", str(tmp), "--device", str(device),
            "--runs", str(size), "--seed", str(a.seed+first), "--ascension", "20", "--final-act",
            "--character", "ironclad", "--search-screens", "REWARDS,BOSS_RELIC",
            "--max-branches", "8", "--k-rollouts", str(a.k), "--reseed", "--rollout-temp", "0",
            "--horizon-floors", "60", "--max-branch-steps", "8" if a.smoke else "1500",
            "--stall-turns", "20", "--root-select", "best", "--anchor-rate", "0",
            "--concurrent-roots", str(size), "--rollout-batch", str(a.batch),
            "--env-threads", str(a.threads), "--ema", "--bf16", "--log-every-sec", "30"])
    t = torch.load(tmp, map_location="cpu", weights_only=True)
    if not len(t["macro_obs"]) or not torch.isfinite(t["macro_q"]).all():
        raise RuntimeError(f"Empty or invalid search shard {index}")
    assert eligible(t["macro_obs"].numpy(), t["macro_mask"].numpy()).all()
    tmp.replace(path)


def distill(a):
    parts = [str(p) for p in shards(a)]
    D.main(["--checkpoint", str(a.checkpoint), "--combat-checkpoint", str(a.checkpoint),
            "--data", *parts, "--out", str(a.out/"student"), "--device", str(device),
            "--seed", "42", "--optimizer", "adam", "--lr", "0.00003", "--epochs", str(a.epochs),
            "--batch-size", "128", "--freeze-encoder", "--anchor-coef", "0",
            "--value-coef", "0", "--tau", "0.45", "--prior-kl-coef", "0.25",
            "--se-shrink", "0.75", "--min-z", "1", "--early-stop", "--eval-episodes", "0"])
    saved = D.read_checkpoint(a.out/"student"/"latest.pt")
    write(a.out/"student"/"completed.json", {"best_epoch": saved["best_epoch"], "shards": len(parts)})


def evaluate(a, variant):
    base, _, _ = S.load_checkpoint(a.checkpoint, device, use_ema=True)
    base.eval()
    student = None
    if variant == "swap":
        student, _, _ = S.load_checkpoint(a.out/"student"/"latest.pt", device, use_ema=True)
        student.eval()
    def actions(net, obs, masks, preview, indices):
        valid = torch.as_tensor(masks[indices], device=device).bool()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type=="cuda"):
            logits, _ = net(torch.as_tensor(obs[indices],device=device), valid,
                            torch.as_tensor(preview[indices],device=device))
        return logits.float().masked_fill(~valid, -torch.inf).argmax(-1).cpu().numpy()

    dest = a.out / (variant + ".jsonl")
    tmp = dest.with_suffix(".partial")
    with tmp.open("w", encoding="utf8") as f:
        for start in range(0, a.eval_episodes, 128):
            n = min(128, a.eval_episodes - start)
            env = StsVecEnv(n=n, ascension=20, threads=min(n,a.threads), max_steps=5000,
                            final_act=True, record=True, copy=False, characters="ironclad",
                            loop_cut=True, stall_turns=20)
            obs, info = env.reset(seed=a.eval_seed + start)
            live = np.ones(n,bool)
            changed = np.zeros(n,dtype=int)
            total = np.zeros(n,dtype=int)
            while live.any():
                mask = S.policy_action_mask(obs, info["mask"]).astype(bool)
                act = mask.argmax(1)
                valid = live & (mask.sum(1)>1)
                choices = live & eligible(obs, mask)
                total += choices
                if valid.any():
                    prev = env.action_previews()
                    act[valid] = actions(base, obs, mask, prev, valid)
                    if student is not None and choices.any():
                        new = actions(student, obs, mask, prev, choices)
                        changed[choices] += new != act[choices]
                        act[choices] = new
                obs, _, _, _, info = env.step(act)
                for e in info["episodes"]:
                    j = e["slot"]
                    if not live[j]:
                        continue
                    assert e["seed"] == run_seed(a.eval_seed + start, j) and e["final_act"]
                    live[j] = False
                    e["macro_choices"], e["macro_changed"] = int(total[j]), int(changed[j])
                    f.write(json.dumps(e, ensure_ascii=False) + "\n")
            f.flush()
            print(variant, "completed", start+n, "/", a.eval_episodes)
    tmp.replace(dest)


def summarize(a):
    def read(tag):
        rows = [json.loads(s) for s in (a.out/(tag + ".jsonl")).read_text(encoding="utf8").splitlines()]
        byseed = {v["seed"]: v for v in rows}
        if len(rows) != len(byseed) or len(rows) != a.eval_episodes:
            raise ValueError("Invalid or incomplete evaluation")
        return byseed
    x, y = read("baseline"), read("swap")
    if x.keys() != y.keys() or set(x).intersection(range(a.seed, a.seed+a.runs)):
        raise ValueError("Seed sets mismatched or overlapping")
    def heart(e):
        return any(p["act"]==4 and p["room"]=="BOSS" and p["fought"] for p in e["path"])
    fields = {
        "act1_clear": lambda e:e["act"]>=2,
        "act2_clear": lambda e:e["act"]>=3,
        "act3_boss": lambda e:e["floor"]>=50,
        "act4_reach": lambda e:e["act"]==4,
        "heart_reach": heart,
        "heart_win": lambda e:e["act"]==4 and e["won"],
        "stalled": lambda e:e.get("stalled", False),
        "truncated": lambda e:e["truncated"],
    }
    result = {"episodes_per_arm":len(x), "smoke":a.smoke, "paired":{}}
    for name, check in fields.items():
        t = Counter((bool(check(x[k])), bool(check(y[k]))) for k in x)
        both, gain, loss = t[True,True], t[False,True], t[True,False]
        result["paired"][name] = dict(baseline=both+loss, swap=both+gain, gain=gain,
                                      loss=loss, delta_pp=round(100*(gain-loss)/len(x),3))
    for mode, data in (("baseline", x), ("swap", y)):
        decks = [e["deck"] for e in data.values() if e["act"]==4]
        hp = [p["hp_before"] for e in data.values() for p in e["path"]
              if p["act"]==4 and p["room"]=="BOSS" and p["fought"]]
        offers = [o for e in data.values() for o in e.get("card_offers",[]) if len(o["cards"])==3]
        result[mode] = dict(heart_mean_hp=sum(hp)/len(hp) if hp else None,
            heart_low_hp=sum(v<30 for v in hp), act4_decks=len(decks),
            act4_mean_cards=sum(map(len,decks))/len(decks) if decks else None,
            three_offers=len(offers), three_skips=sum(o.get("picked") is None for o in offers),
            macro_choices=sum(e["macro_choices"]for e in data.values()),
            macro_changed=sum(e["macro_changed"]for e in data.values()))
    result.update(json.loads((a.out/"student"/"completed.json").read_text(encoding="utf8")))
    write(a.out/"summary.json", result)
    print(json.dumps(result, indent=2))
    if not result["swap"]["macro_changed"]:
        print("WARNING: no changed decisions. Check best_epoch and search signal.")
    if a.smoke:
        print("SMOKE TEST ONLY. Use a fresh --out without --smoke for real data.")


def shards(a):
    return [a.out/"labels"/f"part_{i:03d}.pt" for i in range((a.runs+a.shard-1)//a.shard)]


# TensorBoard reads the same logs for live training, reattaching and post-run imports.
PROGRESS = re.compile(
    r"\[\s*([\d.]+)s\]\s+runs=(\d+)/(\d+)\s+\(fl=([\d.]+), win=([\d.]+)%\)"
    r"\s*\|\s*labels=(\d+)\s+\(sig=([\d.]+)%\)\s*\|\s*branches=(\d+)"
    r"\s+\(active=(\d+)\)\s*\|\s*rollout_sps=([\d.]+)"
)
SAVED = re.compile(r"Saved (\d+) macro labels \(sig z>=1: ([\d.]+)%\)")
EVAL = {
    "act1_clear": "一幕通过率",
    "act2_clear": "二幕通过率",
    "act3_boss": "三幕 Boss 到达率",
    "act4_reach": "第四幕到达率",
    "heart_reach": "心脏到达率",
    "heart_win": "心脏击杀率",
    "stalled": "停滞率",
    "truncated": "截断率",
}
LOSSES = {
    "kl": "策略 KL",
    "regret": "动作遗憾值",
    "prior_kl": "原策略 KL",
    "top1_opt": "显著样本首选命中率 (%)",
    "val_loss": "价值损失",
    "search_loss": "搜索损失",
    "pol_loss": "策略损失",
    "chosen_raw_regret": "所选动作原始遗憾值",
    "chosen_shrunk_regret": "所选动作校正遗憾值",
}


def read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def lines(path):
    # The training process can be in the middle of a UTF-8 character or a JSON record.
    try:
        with path.open("rb") as stream:
            for line in stream:
                if line.endswith(b"\n"):
                    yield line.decode("utf8", errors="replace").strip()
    except FileNotFoundError:
        return


def rows(path):
    for line in lines(path):
        try:
            yield json.loads(line)
        except json.JSONDecodeError:
            continue


class Events:
    """One TensorBoard run per series. Reattach without re-emitting old points."""

    def __init__(self, directory):
        from tensorboard.compat.proto.event_pb2 import Event
        from tensorboard.compat.proto.summary_pb2 import Summary
        from tensorboard.summary.writer.event_file_writer import EventFileWriter
        from tensorboard.backend.event_processing.event_file_loader import RawEventFileLoader

        self.Event, self.Summary, self.Writer = Event, Summary, EventFileWriter
        self.path = directory
        self.writers = {}
        self.high = {}
        for path in directory.glob("*/events.out.tfevents.*"):
            for raw in RawEventFileLoader(str(path)).Load():
                event = Event.FromString(raw)
                for value in event.summary.value:
                    key = (path.parent.name, value.tag)
                    self.high[key] = max(self.high.get(key, -1), event.step)

    def add(self, run, group, step, metrics):
        values = []
        for title, v in metrics.items():
            tag = f"{group}/{title}"
            if v is None or not math.isfinite(v) or step <= self.high.get((run, tag), -1):
                continue
            values.append(self.Summary.Value(tag=tag, simple_value=float(v)))
        if not values:
            return
        if run not in self.writers:
            self.writers[run] = self.Writer(str(self.path / run), flush_secs=5)
        event = self.Event(wall_time=time.time(), step=step, summary=self.Summary(value=values))
        self.writers[run].add_event(event)
        for value in values:
            self.high[run, value.tag] = step

    def flush(self):
        for writer in self.writers.values():
            writer.flush()

    def close(self):
        for writer in self.writers.values():
            writer.close()


def log_search(events, path, expected):
    # Each launcher shard appends attempts. Keep restarts separate on the charts.
    step = attempt = completed = samples = labels = 0
    run = path.stem
    for line in lines(path):
        if line.startswith("Searching "):
            attempt += 1
            step = completed = labels = 0
            if attempt > 1:
                run = f"{path.stem}_retry{attempt-1}"
        m = PROGRESS.search(line)
        if m:
            elapsed, done, total, floor, win, labels, sig, branches, active, sps = map(float, m.groups())
            step += 1
            samples += 1
            completed = int(done)
            events.add(
                run,
                "01_搜索",
                step,
                {
                    "分片进度 (%)": 100 * done / max(1, total),
                    "已完成对局": done,
                    "标签数": labels,
                    "显著标签占比 (%)": sig,
                    "已完成分支": branches,
                    "活跃分支": active,
                    "模拟速度 (步每秒)": sps,
                    "耗时 (秒)": elapsed,
                    "已结束对局平均楼层": floor if done else None,
                    "已结束对局胜率 (%)": win if done else None,
                },
            )
        m = SAVED.search(line)
        if m:
            completed = expected
            samples += 1
            labels = int(m[1])
            events.add(
                run,
                "01_搜索",
                step + 1,
                {
                    "分片进度 (%)": 100,
                    "已完成对局": expected,
                    "标签数": labels,
                    "显著标签占比 (%)": float(m[2]),
                },
            )
        if line.startswith("Labels by screen:"):
            events.add(
                run,
                "01_搜索",
                step + 1,
                {
                    "抓牌标签数" if k == "REWARDS" else "Boss 遗物标签数": int(n)
                    for k, n in re.findall(r"'(REWARDS|BOSS_RELIC)':\s*(\d+)", line)
                },
            )
    return Counter(samples=samples, completed=completed, labels=labels)


def log_distillation(events, out):
    for row in rows(out / "student" / "distill_metrics.jsonl"):
        epoch = row["epoch"]
        for prefix, run in (("train_", "train"), ("val_", "validation")):
            stats = {}
            for key, name in LOSSES.items():
                v = row.get(prefix + key)
                if v is not None:
                    stats[name] = v * 100 if key == "top1_opt" else v
            events.add(run, "02_蒸馏", epoch, stats)
    best = read_json(out / "student" / "completed.json").get("best_epoch")
    if best is not None:
        events.add("overview", "02_蒸馏", best, {"最佳轮次": best})


def percent(n, d):
    return 100 * n / d if d else None


def log_evaluation(events, path, run, expected):
    # Episodes arrive in duration order within each vector batch. Wait for its
    # completion before computing rates, otherwise short losses are overcounted.
    counts = Counter()
    for n, e in enumerate(rows(path), 1):
        act = e["act"]
        heart = next(
            (r for r in e["path"] if r["act"] == 4 and r["room"] == "BOSS" and r["fought"]), None
        )
        counts.update(
            act1_clear=act >= 2,
            act2_clear=act >= 3,
            act3_boss=e["floor"] >= 50,
            act4_reach=act == 4,
            heart_reach=bool(heart),
            heart_win=act == 4 and e["won"],
            stalled=e.get("stalled", False),
            truncated=e.get("truncated", False),
            floor=e["floor"],
            choices=e["macro_choices"],
            changed=e["macro_changed"],
        )
        if act == 4:
            counts["cards"] += len(e["deck"])
        if heart:
            counts["hp"] += heart["hp_before"]
            counts["low"] += heart["hp_before"] < 30
            counts["heart_fight_wins"] += act == 4 and e["won"]
        for offer in e.get("card_offers", []):
            if len(offer["cards"]) == 3:
                counts["offers"] += 1
                counts["skips"] += offer.get("picked") is None
        if n % 128 and n != expected:
            continue
        events.add(run, "03_整局对照", n, {f"{v} (%)": percent(counts[k], n) for k, v in EVAL.items()})
        events.add(
            run,
            "03_整局对照",
            n,
            {
                "平均楼层": counts["floor"] / n,
                "心脏击杀数": counts["heart_win"],
                "见到心脏后击杀率 (%)": percent(counts["heart_fight_wins"], counts["heart_reach"]),
                "进入第四幕局数": counts["act4_reach"],
                "见到心脏局数": counts["heart_reach"],
            },
        )
        events.add(
            run,
            "04_构筑与资源",
            n,
            {
                "第四幕平均牌数": (
                    counts["cards"] / counts["act4_reach"] if counts["act4_reach"] else None
                ),
                "心脏战前平均血量": (
                    counts["hp"] / counts["heart_reach"] if counts["heart_reach"] else None
                ),
                "心脏战前低于30血占比 (%)": percent(counts["low"], counts["heart_reach"]),
                "三选一跳过率 (%)": percent(counts["skips"], counts["offers"]),
                "选牌与遗物改选率 (%)": percent(counts["changed"], counts["choices"]),
            },
        )


class Monitor:
    def __init__(self, out):
        self.out = out
        self.settings = read_json(out / "settings.json")
        if not all(k in self.settings for k in ("runs", "shard", "eval_episodes")):
            raise ValueError(f"Expected stage7_macro.py settings in {out}/settings.json. Check --out.")
        self.events = Events(out / "tensorboard")
        self.stamps = {}
        self.shards = {}

    def changed(self, path):
        try:
            stat = path.stat()
        except FileNotFoundError:
            return False
        stamp = stat.st_mtime_ns, stat.st_size
        if self.stamps.get(path) == stamp:
            return False
        self.stamps[path] = stamp
        return True

    def scan(self):
        out, cfg, events = self.out, self.settings, self.events
        # Read completion first. If this appears during a rename, scan again next tick.
        result = read_json(out / "summary.json")
        runs, shard = cfg["runs"], cfg["shard"]
        for i, first in enumerate(range(0, runs, shard)):
            path = out / "logs" / f"search_{i:03d}.log"
            if self.changed(path):
                self.shards[i] = log_search(events, path, min(shard, runs - first))
        total = sum(self.shards.values(), Counter())
        events.add(
            "overview",
            "00_总览",
            total["samples"],
            {
                "搜索总进度 (%)": percent(total["completed"], runs),
                "累计标签数": total["labels"],
                "已完成搜索对局": total["completed"],
            },
        )
        if self.changed(out / "student" / "distill_metrics.jsonl") or self.changed(
            out / "student" / "completed.json"
        ):
            log_distillation(events, out)
        for run in ("baseline", "swap"):
            path = out / f"{run}.jsonl"
            if not path.exists():
                path = path.with_suffix(".partial")
            if self.changed(path):
                log_evaluation(events, path, run, cfg["eval_episodes"])
        if result:
            n = result["episodes_per_arm"]
            events.add(
                "overview",
                "05_配对差值 (swap - baseline)",
                n,
                {
                    f"{EVAL[k]} (百分点)": info["delta_pp"]
                    for k, info in result["paired"].items()
                    if k in EVAL
                },
            )
        events.flush()
        return bool(result)


@contextmanager
def single_writer(directory):
    """An OS lock is released even if the watcher is killed. Never touch .active."""
    directory.mkdir(exist_ok=True)
    with (directory / ".writer.lock").open("a+b") as lock:
        if not lock.tell():
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError(f"Cannot lock {directory}. Is a monitor already running?") from exc
        yield


def serve(directory, port):
    from tensorboard import program

    tb = program.TensorBoard()
    tb.configure(
        argv=[
            "tensorboard",
            "--logdir",
            str(directory),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--reload_interval",
            "5",
        ]
    )
    print(f"TensorBoard: {tb.launch()}", flush=True)
    return tb


def monitor_run(a, stop=None):
    """The launcher owns one writer. Older jobs can use the same code in attach mode."""
    out = a.out.resolve()
    directory = out / "tensorboard"
    with single_writer(directory):
        monitor = Monitor(out)
        try:
            finished = monitor.scan()
            print(f"[tensorboard] {directory}", flush=True)
            if a.once:
                return
            if a.port is not None:
                try:
                    serve(directory, a.port)
                except Exception as exc:
                    if stop is None:
                        raise
                    print(f"[tensorboard] Web server unavailable: {exc}. Still writing events.", file=sys.stderr)
            while not finished:
                if stop is None:
                    time.sleep(5)
                elif stop.wait(5):
                    # Workers have flushed their files. Include the last batch and paired summary.
                    monitor.scan()
                    break
                finished = monitor.scan()
        finally:
            monitor.events.close()
    if stop is None and a.port is not None:
        print("All metrics imported. Serving TensorBoard until Ctrl+C.", flush=True)
        while True:
            time.sleep(60)


def record_events(a, stop):
    # A logging failure must never cancel a long search or hide its training error.
    try:
        monitor_run(a, stop)
    except Exception as exc:
        print(f"[tensorboard] {exc}. Training continues. Use --tensorboard-only to backfill later.",
              file=sys.stderr, flush=True)


def launch(a):
    devices = [None] if a.gpus is None else [s.strip() for s in a.gpus.split(",")]
    if a.gpus is not None and (not all(s.isdigit() for s in devices) or len(set(devices))!=len(devices)):
        raise ValueError("Pass distinct GPU numbers like --gpus 1,2 or omit --gpus under CUDA_VISIBLE_DEVICES.")
    if a.cpu:
        devices = [None]
    runtime = {"worker", "out", "checkpoint", "gpus", "threads", "tensorboard", "tensorboard_only",
               "port", "once"}
    args = {k:v for k,v in vars(a).items() if k not in runtime}
    args.update(checkpoint=str(a.checkpoint.resolve()),sha256=digest(a.checkpoint),
                script_sha256=digest(HERE),screens=["clean_card_offer", "BOSS_RELIC"])
    if a.out.exists():
        previous = read_json(a.out/"settings.json")
        if previous.get("script_sha256") in PRE_TENSORBOARD_HASHES:
            previous["script_sha256"] = args["script_sha256"]
        if previous != args:
            raise ValueError("Output already exists with a different configuration. Choose a fresh --out.")
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out/"labels").mkdir(exist_ok=True)
    (a.out/"logs").mkdir(exist_ok=True)
    lock = a.out/".active"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError("Run already active or interrupted. Check workers before removing the empty .active directory.")
    worker_env = os.environ.copy()
    stop = threading.Event()
    writer = None
    try:
        write(a.out/"settings.json",args)
        if a.tensorboard:
            # Keep the original GPU selection for workers only, even if TensorBoard imports TensorFlow.
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            writer = threading.Thread(target=record_events, args=(a, stop), name="tensorboard", daemon=True)
            writer.start()
        def work(name, gpu):
            env = worker_env.copy()
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            env.update(PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(a.threads))
            path = a.out/"logs"/(name+".log")
            print(f"[{name}] GPU={env.get('CUDA_VISIBLE_DEVICES','default')} -> {path}",flush=True)
            with path.open("a", encoding="utf8") as log:
                r = subprocess.run([sys.executable, "-u", str(HERE), *sys.argv[1:], "--worker", name],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
            if r.returncode:
                print(path.read_text(encoding="utf8", errors="replace")[-1700:],file=sys.stderr)
                raise RuntimeError(f"{name} failed. Inspect {path}")
            print(f"[{name}] done",flush=True)
        parts = shards(a)
        def search(i):
            for k in range(i,len(parts),len(devices)):
                if not parts[k].is_file():
                    work(f"search_{k:03d}",devices[i])
        with futures.ThreadPoolExecutor(len(devices)) as pool:
            list(pool.map(search,range(len(devices))))
        if not (a.out/"student"/"completed.json").exists():
            work("distill",devices[0])
        with futures.ThreadPoolExecutor(min(len(devices),2)) as pool:
            jobs=[pool.submit(work,tag,devices[i%len(devices)]) for i,tag in enumerate(("baseline","swap"))
                  if not (a.out/(tag+".jsonl")).exists()]
            for job in jobs:
                job.result()
        summarize(a)
    finally:
        if writer is not None:
            stop.set()
            if writer.is_alive():
                writer.join()
            if "CUDA_VISIBLE_DEVICES" in worker_env:
                os.environ["CUDA_VISIBLE_DEVICES"] = worker_env["CUDA_VISIBLE_DEVICES"]
            else:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        lock.rmdir()


if __name__ == "__main__":
    args = settings()
    if args.tensorboard_only:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        try:
            monitor_run(args)
        except KeyboardInterrupt:
            pass
        except (ImportError, ValueError, RuntimeError) as exc:
            sys.exit(str(exc))
    elif args.worker:
        setup(args)
        if args.worker.startswith("search_"):
            collect(args, int(args.worker.split("_")[1]))
        elif args.worker == "distill":
            distill(args)
        elif args.worker in ("baseline","swap"):
            evaluate(args,args.worker)
        else:
            raise ValueError("Unknown worker")
    else:
        launch(args)
