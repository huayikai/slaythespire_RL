#!/usr/bin/env python3
"""A20H Ironclad | paired card/relic search -> macro distillation -> held-out A/B.
Run from the training repository. This launcher never overwrites the PPO checkpoint.
Example: python stage7_macro.py --gpus 1,2 --out runs_macro_a20h/s7_cards_v1
"""
import argparse
import concurrent.futures as futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from collections import Counter

HERE = Path(__file__).resolve()
sys.path.insert(0, str(Path.cwd()))
BASE = "runs_a20/kaiwu6L_a20h_stage7_heart/latest.pt"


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
    p.add_argument("--smoke", action="store_true", help="Tiny end-to-end test, not an experiment")
    p.add_argument("--cpu", action="store_true", help="CPU testing only")
    p.add_argument("--worker", type=str, help=argparse.SUPPRESS)
    a = p.parse_args()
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


def launch(a):
    devices = [None] if a.gpus is None else [s.strip() for s in a.gpus.split(",")]
    if a.gpus is not None and (not all(s.isdigit() for s in devices) or len(set(devices))!=len(devices)):
        raise ValueError("Pass distinct GPU numbers like --gpus 1,2 or omit --gpus under CUDA_VISIBLE_DEVICES.")
    if a.cpu:
        devices = [None]
    args = {k:v for k,v in vars(a).items() if k not in ("worker","out","checkpoint","gpus","threads")}
    args.update(checkpoint=str(a.checkpoint.resolve()),sha256=digest(a.checkpoint),
                script_sha256=digest(HERE),screens=["clean_card_offer", "BOSS_RELIC"])
    if a.out.exists():
        if not (a.out/"settings.json").exists() or json.loads((a.out/"settings.json").read_text(encoding="utf8"))!=args:
            raise ValueError("Output already exists with a different configuration. Choose a fresh --out.")
    a.out.mkdir(exist_ok=True, parents=True)
    (a.out/"labels").mkdir(exist_ok=True)
    (a.out/"logs").mkdir(exist_ok=True)
    lock = a.out/".active"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError("Run already active or interrupted. Check workers before removing the empty .active directory.")
    try:
        write(a.out/"settings.json",args)
        def work(name, gpu):
            env = os.environ.copy()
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
        lock.rmdir()


if __name__ == "__main__":
    args = settings()
    if args.worker:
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
