"""Single writer, one inherited job lock per attempt and one flock per physical GPU."""
from collections import Counter
from contextlib import ExitStack
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time
import uuid

from data_root import code_root, new_run_id
from task_runtime import gpu_lock_dir, tasks_root
from MSTT.queue_logic import tightest_remaining
from MSTT.run_temporal_mix_e_adaptive0 import query_gpus
from MSTT.run_temporal_mix_e_stage2 import GIB, THREAD_VARIABLES, lock
from MSTT.run_time_decomposition import cgroup_ancestors, mem_available, start_ticks
from analysis.mstt_temporal_mix_e_stage2_audit.common import check, digest, read, sha, write
from ..resources import cpu_budget
from . import ARMS, BATCH, C, FREQ, REPORT, REUSABLE, SPEC, control, matrix
from .parts import verify
from .runtime import checked, identity, persist, plan, roots, runtime

MAX_PHYSICAL_GPUS = 6
INTERVAL = SPEC["poll_seconds"]
check(INTERVAL == 15, "Share96 GPU polling interval")
DONE = {"ok", "reused"}
TERMINAL = DONE | {"failed", "blocked"}
WORKER = __package__+".worker"
FILTERS = ("CUDA_VISIBLE_DEVICES", "AUTHORIZED_GPUS", "NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")


def constraints(requested):
    masks = {var: os.environ[var] for var in FILTERS if var in os.environ}
    if masks.get("NVIDIA_VISIBLE_DEVICES") == "all":
        masks.pop("NVIDIA_VISIBLE_DEVICES")
    if requested is not None:
        masks["--gpus"] = requested
    for name, mask in masks.items():
        check(all(re.fullmatch(r"[0-9]+|GPU-[a-fA-F0-9][a-fA-F0-9-]*", token.strip())
                  for token in mask.split(",")), f"empty or invalid GPU mask {name}")
    return masks


def pool(cards, filters):
    indices = set(cards)
    for name, mask in filters.items():
        selected = set()
        for token in map(str.strip, mask.split(",")):
            matches = {i for i, card in cards.items() if token == str(i)
                       or (token.startswith("GPU-") and card["uuid"].startswith(token))}
            check(len(matches) == 1, f"{name} selector {token!r} invalid for a verified full inventory")
            selected.update(matches)
        indices &= selected
    return sorted(cards[i]["uuid"] for i in indices)


def free(card, needed):
    try:
        return (card["uuid"].startswith("GPU-") and not card["pids"] and
                int(card["memory_total"].split()[0])-int(card["memory_used"].split()[0]) >= needed)
    except (ValueError, KeyError, AttributeError, IndexError):
        return False


def probe_cards():
    try:
        cards = query_gpus(timeout=INTERVAL)
        # An authorization ceiling must never be derived from a truncated query.
        listing = subprocess.check_output(["nvidia-smi", "--query-gpu=count,index,uuid",
                                           "--format=csv,noheader,nounits"], text=True, timeout=INTERVAL)
        rows = [line.split(",") for line in listing.splitlines() if line.strip()]
        devices = {int(i): uid.strip() for count, i, uid in rows}
        if (not rows or any(int(count) != len(rows) for count, _, _ in rows) or
                len(rows) != len(devices) or len(set(devices.values())) != len(rows)
                or set(devices) != set(range(len(rows)))
                or any(not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uid) for uid in devices.values())
                or devices != {i: c["uuid"] for i, c in cards.items()}):
            raise RuntimeError("incomplete or inconsistent physical device inventory")
        proc = Path("/proc/driver/nvidia/gpus")
        if proc.is_dir() and len(list(proc.iterdir())) != len(rows):
            raise RuntimeError("GPU query differs from driver inventory")
        return cards
    except (ValueError, KeyError, OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(f"incomplete GPU query: {exc}") from exc


def group_alive(leader):
    """Each attempt owns a fresh process group. Descendants must have exited too."""
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            fields = stat.read_text().rsplit(")", 1)[1].split()
            if fields[0] != "Z" and int(fields[2]) == leader:
                return True
        except (FileNotFoundError, ProcessLookupError):
            continue
        except PermissionError:
            if stat.parent.stat().st_uid == os.getuid():
                return True
    return False


def budget():
    available, limit = tightest_remaining(mem_available(), cgroup_ancestors())
    pressure = Path("/proc/pressure/io")
    io = float(pressure.read_text().splitlines()[-1].split()[1].split("=")[1]) if pressure.exists() else 0.
    return dict(time=time.time(), cpus=cpu_budget(), ram=available, limit=limit, io_full_avg10=io,
                vm={k: int(v) for k, v in (row.split() for row in Path("/proc/vmstat").read_text().splitlines())
                    if k in ("oom_kill", "pswpin", "pswpout")})


def target(settings, spec):
    return Path(settings["root"])/"evidence"/spec["freq"]/spec["arm"]/"-".join(
        map(str, (spec["stage"], *spec["args"])))


def signature(settings, spec, deps):
    return digest([settings["batch"], settings["identity"], settings["runs"], spec, deps])


def check_intervals(events, *, final):
    live = {}
    intervals = []
    peak = 0
    for row in events:
        card = row["uuid"]
        if row["action"] == "dispatch":
            check(card not in live, "overlapping leases")
            live[card] = (row["token"], row["key"], row["started"])
        else:
            check(row["action"] in ("release", "adopt") and
                  live.get(card) == (row["token"], row["key"], row["started"]), "unknown lease interval")
            if row["action"] == "release":
                check(row["end"] >= row["started"], "lease clock reversed")
                intervals.extend([(row["started"], 1, card), (row["end"], -1, card)])
                del live[card]
        peak = max(peak, len(live))
        check(len(live) == row["count"] and peak == row["peak"] <= MAX_PHYSICAL_GPUS, "lease accounting")
    check(not final or not live, "open GPU leases")
    if final:
        occupied = set()
        observed = 0
        for _, change, card in sorted(intervals):
            if change == 1:
                check(card not in occupied, "overlapping time intervals")
                occupied.add(card)
            else:
                occupied.remove(card)
            observed = max(observed, len(occupied))
        check(not occupied and observed == peak, "lease interval peak mismatch")
    return peak


def initial(requested):
    ops = control()
    filters = constraints(requested)
    now = time.time()
    tasks = matrix()
    old = ops/"registration.json"
    if old.exists():
        reg = checked(old)
        check(reg["matrix"] == digest(tasks), "different frozen evidence matrix, preserve the registration, "
              "run IDs and receipts for a verified version migration")
    else:
        reg = dict(batch=BATCH, created=now, matrix=digest(tasks), filters=filters,
                   runs={f+"/"+a: new_run_id("MSTT", f"variable_{f}_p5_p15")+"_"+a.lower() for f in FREQ for a in ARMS})
        check(len(set(reg["runs"].values())) == 32, "duplicate registration")
        persist(ops/"matrix.json", tasks)
        persist(old, reg)
    check(digest(checked(ops/"matrix.json")) == reg["matrix"], "changed task graph")
    return reg, tasks


def initialize(reg):
    ops = control()
    current = identity()
    root, cpu2 = Path(current["root"]), Path(current["cpu2"])
    runtime(root, "controller")
    file = ops/"settings.json"
    if not file.exists():
        resource_plan = plan(cpu2, root)
        persist(ops/"resource_plan.json", resource_plan)
        persist(file, dict(reg, identity=current, root=str(root), cpu2=str(cpu2), resource_sha=digest(resource_plan)))
    settings = checked(file)
    check(current == settings["identity"] and all(settings[k] == v for k, v in reg.items()), "settings conflict")
    check(digest(checked(ops/"resource_plan.json")) == settings["resource_sha"], "capacity plan")
    return settings


class Scheduler:
    def __init__(self, settings, tasks, requested, *, resume=False):
        self.ops = control()
        self.settings, self.tasks, self.requested = settings, tasks, requested
        self.path = self.ops/"state.json"
        self.children = {}
        self.resume = resume
        self.owners = {}
        self.last_probe = self.last_cpu = 0
        self.stop = self.ops/"STOP"
        if self.path.exists():
            state = checked(self.path)
            check(state["settings"] == digest(settings) and set(tasks) == set(state["jobs"]), "changed state")
        else:
            check(not any((self.ops/"attempts").glob("*/launch.json")), "missing durable scheduler state")
            state = dict(settings=digest(settings), jobs={k: dict(status="pending", failures=0) for k in tasks},
                         leases=[], peak=0)
        self.state, self.jobs = state, state["jobs"]
        self.observed = set()
        self.paused = None
        self.save()
        check_intervals(state["leases"], final=False)

    def save(self):
        persist(self.path, self.state)

    def active(self):
        return {key: job["attempt"] for key, job in self.jobs.items() if job["status"] == "running"}

    def leased(self):
        cards = [a["uuid"] for a in self.active().values() if a["uuid"]]
        check(len(set(cards)) == len(cards) <= MAX_PHYSICAL_GPUS, "duplicate UUID or physical GPU ceiling")
        return set(cards)

    def event(self, key, attempt, action):
        count = len(self.leased())
        self.state["peak"] = max(self.state["peak"], count)
        entry = dict(time=time.time(), key=key, stage=self.tasks[key]["stage"], action=action,
                     count=count, peak=self.state["peak"], **attempt)
        if attempt["uuid"]:
            self.state["leases"].append(entry)
        self.save()
        with (self.ops/"leases.jsonl").open("a") as stream:
            stream.write(json.dumps(entry)+"\n")

    def status(self, phase, reason="", **extra):
        workers = {}
        for key, a in self.active().items():
            entry = dict(a, last_heartbeat=a["started"])
            folder = self.ops/"attempts"/a["token"]
            progress = folder/"progress.json"
            pulse = folder/"heartbeat"
            if pulse.exists():
                entry["last_heartbeat"] = pulse.stat().st_mtime
            if progress.exists():
                entry.update(progress=checked(progress))
            if self.tasks[key]["stage"] == "train" and not self.paused:
                run = self.settings["runs"]["/".join(key.split("/")[:2])]
                from data_root import training_glob
                root = tasks_root()/run/"xuancheng26/training_results_3s/datasets"
                for leaf in training_glob(root, "*/*/MSTT/*/*/*/seed_42/"+run):
                    if (leaf/"training_history.json").is_file():
                        entry["epochs"] = len(read(leaf/"training_history.json"))
            workers[key] = entry
        failures = {k: dict(reason=j.get("reason"), log=j.get("last", {}).get("log"),
                            failure_kind=j.get("failure_kind"), recoverable=j.get("recoverable", False),
                            window_failures=j.get("window_failures", 0), attempts=len(j.get("attempts", ())),
                            failures=j["failures"], retry_at=j.get("ready_at") if j["status"] == "pending" else None)
                    for k, j in self.jobs.items() if j["status"] == "failed" or
                    (j["status"] == "pending" and j.get("reason"))}
        pending = Counter(self.tasks[k]["stage"] for k, j in self.jobs.items() if j["status"] == "pending")
        write(self.ops/"status.json", dict(batch=BATCH, phase=phase, reason=reason, heartbeat=time.time(),
              pid=os.getpid(), branch=self.settings["identity"]["branch"], commit=self.settings["identity"]["commit"],
              log=str(self.ops/"controller.log"), report=str(REPORT), active=workers, peak=self.state["peak"],
              jobs=Counter(j["status"] for j in self.jobs.values()), failures=failures, pending=pending,
              awaiting_receipt=[k for k, job in self.jobs.items() if job["status"] == "awaiting_receipt"],
              next_poll=(time.time()+INTERVAL if phase == "waiting_for_mount" else
                         max(self.last_probe+INTERVAL, time.time()) if phase.startswith("waiting") else None), **extra))

    def recover(self):
        # Verify the DAG against the previous receipts. Never rebind an accepted result from today's files.
        self.reap()
        self.reconcile()
        for key, job in self.jobs.items():
            if self.stop.exists():
                return
            if job["status"] == "ok":
                spec = self.tasks[key]
                deps = {k: self.jobs[k]["checksum"] for k in spec["needs"]}
                sig = signature(self.settings, spec, deps)
                check(job["signature"] == sig, key)
                done = verify(target(self.settings, spec), sig)
                check(done["checksum"] == job["checksum"], key)
            elif job["status"] == "reused":
                check(self.jobs[job["alias"]]["checksum"] == job["checksum"], key)
        if self.resume:
            self.reopen()
            self.resume = False

    def reopen(self):
        """Only an explicit resume grants a new bounded window, after identity and storage checks."""
        roots()
        changes = {}
        for key, job in self.jobs.items():
            if (job["status"] != "failed" or job.get("failure_kind") != "transient"
                    or not job.get("recoverable")):
                continue
            spec = self.tasks[key]
            check(all(self.jobs[k]["status"] in DONE for k in spec["needs"]), key)
            deps = {k: self.jobs[k]["checksum"] for k in spec["needs"]}
            check(job["signature"] == signature(self.settings, spec, deps), key)
            folder = target(self.settings, spec)
            if (folder/"request.json").exists():
                check(read(folder/"request.json")["signature"] == job["signature"], key)
            if (folder/"done.json").exists():
                # A completed result discovered after an I/O outage must not be rerun.
                done = verify(folder, job["signature"])
                changes[key] = dict(status="ok", checksum=done["checksum"], reason="verified after recovery",
                                    failure_kind=None, recoverable=False)
            else:
                changes[key] = dict(status="pending", ready_at=0, window_failures=0, reason="explicit resume",
                                    waiting_since=time.time(), failure_kind=None, recoverable=False)
        # No mutation until every candidate's original inputs and partial request have been checked.
        reopened = set(changes)
        for key, update in changes.items():
            self.jobs[key].update(update)
        # Re-evaluate only dependents of reopened nodes, including physical owners of aliases.
        while True:
            children = {k for k, j in self.jobs.items() if j["status"] == "blocked"
                        and reopened.intersection(j["reason"])}
            if not children:
                break
            for key in children:
                self.jobs[key].update(status="pending", reason=None)
            reopened.update(children)
        if reopened:
            self.state.setdefault("resumes", []).append(dict(time=time.time(), jobs=sorted(reopened)))
            self.save()

    def reap(self):
        self.paused = None
        for key, a in self.active().items():
            job = self.jobs[key]
            token = a["token"]
            path = self.ops/"attempts"/token
            child = self.children.get(token)
            exit_code = child.poll() if child is not None else None
            if (path/"pid.json").exists():
                receipt = checked(path/"pid.json")
                check(receipt["token"] == token and receipt["uuid"] == a["uuid"], "PID receipt conflict")
                a.update(pid=receipt["pid"], ticks=receipt["start"])
            try:
                guard = lock(Path(a["job_lock"]))
            except BlockingIOError:
                pid = a.get("pid")
                try:
                    proc = Path(f"/proc/{pid}")
                    env = (proc/"environ").read_bytes().split(b"\0")
                    owned = (pid and a.get("ticks") and start_ticks(pid) == a["ticks"] and
                             token.encode() in (proc/"cmdline").read_bytes().split(b"\0") and
                             ("SHARE96_TOKEN="+token).encode() in env and
                             ("CUDA_VISIBLE_DEVICES="+(a["uuid"] or "")).encode() in env and
                             all(os.path.samestat((proc/"fd"/str(fd)).stat(), os.stat(name))
                                 for fd, name in checked(path/"launch.json")["locks"]))
                except OSError:
                    owned = False
                if not owned:
                    self.paused = f"unknown live attempt {key} {token}"
                elif token not in self.observed:
                    self.event(key, a, "adopt")
                    self.observed.add(token)
                continue
            with guard:
                if child is not None and exit_code is None:
                    continue
                if a.get("pid") and group_alive(a["pid"]):
                    self.paused = f"process exit unconfirmed {key}"
                    continue
                self.children.pop(token, None)
                # Process exit and the release event are local facts. No CPU2 access is needed to stop.
                job["last"] = job.pop("attempt")
                job["last"].update(end=time.time(), exit_code=exit_code)
                job["status"] = "awaiting_receipt"
                self.event(key, a, "release")

    def reconcile(self):
        """Check remote results only after the CPU2 mount is known to be valid."""
        for key, job in self.jobs.items():
            if job["status"] != "awaiting_receipt":
                continue
            attempt = job["last"]
            token = attempt["token"]
            path = self.ops/"attempts"/token/"exit.json"
            receipt = checked(path) if path.exists() else {}
            check(receipt.get("token", token) == token, "wrong exit token")
            folder = target(self.settings, self.tasks[key])
            outcome = receipt.get("status")
            kind = receipt.get("failure_kind", "transient")
            reason = receipt.get("reason", f"interrupted attempt, exit={attempt['exit_code']}")
            update = {}
            if (folder/"done.json").exists():
                try:
                    done = verify(folder, job["signature"], full=outcome != "ok")
                    check(outcome in (None, "ok", "mount", "retry") and
                          receipt.get("checksum", done["checksum"]) == done["checksum"], key)
                    update = dict(status="ok", checksum=done["checksum"], reason="verified",
                                  failure_kind=None, recoverable=False)
                except (ValueError, LookupError, TypeError, FileNotFoundError) as exc:
                    kind, reason = "permanent", f"invalid final receipt {exc}"
            elif outcome == "ok":
                kind, reason = "permanent", "worker succeeded but final receipt is missing"
            if not update:
                update = dict(status="pending", reason=reason, failure_kind=kind, recoverable=kind != "permanent")
                if kind == "mount":
                    update["ready_at"] = time.time()+INTERVAL
                else:
                    job["failures"] += 1
                    job["window_failures"] = n = job.get("window_failures", 0)+1
                    delays = SPEC["retry_seconds"]
                    if kind == "permanent" or n > len(delays):
                        update["status"] = "failed"
                    else:
                        update["ready_at"] = time.time()+delays[n-1]
            job.update(update)
            job.setdefault("attempts", []).append(dict(token=token, started=attempt["started"], end=attempt["end"],
                    uuid=attempt["uuid"], log=attempt["log"], error_type=receipt.get("error_type"), **update))
            self.save()

    def ready(self):
        now = time.time()
        ready = []
        for key, spec in self.tasks.items():
            job = self.jobs[key]
            if job["status"] != "pending":
                continue
            deps = list(spec["needs"])
            arm, f = spec["arm"], spec["freq"]
            alias = None
            if arm in C and spec["stage"] in REUSABLE and self.jobs[f+"/"+arm+"/bind"]["status"] == "ok":
                if (f, arm) not in self.owners:
                    binding = Path(self.settings["root"])/"evidence"/f/arm/"bind/binding.json"
                    self.owners[f, arm] = read(binding)["owner"]
                owner = self.owners[f, arm]
                if owner != arm:
                    check(owner in C[:C.index(arm)], "invalid alias chain")
                    alias = key.replace(f+"/"+arm+"/", f+"/"+owner+"/", 1)
                    deps.append(alias)
            failed = [k for k in deps if self.jobs[k]["status"] in ("failed", "blocked")]
            if failed:
                job.update(status="blocked", reason=failed)
            elif all(self.jobs[k]["status"] in DONE for k in deps):
                if alias:
                    job.update(status="reused", alias=alias, checksum=self.jobs[alias]["checksum"])
                elif now >= job.get("ready_at", 0):
                    since = job.setdefault("waiting_since", now)
                    ready.append((spec["priority"]-(now-since)/900, since, key))
        self.save()
        return [k for _, _, k in sorted(ready)]

    def launch(self, key, threads, index, card, handles):
        if self.stop.exists():
            return
        spec, job = self.tasks[key], self.jobs[key]
        gpu = card["uuid"] if card else None
        if gpu:
            leased = self.leased()
            check(gpu not in leased and len(leased) < MAX_PHYSICAL_GPUS, "no free physical slot")
        token = uuid.uuid4().hex
        folder = self.ops/"attempts"/token
        folder.mkdir(parents=True)
        command = [sys.executable, "-B", "-u", "-m", WORKER, token]
        log = Path(self.settings["root"])/"logs"/key/(token+".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        attempt = dict(token=token, started=time.time(), job_lock=str(handles[0].name),
                       uuid=gpu, physical=index, logical=0 if gpu else None, threads=threads, command=command,
                       log=str(log), lock=str(handles[-1].name) if gpu else None)
        deps = {k: self.jobs[k]["checksum"] for k in spec["needs"]}
        sig = signature(self.settings, spec, deps)
        persist(folder/"launch.json", dict(attempt, key=key, spec=spec, signature=sig, inputs=deps,
                                           locks=[[h.fileno(), str(h.name)] for h in handles]))
        job.update(status="running", signature=sig, attempt=attempt)
        self.event(key, attempt, "dispatch")
        env = dict(os.environ, SHARE96_TOKEN=token, CUDA_VISIBLE_DEVICES=gpu or "", CUDA_DEVICE_ORDER="PCI_BUS_ID")
        env.update(dict.fromkeys(THREAD_VARIABLES, str(threads)))
        with log.open("a") as stream:
            process = subprocess.Popen(command, cwd=code_root(), env=env, start_new_session=True,
                                       pass_fds=[h.fileno() for h in handles], stdout=stream, stderr=subprocess.STDOUT)
        self.children[token] = process
        attempt.update(pid=process.pid, ticks=start_ticks(process.pid))
        self.observed.add(token)
        self.save()
        self.leased()

    def scan(self):
        cards = probe_cards()
        inventory = {str(i): c["uuid"] for i, c in cards.items()}
        initial_filters = self.settings["filters"]
        authorized = self.ops/"allowed.json"
        if not authorized.exists():
            check(not self.state["leases"] and not self.state.get("allowed_sha"), "missing frozen authorization")
            confirmation = probe_cards()
            if inventory != {str(i): c["uuid"] for i, c in confirmation.items()}:
                raise RuntimeError("physical inventory changed during first authorization")
            cards = confirmation
            permitted = pool(cards, initial_filters)
            check(permitted, "empty registered GPU authorization")
            persist(authorized, dict(upper=permitted, filters=initial_filters, inventory=inventory))
        allowed = checked(authorized)
        check(allowed["filters"] == initial_filters, "GPU authorization changed")
        if not set(allowed["inventory"].values()).issubset(inventory.values()):
            raise RuntimeError("temporarily missing GPUs from the registered physical inventory")
        check(self.state.setdefault("allowed_sha", digest(allowed)) == digest(allowed), "UUID ceiling changed")
        self.save()
        usable = set(allowed["upper"]) & set(pool(cards, constraints(self.requested)))
        check(usable, "empty intersection with frozen GPU authorization")
        return {i: card for i, card in cards.items() if card["uuid"] in usable}

    def dispatch(self, ready):
        now = time.time()
        room = budget()
        if now-self.last_cpu >= INTERVAL:
            with (self.ops/"resources.jsonl").open("a") as stream:
                stream.write(json.dumps(dict(room, workers=len(self.active())))+"\n")
            self.last_cpu = now
        probe = now-self.last_probe >= INTERVAL
        cards = None
        reason = ""
        for key in ready:
            if self.stop.exists():
                break
            spec = self.tasks[key]
            gpu = spec["gpu"]
            active = self.active()
            threads = min(8 if not gpu or spec["stage"] == "train" else 4, room["cpus"]-1)
            if (threads < 1 or sum(a["threads"] for a in active.values())+threads >= room["cpus"]
                    or room["ram"] < (SPEC["reserve_gib"]+12*(1+len(active)))*GIB
                    or (room["io_full_avg10"] > 10 and active)):
                reason = "CPU, RAM or I/O pressure"
                continue
            if not gpu and sum(not a["uuid"] for a in active.values()) >= SPEC["cpu_workers"]:
                continue
            if gpu and (not probe or len(self.leased()) >= MAX_PHYSICAL_GPUS):
                continue
            with ExitStack() as stack:
                try:
                    guard = stack.enter_context(lock(self.ops/"jobs"/(key+".lock")))
                except BlockingIOError:
                    self.paused = f"unknown job lock {key}"
                    return self.paused
                if not gpu:
                    self.launch(key, threads, None, None, [guard])
                    continue
                if cards is None:
                    self.last_probe = time.time()
                    try:
                        cards = self.scan()
                    except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
                        cards = {}
                        reason = f"GPU probe unavailable {exc}"
                needed = SPEC["joint_gpu_mib" if spec["arm"] == "A56" else "gpu_mib"]
                last_gpu = self.jobs[key].get("last", {}).get("uuid")
                for i in sorted(cards, key=lambda j: (cards[j]["uuid"] == last_gpu, j)):
                    card = cards[i]
                    if card["uuid"] in self.leased() or not free(card, needed):
                        continue
                    try:
                        with lock(gpu_lock_dir()/(card["uuid"]+".lock")) as shared:
                            second = probe_cards().get(i)
                            if not second or second["uuid"] != card["uuid"] or not free(second, needed):
                                continue
                            self.launch(key, threads, i, card, [guard, shared])
                            break
                    except BlockingIOError:
                        continue
                    except (subprocess.SubprocessError, RuntimeError) as exc:
                        reason = f"GPU recheck unavailable {exc}"
                        cards = {}
                        break
        return reason

    def run(self):
        while True:
            self.reap()
            if self.stop.exists():
                if not self.active():
                    self.status("stopped", exit_code=2)
                    return 2
                self.paused = self.paused or "waiting for in-flight jobs"
                self.status("draining", self.paused)
            elif self.paused:
                self.status("waiting_for_ownership", self.paused)
            else:
                roots()
                self.reconcile()
                ready = self.ready()
                if not self.active() and all(j["status"] in TERMINAL for j in self.jobs.values()):
                    check(check_intervals(self.state["leases"], final=True) == self.state["peak"], "peak mismatch")
                    self.status("reporting")
                    return None
                why = self.dispatch(ready)
                waiting = any(self.tasks[k]["gpu"] and self.jobs[k]["status"] == "pending" for k in ready)
                self.status("waiting_for_gpu" if waiting else "running", why or (
                    "busy, insufficient free memory, shared locks or six active slots" if waiting else ""))
            time.sleep(2)
