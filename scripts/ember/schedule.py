"""Local queue and watchdog for the two Ember Bronze lanes."""

import argparse
import fcntl
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import NamedTemporaryFile
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

KIT = Path(__file__).resolve().parent
ROOT = KIT.parents[1]
HOME = Path.home()
STATE = Path(os.environ.get("EMBER_STATE", ROOT / "logs/ember")).resolve()
GAMES = ("alttp", "chrono_trigger")
MODEL = "openrouter/meta/muse-ember-1.1:free"
MODEL_ID = MODEL.split("/", 1)[1]
RUNTIME = 90 * 60
STALL = 35 * 60
SAFE_NAME = re.compile(r"[a-z0-9][a-z0-9_-]{0,79}")
PATH = f"{HOME}/.local/bin:/usr/bin:/bin"


@cache
def openrouter_auth():
    raw = subprocess.check_output(
        ["opencode", "--standalone", "auth", "export", "openrouter"],
        cwd=HOME, env={"HOME": str(HOME), "PATH": PATH}, stderr=subprocess.DEVNULL,
        timeout=20,
    )
    for credential in json.loads(raw):
        if credential["integrationID"] == "openrouter" and credential["active"]:
            return credential["value"]
    raise ValueError("OpenCode has no active OpenRouter credential")


def free_requests():
    request = Request("https://openrouter.ai/api/v1/key", headers={
        "Authorization": "Bearer " + openrouter_auth()["key"],
    })
    try:
        with urlopen(request, timeout=5) as response:
            quota = json.load(response)["data"].get("free_model_daily_requests")
            return quota["remaining"] if quota else None
    except (URLError, TimeoutError):
        return None


def save_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as handle:
        json.dump(value, handle, indent=2)
        handle.write("\n")
    Path(handle.name).replace(path)


def read_json(path, fallback):
    return json.loads(path.read_text()) if path.is_file() else fallback


def output(item):
    return ROOT / "snes" / item["game"] / "recordings/ember" / item["name"]


def key_for(game, name):
    return f"{game}/{name}"


def workdir(item):
    if item["kind"] == "scout":
        return STATE / "worktrees" / f'{item["game"]}-scouts'
    return STATE / "worktrees" / f'{item["game"]}-{item["name"]}'


def private_home(item):
    return STATE / "homes" / item["game"] / item["name"]


def unit_for(item):
    token = f'{STATE}/{item["game"]}/{item["name"]}/{item["runs"]}'
    return f"retro-ember-{hashlib.sha256(token.encode()).hexdigest()[:16]}.service"


def log_for(item):
    return output(item) / f'attempt-{item["runs"]}.log'


def add_item(items, game, source, fixture=False):
    name = source.stem
    if game not in GAMES or not SAFE_NAME.fullmatch(name):
        raise ValueError(f"Invalid queue entry {game}/{name}")
    key = key_for(game, name)
    kind = "job" if source.suffix == ".sh" else "frontier" if "-frontier-" in name else "scout"
    if key not in items:
        item = {"game": game, "name": name, "kind": kind, "status": "queued",
                "runs": 0, "resumed": False, "provider_retries": 0, "fixture": fixture}
        queue = STATE / game / ("jobs" if kind == "job" else "queue")
        queue.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, queue / source.name)
        items[key] = item


def prepare(item):
    workspace = workdir(item)
    game_path = Path("snes") / item["game"]
    if not (workspace / ".ember-ready").exists():
        if not (workspace / ".git").is_file():
            workspace.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["git", "worktree", "add", "--quiet", "--detach", workspace, "HEAD"],
                           cwd=ROOT, check=True)
        for folder in ("custom_integrations", "roms"):
            for source in (ROOT / game_path / folder).rglob("*"):
                if not source.is_file():
                    continue
                relative = source.relative_to(ROOT)
                target = workspace / relative
                if not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(source, target)
        (workspace / ".ember-ready").touch()
    if (ROOT / game_path / "refs").is_dir():
        (workspace / game_path / "refs").mkdir(exist_ok=True)
    home = private_home(item)
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    if item["kind"] != "job":
        auth = home / ".local/share/opencode/auth.json"
        auth.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW
        with os.fdopen(os.open(auth, flags, 0o600), "w") as handle:
            json.dump({"openrouter": openrouter_auth()}, handle)
    return workspace


def sandbox(item, command):
    workspace = workdir(item)
    dest = output(item)
    game = item["game"]
    home = private_home(item)
    # The agent sees the selected game evidence, its checkout, and its report folder.
    args = ["bwrap", "--unshare-all", "--share-net", "--die-with-parent", "--clearenv",
            "--ro-bind", "/usr", "/usr", "--ro-bind", "/etc", "/etc",
            "--ro-bind-try", "/run/systemd/resolve", "/run/systemd/resolve",
            "--symlink", "usr/bin", "/bin", "--symlink", "usr/lib", "/lib",
            "--symlink", "usr/lib", "/lib64", "--proc", "/proc", "--dev", "/dev",
            "--tmpfs", "/tmp", "--ro-bind", ROOT / ".git", ROOT / ".git",
            "--ro-bind", ROOT / ".venv", ROOT / ".venv",
            "--ro-bind", HOME / ".local/share/uv/python", HOME / ".local/share/uv/python",
            "--ro-bind", HOME / ".local/bin/uv", HOME / ".local/bin/uv",
            "--ro-bind", ROOT / "snes" / game / "recordings", ROOT / "snes" / game / "recordings",
            "--ro-bind", STATE / game, STATE / game,
            "--ro-bind" if item["kind"] == "scout" else "--bind", workspace, workspace,
            "--bind", home, home, "--bind", dest, dest]
    refs = ROOT / "snes" / game / "refs"
    if refs.is_dir():
        args.extend(["--ro-bind", refs, workspace / "snes" / game / "refs"])
    env = {
        "HOME": home, "PATH": PATH, "LANG": "C.UTF-8", "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": ":".join(str(workspace / folder) for folder in (".", "snes", "nes")),
        "QT_QPA_PLATFORM": "offscreen", "SDL_VIDEODRIVER": "dummy", "SDL_AUDIODRIVER": "dummy",
        "UV_NO_SYNC": "1", "UV_PROJECT_ENVIRONMENT": ROOT / ".venv", "UV_CACHE_DIR": "/tmp/uv",
        "EMBER_OUTPUT": dest, "EMBER_BASE": ROOT, "EMBER_STATE": STATE,
        "EMBER_GAME": game, "EMBER_CARD": item["name"], "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_CONFIG_CONTENT": json.dumps({
            "provider": {"openrouter": {"models": {MODEL_ID: {
                "name": "Muse Ember 1.1 Free", "limit": {"context": 1000000, "output": 16384},
            }}}},
            "permission": {
                "external_directory": {"*": "deny", str(dest): "allow", str(dest / "**"): "allow"},
                "webfetch": "deny", "websearch": "deny", "task": "deny",
            },
        }),
    }
    for name, value in env.items():
        args.extend(["--setenv", name, value])
    return [str(arg) for arg in [*args, "--chdir", workspace, "--", *command]]


def run(item):
    dest = output(item)
    source_dir = STATE / item["game"] / ("jobs" if item["kind"] == "job" else "queue")
    if item["kind"] == "job":
        command = ["/bin/bash", source_dir / f'{item["name"]}.sh']
    else:
        source = source_dir / f'{item["name"]}.md'
        if item["resumed"]:
            prompt = (
                'Write a nonempty REPORT.md in $EMBER_OUTPUT now. Preserve evidence from your '
                'previous turn. State blocked or red if acceptance is missing. Do not start '
                'new experiments. Use the earlier card and transcript as evidence.'
            )
        elif item["fixture"]:
            prompt = source.read_text()
        else:
            game_preamble = ROOT / "snes" / item["game"] / "docs/ember/preamble.md"
            prompt = "\n\n".join(path.read_text() for path in (KIT / "preamble.md", game_preamble, source))
        session = "ses_ember_" + hashlib.sha256(
            f'{STATE}/{item["game"]}/{item["name"]}'.encode()
        ).hexdigest()[:24]
        command = ["opencode", "--standalone", "run", "--model", MODEL, "--auto",
                   "--archived", "--format", "json", "--session", session,
                   "--title", f'Ember {item["game"]} {item["name"]}', prompt]
        command = ["/usr/bin/python", "-c",
                   "import json, os, pathlib, sys\n"
                   "path = pathlib.Path.home() / '.local/share/opencode/auth.json'\n"
                   "os.environ['OPENROUTER_API_KEY'] = json.loads(path.read_text())['openrouter']['key']\n"
                   "os.execvp(sys.argv[1], sys.argv[1:])",
                   *command]
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW
    with os.fdopen(os.open(log_for(item), flags, 0o600), "ab", buffering=0) as log:
        rc = subprocess.call(sandbox(item, command), stdout=log, stderr=subprocess.STDOUT)
        log.write(f"\nEXIT:{rc}\n".encode())
    if item["kind"] == "job" and rc == 0:
        (dest / ".done").touch()
    save_json(dest / f'exit-{item["runs"]}.json', {"exit": rc})
    return rc


def start(items, item, now):
    prepare(item)
    dest = output(item)
    dest.mkdir(parents=True, exist_ok=True)
    item["runs"] += 1
    item["started"] = now
    item["status"] = "running"
    item["unit"] = unit_for(item)
    if not item["resumed"]:
        item.pop("note", None)
    job = item["kind"] == "job"
    launch = [
        "systemd-run", "--user", "--collect", "--quiet", "--unit", item["unit"],
        "--property=Type=exec", f"--property=RuntimeMaxSec={RUNTIME}s",
        "--property=TimeoutStopSec=15s", f"--property=Nice={15 if job else 10}",
        f"--property=CPUQuota={50 if job else 35}%", "--property=OOMPolicy=stop",
        "/usr/bin/python", KIT / "schedule.py", "--state", STATE, "run", json.dumps(item),
    ]
    save_json(STATE / "state.json", items)
    subprocess.run(launch, check=True)
    print(f'Launched {item["game"]}/{item["name"]} ({item["unit"]})', flush=True)


def report_exists(item):
    report = output(item) / "REPORT.md"
    return report.is_file() and report.stat().st_size > 0


def provider_error(log):
    if not log.is_file():
        return False
    with log.open("rb") as handle:
        handle.seek(max(0, log.stat().st_size - 65536))
        tail = handle.read().lower()
    errors = b"\n".join(line for line in tail.splitlines()
                        if b'"type":"error"' in line or not line.startswith(b"{"))
    return any(marker in errors for marker in (
        b"rate limit", b"too many requests", b'"statuscode":429', b"rate_limit",
        b"provider overloaded", b"service unavailable", b"provider error", b"provider.auth",
        b"provider.no-route",
    ))


def reap(items, now, watchdog):
    for item in items.values():
        if item["status"] != "running":
            continue
        dest = output(item)
        active = subprocess.run(["systemctl", "--user", "is-active", "--quiet", item["unit"]]).returncode == 0
        log = log_for(item)
        if active:
            activity = max(item["started"], log.stat().st_mtime if log.exists() else 0)
            if not watchdog or now - activity < STALL:
                continue
            subprocess.run(["systemctl", "--user", "stop", item["unit"]], check=True)
            item["note"] = "Culled for inactivity"
        job = item["kind"] == "job"
        reported = (dest / ".done").exists() if job else report_exists(item)
        provider_failed = not job and provider_error(log)
        if reported and not provider_failed:
            item["status"] = "done"
        elif provider_failed and item["provider_retries"] < 4:
            item["provider_retries"] += 1
            item["status"] = "queued"
            item["not_before"] = now + min(3600, 900 * item["provider_retries"])
            item["note"] = "Provider backoff"
        elif job and not (dest / f'exit-{item["runs"]}.json').exists() and item["runs"] == 1:
            item["status"] = "queued"
            item["note"] = "Retrying interrupted job once"
        elif not job and not item["resumed"]:
            item["status"] = "queued"
            item["resumed"] = True
            item["note"] = "One same-session report recovery"
        else:
            item["status"] = "failed"
            item["note"] = item.get("note", "Exited without its completion artifact")
        print(f'{item["status"]}: {item["game"]}/{item["name"]}', flush=True)


def fill(items, now, manual=None):
    stop = read_json(STATE / "settings.json", {}).get("stop_at")
    if stop is not None and now >= stop:
        print("Past cutoff; starts paused.", flush=True)
        return
    if os.getloadavg()[0] >= max(1, os.cpu_count() - 8):
        print("Host load is above the start threshold.", flush=True)
        return
    running = [item for item in items.values() if item["status"] == "running"]
    jobs = sum(item["kind"] == "job" for item in running)
    workers = len(running) - jobs
    frontiers = {item["game"] for item in running if item["kind"] == "frontier"}
    provider_pause = max((item.get("not_before", 0) for item in items.values()
                          if item.get("note") == "Provider backoff"), default=0)
    remaining = None
    for key, item in sorted(items.items(), key=lambda pair: (pair[1]["name"], pair[1]["game"])):
        if manual and key != manual:
            continue
        if item["status"] != "queued" or item.get("not_before", 0) > now:
            continue
        if key == "alttp/02-frontier-aa-key-route" and not (
            STATE / "alttp/reviewed-a9-edge.json"
        ).is_file():
            item["note"] = "Waiting on reviewed A9 power-on edge"
            continue
        if key == "chrono_trigger/02-frontier-rest":
            prior = items.get("chrono_trigger/01-frontier-gaspar")
            if not prior or prior["status"] != "done" or not (output(prior) / "patch_01.diff").is_file():
                item["note"] = "Waiting on Gaspar proof and patch"
                continue
        if key == "chrono_trigger/02-chrono-rest-power-on":
            prior = items.get("chrono_trigger/02-frontier-rest")
            baseline = items.get("chrono_trigger/00-chrono-rom-baseline")
            if (not prior or prior["status"] != "done" or not (output(prior) / "patch_02.diff").is_file()
                    or not baseline or baseline["status"] != "done"):
                item["note"] = "Waiting on recovery proof and baseline ROM job"
                continue
        job = item["kind"] == "job"
        frontier = item["kind"] == "frontier"
        if ((job and jobs >= 2) or (not job and (workers >= 4 or now < provider_pause))
                or (frontier and item["game"] in frontiers)):
            continue
        try:
            if not job and remaining is None:
                quota = free_requests()
                remaining = quota if quota is not None else -1
                if remaining == 0:
                    print("OpenRouter free quota exhausted until the UTC reset.", flush=True)
            if not job and remaining == 0:
                continue
            start(items, item, now)
        except (OSError, ValueError, subprocess.SubprocessError) as error:
            item["status"] = "queued"
            item["not_before"] = now + 900
            item["note"] = f"Launch setup failed: {error}"
            print(f'{key}: {item["note"]}', file=sys.stderr, flush=True)
            continue
        if frontier:
            frontiers.add(item["game"])
        jobs += job
        workers += not job
        if not job and remaining > 0:
            remaining -= 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", type=Path, default=STATE)
    sub = parser.add_subparsers(dest="action", required=True)
    sub.add_parser("status")
    sub.add_parser("seed")
    tick = sub.add_parser("tick")
    tick.add_argument("--fill-only", action="store_true")
    enqueue = sub.add_parser("enqueue")
    enqueue.add_argument("game", choices=GAMES)
    enqueue.add_argument("source", type=Path)
    enqueue.add_argument("--fixture", action="store_true")
    launch = sub.add_parser("launch")
    launch.add_argument("game", choices=GAMES)
    launch.add_argument("card")
    retry = sub.add_parser("retry")
    retry.add_argument("game", choices=GAMES)
    retry.add_argument("card")
    stop = sub.add_parser("cutoff")
    stop.add_argument("epoch_seconds", type=int)
    worker = sub.add_parser("run")
    worker.add_argument("item")
    args = parser.parse_args()
    if args.state.resolve() != STATE:
        os.environ["EMBER_STATE"] = str(args.state.resolve())
        os.execv(sys.executable, [sys.executable, __file__, *sys.argv[1:]])
    if args.action == "run":
        return run(json.loads(args.item))
    STATE.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (STATE / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        filename = STATE / "state.json"
        items = read_json(filename, {})
        if args.action == "seed":
            for game in GAMES:
                folder = ROOT / "snes" / game / "docs/ember"
                for source in sorted(folder.glob("cards/*.md")) + sorted(folder.glob("jobs/*.sh")):
                    add_item(items, game, source)
        elif args.action == "enqueue":
            add_item(items, args.game, args.source, args.fixture)
        elif args.action == "cutoff":
            save_json(STATE / "settings.json", {"stop_at": args.epoch_seconds})
        elif args.action == "retry":
            item = items.get(key_for(args.game, args.card))
            if not item or item["status"] not in ("failed", "queued"):
                parser.error("Only failed or queued items can be retried")
            item.update(status="queued", resumed=False, provider_retries=0, not_before=0)
            item.pop("note", None)
        elif args.action == "status":
            for item in sorted(items.values(), key=lambda row: (row["status"], row["game"], row["name"])):
                print(f'{item["status"]:7} {item["game"]:14} {item["name"]:36} '
                      f'{item.get("unit", "")} {item.get("note", "")}'.rstrip())
            return 0
        else:
            now = int(os.environ.get("EMBER_NOW", time.time()))
            reap(items, now, args.action == "tick" and not args.fill_only)
            manual = key_for(args.game, args.card) if args.action == "launch" else None
            if manual and manual not in items:
                parser.error(f"Queue entry not found: {manual}")
            fill(items, now, manual)
        save_json(filename, items)
    return 0


if __name__ == "__main__":
    sys.exit(main())
