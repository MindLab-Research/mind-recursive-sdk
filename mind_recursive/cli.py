"""``mind-recursive``: the command line over :class:`mind_recursive.UserClient`.

Install with ``uv tool install mind-recursive`` (or run ``uvx mind-recursive``).
Everything here is a thin layer over the SDK's session-less platform calls;
the training-loop side (``ServiceClient``, trainers, samplers, async futures)
has no command-line form and stays Python-only.

Exit codes: 0 ok, 1 request error, 2 usage error, 3 authentication error,
10 training failed, 11 training cancelled, 12 wait timed out.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
import tomllib
from pathlib import Path
from typing import Any, Sequence

from ._errors import (
    AuthenticationError,
    ConfigurationError,
    MindRecursiveError,
    NotFoundError,
)
from ._version import __version__
from .platform import TERMINAL_STATES, TrainingConfigError

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_AUTH = 0, 1, 2, 3
EXIT_FAILED, EXIT_CANCELLED, EXIT_TIMEOUT = 10, 11, 12

ENV_CONFIG = "MIND_RECURSIVE_CONFIG"
ENV_SERVER = "MIND_RECURSIVE_BASE_URL"  # same variables the SDK reads
ENV_API_KEY = "MIND_RECURSIVE_API_KEY"


class UsageError(Exception):
    """A bad argument the parser could not catch; exits with code 2."""


# -- config file ---------------------------------------------------------------
def config_path(environ: dict[str, str]) -> Path:
    return Path(environ.get(ENV_CONFIG) or Path.home() / ".mind-recursive" / "config.toml")


def load_config(path: Path) -> dict[str, str]:
    """The saved ``server`` / ``api_key`` (a flat TOML file); empty when absent."""
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        return {}
    except tomllib.TOMLDecodeError as exc:
        raise UsageError(f"cannot parse {path}: {exc}") from exc
    return {k: v for k, v in data.items() if k in ("server", "api_key") and isinstance(v, str)}


def _toml_str(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)  # a JSON string is a valid TOML basic string


def save_config(path: Path, data: dict[str, str]) -> None:
    """Atomic write, directory 0700 and file 0600 (it holds the API key)."""
    lines = [f"{k} = {_toml_str(v)}" for k, v in data.items() if v]
    path.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def resolve_connection(args: argparse.Namespace, environ: dict[str, str]) -> tuple[str | None, str | None]:
    """``(server, api_key)``: flag > environment > config file. ``None`` means "SDK default"."""
    cfg = load_config(config_path(environ))
    server = args.server or environ.get(ENV_SERVER) or cfg.get("server")
    key = args.api_key or environ.get(ENV_API_KEY) or cfg.get("api_key")
    return server or None, key or None


# -- output --------------------------------------------------------------------
def to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def emit(args: argparse.Namespace, value: Any, human: Any = None) -> None:
    """Print ``value`` as JSON under ``--json``, else via ``human(value)`` or key/value lines."""
    if args.json:
        print(json.dumps(to_jsonable(value), ensure_ascii=False, indent=2))
    elif human is not None:
        human(value)
    else:
        print_kv(value)


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def print_kv(value: Any) -> None:
    data = to_jsonable(value)
    data.pop("raw", None)
    width = max((len(k) for k in data), default=0)
    for k, v in data.items():
        if v is not None:
            print(f"{k.ljust(width)}  {_cell(v)}")


def print_table(rows: Sequence[Any], cols: Sequence[str]) -> None:
    items = [to_jsonable(r) for r in rows]
    table = [[c.upper() for c in cols]] + [[_cell(i.get(c)) for c in cols] for i in items]
    widths = [max(len(r[n]) for r in table) for n in range(len(cols))]
    for r in table:
        print("  ".join(cell.ljust(w) for cell, w in zip(r, widths)).rstrip())


def emit_list(args: argparse.Namespace, rows: Any, cols: Sequence[str], empty: str) -> None:
    """``rows`` is a list or a :class:`Page`; the table gets the ``total`` footer for pages."""
    items = list(rows)
    total = getattr(rows, "total", None)

    def human(_: Any) -> None:
        if not items:
            print(empty)
            return
        print_table(items, cols)
        if total is not None:
            print(f"\nTotal: {total}")

    payload: Any = {"items": items, "total": total} if hasattr(rows, "total") else items
    emit(args, payload, human)


# -- shared helpers ------------------------------------------------------------
def read_secret(prompt: str) -> str:
    if sys.stdin.isatty():
        import getpass

        return getpass.getpass(prompt).strip()
    return sys.stdin.readline().strip()


def parse_set(pairs: Sequence[str]) -> dict[str, Any]:
    """``--set a.b=1`` overrides: the value is parsed as JSON, else kept as a string."""
    out: dict[str, Any] = {}
    for pair in pairs:
        key, sep, raw = pair.partition("=")
        if not sep or not key:
            raise UsageError(f"--set expects key=value, got {pair!r}")
        try:
            value: Any = json.loads(raw)
        except ValueError:
            value = raw
        node = out
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
            if not isinstance(node, dict):
                raise UsageError(f"--set {key}: {p!r} is not an object")
        node[leaf] = value
    return out


def merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            merge(base[k], v)
        else:
            base[k] = v
    return base


def load_train_config(config_file: str | None, sets: Sequence[str]) -> dict[str, Any]:
    cfg: dict[str, Any] = {}
    if config_file:
        try:
            raw = Path(config_file).read_bytes()
            cfg = tomllib.loads(raw.decode()) if config_file.endswith(".toml") else json.loads(raw)
        except (OSError, ValueError) as exc:
            raise UsageError(f"cannot read --config-file: {exc}") from exc
        if not isinstance(cfg, dict):
            raise UsageError("--config-file must hold an object")
    return merge(cfg, parse_set(sets))


# -- auth / capabilities -------------------------------------------------------
def cmd_login(args: argparse.Namespace, uc: Any, environ: dict[str, str]) -> int:
    # `login` builds its own client from the credential it is about to save.
    from .user import UserClient

    server = resolve_connection(args, environ)[0]
    key = args.api_key or read_secret("sk-key: ")
    if not key:
        raise UsageError("empty credential")
    with UserClient(api_key=key, base_url=server) as client:
        me = client.whoami()
    if not me.user_id:
        print("server accepted the request but returned no identity", file=sys.stderr)
        return EXIT_AUTH
    path = config_path(environ)
    save_config(path, {"server": server or "", "api_key": key})
    emit(args, me, lambda m: print(f"logged in as {m.user_id} (role {m.role}), saved to {path}"))
    return EXIT_OK


def cmd_logout(args: argparse.Namespace, uc: Any, environ: dict[str, str]) -> int:
    path = config_path(environ)
    cfg = load_config(path)
    if not cfg.get("api_key"):
        print("no saved credential")
        return EXIT_OK
    cfg.pop("api_key")  # keep the server address
    save_config(path, cfg)
    print("logged out")
    return EXIT_OK


def cmd_whoami(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.whoami())
    return EXIT_OK


# -- dataset -------------------------------------------------------------------
def cmd_dataset_upload(args: argparse.Namespace, uc: Any) -> int:
    ds = uc.datasets.upload(
        args.file,
        type=args.type,
        dataset_version=args.dataset_version,
        note=args.note,
        idempotency_key=args.idempotency_key,
        wait=not args.no_wait,
        timeout=args.max_wait,
    )
    emit(args, ds)
    return EXIT_OK


def cmd_dataset_list(args: argparse.Namespace, uc: Any) -> int:
    emit_list(
        args,
        uc.datasets.list(type=args.type, page=args.page, page_size=args.page_size),
        ["dataset_version", "type", "status", "rows", "size_bytes", "note"],
        "No datasets found.",
    )
    return EXIT_OK


def cmd_dataset_show(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.datasets.get(args.dataset_version, owner_uid=args.owner_uid))
    return EXIT_OK


def cmd_dataset_rows(args: argparse.Namespace, uc: Any) -> int:
    emit(
        args,
        uc.datasets.rows(args.dataset_version, offset=args.offset, limit=args.limit, owner_uid=args.owner_uid),
        lambda v: print(json.dumps(to_jsonable(v), ensure_ascii=False, indent=2)),
    )
    return EXIT_OK


def cmd_dataset_report(args: argparse.Namespace, uc: Any) -> int:
    emit(
        args,
        uc.datasets.validation_report(
            args.dataset_version, offset=args.offset, limit=args.limit, owner_uid=args.owner_uid
        ),
        lambda v: print(json.dumps(to_jsonable(v), ensure_ascii=False, indent=2)),
    )
    return EXIT_OK


def cmd_dataset_note(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.datasets.update_note(args.dataset_version, args.note))
    return EXIT_OK


def cmd_dataset_delete(args: argparse.Namespace, uc: Any) -> int:
    uc.datasets.delete(args.dataset_version)
    print(f"deleted {args.dataset_version}")
    return EXIT_OK


def cmd_dataset_download(args: argparse.Namespace, uc: Any) -> int:
    path = uc.datasets.download(args.dataset_version, args.out, timeout=args.max_wait)
    emit(args, {"dataset_version": args.dataset_version, "path": path}, lambda v: print(f"saved to {path}"))
    return EXIT_OK


# -- train ---------------------------------------------------------------------
def cmd_train_start(args: argparse.Namespace, uc: Any) -> int:
    if not args.dataset:
        raise UsageError("--dataset is required")
    if not args.base_model and not args.base_artifact:
        raise UsageError("--base-model is required (or --base-artifact to continue from a state artifact)")
    config = load_train_config(args.config_file, args.set)
    if args.dry_run:
        package = None if args.no_validate else uc.training.validate_config(
            config, kind=args.kind, package_version=args.package_version
        )
        body = {
            "dataset_version": args.dataset,
            "base_model": args.base_model,
            "base_artifact_id": args.base_artifact,
            "kind": args.kind,
            "package_version": args.package_version,
            "config": config,
        }
        emit(args, body, lambda b: (
            package and print(f"config valid against package {package.kind}/{package.package_version}"),
            print("dry run, request body:"),
            print(json.dumps(b, ensure_ascii=False, indent=2)),
        ))
        return EXIT_OK
    run = uc.training.submit(
        dataset_version=args.dataset,
        base_model=args.base_model,
        config=config,
        kind=args.kind,
        display_name=args.name,
        package_version=args.package_version,
        base_artifact_id=args.base_artifact,
        idempotency_key=args.idempotency_key or None,
        validate=not args.no_validate,
    )
    emit(args, run)
    return EXIT_OK


def cmd_train_retry(args: argparse.Namespace, uc: Any) -> int:
    config = load_train_config(args.config_file, args.set) or None
    run = uc.training.retry(
        args.execution_id,
        config=config,
        display_name=args.name,
        idempotency_key=args.idempotency_key or None,
        validate=not args.no_validate,
    )
    emit(args, run)
    return EXIT_OK


def cmd_train_list(args: argparse.Namespace, uc: Any) -> int:
    emit_list(
        args,
        uc.training.list(state=args.state, page=args.page, page_size=args.page_size),
        ["execution_id", "state", "display_name", "dataset_version", "base_model", "base_artifact_id"],
        "No training runs found.",
    )
    return EXIT_OK


def cmd_train_show(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.training.get(args.execution_id))
    return EXIT_OK


def cmd_train_cancel(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.training.cancel(args.execution_id))
    return EXIT_OK


def cmd_train_rename(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.training.rename(args.execution_id, args.name))
    return EXIT_OK


def cmd_train_delete(args: argparse.Namespace, uc: Any) -> int:
    uc.training.delete(args.execution_id)
    print(f"deleted {args.execution_id}")
    return EXIT_OK


def cmd_train_wait(args: argparse.Namespace, uc: Any) -> int:
    deadline = time.monotonic() + args.max_wait if args.max_wait else None
    last = ""
    while True:
        run = uc.training.get(args.execution_id)
        line = f"{run.state} {_cell(run.progress and to_jsonable(run.progress))}"
        if not args.json and line != last:
            print(f"[{time.strftime('%H:%M:%S')}] {line}", file=sys.stderr)
            last = line
        if run.state in TERMINAL_STATES:
            break
        if deadline is not None and time.monotonic() >= deadline:
            print(f"timed out after {args.max_wait}s waiting for {args.execution_id}", file=sys.stderr)
            return EXIT_TIMEOUT
        time.sleep(args.interval)
    emit(args, run)
    if run.state == "failed":
        if not args.json:
            print(f"{run.execution_id} failed: {run.result_reason}", file=sys.stderr)
        return EXIT_FAILED
    if run.state == "cancelled":
        if not args.json:
            print(f"{run.execution_id} was cancelled", file=sys.stderr)
        return EXIT_CANCELLED
    return EXIT_OK


def cmd_train_progress(args: argparse.Namespace, uc: Any) -> int:
    lines = uc.training.progress(args.execution_id, tail=args.tail)
    if not args.follow:
        emit(args, lines, lambda ls: [print(x) for x in ls])
        return EXIT_OK
    seen = 0
    while True:
        lines = uc.training.progress(args.execution_id, tail=args.tail)
        for line in lines[seen:] if len(lines) >= seen else lines:
            print(line, flush=True)
        seen = len(lines)
        if uc.training.get(args.execution_id).state in TERMINAL_STATES:
            return EXIT_OK
        time.sleep(args.interval)


def cmd_train_metrics(args: argparse.Namespace, uc: Any) -> int:
    page = uc.training.metrics(
        args.execution_id,
        cursor=args.cursor,
        limit=args.limit,
        keys=args.key or None,
        include_snapshots=args.include_snapshots,
    )  # one page per call: the caller passes next_cursor back to continue
    emit(args, page, lambda p: (
        print_table(p.points, ["step", "ts", "metrics"]),
        print(f"\nnext_cursor: {p.next_cursor or '-'}  caught_up: {p.caught_up}"),
    ))
    return EXIT_OK


def cmd_train_metric_keys(args: argparse.Namespace, uc: Any) -> int:
    emit_list(args, uc.training.metric_keys(args.execution_id), ["key", "type", "kind", "first_step", "last_step"], "No metric keys.")
    return EXIT_OK


def cmd_train_result(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.training.result(args.execution_id))
    return EXIT_OK


def cmd_train_events(args: argparse.Namespace, uc: Any) -> int:
    emit_list(
        args,
        uc.training.events(args.execution_id, page=args.page, page_size=args.page_size),
        ["seq", "level", "type", "code", "message"],
        "No events.",
    )
    return EXIT_OK


# -- package -------------------------------------------------------------------
def cmd_package_list(args: argparse.Namespace, uc: Any) -> int:
    pkgs = uc.training.packages(args.kind)
    emit_list(args, pkgs, ["kind", "package_version", "channel", "display_name", "resumable"], "No packages.")
    return EXIT_OK


def cmd_package_show(args: argparse.Namespace, uc: Any) -> int:
    package = next(
        (p for p in uc.training.packages(args.kind)
         if p.kind == args.kind and p.channel == "stable"),
        None,
    )
    if package is None:
        raise NotFoundError(f"no stable {args.kind} package", path="/packages")
    emit(args, package, lambda p: (
        print_kv({**to_jsonable(p), "config_schema": None}),
        print("config_schema:"),
        print(json.dumps(p.config_schema, ensure_ascii=False, indent=2)),
    ))
    return EXIT_OK


# -- artifact ------------------------------------------------------------------
def cmd_artifact_list(args: argparse.Namespace, uc: Any) -> int:
    emit_list(
        args,
        uc.artifacts.list(
            page=args.page,
            page_size=args.page_size,
            kind=args.kind,
            source=args.source,
            base_model=args.base_model,
            training_id=args.training,
            keyword=args.keyword,
        ),
        ["artifact_id", "kind", "name", "base_model", "source", "training_name", "expired"],
        "No artifacts.",
    )
    return EXIT_OK


def cmd_artifact_show(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.artifacts.get(args.artifact_id))
    return EXIT_OK


def cmd_artifact_filters(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.artifacts.filters())
    return EXIT_OK


def cmd_artifact_rename(args: argparse.Namespace, uc: Any) -> int:
    emit(args, uc.artifacts.rename(args.artifact_id, args.name))
    return EXIT_OK


def cmd_artifact_delete(args: argparse.Namespace, uc: Any) -> int:
    uc.artifacts.delete(args.artifact_id)
    print(f"deleted {args.artifact_id}")
    return EXIT_OK


# -- deployment ----------------------------------------------------------------
def cmd_deployment_create(args: argparse.Namespace, uc: Any) -> int:
    emit(
        args,
        uc.deployments.create(
            artifact_id=args.artifact_id,
            display_name=args.name,
            source=args.source,
        ),
    )
    return EXIT_OK


def cmd_deployment_list(args: argparse.Namespace, uc: Any) -> int:
    emit_list(
        args,
        uc.deployments.list(state=args.state, page=args.page, page_size=args.page_size),
        ["deployment_id", "state", "display_name", "artifact_id", "public_model_id"],
        "No deployments.",
    )
    return EXIT_OK


def _deployment_action(method: str):
    def run(args: argparse.Namespace, uc: Any) -> int:
        emit(args, getattr(uc.deployments, method)(args.deployment_id))
        return EXIT_OK

    return run


def cmd_deployment_infer(args: argparse.Namespace, uc: Any) -> int:
    if args.protocol == "messages":
        raise UsageError("--protocol messages is not supported by this client yet; use chat-completions")
    raw = sys.stdin.read() if args.body_file == "-" else Path(args.body_file).read_text(encoding="utf-8")
    try:
        body = json.loads(raw)
    except ValueError as exc:
        raise UsageError(f"--body-file is not valid JSON: {exc}") from exc
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        raise UsageError("--body-file must be a JSON object with a messages array")
    dep = uc.deployments.get(args.deployment_id)
    if not dep.public_model_id:
        print(f"deployment {args.deployment_id} has no public model yet (state: {dep.state})", file=sys.stderr)
        return EXIT_ERROR
    body.pop("model", None)  # the model is always the deployment's own
    stream = bool(body.pop("stream", False))
    resp = uc.chat.completions.create(model=dep.public_model_id, stream=stream, timeout=args.timeout, **body)
    if stream:
        for chunk in resp:
            print(json.dumps(chunk, ensure_ascii=False), flush=True)
    else:
        print(json.dumps(resp, ensure_ascii=False, indent=None if args.json else 2))
    return EXIT_OK


# -- parser --------------------------------------------------------------------
class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> None:  # argparse exits 2 by default; keep it, but on stderr only
        self.print_usage(sys.stderr)
        self.exit(EXIT_USAGE, f"{self.prog}: error: {message}\n")


def _paging(p: argparse.ArgumentParser) -> None:
    p.add_argument("--page", type=int)
    p.add_argument("--page-size", type=int)


def _train_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config-file", help="hyperparameters as JSON or TOML")
    p.add_argument("--set", action="append", default=[], metavar="K=V", help="override one key (JSON value; a.b=1 for nested)")
    p.add_argument("--idempotency-key")
    p.add_argument("--no-validate", action="store_true", help="skip the local config_schema check")


def _global_flags(*, leaf: bool) -> argparse.ArgumentParser:
    """The connection flags. Added to the root and to every leaf command, so they work on
    either side of the subcommand. On a leaf the defaults are ``SUPPRESS`` so a value the
    root already parsed is not overwritten."""
    unset = argparse.SUPPRESS if leaf else None
    g = argparse.ArgumentParser(add_help=False)
    g.add_argument("--json", action="store_true", default=argparse.SUPPRESS if leaf else False,
                   help="print JSON for scripts and agents")
    g.add_argument("--server", default=unset, help="relay origin (overrides $MIND_RECURSIVE_BASE_URL and the saved config)")
    g.add_argument("--api-key", default=unset, help="sk-key (overrides $MIND_RECURSIVE_API_KEY and the saved config)")
    return g


def build_parser() -> argparse.ArgumentParser:
    root = _Parser(prog="mind-recursive", description="Mind Recursive platform CLI: datasets, training, artifacts, deployments.",
                   parents=[_global_flags(leaf=False)])
    root.add_argument("--version", action="version", version=f"mind-recursive {__version__}")
    leaf_flags = _global_flags(leaf=True)
    groups = root.add_subparsers(dest="group", metavar="<command>", required=True, parser_class=_Parser)

    def group(name: str, help: str):
        g = groups.add_parser(name, help=help)
        return g.add_subparsers(dest="action", metavar="<action>", required=True, parser_class=_Parser)

    def add(sub, name: str, fn, help: str, *positional: str):
        p = sub.add_parser(name, help=help, parents=[leaf_flags])
        for pos in positional:
            p.add_argument(pos)
        p.set_defaults(fn=fn)
        return p

    auth = group("auth", "log in, show identity, log out")
    p = add(auth, "login", cmd_login, "verify a key and save it to the config file")
    p.set_defaults(no_client=True)
    p = add(auth, "logout", cmd_logout, "forget the saved key (keeps the server)")
    p.set_defaults(no_client=True)
    add(auth, "whoami", cmd_whoami, "show the identity of the current credential")

    ds = group("dataset", "datasets: upload, inspect, delete")
    p = add(ds, "upload", cmd_dataset_upload, "upload a local JSONL file", "file")
    p.add_argument("--type", default="sft")
    p.add_argument("--dataset-version")
    p.add_argument("--note")
    p.add_argument("--idempotency-key", help="save it so an interrupted upload can be retried without a duplicate")
    p.add_argument("--no-wait", action="store_true", help="return before server-side validation finishes")
    p.add_argument("--max-wait", type=float, default=600.0)
    p = add(ds, "list", cmd_dataset_list, "list datasets")
    p.add_argument("--type")
    _paging(p)
    for name, fn, h in (("show", cmd_dataset_show, "show one dataset"), ("rows", cmd_dataset_rows, "read rows"), ("report", cmd_dataset_report, "validation report")):
        p = add(ds, name, fn, h, "dataset_version")
        p.add_argument("--owner-uid")
        if name != "show":
            p.add_argument("--offset", type=int)
            p.add_argument("--limit", type=int)
    p = add(ds, "note", cmd_dataset_note, "set the note", "dataset_version", "note")
    add(ds, "delete", cmd_dataset_delete, "delete a dataset", "dataset_version")
    p = add(ds, "download", cmd_dataset_download, "download an available dataset (refuses to overwrite)", "dataset_version")
    p.add_argument("--out", required=True)
    p.add_argument("--max-wait", type=float, default=600.0)

    tr = group("train", "managed training (SFT)")
    p = add(tr, "start", cmd_train_start, "submit a training run")
    p.add_argument("--dataset")
    p.add_argument("--base-model", help="platform base model name from uc.get_server_capabilities()")
    p.add_argument("--base-artifact", help="continue from a state artifact id")
    p.add_argument("--kind", default="sft")
    p.add_argument("--name")
    p.add_argument("--package-version")
    p.add_argument("--dry-run", action="store_true", help="validate and print the request only")
    _train_opts(p)
    p = add(tr, "retry", cmd_train_retry, "retry a run", "execution_id")
    p.add_argument("--name")
    _train_opts(p)
    p = add(tr, "list", cmd_train_list, "list runs")
    p.add_argument("--state")
    _paging(p)
    add(tr, "show", cmd_train_show, "show one run", "execution_id")
    add(tr, "cancel", cmd_train_cancel, "cancel a run", "execution_id")
    add(tr, "rename", cmd_train_rename, "rename a run", "execution_id", "name")
    add(tr, "delete", cmd_train_delete, "delete a run record", "execution_id")
    p = add(tr, "wait", cmd_train_wait, "wait for a final state: exit 0 succeeded, 10 failed, 11 cancelled, 12 timeout", "execution_id")
    p.add_argument("--max-wait", type=float, default=0.0, help="seconds; 0 = no limit")
    p.add_argument("--interval", type=float, default=10.0)
    p = add(tr, "progress", cmd_train_progress, "recent reported progress lines", "execution_id")
    p.add_argument("--tail", type=int)
    p.add_argument("--follow", action="store_true")
    p.add_argument("--interval", type=float, default=5.0)
    p = add(tr, "metrics", cmd_train_metrics, "read ONE page of metrics (pass --cursor to continue)", "execution_id")
    p.add_argument("--cursor")
    p.add_argument("--limit", type=int)
    p.add_argument("--key", action="append", default=[])
    p.add_argument("--include-snapshots", action="store_true")
    add(tr, "metric-keys", cmd_train_metric_keys, "list metric keys", "execution_id")
    add(tr, "result", cmd_train_result, "algorithm-reported result", "execution_id")
    p = add(tr, "events", cmd_train_events, "run events, newest first", "execution_id")
    _paging(p)
    pk = tr.add_parser("package", help="algorithm packages: training image and hyperparameter schema", parents=[leaf_flags])
    pk = pk.add_subparsers(dest="package_action", metavar="<action>", required=True, parser_class=_Parser)
    p = add(pk, "list", cmd_package_list, "list stable and beta packages")
    p.add_argument("--kind")
    add(pk, "show", cmd_package_show, "show the stable package of a kind, with config_schema", "kind")

    ad = group("artifact", "training outputs: checkpoints (state) and sample weights (sampler)")
    p = add(ad, "list", cmd_artifact_list, "list artifacts")
    p.add_argument("--kind", choices=["state", "sampler"], help="state = checkpoint, sampler = sample weights")
    p.add_argument("--source", choices=["managed", "custom"])
    p.add_argument("--base-model")
    p.add_argument("--training", help="execution_id or service_session_id that produced it")
    p.add_argument("--keyword")
    _paging(p)
    p = add(ad, "show", cmd_artifact_show, "show one artifact", "artifact_id")
    p = add(ad, "filters", cmd_artifact_filters, "list server-computed filter values")
    p = add(ad, "rename", cmd_artifact_rename, "rename an artifact", "artifact_id", "name")
    add(ad, "delete", cmd_artifact_delete, "delete an artifact", "artifact_id")

    dp = group("deployment", "deployments of sampler artifacts")
    p = add(dp, "create", cmd_deployment_create, "deploy a sampler artifact")
    p.add_argument("--artifact-id", required=True)
    p.add_argument("--name")
    p.add_argument("--source")
    p = add(dp, "list", cmd_deployment_list, "list deployments")
    p.add_argument("--state")
    _paging(p)
    add(dp, "show", _deployment_action("get"), "show one deployment", "deployment_id")
    add(dp, "stop", _deployment_action("stop"), "stop (keeps the record)", "deployment_id")
    add(dp, "start", _deployment_action("start"), "start a stopped deployment", "deployment_id")
    add(dp, "delete", _deployment_action("delete"), "delete a stopped deployment", "deployment_id")
    p = add(dp, "infer", cmd_deployment_infer, "send one chat request to a ready deployment", "deployment_id")
    p.add_argument("--protocol", default="chat-completions", choices=["chat-completions", "messages"])
    p.add_argument("--body-file", required=True, help="JSON object with a messages array; - reads stdin")
    p.add_argument("--timeout", type=float, default=600.0)

    return root


# -- entry ---------------------------------------------------------------------
def run(argv: Sequence[str] | None = None, environ: dict[str, str] | None = None) -> int:
    environ = dict(os.environ) if environ is None else environ
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "no_client", False):
            return args.fn(args, None, environ)
        from .user import UserClient

        server, key = resolve_connection(args, environ)
        if not key:
            print("not logged in; run `mind-recursive auth login` or set MIND_RECURSIVE_API_KEY", file=sys.stderr)
            return EXIT_AUTH
        with UserClient(api_key=key, base_url=server) as uc:
            return args.fn(args, uc)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except ValueError as exc:  # SDK-side argument checks
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except AuthenticationError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_AUTH
    except TrainingConfigError as exc:  # config does not match the package schema
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except (MindRecursiveError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE if isinstance(exc, ConfigurationError) else EXIT_ERROR
    except KeyboardInterrupt:
        return 130


def main() -> None:
    sys.exit(run())


if __name__ == "__main__":
    main()
