"""The ``mind-recursive`` CLI, run in-process against the same fake relay as test_platform."""
from __future__ import annotations

import json
import stat

import httpx
import pytest

from mind_recursive import cli
from tests.test_platform import (  # noqa: F401  (fixtures)
    DATASET,
    EXECUTION,
    PACKAGES,
    fake,
    no_sleep,
    ok,
)

ORIGIN = "https://relay.test"


@pytest.fixture
def env(tmp_path):
    return {"MIND_RECURSIVE_CONFIG": str(tmp_path / "cfg" / "config.toml"),
            "MIND_RECURSIVE_API_KEY": "sk-test", "MIND_RECURSIVE_BASE_URL": ORIGIN}


def run(argv, env, capsys):
    code = cli.run(argv, env)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_json_output_carries_the_dataclass(fake, env, capsys):
    fake.route("GET", "/datasets/ds-1", ok(DATASET))
    code, out, _ = run(["--json", "dataset", "show", "ds-1"], env, capsys)
    assert code == 0 and json.loads(out)["dataset_version"] == "ds-1"


def test_list_table_and_total(fake, env, capsys):
    fake.route("GET", "/executions", ok({"list": [EXECUTION], "total": "1"}))
    code, out, _ = run(["train", "list"], env, capsys)
    assert code == 0 and "ex-1" in out and "Total: 1" in out


def test_not_logged_in_exits_3(env, capsys):
    env = {k: v for k, v in env.items() if k != "MIND_RECURSIVE_API_KEY"}
    code, _, err = run(["whoami"] if False else ["auth", "whoami"], env, capsys)
    assert code == 3 and "not logged in" in err


def test_usage_errors_exit_2(env, capsys):
    assert run(["train", "start", "--base-model", "m"], env, capsys)[0] == 2   # no --dataset
    with pytest.raises(SystemExit) as ei:
        cli.build_parser().parse_args(["train", "nope"])
    assert ei.value.code == 2


def test_auth_error_maps_to_3(fake, env, capsys):
    fake.route("GET", "/me", httpx.Response(401, json={"error": {"code": "credential_invalid", "message": "bad"}}))
    code, _, err = run(["auth", "whoami"], env, capsys)
    assert code == 3 and "credential_invalid" in err


@pytest.mark.parametrize("output_flags", [[], ["--json"]])
def test_whoami_only_displays_identity(fake, env, capsys, output_flags):
    identity = {"user_id": "42", "role": "user", "channel": "cli"}
    fake.route("GET", "/me", ok(identity))
    code, out, err = run([*output_flags, "auth", "whoami"], env, capsys)
    assert code == 0 and not err
    assert "42" in out and "user" in out and "cli" in out
    assert "admission" not in out
    if output_flags:
        assert json.loads(out) == identity


def test_login_saves_0600_and_logout_keeps_server(fake, env, capsys, tmp_path):
    fake.route("GET", "/me", ok({"user_id": "u1", "role": "user"}))
    code, out, _ = run(["auth", "login", "--api-key", "sk-new", "--server", ORIGIN], env, capsys)
    path = tmp_path / "cfg" / "config.toml"
    assert code == 0 and "u1" in out
    assert stat.S_IMODE(path.stat().st_mode) == 0o600 and stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    cfg = cli.load_config(path)
    assert cfg == {"server": ORIGIN, "api_key": "sk-new"}
    env.pop("MIND_RECURSIVE_API_KEY"); env.pop("MIND_RECURSIVE_BASE_URL")
    assert cli.resolve_connection(cli.build_parser().parse_args(["auth", "whoami"]), env) == (ORIGIN, "sk-new")
    assert run(["auth", "logout"], env, capsys)[0] == 0
    assert cli.load_config(path) == {"server": ORIGIN}


def test_flag_beats_env(env):
    args = cli.build_parser().parse_args(["--api-key", "sk-flag", "auth", "whoami"])
    assert cli.resolve_connection(args, env)[1] == "sk-flag"


def test_train_start_dry_run_validates_and_sends_nothing(fake, env, capsys):
    fake.route("GET", "/packages", ok(PACKAGES))
    code, out, _ = run(["train", "start", "--dataset", "ds-1", "--base-model", "m", "--dry-run",
                        "--set", "learning_rate=1e-4", "--set", "rank=32"], env, capsys)
    assert code == 0 and "config valid" in out and '"rank": 32' in out
    assert not fake.to("/training/runs")


def test_train_start_rejects_unknown_config_key(fake, env, capsys):
    fake.route("GET", "/packages", ok(PACKAGES))
    code, _, err = run(["train", "start", "--dataset", "ds-1", "--base-model", "m", "--set", "lora_rank=1"], env, capsys)
    assert code == 2 and "lora_rank" in err and not fake.to("/training/runs")


def test_train_start_submits_with_key(fake, env, capsys):
    fake.route("GET", "/packages", ok(PACKAGES))
    fake.route("POST", "/training/runs", ok(EXECUTION))
    code, _, _ = run(["train", "start", "--dataset", "ds-1", "--base-model", "m",
                      "--idempotency-key", "k1", "--set", "rank=8"], env, capsys)
    req = fake.to("/training/runs")[0]
    assert code == 0 and req.headers["Idempotency-Key"] == "k1"
    assert json.loads(req.content)["config"] == {"rank": 8}


@pytest.mark.parametrize("state,code", [("succeeded", 0), ("failed", 10), ("cancelled", 11)])
def test_train_wait_exit_codes(fake, env, capsys, state, code):
    fake.route("GET", "/executions/ex-1", ok({**EXECUTION, "state": state, "result_reason": "boom"}))
    assert run(["train", "wait", "ex-1"], env, capsys)[0] == code


def test_train_wait_timeout_exits_12(fake, env, capsys, monkeypatch):
    fake.route("GET", "/executions/ex-1", ok(EXECUTION))  # stays running
    monkeypatch.setattr(cli.time, "sleep", lambda _s: None)
    ticks = iter(range(0, 1000, 10))
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(ticks))
    assert run(["train", "wait", "ex-1", "--max-wait", "25"], env, capsys)[0] == 12


def test_metrics_reads_one_page(fake, env, capsys):
    fake.route("GET", "/executions/ex-1/metrics", ok({"points": [], "next_cursor": "c2", "caught_up": False}))
    code, out, _ = run(["train", "metrics", "ex-1", "--key", "loss", "--limit", "5"], env, capsys)
    assert code == 0 and "c2" in out and len(fake.to("/executions/ex-1/metrics")) == 1


def test_package_show_prints_schema(fake, env, capsys):
    fake.route("GET", "/packages", ok({"list": list(reversed(PACKAGES["list"]))}))
    code, out, _ = run(["train", "package", "show", "sft"], env, capsys)
    assert code == 0 and "config_schema:" in out and "learning_rate" in out


def test_package_show_without_stable_exits_with_error(fake, env, capsys):
    fake.route("GET", "/packages", ok({"list": [PACKAGES["list"][1]]}))
    code, _, err = run(["train", "package", "show", "sft"], env, capsys)
    assert code == 1 and "no stable sft package" in err


def test_artifact_list_passes_filters_and_displays_artifact(fake, env, capsys):
    fake.route("GET", "/artifacts", ok({"list": [{
        "artifact_id": "art-1", "kind": "sampler", "source": "managed",
        "name": "step-10", "base_model": "model", "training_name": "sft-v1",
    }], "total": "1"}))
    code, out, err = run([
        "artifact", "list", "--kind", "sampler", "--source", "managed",
        "--base-model", "model", "--training", "ex-1", "--keyword", "step",
        "--page", "2", "--page-size", "10",
    ], env, capsys)
    assert code == 0 and not err and "art-1" in out and "step-10" in out
    assert dict(fake.to("/artifacts")[0].url.params) == {
        "kind": "sampler", "source": "managed", "base_model": "model",
        "training_id": "ex-1", "keyword": "step", "page": "2", "page_size": "10",
    }


def test_train_start_from_state_artifact_sends_artifact_id(fake, env, capsys):
    fake.route("GET", "/packages", ok(PACKAGES))
    fake.route("POST", "/training/runs", ok({**EXECUTION, "base_artifact_id": "state-1"}))
    code, _, err = run([
        "train", "start", "--dataset", "ds-1", "--base-artifact", "state-1",
    ], env, capsys)
    assert code == 0 and not err
    body = json.loads(fake.to("/training/runs")[0].content)
    assert body["base_artifact_id"] == "state-1"
    assert "base_model" not in body and "base_version_id" not in body


def test_deployment_create_uses_sampler_artifact(fake, env, capsys):
    fake.route("POST", "/deployments", ok({
        "deployment_id": "dep-1", "artifact_id": "sampler-1", "state": "pending",
    }))
    code, out, err = run([
        "--json", "deployment", "create", "--artifact-id", "sampler-1", "--name", "my-model",
    ], env, capsys)
    assert code == 0 and not err
    assert json.loads(out)["artifact_id"] == "sampler-1"
    assert json.loads(fake.to("/deployments")[0].content) == {
        "artifact_id": "sampler-1", "display_name": "my-model",
    }


def test_deployment_infer_uses_public_model(fake, env, capsys, tmp_path):
    fake.route("GET", "/deployments/d1", ok({"deployment_id": "d1", "state": "ready", "public_model_id": "pm-1"}))
    seen = {}
    def chat(request):
        seen.update(json.loads(request.content)); return httpx.Response(200, json={"choices": []})
    fake.routes[("POST", "/v1/chat/completions")] = chat
    body = tmp_path / "b.json"
    body.write_text(json.dumps({"model": "ignored", "messages": [{"role": "user", "content": "hi"}]}))
    code, _, _ = run(["deployment", "infer", "d1", "--body-file", str(body)], env, capsys)
    assert code == 0 and seen["model"] == "pm-1"


def test_set_parsing():
    assert cli.parse_set(["a.b=1", "c=x", "d=[1,2]"]) == {"a": {"b": 1}, "c": "x", "d": [1, 2]}
    with pytest.raises(cli.UsageError):
        cli.parse_set(["novalue"])
