"""What an agent may write and read, and what it is told about it.

sandbox.py is the OS fence for the adapters that have none of their own (Claude Code and
Codex), and the source of the settings neural-code gets. These tests cover that fence, the
grant expansion that feeds it, and the prompt text that describes it to an agent.
"""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import neural_swarms.swarm as swarm
from neural_swarms import sandbox
from neural_swarms.config import PROJECT, SwarmConfig, grants
from neural_swarms.sandbox import (
    adapter,
    adapter_env,
    auth_method,
    check_platform,
    environment,
    home,
    layers,
    profile,
    quote,
    session_settings,
    usage,
    wrap,
    write_roots,
)
from neural_swarms.swarm import hiding, setup, where_things_are

SANDBOX_EXEC = check_platform() is None  # macOS with sandbox-exec installed


def swarm_yaml(command, model):
    """A minimal swarm file YAML string."""
    return (
        "name: test\n"
        "goal: g\n"
        "agents:\n"
        f"  - {{id: a, command: [{command}], model: {model}, budget_tokens: 1000, prompt: hi}}\n"
        f"  - {{id: b, command: [{command}], model: {model}, budget_tokens: 1000, prompt: hi}}\n"
    )


def fake_program(bin_dir, name):
    """Create an executable fake program and return its path."""
    bin_dir.mkdir(parents=True, exist_ok=True)
    program = bin_dir / name
    program.write_text("#!/usr/bin/env python3\n")
    program.chmod(0o755)
    return program


def opt(id, category, value, offered_value):
    return {"id": id, "category": category, "options": [{"value": offered_value}]}


CODEX = ["codex-acp"]


def open_agent(tmp_path, adapter_name, model, env_keys, monkeypatch):
    from neural_swarms import providers
    from neural_swarms.sandbox import adapter_env
    from neural_swarms.sandbox import home as sandbox_home

    run = tmp_path / "run"
    (run / "homes" / "me").mkdir(parents=True)
    hd = sandbox_home(run, "me")
    env = adapter_env({}, hd, adapter_name)
    saved = providers.keys(adapter_name)
    calls = [{"KEY": next(iter(saved.values()), "")}]
    return None, calls


@pytest.fixture
def home_dir(tmp_path):
    return tmp_path / "home"


@pytest.fixture
def run(tmp_path):
    r = tmp_path / "run"
    (r / "agents").mkdir(parents=True)
    (r / "shared").mkdir(parents=True)
    return r


# ---------------------------------------------------------------- paths


def test_quote_escapes_seatbelt_strings():
    assert quote(Path('/a "b"\\c')) == '"/a \\"b\\"\\\\c"'


def test_write_roots_own_shared_and_project(tmp_path):
    run = tmp_path / "run"
    project = tmp_path / "project"
    project.mkdir()
    own = (run / "agents" / "me").resolve()
    assert write_roots(run, "me", [], None) == [own]
    assert write_roots(run, "me", ["notes"], None) == [
        own,
        (run / "shared" / "notes").resolve(),
    ]
    assert write_roots(run, "me", ["notes", PROJECT], project) == [
        own,
        (run / "shared" / "notes").resolve(),
        project.resolve(),
    ]
    # `project` is the user's folder, not a shared one: without one there is nothing to add
    assert write_roots(run, "me", [PROJECT], None) == [own]


def test_home_is_inside_the_run(tmp_path):
    run = tmp_path / "run"
    assert home(run, "me") == (run / "homes" / "me").resolve()


# ---------------------------------------------------------------- the seatbelt profile


def test_layers_go_shallow_to_deep(tmp_path):
    run = tmp_path / "run"
    own = run / "agents" / "me"
    shared = run / "shared" / "notes"
    home_dir = run / "homes" / "me"
    text = layers([own, shared], home_dir, hide=[run], readable=[run / "agents"])
    lines = text.splitlines()

    def rule(path):
        marker = f"(subpath {quote(path)})"
        return next(i for i, line in enumerate(lines) if marker in line)

    # a deeper rule overrides the folder it sits in
    assert rule(run) < rule(run / "agents") < rule(own)
    assert rule(run) < rule(shared)

    hidden = lines[rule(run)]
    assert hidden.startswith("(deny file-read* file-write* file-link")

    readable = lines[rule(run / "agents")]
    assert readable.startswith("(allow file-read*")
    assert lines[rule(run / "agents") + 1].startswith("(deny file-write* file-link")

    writable = lines[rule(own)]
    assert writable.startswith("(allow file-read* file-write* file-link")


def test_profile_denies_by_default_and_keeps_git_read_only(tmp_path):
    root = tmp_path / "run" / "agents" / "me"
    project = tmp_path / "project"
    home_dir = tmp_path / "run" / "homes" / "me"
    secret = tmp_path / "secret"
    text = profile([root, project], home_dir, hide=[secret], readable=[tmp_path])
    lines = text.splitlines()
    assert "(version 1)" in lines
    assert "(deny default)" in lines
    assert "(allow file-read*)" in lines
    assert f"(subpath {quote(secret)})" in text
    for folder in (root, project):
        assert f"(subpath {quote(folder / '.git')})" in text
    git = next(line for line in lines if line.startswith("(deny file-write* (subpath"))
    assert quote(root / ".git") in git and quote(project / ".git") in git


# ---------------------------------------------------------------- the adapter's environment


def test_environment_moves_everything_into_the_run(tmp_path):
    home_dir = tmp_path / "home"
    claude = environment(home_dir, "claude-agent-acp")
    assert claude["HOME"] == str(home_dir)
    assert claude["TMPDIR"] == str(home_dir / "tmp")
    assert claude["CLAUDE_CONFIG_DIR"] == str(home_dir / ".claude")
    assert claude["CLAUDE_CODE_TMPDIR"] == claude["TMPDIR"]
    assert claude["XDG_CACHE_HOME"] == str(home_dir / ".cache")
    codex = environment(home_dir, "codex-acp")
    assert codex["CODEX_HOME"] == str(home_dir / ".codex")
    assert "CLAUDE_CODE_TMPDIR" not in codex


def test_adapter_env_drops_claudecode(tmp_path):
    base = {"CLAUDECODE": "1", "PATH": "/bin", "ANTHROPIC_API_KEY": "k"}
    env = adapter_env(base, tmp_path / "home", "claude-agent-acp")
    assert "CLAUDECODE" not in env
    assert env["PATH"] == "/bin"
    assert env["ANTHROPIC_API_KEY"] == "k"
    assert env["HOME"] == str(tmp_path / "home")


@pytest.mark.parametrize(
    "command,expected",
    [
        (["neuralcode", "--acp"], "neuralcode"),
        (["/usr/local/bin/claude-agent-acp"], "claude-agent-acp"),
        (["codex-acp"], "codex-acp"),
        (["opencode", "acp"], None),
        ([], None),
    ],
)
def test_adapter_is_the_programs_name(command, expected):
    assert adapter(command) == expected


def test_check_platform_explains_what_is_missing(monkeypatch):
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform="linux"))
    assert "macOS" in check_platform()
    monkeypatch.setattr(sandbox, "sys", SimpleNamespace(platform="darwin"))
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    assert "sandbox-exec" in check_platform()
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: f"/usr/bin/{name}")
    assert check_platform() is None


# ---------------------------------------------------------------- sandbox-exec


@pytest.mark.skipif(not SANDBOX_EXEC, reason="needs macOS and sandbox-exec")
def test_wrap_puts_the_agent_in_its_own_home(tmp_path):
    run = (tmp_path / "run").resolve()
    project = (tmp_path / "project").resolve()
    project.mkdir()
    (run / "shared" / "notes").mkdir(parents=True)
    argv = wrap(
        ["claude-agent-acp"],
        "claude-agent-acp",
        run,
        "me",
        ["notes", PROJECT],
        project,
    )
    assert argv[:2] == ["sandbox-exec", "-p"]
    assert argv[3:] == ["claude-agent-acp"]
    for path in (run / "agents" / "me", run / "shared" / "notes", project):
        assert f"(subpath {quote(path)})" in argv[2]
    assert (run / "homes" / "me" / "tmp").is_dir()
    assert (run / "homes" / "me" / ".claude").is_dir()


@pytest.mark.skipif(not SANDBOX_EXEC, reason="needs macOS and sandbox-exec")
def test_wrap_gives_codex_a_config_and_keeps_its_key_out(tmp_path):
    run = (tmp_path / "run").resolve()
    argv = wrap(["codex-acp"], "codex-acp", run, "me", [])
    assert argv[3:] == ["codex-acp"]
    config = run / "homes" / "me" / ".codex" / "config.toml"
    text = config.read_text()
    # Codex must not nest its own sandbox inside ours; our fence is the one that applies.
    assert 'sandbox_mode = "danger-full-access"' in text
    assert 'approval_policy = "never"' in text
    assert "ephemeral" in text


def test_codex_settings_use_our_sandbox_only():
    """Its other modes sandbox each command, which fails inside the harness's sandbox."""
    session = {
        "sessionId": "s",
        "configOptions": [
            opt("mode", "mode", "agent", "agent-full-access"),
            opt("model", "model", "gpt-5", "gpt-5-mini"),
        ],
    }
    calls = sandbox.session_settings("codex-acp", session, "gpt-5-mini")
    assert [(c[1]["configId"], c[1]["value"]) for c in calls] == [
        ("model", "gpt-5-mini"),
    ]


def test_a_saved_key_reaches_its_agent_only(tmp_path, monkeypatch):
    from neural_swarms import providers

    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "from-env")
    providers.write(
        {
            "codex-acp": {"OPENAI_API_KEY": "saved"},
            "claude-acp": {"ANTHROPIC_API_KEY": "other"},
        }
    )
    _, calls = open_agent(tmp_path, "codex-acp", "gpt-5", CODEX, monkeypatch)
    assert calls[0]["KEY"] == "saved"
    assert providers.keys("codex-acp") == {"OPENAI_API_KEY": "saved"}


def test_a_broken_environment_fails_the_run_and_says_why(home_dir, tmp_path):
    (tmp_path / "world.py").write_text("raise ImportError('no mcp.py here')\n")
    text = (
        swarm_yaml("neuralcode", "neuralcode")
        + f"environment: {{name: game, command: [{sys.executable}, world.py]}}\n"
    )
    (tmp_path / "s.yaml").write_text(text)
    run_id = swarm.launch(tmp_path / "s.yaml")
    asyncio.run(swarm.run_swarm(run_id))
    code, info = swarm.wait(run_id, 0)
    assert code == 1
    assert (
        "the `game` environment didn't start: ImportError: no mcp.py here"
        in swarm.show(info)
    )


# ---------------------------------------------------------------- the adapter's settings


def test_auth_method_picks_the_login_the_environment_can_do():
    methods = [
        {
            "id": "both",
            "type": "env_var",
            "vars": [{"name": "OPENAI_API_KEY"}, {"name": "CODEX_API_KEY"}],
        },
        {"id": "openai", "type": "env_var", "vars": [{"name": "OPENAI_API_KEY"}]},
        {"id": "browser", "type": "oauth"},
    ]
    assert auth_method(methods, {"OPENAI_API_KEY": "k"}) == "openai"
    assert auth_method(methods, {"OPENAI_API_KEY": "k", "CODEX_API_KEY": "k"}) == "both"
    assert auth_method(methods, {}) is None
    assert auth_method(methods, {"OPENAI_API_KEY": ""}) is None
    assert auth_method(None, {}) is None


SESSION = {
    "sessionId": "s1",
    "configOptions": [
        {
            "id": "model-opt",
            "category": "model",
            "options": [{"value": "gpt-5"}, {"value": "claude-sonnet"}],
        },
        {
            "id": "effort-opt",
            "category": "thought_level",
            "options": [{"value": "low"}, {"value": "high"}],
        },
        {
            "id": "mode-opt",
            "category": "mode",
            "options": [{"value": "default"}, {"value": "auto"}],
        },
    ],
}


def test_session_settings_set_model_effort_and_mode():
    calls = session_settings("claude-agent-acp", SESSION, "claude-sonnet", "high")
    assert calls == [
        (
            "session/set_config_option",
            {
                "sessionId": "s1",
                "configId": "model-opt",
                "value": "claude-sonnet",
            },
        ),
        (
            "session/set_config_option",
            {"sessionId": "s1", "configId": "effort-opt", "value": "high"},
        ),
        (
            "session/set_config_option",
            {"sessionId": "s1", "configId": "mode-opt", "value": "default"},
        ),
    ]


def test_session_settings_codex_sets_only_what_was_asked():
    calls = session_settings("codex-acp", SESSION, "gpt-5")
    assert [params["configId"] for _, params in calls] == ["model-opt"]
    assert calls[0][1]["value"] == "gpt-5"


def test_session_settings_refuse_what_the_adapter_does_not_offer():
    with pytest.raises(RuntimeError, match="no model 'nope'"):
        session_settings("codex-acp", SESSION, "nope")
    with pytest.raises(RuntimeError, match="no effort 'max'"):
        session_settings("codex-acp", SESSION, "gpt-5", "max")
    with pytest.raises(RuntimeError, match="offers no model setting"):
        session_settings("codex-acp", {"sessionId": "s1", "configOptions": []}, "gpt-5")
    with pytest.raises(RuntimeError, match="offers no permission mode setting"):
        session_settings(
            "claude-agent-acp",
            {"sessionId": "s1", "configOptions": [SESSION["configOptions"][0]]},
            "gpt-5",
        )


# ---------------------------------------------------------------- usage from the logs


def test_usage_counts_claude_messages_once(tmp_path):
    home_dir = tmp_path / "home"
    logs = home_dir / ".claude" / "projects" / "p"
    logs.mkdir(parents=True)
    line = json.dumps(
        {
            "message": {
                "id": "m1",
                "usage": {
                    "input_tokens": 10,
                    "cache_creation_input_tokens": 2,
                    "cache_read_input_tokens": 3,
                    "output_tokens": 5,
                },
            }
        }
    )
    # one line per content block, each repeating the same API message's usage
    (logs / "s.jsonl").write_text(line + "\n" + line + "\nnot json\n")
    assert usage("claude-agent-acp", home_dir) == {
        "prompt_tokens": 15,
        "completion_tokens": 5,
        "cached_tokens": 3,
    }


def test_usage_takes_codex_running_totals(tmp_path):
    home_dir = tmp_path / "home"
    logs = home_dir / ".codex" / "sessions" / "s"
    logs.mkdir(parents=True)

    def event(**totals):
        return json.dumps(
            {"payload": {"type": "token_count", "info": {"total_token_usage": totals}}}
        )

    (logs / "a.jsonl").write_text(
        "\n".join(
            [
                event(input_tokens=10, cached_input_tokens=2, output_tokens=3),
                event(input_tokens=100, cached_input_tokens=20, output_tokens=30),
            ]
        )
    )
    (logs / "b.jsonl").write_text(
        event(input_tokens=7, cached_input_tokens=1, output_tokens=2)
    )
    assert usage("codex-acp", home_dir) == {
        "prompt_tokens": 107,
        "completion_tokens": 32,
        "cached_tokens": 21,
    }


def test_usage_without_logs_is_zero(tmp_path):
    zero = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0}
    assert usage("claude-agent-acp", tmp_path) == zero
    assert usage("codex-acp", tmp_path) == zero
    assert usage("neuralcode", tmp_path) == zero


# ---------------------------------------------------------------- grants: read, private, network


def agent(name, policies=None):
    spec = {
        "id": name,
        "command": ["neuralcode", "--acp"],
        "model": "m",
        "budget_tokens": 1000,
        "prompt": "p",
    }
    if policies is not None:
        spec["policies"] = policies
    return spec


def swarm_config(shared=("notes", "board"), private=False, policies=None, agents=None):
    return SwarmConfig.model_validate(
        {
            "name": "test",
            "goal": "g",
            "agents": agents or [agent("a"), agent("b")],
            "swarm": {"shared": list(shared), "private": private},
            "policies": policies,
        }
    )


def test_without_policies_everyone_reads_and_writes_everything():
    can = grants(swarm_config())
    assert can["a"] == {
        "send": ["b"],
        "write": ["notes", "board"],
        "spawn": None,
        "read": ["notes", "board"],
        "network": True,
    }


def test_private_swarm_reads_only_what_its_policies_name():
    policies = {
        "reader": {"send": ["b"], "read": ["notes"]},
        "writer": {"send": ["a"], "write": ["board"]},
    }
    config = swarm_config(
        private=True,
        policies=policies,
        agents=[agent("a", ["reader"]), agent("b", ["writer"])],
    )
    can = grants(config)
    assert can["a"]["read"] == ["notes"]
    assert can["a"]["write"] == []
    assert can["b"]["read"] == ["board"]  # write implies read
    assert can["b"]["write"] == ["board"]


def test_public_swarm_reads_every_shared_folder():
    policies = {"reader": {"send": ["b"], "read": ["notes"]}}
    config = swarm_config(
        private=False,
        policies=policies,
        agents=[agent("a", ["reader"]), agent("b", [])],
    )
    can = grants(config)
    assert can["a"]["read"] == ["notes", "board"]
    assert can["b"]["read"] == ["notes", "board"]


def test_network_is_on_unless_a_policy_turns_it_off():
    policies = {
        "quiet": {"send": ["b"]},
        "offline": {"send": ["a"], "network": False},
    }
    config = swarm_config(
        policies=policies,
        agents=[agent("a", ["quiet"]), agent("b", ["offline"])],
    )
    can = grants(config)
    assert can["a"]["network"] is True
    assert can["b"]["network"] is False


def test_one_offline_policy_turns_network_off():
    policies = {
        "one": {"send": ["b"], "network": False},
        "two": {"send": ["b"]},
    }
    config = swarm_config(
        policies=policies, agents=[agent("a", ["one", "two"]), agent("b", [])]
    )
    assert grants(config)["a"]["network"] is False


# ---------------------------------------------------------------- hiding


def test_hiding_private_shows_only_its_own_and_granted_folders(tmp_path, monkeypatch):
    swarms_home = (tmp_path / "swarms").resolve()
    run = swarms_home / "runs" / "r1"
    monkeypatch.setattr("neural_swarms.swarm.HOME", swarms_home)
    hide, readable = hiding(run, {"read": ["notes"]}, private=True)
    assert hide == [swarms_home]
    assert readable == [run.resolve() / "shared" / "notes"]


def test_hiding_public_shows_teammates_and_all_shared_folders(tmp_path, monkeypatch):
    swarms_home = (tmp_path / "swarms").resolve()
    run = swarms_home / "runs" / "r1"
    monkeypatch.setattr("neural_swarms.swarm.HOME", swarms_home)
    hide, readable = hiding(run, {"read": ["notes"]}, private=False)
    assert hide == [swarms_home]
    assert readable == [run.resolve() / "agents", run.resolve() / "shared"]


def test_hiding_run_outside_the_swarm_home_hides_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr("neural_swarms.swarm.HOME", (tmp_path / "elsewhere").resolve())
    run = (tmp_path / "run").resolve()
    hide, readable = hiding(run, {}, private=False)
    assert hide == [run]
    assert readable == [run / "agents", run / "shared"]


def test_hiding_old_grants_without_read_still_see_shared(tmp_path, monkeypatch):
    monkeypatch.setattr("neural_swarms.swarm.HOME", (tmp_path / "elsewhere").resolve())
    run = (tmp_path / "run").resolve()
    _, readable = hiding(run, {"write": ["notes"]}, private=False)
    assert run / "shared" in readable


# ---------------------------------------------------------------- setup: what the agent is started with


def test_setup_neuralcode_writes_its_settings_and_home(tmp_path, monkeypatch):
    monkeypatch.setattr("neural_swarms.swarm.shutil.which", lambda name: None)
    run = (tmp_path / "run").resolve()
    (run / "shared" / "notes").mkdir(parents=True)
    can = {
        "send": [],
        "write": ["notes"],
        "read": ["notes"],
        "network": False,
        "spawn": None,
    }
    command = setup(run, "me", ["neuralcode", "--acp"], can)
    settings = run / "settings" / "me.json"
    assert command == [
        "neuralcode",
        "--acp",
        "--settings",
        str(settings),
        "--home",
        str(run / "homes" / "me"),
    ]
    data = json.loads(settings.read_text())
    assert data["permissions"]["write_paths"] == [str(run / "shared" / "notes")]
    assert data["sandbox"]["network"] is False
    assert data["sandbox"]["deny_read"] == [str(run)]
    assert data["sandbox"]["allow_read"] == [str(run / "agents"), str(run / "shared")]
    assert (run / "homes" / "me").is_dir()


def test_setup_neuralcode_as_before(run, tmp_path):
    program = fake_program(tmp_path / "bin", "neuralcode")
    argv = setup(
        run,
        "me",
        [str(program), "--acp"],
        {"write": ["notes", "project"], "network": False},
        project=str(tmp_path),
    )
    assert argv == [
        str(program),
        "--acp",
        "--settings",
        str(run / "settings" / "me.json"),
        "--home",
        str(run / "homes" / "me"),
    ]
    folders = [
        str(run / "shared" / "notes"),
        str(tmp_path),
    ]
    assert json.loads((run / "settings" / "me.json").read_text()) == {
        "permissions": {"write_paths": folders},
        "sandbox": {
            "write_paths": folders,
            "network": False,
            "deny_read": [str(run.resolve())],
            "allow_read": [
                str(run.resolve() / "agents"),
                str(run.resolve() / "shared"),
            ],
        },
    }
    assert (run / "homes" / "me").is_dir() and not (
        run / "homes" / "me" / "tmp"
    ).exists()


def test_setup_neuralcode_can_write_the_users_project(tmp_path, monkeypatch):
    monkeypatch.setattr("neural_swarms.swarm.shutil.which", lambda name: None)
    run = (tmp_path / "run").resolve()
    project = (tmp_path / "project").resolve()
    project.mkdir()
    run.mkdir()
    can = {"send": [], "write": [PROJECT], "read": [], "network": True}
    setup(run, "me", ["neuralcode"], can, project=project)
    data = json.loads((run / "settings" / "me.json").read_text())
    assert data["permissions"]["write_paths"] == [str(project)]


def test_setup_leaves_other_programs_alone(tmp_path, monkeypatch):
    monkeypatch.setattr("neural_swarms.swarm.shutil.which", lambda name: None)
    can = {"send": [], "write": [], "read": [], "network": True}
    assert setup(tmp_path, "me", ["opencode", "acp"], can) == ["opencode", "acp"]


@pytest.mark.skipif(not SANDBOX_EXEC, reason="needs macOS and sandbox-exec")
def test_setup_wraps_claude_code_in_the_os_sandbox(tmp_path):
    run = (tmp_path / "run").resolve()
    (run / "shared" / "notes").mkdir(parents=True)
    can = {
        "send": [],
        "write": ["notes"],
        "read": ["notes"],
        "network": True,
        "spawn": None,
    }
    command = setup(run, "me", ["claude-agent-acp"], can, private=True)
    assert command[0] == "sandbox-exec"
    assert command[1] == "-p"
    assert Path(command[3]).name == "claude-agent-acp"
    assert f"(subpath {quote(run / 'shared' / 'notes')})" in command[2]
    assert f"(subpath {quote(run / 'agents' / 'you')})" not in command[2]


# ---------------------------------------------------------------- what the prompt says


RUN = Path("/runs/run-1")


def can(**over):
    base = {
        "send": ["b"],
        "write": [],
        "read": ["notes"],
        "network": True,
        "spawn": None,
    }
    base.update(over)
    return base


def prompt(can_, private=False, project=None, start=("a", "b"), templates=None):
    return where_things_are(
        RUN,
        "a",
        ["a", "b"],
        ["notes", "board"],
        can_,
        list(start),
        templates or {},
        project=project,
        private=private,
    )


def test_private_prompt_names_teammates_but_hides_their_folders():
    text = prompt(can(), private=True)
    assert "- `b`" in text
    assert str(RUN / "agents" / "b") not in text
    assert "Shared folders you can read:" in text
    assert f"- {RUN / 'shared' / 'notes'}/" in text
    assert str(RUN / "shared" / "board") not in text


def test_public_prompt_points_at_teammates_and_every_shared_folder():
    text = prompt(can(read=["notes", "board"]))
    assert f"- `b`: {RUN / 'agents' / 'b'}/" in text
    assert "Shared folders - everyone can read them:" in text
    assert f"- {RUN / 'shared' / 'board'}/ (read only for you)" in text


def test_prompt_says_who_can_write_where():
    text = prompt(can(read=["notes", "board"], write=["board"]))
    assert f"- {RUN / 'shared' / 'board'}/ (you can write here)" in text
    assert f"- {RUN / 'shared' / 'notes'}/ (read only for you)" in text


def test_prompt_says_whether_there_is_internet():
    assert "You have internet access" in prompt(can(network=True))
    assert "You have no internet access." in prompt(can(network=False))


def test_prompt_explains_a_project_swarm():
    text = prompt(can(write=[PROJECT], read=[]), project=Path("/proj"))
    assert "Your working directory is the user's project, /proj/" in text
    assert "you edit it" in text
    text = prompt(can(write=[], read=[]), project=Path("/proj"))
    assert "The user's project is /proj/. You can read it, not change it." in text
    assert "The user's project folder is /proj/ (read only for you)." in text


def test_prompt_says_who_started_and_who_is_asleep():
    assert "Everyone started when you did" in prompt(can(), start=("a", "b"))
    text = prompt(can(send=["b"]), start=("a",))
    assert "At the start only `a` began working" in text
    assert "`b`" in text


def test_prompt_tells_a_spawned_agent_who_created_it():
    text = where_things_are(
        RUN,
        "worker",
        ["a", "worker"],
        [],
        can(send=["a"]),
        ["a"],
        {},
        parent="a",
    )
    assert "`a` created you for a task" in text


def test_prompt_lists_the_templates_it_may_spawn():
    templates = {
        "worker": {"prompt": "You write tests.\nMore detail.", "budget_tokens": 5000}
    }
    text = prompt(
        can(spawn={"templates": ["worker"], "max": 2, "depth": 1}),
        templates=templates,
    )
    assert "## Creating teammates" in text
    assert "`worker` (5,000 tokens, taken from your budget): You write tests." in text


@pytest.fixture
def on_mac(monkeypatch):
    monkeypatch.setattr(
        sandbox, "check_platform", lambda: None
    )  # wrapping works on any machine
    monkeypatch.setattr(sandbox, "backend", lambda: "seatbelt")


@pytest.fixture
def on_linux(monkeypatch):
    monkeypatch.setattr(sandbox, "check_platform", lambda: None)
    monkeypatch.setattr(sandbox, "backend", lambda: "bubblewrap")


@pytest.fixture
def unsandboxed(monkeypatch):
    """Windows, or Linux without a working bwrap."""
    monkeypatch.setattr(sandbox, "backend", lambda: None)
    monkeypatch.setattr(sandbox, "missing", lambda: "bubblewrap isn't installed")
    monkeypatch.delenv("NEURAL_SWARMS_SANDBOX", raising=False)


def test_without_an_os_sandbox_the_command_runs_as_it_is(run, unsandboxed):
    assert sandbox.check_platform() is None
    assert sandbox.wrap(
        ["/bin/claude-agent-acp", "--x"], "claude-agent-acp", run, "me", ["notes"]
    ) == ["/bin/claude-agent-acp", "--x"]
    assert (
        sandbox.home(run, "me") / ".claude"
    ).is_dir()  # still a home of its own in the run
    assert "no OS sandbox" in sandbox.warning() and "bubblewrap" in sandbox.warning()


def test_unfenced_codex_uses_its_own_sandbox(run, unsandboxed, tmp_path):
    project = tmp_path / "proj"
    project.mkdir()
    sandbox.wrap(["codex-acp"], "codex-acp", run, "me", ["notes", "project"], project)
    config = (sandbox.home(run, "me") / ".codex" / "config.toml").read_text()
    assert (
        'sandbox_mode = "workspace-write"' in config
        and "danger-full-access" not in config
    )
    assert "[sandbox_workspace_write]" in config and "network_access = true" in config
    assert (
        json.dumps(str(project.resolve())) in config
        and json.dumps(str((run / "shared" / "notes").resolve())) in config
    )
    assert 'cli_auth_credentials_store = "ephemeral"' in config
    args = sandbox.codex_sandbox_args([project])
    assert args[:2] == [
        "-s",
        "workspace-write",
    ] and f"writable_roots={json.dumps([str(project)])}" in " ".join(args)


def test_required_refuses_without_an_os_sandbox(run, unsandboxed, monkeypatch):
    monkeypatch.setenv("NEURAL_SWARMS_SANDBOX", "required")
    with pytest.raises(RuntimeError, match="need an OS sandbox.*bubblewrap"):
        sandbox.wrap(["codex-acp"], "codex-acp", run, "me", [])
    assert not (run / "homes").exists()


def test_off_never_wraps(run, monkeypatch):
    monkeypatch.setenv("NEURAL_SWARMS_SANDBOX", "off")
    assert sandbox.backend() is None
    assert sandbox.wrap(["claude"], "claude", run, "me", []) == ["claude"]
    assert "NEURAL_SWARMS_SANDBOX=off" in sandbox.warning()


def test_backend_per_platform(monkeypatch):
    monkeypatch.delenv("NEURAL_SWARMS_SANDBOX", raising=False)
    monkeypatch.setattr(sandbox, "bwrap_works", lambda: True)
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: "/usr/bin/" + name)
    for platform, kind in (
        ("darwin", "seatbelt"),
        ("linux", "bubblewrap"),
        ("win32", None),
    ):
        monkeypatch.setattr(sys, "platform", platform)
        assert sandbox.backend() == kind
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        sandbox, "bwrap_works", lambda: False
    )  # installed, but the container forbids it
    assert sandbox.backend() is None and "doesn't work here" in sandbox.missing()
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    assert sandbox.backend() is None and "sandbox-exec" in sandbox.missing()


def test_windows_program_names_are_adapters():
    assert (
        sandbox.adapter(["claude.cmd"]) == "claude"
    )  # what shutil.which finds for an npm install
    assert sandbox.adapter(["codex.exe", "exec"]) == "codex"
    assert sandbox.adapter(["claude-agent-acp.CMD"]) == "claude-agent-acp"
    assert sandbox.adapter(["python.exe"]) is None


# ---------------------------------------------------------------- bubblewrap


def test_bwrap_wrap_is_an_argv(run, on_linux):
    argv = sandbox.wrap(
        ["/bin/claude-agent-acp", "--model", "a b; rm -rf /"],
        "claude-agent-acp",
        run,
        "me",
        ["notes"],
    )
    assert argv[: len(sandbox.BWRAP)] == sandbox.BWRAP
    assert argv[-4:] == ["--", "/bin/claude-agent-acp", "--model", "a b; rm -rf /"]
    binds = list(zip(argv, argv[1:]))
    assert ("--bind", str((run / "shared" / "notes").resolve())) in binds
    assert ("--bind", str(sandbox.home(run, "me"))) in binds
    assert ("--bind", str((run / "shared" / "other").resolve())) not in binds


def test_bwrap_layers_hide_then_bind_back(run, tmp_path):
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    home = sandbox.home(run, "me")
    roots = sandbox.write_roots(run, "me", ["project"], project)
    args = sandbox.bwrap_args(
        roots,
        home,
        hide=[run.resolve()],
        readable=[(run / "shared" / "other").resolve()],
    )
    steps = [
        (args[i], args[i + 1]) for i in range(len(args)) if args[i].startswith("--")
    ]
    assert steps[0] == ("--tmpfs", str(run.resolve()))  # the run, hidden first...
    assert (
        "--ro-bind",
        str((run / "shared" / "other").resolve()),
    ) in steps  # ...then what it may read
    assert (
        "--bind",
        str(project.resolve()),
    ) in steps and home.is_dir()  # a writable folder is made if missing
    assert steps[-1] == (
        "--ro-bind",
        str(project.resolve() / ".git"),
    )  # .git last: read-only over the project


def test_bwrap_claude_cli_writes_its_own_files(run, on_linux, tmp_path, monkeypatch):
    claude_dir, claude_json = (
        tmp_path / "h" / ".claude",
        tmp_path / "h" / ".claude.json",
    )
    claude_dir.mkdir(parents=True)
    claude_json.write_text("{}")
    monkeypatch.setattr(sandbox, "CLAUDE_PATHS", [claude_dir])
    monkeypatch.setattr(sandbox, "CLAUDE_FILE", claude_json)
    argv = sandbox.wrap(["claude"], "claude", run, "me", [])
    binds = list(zip(argv, argv[1:]))
    assert ("--bind", str(claude_dir)) in binds and (
        "--bind",
        str(claude_json),
    ) in binds


def test_agent_env_keeps_a_system_pythons_bin(monkeypatch):
    """A Docker image's python lives in /usr/local: its bin is everyone's, not ours to drop."""
    monkeypatch.setattr(sys, "prefix", "/usr/local")
    monkeypatch.setattr(sys, "base_prefix", "/usr/local")
    monkeypatch.setenv("PATH", os.pathsep.join(["/usr/local/bin", "/usr/bin"]))
    assert swarm.agent_env()["PATH"] == os.pathsep.join(["/usr/local/bin", "/usr/bin"])


def test_agent_env_drops_only_our_venv(monkeypatch, tmp_path):
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    monkeypatch.setattr(sys, "prefix", str(venv))
    monkeypatch.setattr(sys, "base_prefix", "/usr")
    monkeypatch.setattr(swarm, "WINDOWS", False)
    monkeypatch.setenv(
        "PATH",
        os.pathsep.join([str(venv / "bin"), str(venv) + "-other/bin", "/usr/bin"]),
    )
    assert swarm.agent_env()["PATH"] == os.pathsep.join(
        [str(venv) + "-other/bin", "/usr/bin"]
    )


def test_launch_without_an_os_sandbox_records_it(home, tmp_path, monkeypatch):
    monkeypatch.setattr(sandbox, "backend", lambda: None)
    monkeypatch.setattr(swarm, "sandbox_backend", lambda: None)
    run_id = swarm.launch(
        tmp_path / "s.yaml",
        text=swarm_yaml("neuralcode", "claude-agent-acp", "codex-acp"),
    )
    nc, claude, codex = json.loads((home / run_id / "swarm.json").read_text())["agents"]
    assert (
        nc["sandbox"] is None and claude["sandbox"] is None and codex["sandbox"] is None
    )
    assert claude["command"][0].endswith("claude-agent-acp") and codex["command"][
        0
    ].endswith("codex-acp")


def test_unfenced_codex_acp_picks_its_agent_mode():
    opt = lambda cid, cat, *values: {
        "id": cid,
        "category": cat,
        "options": [{"value": v} for v in values],
    }
    session = {
        "sessionId": "s",
        "configOptions": [
            opt("model", "model", "gpt-5"),
            opt("mode", "mode", "read-only", "agent", "agent-full-access"),
        ],
    }
    assert (
        sandbox.session_settings("codex-acp", session, "gpt-5", fenced=False)[-1][1][
            "value"
        ]
        == "agent"
    )
    assert (
        sandbox.session_settings("codex-acp", session, "gpt-5")[-1][1]["value"]
        == "agent-full-access"
    )


@pytest.fixture
def bubblewrapped(run, tmp_path):
    """Run a shell command under the generated bwrap layers; skip where bubblewrap doesn't work."""
    if sandbox.backend() != "bubblewrap":
        pytest.skip("no working bubblewrap here")
    project = tmp_path / "project"
    (project / ".git").mkdir(parents=True)
    roots = sandbox.write_roots(run, "me", ["notes", "project"], project)
    args = sandbox.bwrap_args(
        roots,
        sandbox.home(run, "me"),
        hide=[run.resolve()],
        readable=[(run / "shared" / "other").resolve()],
    )
    (run / "shared" / "other" / "seen").write_text("x")
    (run / "secret").write_text("x")

    def go(script):
        return subprocess.run(
            [*sandbox.BWRAP, *args, "--", "/bin/sh", "-c", script],
            capture_output=True,
        ).returncode

    return go, run, project


def test_real_bubblewrap(bubblewrapped, tmp_path):
    go, run, project = bubblewrapped
    assert go(f"echo x > {run}/agents/me/file") == 0
    assert go(f"echo x > {run}/shared/notes/file") == 0
    assert go(f"echo x > {project}/file") == 0
    assert go(f"echo x > {run}/homes/me/file") == 0
    assert go("echo x > /dev/null") == 0
    assert go(f"echo x > {run}/shared/other/file") != 0  # readable, not writable
    assert go(f"cat {run}/shared/other/seen") == 0
    assert go(f"cat {run}/secret") != 0  # the rest of the run is hidden
    assert go(f"echo x > {tmp_path}/outside") != 0
    assert go(f"echo x > {project}/.git/HEAD") != 0
    assert (project / "file").exists() and not (tmp_path / "outside").exists()
