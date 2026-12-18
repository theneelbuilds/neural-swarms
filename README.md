# neural-swarms

Any coding agent can read the `neural-swarm-god` skill and launch a swarm!

A minimal harness that gives birth to swarms of coding agents. Describe a problem, and the `neural-swarm-god` agent designs a team of agents for it; the harness runs them and records everything they do.

## What works so far

- **The `neural-swarm-god` skill** (`.agents/skills/neural-swarm-god/`): describe a problem, get a validated `swarm.yaml` with an agent per role, and launch it. Works with any coding agent that reads skills.
- **Any ACP agent can join a swarm.** The first one is [neural-code](https://github.com/theneelbuilds/NeuralCode), a minimal coding agent.
- **Launch returns an ID.** The harness runs every agent and logs every event to SQLite (`runs/<id>/events.db`).
- **Live web view**: one column per agent streaming its work, token counts, and the run's files as they're written.

## Try it

```bash
uv run swarm.py up                          # supervisor + web view at http://localhost:8642
uv run swarm.py launch control/swarm.yaml   # prints the run's ID and a link to follow it
uv run swarm.py watch <id>                  # or follow it in the terminal
```

`uv run validate.py control/swarm.yaml` checks a swarm file without launching it.
