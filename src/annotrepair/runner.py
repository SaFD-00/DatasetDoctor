"""Policy-neutral orchestration with Runner-owned state, pixels and accounting."""
from __future__ import annotations

import platform
import signal
import threading
from datetime import datetime, timezone
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path

import PIL

from .common import canonical_json, digest, write_json
from .environment import EpisodeEnvironment
from .schemas import tool_schemas


class EpisodeDeadline(TimeoutError):
    pass


@contextmanager
def _deadline_alarm(seconds: float):
    """Interrupt Python-blocking work on POSIX main threads.

    CUDA/C extensions may only deliver the signal once they return. The environment
    still forbids late state changes; hostile or indefinitely blocked clients require a
    process/container supervisor, not an in-process Python timeout.
    """
    usable = hasattr(signal, "setitimer") and threading.current_thread() is threading.main_thread()
    previous_handler = previous_timer = None
    if usable:
        previous_timer = signal.getitimer(signal.ITIMER_REAL)
        usable = previous_timer == (0.0, 0.0)
    if usable:
        previous_handler = signal.getsignal(signal.SIGALRM)
        def timeout(_signum, _frame):
            raise EpisodeDeadline("Episode wall-clock budget expired during policy inference")
        signal.signal(signal.SIGALRM, timeout)
        signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))
    try:
        yield
    finally:
        if usable:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)


def run_episode(public_input: dict, config: dict, asset_root: str | Path, output_dir: str | Path,
                agent, *, attestation_key: bytes | None = None) -> dict:
    """Execute one fresh episode. Load model weights before this function."""
    env = EpisodeEnvironment(public_input, config, asset_root, output_dir, attestation_key=attestation_key)
    # These are the same validated bytes used by the environment, even if the
    # dataset file changes after initialization.
    with (Path(output_dir) / "input_image").open("xb") as stream:
        stream.write(env._asset_bytes)
    write_json(Path(output_dir) / "session.json", {
        "format": "annotrepair-session-1", "started_at": datetime.now(timezone.utc).isoformat(),
        "public_input": deepcopy(public_input), "agent": getattr(agent, "name", type(agent).__name__),
        "config": deepcopy(config), "budget": deepcopy(config["budget"]), "image_artifact": "input_image",
        "image_sha256": env.image_sha256,
    })
    turns_written = 0
    last_result = None
    try:
        with _deadline_alarm(env.budget()["wall_time_remaining_s"]):
            agent.reset(deepcopy(public_input), tool_schemas())
        agent.set_deadline(env.deadline)
        while not env.closed:
            if env.elapsed() >= config["budget"]["max_wall_time_s"]:
                env.abort("timeout")
                break
            observation = env.observe()
            pixels = env.deliver(observation)
            # Never raise asynchronous timer exceptions inside a transaction or
            # append-only log write. Trusted tools perform their own deadline
            # checks immediately before state transitions.
            try:
                with _deadline_alarm(env.budget()["wall_time_remaining_s"]):
                    action = agent.act(deepcopy(last_result), pixels, observation=deepcopy(observation))
            finally:
                usages = agent.pop_model_usage()
                turns = getattr(agent, "_turns", [])
                new_turns = turns[turns_written:]
                if new_turns and len(new_turns) != len(usages):
                    raise ValueError("Model turns and model usage must correspond one to one")
                for index, usage in enumerate(usages):
                    env.record_model_usage(usage, observation_id=observation["observation_id"])
                    if new_turns:
                        with (Path(output_dir) / "model_turns.jsonl").open("a", encoding="utf-8") as stream:
                            stream.write(canonical_json({"seq": env.trace[-1]["seq"], "turn": new_turns[index]}) + "\n")
                turns_written = len(turns)
            if env.elapsed() >= config["budget"]["max_wall_time_s"]:
                env.abort("timeout", "Policy returned after its deadline; its action was not executed")
                break
            last_result = env.call(action)
    except (EpisodeDeadline, TimeoutError) as exc:
        env.abort("timeout", str(exc))
    except KeyboardInterrupt:
        env.abort("interrupted", "Execution interrupted by operator")
    except Exception as exc:
        env.abort("agent_error", f"{type(exc).__name__}: {exc}")
    if not env.closed:
        env.abort("agent_error", "Policy loop ended without a termination")
    exported = env.export()
    metadata = {**agent.metadata(), "runtime": {"python": platform.python_version(), "platform": platform.platform(),
                                                 "pillow": PIL.__version__},
                "config_fingerprint": digest(config), "episode_isolation": "fresh_state_and_policy_reset"}
    write_json(Path(output_dir) / "agent_metadata.json", metadata)
    exported.update(resources=deepcopy(env.trace[-1]["resources"]), agent_metadata=metadata)
    return exported

