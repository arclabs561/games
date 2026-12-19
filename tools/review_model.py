"""Tool-free image judgments through one shared Pydantic AI agent per batch run."""

import asyncio
import os
from collections.abc import Sequence
from contextlib import asynccontextmanager
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path

from pydantic_ai import Agent, BinaryContent, NativeOutput, StructuredDict, UsageLimits

DEFAULT = "openai-codex:gpt-6.3-astra"


def native(model: str) -> bool:
    return model.startswith(("openai-codex:", "openrouter:"))


def runtime() -> str:
    return f"pydantic-ai-slim/{version('pydantic-ai-slim')} openai/{version('openai')}"


@asynccontextmanager
async def session(model: str, schema: dict):
    """Keep provider connections open across independent, stateless requests."""
    os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
    os.environ.setdefault("PYDANTIC_AI_NO_VERSION_CHECK", "1")
    try:
        output = StructuredDict(deepcopy(schema), name="PageJudgment")
        agent = Agent(
            model, output_type=NativeOutput(output), retries=0, model_settings={"timeout": 180}
        )
    except Exception as exc:
        raise RuntimeError(
            f"Cannot initialize visual judge ({type(exc).__name__}). Check the chosen model and provider login."
        ) from None
    async with agent:
        yield agent


async def ask(agent: Agent, prompt: str, images: Sequence[str | Path], stats: dict):
    content = [BinaryContent(data=Path(p).read_bytes(), media_type="image/png") for p in images]
    try:
        async with asyncio.timeout(240):
            result = await agent.run([prompt, *content], usage_limits=UsageLimits(request_limit=1))
    except Exception as exc:
        # Provider exceptions may contain request data or account details.
        raise RuntimeError(f"Visual judge failed ({type(exc).__name__})") from None
    usage = result.usage
    for name in ("input_tokens", "output_tokens", "requests"):
        stats[name] = stats.get(name, 0) + getattr(usage, name)
    stats["resolved_model"] = result.response.model_name
    return result.output


async def single(model, prompt, images, schema, stats):
    async with session(model, schema) as agent:
        return await ask(agent, prompt, images, stats)
