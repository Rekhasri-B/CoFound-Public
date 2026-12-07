import json
import logging
import time

import requests

from app.config import OLLAMA_URL, MODEL_NAME, LOG_PATH, NUM_CTX, OLLAMA_TIMEOUT

log = logging.getLogger("cofound.llm")

# Track token usage for experiments
usage = {
    "prompt": 0,
    "output": 0
}


class LLMError(Exception):
    """Base class for problems when calling the model."""


class LLMUnavailable(LLMError):
    """Ollama is not reachable, or it did not answer in time."""


class LLMEmptyResponse(LLMError):
    """The model returned no text at all."""


class LLMInvalidJSON(LLMError, ValueError):
    """The model never returned a valid JSON object (still a ValueError,
    so older code that catches ValueError keeps working)."""


def _prepare_system(system: str) -> str:
    """Qwen3 can spend its whole token budget on hidden 'thinking'.
    "think": False should stop that, but older Ollama versions ignore it,
    so we also add Qwen3's documented /no_think switch."""
    if "qwen3" in MODEL_NAME.lower() and "/no_think" not in system:
        return system + "\n\n/no_think"
    return system


def call_llm(
    system: str,
    user: str,
    temperature: float = 0.0,
    num_predict: int = 1200,
    schema: dict | None = None,
    seed: int = 42,
) -> str:
    """One model call. Returns the text, or raises an LLMError.

    num_predict: maximum tokens to generate (thinking tokens count too).
    schema: optional JSON schema for Ollama structured output. Leave it as
        None with Qwen3: some Ollama versions ignore the schema when
        thinking is switched off (see the review notes).
    """

    payload = {
        "model": MODEL_NAME,
        "think": False,
        "stream": False,
        "format": schema if schema else "json",
        "messages": [
            {"role": "system", "content": _prepare_system(system)},
            {"role": "user", "content": user}
        ],
        "options": {
            "temperature": temperature,
            "seed": seed,
            "num_predict": num_predict,
            "num_ctx": NUM_CTX
        }
    }

    start = time.time()

    try:
        response = requests.post(
            f"{OLLAMA_URL}/api/chat",
            json=payload,
            timeout=OLLAMA_TIMEOUT
        )
        response.raise_for_status()
    except requests.exceptions.ConnectionError as exc:
        raise LLMUnavailable(
            f"Cannot reach Ollama at {OLLAMA_URL}. "
            "Is it running? Start it with: ollama serve"
        ) from exc
    except requests.exceptions.Timeout as exc:
        raise LLMUnavailable(
            f"Ollama did not answer within {OLLAMA_TIMEOUT} seconds. "
            "Use a smaller model, a shorter prompt, a lower num_predict, "
            "or raise OLLAMA_TIMEOUT in .env."
        ) from exc
    except requests.exceptions.HTTPError as exc:
        # e.g. 404 "model not found" after changing MODEL_NAME without pulling it
        bad = getattr(exc, "response", None)
        try:
            detail = bad.json().get("error", "")
        except Exception:
            detail = (getattr(bad, "text", "") or "")[:200]
        raise LLMError(
            f"Ollama returned an error: {detail or exc}. "
            f"If the model is not installed, run: ollama pull {MODEL_NAME}"
        ) from exc

    data = response.json()
    message = data.get("message") or {}
    text = message.get("content") or ""
    thinking = message.get("thinking") or ""

    prompt_tokens = data.get("prompt_eval_count") or 0
    output_tokens = data.get("eval_count") or 0
    usage["prompt"] += prompt_tokens
    usage["output"] += output_tokens

    # done_reason == "length" means the token budget ran out.
    _log({
        "model": MODEL_NAME,
        "seconds": round(time.time() - start, 2),
        "done_reason": data.get("done_reason"),
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "thinking_chars": len(thinking),
        "num_predict": num_predict,
        "system": system,
        "user": user,
        "output": text
    })

    if not text.strip():
        raise LLMEmptyResponse(
            f"Empty response (done_reason={data.get('done_reason')}, "
            f"output_tokens={output_tokens}, thinking_chars={len(thinking)}). "
            "If thinking_chars is large, the token budget was spent on thinking."
        )

    return text


def call_llm_json(
    system: str,
    user: str,
    retries: int = 2,
    num_predict: int = 1200,
    schema: dict | None = None,
) -> dict:
    """Ask for a JSON object. Retries with a different seed and a little
    randomness, because repeating the same call at temperature 0 with the
    same seed just repeats the same failure."""

    last_error = ""

    for attempt in range(retries + 1):

        try:
            text = call_llm(
                system,
                user if attempt == 0 else user + "\n\nReturn ONLY a valid JSON object.",
                temperature=0.0 if attempt == 0 else 0.3,
                num_predict=num_predict,
                schema=schema,
                seed=42 + attempt,
            )
        except LLMEmptyResponse as exc:
            last_error = str(exc)
            log.warning("Attempt %d: %s", attempt + 1, last_error)
            continue

        try:
            result = json.loads(text)
        except json.JSONDecodeError as exc:
            last_error = f"Invalid JSON ({exc}). Response started: {text[:150]!r}"
            log.warning("Attempt %d: %s", attempt + 1, last_error)
            continue

        if isinstance(result, dict):
            return result

        last_error = "The JSON was valid but was not an object."

    raise LLMInvalidJSON(
        f"Model did not return a usable JSON object after {retries + 1} "
        f"attempts. Last problem: {last_error}"
    )


def _log(record: dict):
    """Save every LLM call for debugging and experiments."""

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(LOG_PATH, "a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")

