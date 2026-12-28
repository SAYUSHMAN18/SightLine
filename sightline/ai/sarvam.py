"""Optional text and still-image scene explanations via Sarvam."""

from __future__ import annotations

import json
import re

import httpx

SCENE_CELLS = (
    "top-left",
    "top-center",
    "top-right",
    "middle-left",
    "center",
    "middle-right",
    "bottom-left",
    "bottom-center",
    "bottom-right",
)


class SarvamCallError(Exception):
    def __init__(
        self,
        status_code: int | None = None,
        *,
        timed_out: bool = False,
        kind: str = "invalid_response",
    ):
        self.status_code = status_code
        self.timed_out = timed_out
        self.kind = kind
        super().__init__("Sarvam explanation failed")


async def summarize_activity(client, events: list[dict]) -> str:
    from sarvamai.core.api_error import ApiError

    try:
        response = await client.chat.completions_v2(
            model="sarvam-105b-conversations",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Explain only the machine-detected eye and head movement events provided. "
                        "Use one or two short, plain-English sentences. Call the signals estimates. "
                        "Stick to observable labels; do not claim who the person is, how they feel, "
                        "what they mean, where they focus, or what condition they may have."
                    ),
                },
                {
                    "role": "user",
                    "content": json.dumps({"events": events}, separators=(",", ":")),
                },
            ],
            temperature=0.2,
            max_tokens=120,
            request_options={"timeout_in_seconds": 12.0, "max_retries": 0},
        )
    except ApiError as exc:
        raise SarvamCallError(exc.status_code, kind="provider") from exc
    except httpx.TimeoutException as exc:
        raise SarvamCallError(timed_out=True, kind="timeout") from exc
    except httpx.RequestError as exc:
        raise SarvamCallError(kind="connection") from exc

    try:
        summary = response.choices[0].message.content
    except (AttributeError, IndexError, TypeError) as exc:
        raise SarvamCallError() from exc
    if not isinstance(summary, str) or not summary.strip():
        raise SarvamCallError()
    return summary.strip()[:600]


async def summarize_scene(client, image_data_url: str) -> dict:
    from sarvamai.core.api_error import ApiError

    prompt = (
        "Describe only visible scene details. Do not identify people or infer personal "
        "characteristics, mental state, or intent. Return JSON with a summary and "
        "exactly nine region objects, "
        "ordered top-left to bottom-right using the supplied 3-by-3 cell names. Keep the "
        "summary to one sentence of at most 20 words. Keep each region description to "
        "one short sentence of at most 12 words. Mention only clearly visible details; "
        "use 'No clear detail visible.' when a region is obscured or unclear. Each region "
        "object must contain cell and description."
    )
    scene_schema = {
        "name": "sightline_scene_description",
        "strict": True,
        "schema": {
            "type": "object",
            "additionalProperties": False,
            "required": ["summary", "regions"],
            "properties": {
                "summary": {"type": "string"},
                "regions": {
                    "type": "array",
                    "minItems": 9,
                    "maxItems": 9,
                    "items": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["cell", "description"],
                        "properties": {
                            "cell": {"type": "string", "enum": list(SCENE_CELLS)},
                            "description": {"type": "string"},
                        },
                    },
                },
            },
        },
    }
    try:
        response = await client.chat.completions_v2(
            model="glm5.3-flash",
            messages=[
                {"role": "system", "content": prompt},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe this single still image."},
                        {"type": "image_url", "image_url": {"url": image_data_url}},
                    ],
                },
            ],
            reasoning_effort="low",
            response_format={"type": "json_schema", "json_schema": scene_schema},
            temperature=0.1,
            max_tokens=400,
            request_options={"timeout_in_seconds": 12.0, "max_retries": 0},
        )
    except ApiError as exc:
        raise SarvamCallError(exc.status_code, kind="provider") from exc
    except httpx.TimeoutException as exc:
        raise SarvamCallError(timed_out=True, kind="timeout") from exc
    except httpx.RequestError as exc:
        raise SarvamCallError(kind="connection") from exc

    try:
        content = response.choices[0].message.content
        if isinstance(content, list):
            text_parts = []
            for part in content:
                if isinstance(part, str):
                    text_parts.append(part)
                elif isinstance(part, dict):
                    text = part.get("text")
                    if isinstance(text, str):
                        text_parts.append(text)
            content = "".join(text_parts)
        if not isinstance(content, str):
            raise SarvamCallError()
        content = content.strip()
        if content.startswith("```"):
            content = re.sub(r"^```(?:json)?\s*", "", content, flags=re.I)
            content = re.sub(r"\s*```$", "", content)
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            if start < 0:
                raise
            result, _ = json.JSONDecoder().raw_decode(content[start:])
    except (AttributeError, IndexError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise SarvamCallError() from exc
    if not isinstance(result, dict):
        raise SarvamCallError()
    summary = result.get("summary")
    regions = result.get("regions")
    if not isinstance(summary, str) or not summary.strip() or not isinstance(regions, list):
        raise SarvamCallError()

    by_cell = {}
    for region in regions:
        if not isinstance(region, dict):
            raise SarvamCallError()
        cell = region.get("cell")
        description = region.get("description")
        if (
            cell not in SCENE_CELLS
            or cell in by_cell
            or not isinstance(description, str)
        ):
            raise SarvamCallError()
        by_cell[cell] = description.strip()[:160] or "No clear detail visible."
    if set(by_cell) != set(SCENE_CELLS):
        raise SarvamCallError()
    return {
        "summary": summary.strip()[:320],
        "regions": [{"cell": cell, "description": by_cell[cell]} for cell in SCENE_CELLS],
    }
