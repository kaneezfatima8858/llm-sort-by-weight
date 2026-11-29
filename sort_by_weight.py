#!/usr/bin/env python3
"""Sort objects by weight using a locally hosted LLM (Ollama).

Run with no arguments, the program does exactly what the exercise asks:

  1. sends the prompt "Please sort the following objects by weight from
     lightest to heaviest: pencil, book, paperclip", asking the LLM to reply
     only with a JSON document,
  2. receives the JSON response,
  3. parses it to extract the ordered list of objects,
  4. prints the objects to standard output, one per line.

Only the Python standard library is used, so nothing needs to be installed.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import urllib.error
import urllib.request

DEFAULT_OBJECTS = ["pencil", "book", "paperclip"]
DEFAULT_MODEL = "llama3.2"
DEFAULT_HOST = "http://localhost:11434"


class InvalidReply(ValueError):
    """The LLM answered, but the answer is not valid for the task."""


def build_prompt(objects):
    """Return the prompt for the given objects.

    The format example uses placeholders, not real object names, so the
    prompt does not give the model the answer.
    """
    return (
        "Please sort the following objects by weight from lightest to heaviest: "
        + ", ".join(objects)
        + "\n\nRespond only with a JSON document structured as follows, with no other text:\n"
        + '{"objects": ["<lightest>", "...", "<heaviest>"]}'
    )


def build_schema(objects):
    """Return the JSON schema passed to Ollama's "format" option.

    It constrains the reply to an object with an "objects" list that contains
    only the given names and has exactly as many entries as there are objects.
    """
    return {
        "type": "object",
        "properties": {
            "objects": {
                "type": "array",
                "items": {"type": "string", "enum": list(objects)},
                "minItems": len(objects),
                "maxItems": len(objects),
            }
        },
        "required": ["objects"],
    }


def normalise_host(host):
    """Accept 'localhost:11434' as well as 'http://localhost:11434/'."""
    host = host.strip().rstrip("/")
    if "://" not in host:
        host = "http://" + host
    return host


def ask_llm(prompt, model, host=DEFAULT_HOST, temperature=0.0, schema=None, timeout=300):
    """Send the prompt to Ollama's chat API and return the model's reply text.

    If a schema is given, Ollama constrains the reply to match it (structured
    outputs). Without a schema, only the prompt asks for JSON.
    """
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "options": {"temperature": temperature},
    }
    if schema is not None:
        payload["format"] = schema
    request = urllib.request.Request(
        normalise_host(host) + "/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        body = json.loads(response.read().decode("utf-8"))
    return body["message"]["content"]


def parse_objects(content, expected):
    """Parse the LLM's JSON reply and return the ordered list of objects.

    The reply must be valid JSON with an "objects" list containing each
    expected object exactly once (case and surrounding spaces are ignored).
    Names are returned with the spelling of `expected`.

    Raises InvalidReply otherwise.
    """
    try:
        data = json.loads(content)
    except (json.JSONDecodeError, TypeError) as error:
        raise InvalidReply(f"response is not valid JSON ({error})") from error

    if not isinstance(data, dict) or not isinstance(data.get("objects"), list):
        raise InvalidReply('JSON does not contain an "objects" list')

    canonical = {name.strip().lower(): name for name in expected}
    received = [str(item).strip().lower() for item in data["objects"]]
    if sorted(received) != sorted(canonical):
        raise InvalidReply(f"expected exactly {list(expected)}, got {data['objects']}")
    return [canonical[name] for name in received]


def sort_objects(objects, model=DEFAULT_MODEL, host=DEFAULT_HOST, retries=3,
                 temperature=0.0, use_schema=True, show_raw=False, log=None):
    """Ask the LLM to sort `objects` by weight and return the ordered list.

    An invalid reply is retried up to `retries` times in total. Network and
    HTTP errors are not retried; they are raised to the caller.
    """
    log = log or sys.stderr
    prompt = build_prompt(objects)
    schema = build_schema(objects) if use_schema else None
    last_error = None
    for attempt in range(1, retries + 1):
        content = ask_llm(prompt, model, host, temperature=temperature, schema=schema)
        if show_raw:
            print(f"Raw reply (attempt {attempt}): {content}", file=log)
        try:
            return parse_objects(content, objects)
        except InvalidReply as error:
            last_error = error
            print(f"Attempt {attempt}: invalid reply, {error}", file=log)
    raise InvalidReply(f"no valid reply after {retries} attempts ({last_error})")


def parse_object_list(text):
    """Turn 'a, b, c' into ['a', 'b', 'c'] and check the list makes sense."""
    objects = [item.strip() for item in text.split(",") if item.strip()]
    if len(objects) < 2:
        raise argparse.ArgumentTypeError("give at least two objects, separated by commas")
    if len({item.lower() for item in objects}) != len(objects):
        raise argparse.ArgumentTypeError("each object must appear only once")
    return objects


def build_parser():
    parser = argparse.ArgumentParser(
        description="Ask an LLM (via Ollama) to sort objects by weight and print the result."
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OLLAMA_MODEL", DEFAULT_MODEL),
        help=f"Ollama model to use (default: {DEFAULT_MODEL}, or the OLLAMA_MODEL environment variable)",
    )
    parser.add_argument(
        "--host",
        default=os.environ.get("OLLAMA_HOST", DEFAULT_HOST),
        help=f"Ollama server address (default: {DEFAULT_HOST}, or the OLLAMA_HOST environment variable)",
    )
    parser.add_argument(
        "--objects",
        type=parse_object_list,
        default=DEFAULT_OBJECTS,
        help='comma-separated objects to sort (default: "pencil, book, paperclip")',
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="how many times to ask in total if the reply is invalid (default: 3)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="sampling temperature; 0 gives the most consistent answers (default: 0)",
    )
    parser.add_argument(
        "--no-schema",
        action="store_true",
        help="ask for JSON in the prompt only, without Ollama's schema-constrained output",
    )
    parser.add_argument(
        "--show-raw",
        action="store_true",
        help="also print the LLM's raw JSON reply (to standard error, so the output stays clean)",
    )
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.retries < 1:
        print("Error: --retries must be at least 1.", file=sys.stderr)
        return 2

    try:
        ordered = sort_objects(
            args.objects,
            model=args.model,
            host=args.host,
            retries=args.retries,
            temperature=args.temperature,
            use_schema=not args.no_schema,
            show_raw=args.show_raw,
        )
    except urllib.error.HTTPError as error:
        detail = error.read().decode("utf-8", errors="replace")
        print(f"Error: Ollama returned HTTP {error.code}: {detail}", file=sys.stderr)
        if error.code == 404:
            print(f"Hint: download the model first with: ollama pull {args.model}", file=sys.stderr)
        return 1
    except urllib.error.URLError as error:
        print(
            f"Error: could not reach Ollama at {normalise_host(args.host)} ({error.reason}).\n"
            "Hint: make sure Ollama is installed and running (for example: ollama serve).",
            file=sys.stderr,
        )
        return 1
    except (socket.timeout, TimeoutError):
        print("Error: the model took too long to answer. Try again, or use a smaller model.",
              file=sys.stderr)
        return 1
    except InvalidReply as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    for name in ordered:
        print(name)
    return 0


if __name__ == "__main__":
    sys.exit(main())
