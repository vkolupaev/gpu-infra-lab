#!/usr/bin/env python3
"""A question from the audience: a real document, a real answer, through the llm-d router.

The live view (llmd_demo.py) sends synthetic text and shows only numbers. Here anyone can see that a
model answers: the document is this repository's own report, the question is typed on the spot. The
first question makes the model prefill the whole document, the next ones find it in the KV cache. Two
lines under each answer: what the request was made of and how much of it came from the cache; which
replica served it, the time to the first token and the decode after it.

    question + Enter   ask; the conversation goes on, every request carries all of it again
    /new               a new conversation: the document is prefilled again
    Ctrl-C             stop waiting for an answer; Ctrl-D: leave

Run it between the scenes of the live view, not during one: its requests would count there.
A simulator answers with random text: there it only checks that everything is wired up.
Example: python3 scripts/llmd_ask.py --document notes/llmd-prefix-routing.md
"""

from __future__ import annotations

import argparse
import http.client
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import llmd_demo
import llmd_evidence
import llmd_load

REPORT = Path(__file__).resolve().parents[1] / "notes" / "llmd-prefix-routing.md"
RULES = (
    "Answer the question from the document below. Be brief: a few sentences, plain text, in the language "
    "of the question. If the document does not say it, say so."
)


class Talk:
    """One conversation about one document; keeps the full history."""

    def __init__(self, document: str, tag: str):
        # The tag makes the start unique: a rehearsal an hour ago must not turn the first question into a hit.
        self.start = f"Conversation {tag}. {RULES}\n\n{document}\n\n"
        self.messages: list[dict[str, str]] = []
        self.document_tokens: int | None = None  # counted by the model server after the first answer
        self.past_tokens = 0  # prompt and answer of the last finished turn

    def request(self, question: str) -> list[dict[str, str]]:
        """The history and the new question; the history itself changes only when the answer is in."""
        content = question if self.messages else self.start + question
        return [*self.messages, {"role": "user", "content": content}]

    def answered(self, request: list[dict[str, str]], text: str, result: dict) -> None:
        self.messages = [*request, {"role": "assistant", "content": text}]
        self.past_tokens = (result["prompt_tokens"] or 0) + (result["completion_tokens"] or 0)

    def parts(self, prompt: int) -> str:
        """The terms of a prompt; call before answered(). The question includes the chat template's few tokens."""
        if self.document_tokens is None:
            return (
                f"document and question {prompt:,}"
                if not self.past_tokens
                else (f"document and history {self.past_tokens:,} + question {prompt - self.past_tokens:,}")
            )
        history = max(0, self.past_tokens - self.document_tokens)
        question = prompt - self.document_tokens - history
        return f"document {self.document_tokens:,} + history {history:,} + question {question:,}"


def clean(text: str) -> str:
    """Printable characters only: an answer must not control the terminal."""
    return "".join(c for c in text if c.isprintable() or c == "\n")


def count_tokens(addr: str, text: str, timeout: float = 10.0) -> int | None:
    """Tokens of a text by the model server's own tokenizer, None if it does not say."""
    conn = http.client.HTTPConnection(*llmd_load.split_addr(addr), timeout=timeout)
    body = json.dumps({"model": llmd_load.MODEL, "messages": [{"role": "user", "content": text}]})
    try:
        conn.request("POST", "/tokenize", body, {"Content-Type": "application/json"})
        resp = conn.getresponse()
        return json.loads(resp.read())["count"] if resp.status == 200 else None
    except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
        return None
    finally:
        conn.close()


def summary(number: int | None, result: dict, parts: str) -> str:
    prompt, cached = result["prompt_tokens"] or 0, result["cached_tokens"] or 0
    ttft, e2el = (result["ttft_ms"] or 0) / 1000, result["e2el_ms"] / 1000
    share, tokens = f"{cached / prompt:.0%}" if prompt else "n/a", result["completion_tokens"] or 0
    pace = f", {(e2el - ttft) / (tokens - 1) * 1000:.0f} ms per token" if tokens > 1 else ""
    return (
        f"[prompt {prompt:,} tokens = {parts} | {share} from cache]\n"
        f"[replica {number or '?'} | TTFT {ttft:.2f} s + decode {e2el - ttft:.2f} s = {e2el:.2f} s"
        f" | answer {tokens:,} tokens{pace}]"
    )


def ask(talk: Talk, pods: dict[str, str], target: str, question: str, answer_tokens: int, timeout: float) -> str:
    """Send one question, print the answer as it comes, return the summary lines."""
    before, request = llmd_load.snapshot(pods), talk.request(question)
    result = llmd_load.chat(
        target,
        request,
        answer_tokens,
        timeout,
        on_text=lambda piece: print(clean(piece), end="", flush=True),
        ignore_eos=False,  # the model decides where the answer ends
    )
    pod, hits = llmd_demo.served_by(before, llmd_demo.settled(pods, before))
    if result["cached_tokens"] is None:
        result["cached_tokens"] = hits
    if talk.document_tokens is None and not talk.messages:  # after the answer, so it is in no measured time
        talk.document_tokens = count_tokens(pods[pod] if pod else target, talk.start)
    parts = talk.parts(result["prompt_tokens"] or 0)
    talk.answered(request, result.pop("text"), result)
    return summary(list(pods).index(pod) + 1 if pod else None, result, parts)


def address(args: argparse.Namespace) -> str:
    cmd = [
        *llmd_evidence.kubectl(args),
        "get",
        "svc",
        llmd_load.SERVICES[args.path],
        "-o",
        "jsonpath={.spec.clusterIP}",
    ]
    return subprocess.check_output(cmd, text=True).strip() + ":80"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument(
        "--document", type=Path, default=REPORT, help="a text file; the report of this experiment by default"
    )
    p.add_argument("--path", choices=sorted(llmd_load.SERVICES), default="router")
    p.add_argument("--answer-tokens", type=int, default=300, help="longest answer")
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--context", help="kube context, the current one by default")
    p.add_argument("--ns", default="llm-d-lab")
    args = p.parse_args(argv)

    document = args.document.read_text(encoding="utf-8")
    try:
        import readline  # noqa: F401  (arrow keys and Backspace on non-ASCII text in input())
    except ImportError:
        pass
    print(f"{llmd_load.MODEL}, document: {args.document.name}, {len(document.split()):,} words")
    print("Ask about it in any language. /new starts over. No confidential data: this is a rented machine.")
    talk = None
    while True:
        try:
            question = input("\n> ").strip()
        except KeyboardInterrupt:
            continue
        except EOFError:
            print()
            return 0
        if question == "/new":
            talk = None
            print("a new conversation")
            continue
        if not question:
            continue
        talk = talk or Talk(document, f"{datetime.now():%H%M%S}")
        try:
            pods, target = llmd_evidence.fleet(args), address(args)
            print("\n" + ask(talk, pods, target, question, args.answer_tokens, args.timeout))
        except KeyboardInterrupt:
            print("\n[stopped]")
        except (OSError, RuntimeError, ValueError, http.client.HTTPException, subprocess.CalledProcessError) as err:
            print(f"\n[no answer: {type(err).__name__}: {err}]")


if __name__ == "__main__":
    sys.exit(main())
