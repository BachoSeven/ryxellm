#!/usr/bin/env python3
"""
tools/review_chat.py — Parse, inspect, and review chat turns, reasoning,
intermediate messages, tool calls, and throughput telemetry.

Supports parsing:
  1. Standard chat logs / transcripts with ANSI escapes and live footers
  2. Raw token streams (ChatML tags, <think>, <tool_call>, <tool_response>)
  3. Interactive execution via `./bin/lfmolith chat` or `./bin/lfmolith debug`
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, List, Optional

ANSI_ESCAPE_RE = re.compile(r"\x1B(?:[@-Z\\-_]|\[[0-?]*[ -/]*[@-~])")
FOOTER_RE = re.compile(
    r"\[pp\s+(?:\[[^\]]*\]\s+)?(\d+)(?:/\d+)?\s+@\s+([\d.]+)\s+tok/s\s+\|\s+tg\s+(\d+)\s+@\s+([\d.]+)\s+tok/s\s+\|\s+ctx\s+(\d+)/(\d+)\]"
)
TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(?:<function=([^>]+)>|function\s*:\s*([^\n<]+))\s*(.*?)</tool_call>",
    re.DOTALL | re.IGNORECASE,
)
PARAM_RE = re.compile(r"<parameter=([^>]+)>(.*?)</parameter>", re.DOTALL | re.IGNORECASE)


@dataclass
class ToolCall:
    name: str
    params: dict[str, str] = field(default_factory=dict)
    raw: str = ""
    response: Optional[str] = None


@dataclass
class TurnItem:
    item_type: str  # 'think', 'tool', 'text', 'intermediate_text'
    content: str = ""
    tool_call: Optional[ToolCall] = None


@dataclass
class ChatTurn:
    index: int
    user_prompt: str = ""
    items: List[TurnItem] = field(default_factory=list)
    pp_toks: Optional[int] = None
    pp_speed: Optional[float] = None
    tg_toks: Optional[int] = None
    tg_speed: Optional[float] = None
    ctx_pos: Optional[int] = None
    max_ctx: Optional[int] = None


def strip_ansi(text: str) -> str:
    """Remove ANSI SGR and terminal escape codes."""
    return ANSI_ESCAPE_RE.sub("", text)


def parse_tool_call(raw_xml: str) -> Optional[ToolCall]:
    """Parse XML-formatted tool call block."""
    m = re.search(r"<function=([^>]+)>", raw_xml, re.IGNORECASE)
    func_name = m.group(1).strip() if m else "unknown"
    params: dict[str, str] = {}
    for pm in PARAM_RE.finditer(raw_xml):
        pname = pm.group(1).strip()
        pval = pm.group(2).strip()
        params[pname] = pval
    return ToolCall(name=func_name, params=params, raw=raw_xml.strip())


def parse_text_stream(raw_text: str) -> List[ChatTurn]:
    """Parse raw text, transcript, or ChatML stream into structured turns."""
    clean = strip_ansi(raw_text)

    # Split into user turns if ChatML tags or prompt arrows exist
    turns: List[ChatTurn] = []
    current_turn = ChatTurn(index=len(turns) + 1)

    # Check if text is ChatML formatted
    has_chatml = "<|im_start|>" in clean

    if has_chatml:
        # ChatML token format
        segments = re.split(r"(<\|im_start\|>[^\n]*\n)", clean)
        role = ""
        for i in range(1, len(segments), 2):
            header = segments[i].strip()
            body = segments[i + 1] if i + 1 < len(segments) else ""
            if "<|im_end|>" in body:
                body = body.split("<|im_end|>")[0]

            if "user" in header:
                if current_turn.user_prompt or current_turn.items:
                    turns.append(current_turn)
                    current_turn = ChatTurn(index=len(turns) + 1)
                current_turn.user_prompt = body.strip()
            elif "tool" in header:
                # Tool response block
                res_match = re.search(r"<tool_response>(.*?)</tool_response>", body, re.DOTALL)
                res_content = res_match.group(1).strip() if res_match else body.strip()
                # Attach response to the last pending tool call if available
                matched = False
                for it in current_turn.items:
                    if it.item_type == "tool" and it.tool_call and it.tool_call.response is None:
                        it.tool_call.response = res_content
                        matched = True
                        break
                if not matched:
                    current_turn.items.append(TurnItem(item_type="tool", content=res_content))
            elif "assistant" in header:
                # Assistant generation: may contain <think>, tool calls, and text
                pos = 0
                while pos < len(body):
                    think_start = body.find("<think>", pos)
                    think_end = body.find("</think>", pos)
                    tc_start = body.find("<tool_call>", pos)

                    # Determine next construct
                    candidates = []
                    if think_start != -1:
                        candidates.append((think_start, "think_open"))
                    elif think_end != -1 and (tc_start == -1 or think_end < tc_start):
                        # Thinking prefilled in prefix, closed in body
                        candidates.append((pos, "think_implicit"))
                    if tc_start != -1:
                        candidates.append((tc_start, "tool"))

                    if not candidates:
                        # Remaining is answer text
                        rem = body[pos:].strip()
                        if rem:
                            current_turn.items.append(TurnItem(item_type="text", content=rem))
                        break

                    candidates.sort(key=lambda x: x[0])
                    next_pos, next_type = candidates[0]

                    if next_pos > pos:
                        interm = body[pos:next_pos].strip()
                        if interm:
                            current_turn.items.append(TurnItem(item_type="intermediate_text", content=interm))

                    if next_type == "think_open":
                        tend = body.find("</think>", next_pos + 7)
                        if tend != -1:
                            th_content = body[next_pos + 7 : tend].strip()
                            pos = tend + 8
                        else:
                            th_content = body[next_pos + 7 :].strip()
                            pos = len(body)
                        current_turn.items.append(TurnItem(item_type="think", content=th_content))
                    elif next_type == "think_implicit":
                        tend = body.find("</think>", next_pos)
                        th_content = body[next_pos:tend].strip()
                        pos = tend + 8
                        current_turn.items.append(TurnItem(item_type="think", content=th_content))
                    elif next_type == "tool":
                        tc_end = body.find("</tool_call>", next_pos)
                        if tc_end != -1:
                            tc_raw = body[next_pos : tc_end + 12]
                            pos = tc_end + 12
                        else:
                            tc_raw = body[next_pos:]
                            pos = len(body)
                        parsed_tc = parse_tool_call(tc_raw)
                        current_turn.items.append(
                            TurnItem(item_type="tool", content=tc_raw, tool_call=parsed_tc)
                        )
    else:
        # Plain terminal transcript or REPL output
        lines = clean.splitlines()
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()
            if not stripped:
                i += 1
                continue

            if line.startswith("▶ "):
                if current_turn.user_prompt or current_turn.items:
                    turns.append(current_turn)
                    current_turn = ChatTurn(index=len(turns) + 1)
                current_turn.user_prompt = line[2:].strip()
                i += 1
                continue

            fm = FOOTER_RE.search(line)
            if fm:
                current_turn.pp_toks = int(fm.group(1))
                current_turn.pp_speed = float(fm.group(2))
                current_turn.tg_toks = int(fm.group(3))
                current_turn.tg_speed = float(fm.group(4))
                current_turn.ctx_pos = int(fm.group(5))
                current_turn.max_ctx = int(fm.group(6))
                i += 1
                continue

            if "⧖" in line:
                th_lines = [line.replace("⧖", "").strip()]
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    if nxt.startswith("● ") or nxt.startswith("○ ") or nxt.startswith("▶ ") or FOOTER_RE.search(nxt):
                        break
                    th_lines.append(nxt.strip())
                    i += 1
                current_turn.items.append(TurnItem(item_type="think", content=" ".join(th_lines).strip()))
                continue

            if line.startswith("● ") or line.startswith("○ "):
                fn_parts = line[2:].strip().split()
                fn_name = fn_parts[0] if fn_parts else "unknown"
                params = {}
                p_idx = 1
                while p_idx < len(fn_parts):
                    k = fn_parts[p_idx]
                    if p_idx + 1 < len(fn_parts) and not fn_parts[p_idx + 1].startswith("-"):
                        params[k] = fn_parts[p_idx + 1]
                        p_idx += 2
                    else:
                        params[k] = "true"
                        p_idx += 1
                tc = ToolCall(name=fn_name, params=params, raw=line.strip())
                resp_lines = []
                i += 1
                while i < len(lines):
                    nxt = lines[i]
                    if nxt.startswith("● ") or nxt.startswith("○ ") or nxt.startswith("▶ ") or "⧖" in nxt or FOOTER_RE.search(nxt):
                        break
                    if "</think>" in nxt:
                        break
                    if nxt.startswith(" ") or "..." in nxt or "|" in nxt:
                        resp_lines.append(nxt.strip())
                        i += 1
                    else:
                        break
                tc.response = "\n".join(resp_lines) if resp_lines else None
                current_turn.items.append(TurnItem(item_type="tool", content=line.strip(), tool_call=tc))
                continue

            if "</think>" in line:
                parts = line.split("</think>", 1)
                if parts[0].strip():
                    current_turn.items.append(TurnItem(item_type="think", content=parts[0].strip()))
                if parts[1].strip():
                    current_turn.items.append(TurnItem(item_type="text", content=parts[1].strip()))
                i += 1
                continue

            txt_lines = [line]
            i += 1
            while i < len(lines):
                nxt = lines[i]
                if nxt.startswith("▶ ") or FOOTER_RE.search(nxt) or nxt.startswith("● ") or nxt.startswith("○ ") or "⧖" in nxt:
                    break
                if "</think>" in nxt:
                    parts = nxt.split("</think>", 1)
                    txt_lines.append(parts[0])
                    current_turn.items.append(TurnItem(item_type="think", content="\n".join(txt_lines).strip()))
                    txt_lines = [parts[1]] if parts[1].strip() else []
                    i += 1
                    continue
                txt_lines.append(nxt)
                i += 1
            rem = "\n".join(txt_lines).strip()
            if rem:
                if current_turn.items and current_turn.items[-1].item_type == "text":
                    current_turn.items[-1].content += "\n\n" + rem
                else:
                    current_turn.items.append(TurnItem(item_type="text", content=rem))

    if current_turn.user_prompt or current_turn.items:
        turns.append(current_turn)

    return turns


def render_review(turns: List[ChatTurn], use_color: bool = True) -> None:
    """Print a visually formatted review of the parsed chat turns."""
    c_bold = "\033[1m" if use_color else ""
    c_cyan = "\033[36m" if use_color else ""
    c_green = "\033[32m" if use_color else ""
    c_yellow = "\033[33m" if use_color else ""
    c_dim = "\033[2m" if use_color else ""
    c_reset = "\033[0m" if use_color else ""

    print(f"\n{c_bold}=== Chat Trace Review ({len(turns)} turns) ==={c_reset}\n")

    for turn in turns:
        print(f"{c_bold}{c_green}▶ User Turn #{turn.index}:{c_reset} {turn.user_prompt}")
        print(f"{c_dim}{'─' * 60}{c_reset}")

        for item in turn.items:
            if item.item_type == "think":
                print(f"  {c_dim}⧖ [Thinking]{c_reset}")
                for ln in item.content.splitlines():
                    print(f"    {c_dim}{ln}{c_reset}")
            elif item.item_type == "intermediate_text":
                print(f"  {c_cyan}💬 [Intermediate User Message]{c_reset}")
                for ln in item.content.splitlines():
                    print(f"    {ln}")
            elif item.item_type == "tool":
                tc = item.tool_call
                if tc:
                    params_str = ", ".join(f"{k}={v}" for k, v in tc.params.items())
                    print(f"  {c_yellow}○ [Tool Call]{c_reset} {c_bold}{tc.name}{c_reset}({params_str})")
                    if tc.response:
                        preview = tc.response if len(tc.response) <= 120 else tc.response[:117] + "..."
                        print(f"    {c_green}● [Response]{c_reset} {c_dim}{preview}{c_reset}")
                else:
                    print(f"  {c_yellow}○ [Tool]{c_reset} {item.content}")
            elif item.item_type == "text":
                print(f"  {c_bold}💬 [Assistant Response]{c_reset}")
                for ln in item.content.splitlines():
                    print(f"    {ln}")

        if turn.pp_toks is not None and turn.tg_toks is not None:
            print(
                f"\n  {c_dim}📊 Telemetry: pp {turn.pp_toks} @ {turn.pp_speed:.1f} tok/s | "
                f"tg {turn.tg_toks} @ {turn.tg_speed:.1f} tok/s | "
                f"ctx {turn.ctx_pos}/{turn.max_ctx}{c_reset}"
            )
        print()


def export_json(turns: List[ChatTurn]) -> str:
    """Serialize parsed turns to structured JSON."""
    data = []
    for t in turns:
        td = {
            "index": t.index,
            "user_prompt": t.user_prompt,
            "items": [],
            "stats": {
                "pp_toks": t.pp_toks,
                "pp_speed": t.pp_speed,
                "tg_toks": t.tg_toks,
                "tg_speed": t.tg_speed,
                "ctx_pos": t.ctx_pos,
                "max_ctx": t.max_ctx,
            },
        }
        for it in t.items:
            item_dict: dict[str, Any] = {"type": it.item_type, "content": it.content}
            if it.tool_call:
                item_dict["tool_call"] = {
                    "name": it.tool_call.name,
                    "params": it.tool_call.params,
                    "response": it.tool_call.response,
                }
            td["items"].append(item_dict)
        data.append(td)
    return json.dumps(data, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Parse, inspect, and review chat turns, reasoning, tool calls, and throughput telemetry.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("file", nargs="?", default=None, help="Input file or '-' for stdin (default: stdin if piped)")
    parser.add_argument("--json", dest="json_mode", action="store_true", help="Output structured JSON instead of terminal review")
    parser.add_argument("--no-json", dest="json_mode", action="store_false", help="Disable JSON output mode (default)")
    parser.add_argument("--color", dest="color", action="store_true", default=sys.stdout.isatty(), help="Force ANSI color rendering")
    parser.add_argument("--no-color", dest="color", action="store_false", help="Disable ANSI color rendering")
    parser.add_argument("--run", type=str, metavar="PROMPT", help="Run `./bin/lfmolith chat` with PROMPT and review output")
    parser.add_argument("--model", type=str, default="build/synth-full.gguf", help="Model path for --run (default: build/synth-full.gguf)")
    parser.set_defaults(json_mode=False)

    args = parser.parse_args()

    content = ""
    if args.run:
        cmd = ["./bin/lfmolith", "chat", args.model, "-t", "4", "--max-tokens", "256"]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        out, _ = proc.communicate(input=args.run + "\n/quit\n")
        content = out
    elif args.file and args.file != "-":
        if not os.path.isfile(args.file):
            sys.stderr.write(f"Error: file not found '{args.file}'\n")
            sys.exit(1)
        with open(args.file, "r", encoding="utf-8", errors="replace") as f:
            content = f.read()
    elif not sys.stdin.isatty() or args.file == "-":
        content = sys.stdin.read()
    else:
        parser.print_help()
        sys.exit(0)

    turns = parse_text_stream(content)

    if args.json_mode:
        print(export_json(turns))
    else:
        render_review(turns, use_color=args.color)


if __name__ == "__main__":
    main()
