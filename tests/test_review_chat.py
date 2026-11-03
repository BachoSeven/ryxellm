#!/usr/bin/env python3
"""
tests/test_review_chat.py — Tests for tool calling, reasoning, and ChatML/terminal turn parsing.
"""

import sys
import unittest
from tools.review_chat import parse_text_stream, ChatTurn, TurnItem, ToolCall


class TestReviewChatParsing(unittest.TestCase):

    def test_raw_chatml_multi_tool_with_thinking(self):
        sample = """<|im_start|>user
read the readme<|im_end|>
<|im_start|>assistant
<think>
The user wants me to read the readme. Let's use glob_files to find README files.
</think>
<tool_call>
<function=glob_files>
<parameter=pattern>README*</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
README.md
</tool_response><|im_end|>
<|im_start|>assistant
<tool_call>
<function=read_file>
<parameter=path>README.md</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
1 | # lfmx
2 | A self-contained C inference engine for LFM3-1.7B
</tool_response><|im_end|>
<|im_start|>assistant
<think>
The user asked read the readme. I have read README.md.
</think>
Here's the content of the README.md file:

## lfmx
A self-contained C inference engine.
<|im_end|>
"""
        turns = parse_text_stream(sample)
        self.assertEqual(len(turns), 1)
        turn = turns[0]
        self.assertEqual(turn.user_prompt, "read the readme")

        # Expect items: think, tool (glob_files), tool (read_file), think, text
        types = [it.item_type for it in turn.items]
        self.assertEqual(types, ["think", "tool", "tool", "think", "text"])

        # Tool 1 verification
        t1 = turn.items[1].tool_call
        self.assertIsNotNone(t1)
        self.assertEqual(t1.name, "glob_files")
        self.assertEqual(t1.params.get("pattern"), "README*")
        self.assertEqual(t1.response, "README.md")

        # Tool 2 verification
        t2 = turn.items[2].tool_call
        self.assertIsNotNone(t2)
        self.assertEqual(t2.name, "read_file")
        self.assertEqual(t2.params.get("path"), "README.md")
        self.assertIn("A self-contained C inference engine", t2.response)

        # Final answer text
        ans = turn.items[4].content
        self.assertIn("## lfmx", ans)
        self.assertNotIn("</think>", ans)

    def test_raw_chatml_implicit_continuation_thinking(self):
        """Simulate when assistant continuation is fed <|im_start|>assistant\n<think>
        so the generated tokens start directly with thinking content and end with </think>."""
        sample = """<|im_start|>user
inspect files<|im_end|>
<|im_start|>assistant
<tool_call>
<function=read_file>
<parameter=path>src/main.c</parameter>
</function>
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
int main() { return 0; }
</tool_response><|im_end|>
<|im_start|>assistant
<think>
I have read main.c and see the main function.
</think>
The file has an empty main function.
<|im_end|>
"""
        turns = parse_text_stream(sample)
        self.assertEqual(len(turns), 1)
        turn = turns[0]
        types = [it.item_type for it in turn.items]
        self.assertEqual(types, ["tool", "think", "text"])
        self.assertIn("I have read main.c", turn.items[1].content)
        self.assertIn("empty main function", turn.items[2].content)

    def test_terminal_transcript_with_tools_and_reasoning(self):
        sample = """▶ read the readme
⧖ The user wants me to "read the readme". This likely means they want me to read a README file.
● glob_files pattern README*
  README.md
● read_file path README.md
       1 | # lfmx
       2 | A self-contained C inference engine
The user asked "read the readme". I've read the README.md file.
Let me respond with the summary and offer to read more if needed.</think>Here's the content of the README.md file:

 ## lfmx
A self-contained C inference engine for LFM3-1.7B.
"""
        turns = parse_text_stream(sample)
        self.assertEqual(len(turns), 1)
        turn = turns[0]
        self.assertEqual(turn.user_prompt, "read the readme")

        types = [it.item_type for it in turn.items]
        self.assertEqual(types, ["think", "tool", "tool", "think", "text"])

        # Check tool parsing from terminal line
        tc1 = turn.items[1].tool_call
        self.assertEqual(tc1.name, "glob_files")
        self.assertEqual(tc1.params.get("pattern"), "README*")
        self.assertIn("README.md", tc1.response)

        tc2 = turn.items[2].tool_call
        self.assertEqual(tc2.name, "read_file")
        self.assertEqual(tc2.params.get("path"), "README.md")
        self.assertIn("A self-contained C inference engine", tc2.response)

        # Check post-tool thinking was parsed out of </think>
        th2 = turn.items[3].content
        self.assertIn("The user asked \"read the readme\"", th2)
        self.assertNotIn("</think>", th2)

        # Check answer text
        ans = turn.items[4].content
        self.assertIn("Here's the content of the README.md file", ans)
        self.assertNotIn("</think>", ans)


if __name__ == "__main__":
    unittest.main()
