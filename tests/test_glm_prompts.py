import copy
import contextlib
import io
import json
import unittest

from glm_prompts import adapt_profile
from glm_tools import TOOL_DEFINITIONS


class PromptProfileTests(unittest.TestCase):
    def test_adaptation_keeps_real_schemas_and_does_not_modify_global_tools(self):
        before = copy.deepcopy(TOOL_DEFINITIONS)
        prompt, adapted = adapt_profile("astra-local", "LOCAL PROTOCOL", TOOL_DEFINITIONS)
        self.assertIn("You are GLM", prompt)
        self.assertIn("LOCAL PROTOCOL", prompt)
        self.assertEqual(TOOL_DEFINITIONS, before)
        self.assertEqual(len(adapted), len(before))
        for original, result in zip(before, adapted):
            self.assertEqual(original["function"]["name"], result["function"]["name"])
            self.assertEqual(original["function"]["parameters"], result["function"]["parameters"])
            self.assertNotEqual(original["function"]["description"], result["function"]["description"])

    def test_plain_chat_advertises_no_execution_capabilities(self):
        prompt, _ = adapt_profile("astra-local", "LOCAL PROTOCOL", TOOL_DEFINITIONS, tools_enabled=False)
        self.assertIn("Tools are disabled", prompt)
        self.assertNotIn("LOCAL PROTOCOL", prompt)

    def test_minimal_profile_and_invalid_selection(self):
        prompt, definitions = adapt_profile("minimal", "minimal prompt", TOOL_DEFINITIONS)
        self.assertEqual(prompt, "minimal prompt")
        self.assertEqual(definitions, TOOL_DEFINITIONS)
        with self.assertRaises(ValueError):
            adapt_profile("../../upstream", "unused", TOOL_DEFINITIONS)

    def test_show_prompt_exposes_the_system_and_real_web_schemas_without_model_load(self):
        from agent_glm import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--show-prompt"]), 0)
        message = json.loads(output.getvalue())
        self.assertEqual(message["role"], "system")
        self.assertIn("working web access", message["content"])
        names = {item["function"]["name"] for item in message["tools"]}
        self.assertIn("web_fetch", names)
        self.assertIn("web_search", names)

    def test_show_prompt_without_tools_does_not_advertise_web_execution(self):
        from agent_glm import main
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.assertEqual(main(["--show-prompt", "--no-tools"]), 0)
        message = json.loads(output.getvalue())
        self.assertNotIn("tools", message)
        self.assertNotIn("working web access", message["content"])


if __name__ == "__main__":
    unittest.main()
