import re
from pathlib import Path

import yaml
from django.conf import settings
from django.test import SimpleTestCase

from maps.agent_contract import get_tool_manifest


PROJECT_ROOT = Path(__file__).resolve().parent.parent
SKILL_ROOT = PROJECT_ROOT / "skills" / "unconscious-network"
SKILL_PATH = SKILL_ROOT / "SKILL.md"
OPENAI_METADATA_PATH = SKILL_ROOT / "agents" / "openai.yaml"


def read_skill():
    text = SKILL_PATH.read_text(encoding="utf-8")
    match = re.fullmatch(r"---\n(?P<frontmatter>.*?)\n---\n(?P<body>.*)", text, re.DOTALL)
    if match is None:
        raise AssertionError("SKILL.md must contain YAML frontmatter followed by Markdown.")
    return yaml.safe_load(match.group("frontmatter")), match.group("body"), text


class SkillPackageTests(SimpleTestCase):
    def test_skill_frontmatter_and_package_layout(self):
        frontmatter, body, _ = read_skill()

        self.assertEqual(set(frontmatter), {"name", "description"})
        self.assertEqual(frontmatter["name"], SKILL_ROOT.name)
        self.assertRegex(frontmatter["name"], r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
        self.assertLessEqual(len(frontmatter["name"]), 64)
        self.assertTrue(frontmatter["description"].strip())
        self.assertLessEqual(len(frontmatter["description"]), 1024)
        self.assertNotIn("TODO", body)
        self.assertTrue(OPENAI_METADATA_PATH.is_file())

    def test_openai_metadata_declares_native_mcp_dependency(self):
        metadata = yaml.safe_load(OPENAI_METADATA_PATH.read_text(encoding="utf-8"))
        interface = metadata["interface"]
        dependencies = metadata["dependencies"]["tools"]

        self.assertEqual(set(metadata), {"interface", "dependencies", "policy"})
        self.assertEqual(interface["display_name"], "Unconscious Network")
        self.assertTrue(25 <= len(interface["short_description"]) <= 64)
        self.assertIn("$unconscious-network", interface["default_prompt"])
        self.assertEqual(len(dependencies), 1)
        dependency = dependencies[0]
        self.assertEqual(
            set(dependency),
            {"type", "value", "description", "transport", "url"},
        )
        self.assertEqual(dependency["type"], "mcp")
        self.assertEqual(dependency["value"], "unconscious-network")
        self.assertTrue(dependency["description"].strip())
        self.assertEqual(dependency["transport"], "streamable_http")
        self.assertEqual(dependency["url"], settings.MCP_RESOURCE_URL)
        self.assertIs(metadata["policy"]["allow_implicit_invocation"], True)

    def test_skill_covers_current_manifest_without_client_side_fallbacks(self):
        _, _, skill_text = read_skill()
        missing_tools = [
            tool["name"]
            for tool in get_tool_manifest()["tools"]
            if f'`{tool["name"]}`' not in skill_text
        ]

        self.assertEqual(missing_tools, [])

        normalized = skill_text.casefold()
        self.assertRegex(normalized, r"native client .* authentication")
        self.assertIn("never request or handle credentials", normalized)
        self.assertIn("construct direct http requests", normalized)
        self.assertIn("token-based fallback", normalized)

        normalized_without_link_targets = re.sub(
            r"\]\(https?://[^)]+\)",
            "]()",
            normalized,
        )
        forbidden_fragments = (
            "authorization:",
            "access_token",
            "refresh_token",
            "client_secret",
            "code_verifier",
            "bearer_token_env_var",
            "bearer ",
            "/o/token",
            "curl ",
            "requests.",
            "httpx.",
            "fetch(",
            "paste your token",
            "paste an access token",
            "`confirmed`",
            "requiresconfirmation",
            'scope="',
            "read write",
        )
        for fragment in forbidden_fragments:
            with self.subTest(fragment=fragment):
                self.assertNotIn(fragment, normalized_without_link_targets)
