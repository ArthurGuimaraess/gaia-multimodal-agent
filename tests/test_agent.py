
import json
import socket
import tempfile
import unittest

from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage

import agent_components as c
from agent import build_agent


class TestCalculator(unittest.TestCase):

    def test_arithmetic(self):
        self.assertEqual(c.safe_calculate("2 + 3 * 4"), 14)

    def test_square_root(self):
        self.assertEqual(c.safe_calculate("sqrt(81)"), 9)

    def test_power(self):
        self.assertEqual(c.safe_calculate("2 ** 10"), 1024)

    def test_code_execution_blocked(self):
        with self.assertRaises(ValueError):
            c.safe_calculate("__import__('os')")

    def test_exponent_limit(self):
        with self.assertRaises(ValueError):
            c.safe_calculate("2 ** 1000")

    def test_division_by_zero(self):
        with self.assertRaises(ZeroDivisionError):
            c.safe_calculate("1 / 0")


class TestURLValidation(unittest.TestCase):

    def test_invalid_scheme(self):
        with self.assertRaises(ValueError):
            c.validate_public_url("file:///etc/passwd")

    def test_credentials_blocked(self):
        with self.assertRaises(ValueError):
            c.validate_public_url("https://user:pass@example.com")

    def test_invalid_port(self):
        with self.assertRaises(ValueError):
            c.validate_public_url("https://example.com:8080")

    def test_private_ip_blocked(self):
        with self.assertRaises(ValueError):
            c.validate_public_url("http://127.0.0.1")

    @patch.object(c.socket, "getaddrinfo")
    def test_private_dns_blocked(self, resolve):
        resolve.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM,
             6, "", ("192.168.1.1", 443))
        ]

        with self.assertRaises(ValueError):
            c.validate_public_url("https://example.com")

    @patch.object(c.socket, "getaddrinfo")
    def test_public_dns_accepted(self, resolve):
        resolve.return_value = [
            (socket.AF_INET, socket.SOCK_STREAM,
             6, "", ("8.8.8.8", 443))
        ]

        url = "https://example.com"
        self.assertEqual(c.validate_public_url(url), url)


class TestAttachments(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)
        self.file = self.root / "example.txt"
        self.file.write_text(
            "Synthetic test document.",
            encoding="utf-8"
        )

        c.GAIA_FILES = self.root
        c.downloaded_files = {"task-1": self.file}

    def test_document_read(self):
        result = json.loads(
            c.gaia_read_document.invoke(
                {"task_id": "task-1"}
            )
        )

        self.assertEqual(result["status"], "success")
        self.assertIn(
            "Synthetic test document.",
            result["content"]
        )

    def test_missing_attachment(self):
        result = json.loads(
            c.gaia_read_document.invoke(
                {"task_id": "missing"}
            )
        )

        self.assertEqual(
            result["status"], "file_unavailable"
        )

    def test_cross_task_access_denied(self):
        call = {
            "name": "gaia_read_document",
            "args": {"task_id": "task-2"}
        }

        self.assertFalse(
            c.validate_attachment_access(call, "task-1")
        )

    def test_same_task_access_allowed(self):
        call = {
            "name": "gaia_read_document",
            "args": {"task_id": "task-1"}
        }

        self.assertTrue(
            c.validate_attachment_access(call, "task-1")
        )

    def test_root_required(self):
        with self.assertRaises(ValueError):
            build_agent(
                "offline-test-key",
                {"task-1": self.file},
                lambda _: "test"
            )

    def test_external_file_rejected(self):
        with tempfile.TemporaryDirectory() as outside:
            external = Path(outside) / "outside.txt"
            external.write_text("Synthetic data")

            with self.assertRaises(ValueError):
                build_agent(
                    "offline-test-key",
                    {"task-1": external},
                    lambda _: "test",
                    attachment_root=self.root
                )


class TestAgentGraph(unittest.TestCase):

    def test_graph_initialization(self):
        graph = build_agent(
            "offline-test-key",
            {},
            lambda _: "Mock vision"
        )

        self.assertTrue(callable(graph.invoke))

    def test_mocked_final_response(self):
        graph = build_agent(
            "offline-test-key",
            {},
            lambda _: "Mock vision"
        )

        with patch.object(
            c,
            "gaia_original_invoke",
            return_value=AIMessage(content="42")
        ):
            result = graph.invoke({
                "task_id": "synthetic",
                "messages": [
                    HumanMessage(content="What is 6 * 7?")
                ]
            })

        self.assertEqual(
            result["messages"][-1].content,
            "42"
        )

    def test_mocked_tool_execution(self):
        graph = build_agent(
            "offline-test-key",
            {},
            lambda _: "Mock vision"
        )

        responses = [
            AIMessage(
                content="",
                tool_calls=[{
                    "name": "gaia_calculator",
                    "args": {"expression": "6 * 7"},
                    "id": "test-call-1",
                    "type": "tool_call"
                }]
            ),
            AIMessage(content="42")
        ]

        with patch.object(
            c,
            "gaia_original_invoke",
            side_effect=responses
        ) as mocked:

            result = graph.invoke({
                "task_id": "synthetic",
                "messages": [
                    HumanMessage(content="Calculate 6 * 7")
                ]
            })

        self.assertEqual(mocked.call_count, 2)
        self.assertEqual(
            result["messages"][-1].content, "42"
        )

        tool_messages = [
            m for m in result["messages"]
            if m.type == "tool"
        ]

        self.assertEqual(len(tool_messages), 1)

        payload = json.loads(tool_messages[0].content)
        self.assertEqual(payload["result"], 42)


if __name__ == "__main__":
    unittest.main(verbosity=2)
