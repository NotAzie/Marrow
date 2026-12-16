"""Contract tests for senses/. One TestCase per module; contracts/senses/."""

import json
import subprocess
import sys
import threading
import time
import unittest
from unittest import mock

from marrow.tests import support


class TestFs(unittest.TestCase):
    def test_read_is_read_only(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            target = root / "note.txt"
            target.write_text("hello")
            before = target.read_text()
            self.assertEqual(fs.read(str(target)), "hello")
            self.assertEqual(target.read_text(), before)
            self.assertEqual(sorted(entry.name for entry in root.iterdir()), ["note.txt"])

    def test_path_outside_sandbox_is_refused(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            with self.assertRaises(PermissionError):
                fs.read(str(root / ".." / "escaped.txt"))
            with self.assertRaises(PermissionError):
                fs.list("/")

    def test_stat_reports_size_and_type(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            target = root / "note.txt"
            target.write_text("hello")
            info = fs.stat(str(target))
            self.assertEqual(info["size"], 5)
            self.assertEqual(info["type"], "file")
            self.assertIsInstance(info["mtime"], float)
            self.assertEqual(fs.stat(str(root))["type"], "dir")

    def test_list_is_sorted_with_types(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            (root / "b.txt").write_text("b")
            (root / "a").mkdir()
            self.assertEqual(
                fs.list(str(root)),
                [{"name": "a", "type": "dir"}, {"name": "b.txt", "type": "file"}],
            )

    def test_relative_path_resolves_inside_sandbox(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            (root / "note.txt").write_text("relative")
            self.assertEqual(fs.read("note.txt"), "relative")

    def test_missing_path_raises_file_not_found(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            with self.assertRaises(FileNotFoundError):
                fs.read(str(root / "absent.txt"))
            with self.assertRaises(FileNotFoundError):
                fs.list(str(root / "absent-dir"))

    def test_undecodable_bytes_propagate_without_text(self):
        from marrow.senses import fs
        with support.temp_dir() as root:
            (root / "raw.bin").write_bytes(b"\xff\xfe\x00")
            with self.assertRaises(UnicodeDecodeError):
                fs.read(str(root / "raw.bin"))


class TestWeb(unittest.TestCase):
    def test_non_http_scheme_is_refused_without_a_request(self):
        from marrow.senses.web import fetch
        with self.assertRaises(ValueError):
            fetch("file:///etc/passwd")

    def test_body_over_cap_is_refused(self):
        from marrow.senses.web import fetch
        with self.assertRaises(ValueError):
            fetch("https://example.com/" + "a" * 10000)

    def test_oversized_url_is_refused_without_a_request(self):
        from marrow.senses.web import fetch
        with self.assertRaises(ValueError):
            fetch("https://example.com/" + "a" * 3000)


class TestWebAgainstALocalServer(unittest.TestCase):
    """All four limits, checked against 127.0.0.1: no network leaves the machine."""

    @classmethod
    def setUpClass(cls):
        import threading
        from http.server import BaseHTTPRequestHandler, HTTPServer

        from marrow.senses import web

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                routes = {
                    "/ok": (200, "text/plain; charset=utf-8", b"hello web"),
                    "/json": (200, "application/json", b'{"ok": true}'),
                    "/binary": (200, "application/octet-stream", b"\x00\x01"),
                    "/big": (200, "text/plain", b"a" * (web.MAX_BYTES + 1)),
                    "/missing": (404, "text/plain", b"nope"),
                }
                status, content_type, body = routes.get(self.path, (500, "text/plain", b"?"))
                self.send_response(status)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def test_text_body_is_returned(self):
        from marrow.senses.web import fetch
        self.assertEqual(fetch(self.base + "/ok"), "hello web")

    def test_json_body_is_returned(self):
        from marrow.senses.web import fetch
        self.assertEqual(json.loads(fetch(self.base + "/json")), {"ok": True})

    def test_non_text_content_type_is_refused(self):
        from marrow.senses.web import fetch
        with self.assertRaises(ValueError):
            fetch(self.base + "/binary")

    def test_body_over_cap_is_refused(self):
        from marrow.senses.web import fetch, MAX_BYTES
        with self.assertRaises(ValueError):
            fetch(self.base + "/big")
        self.assertGreater(MAX_BYTES, 0)

    def test_non_2xx_status_raises(self):
        from urllib.error import HTTPError
        from marrow.senses.web import fetch
        with self.assertRaises(HTTPError) as caught:
            fetch(self.base + "/missing")
        caught.exception.close()  # the 404 body was never handed out; close it here


class _FakeResponse:
    def __init__(self, body):
        self.body = body

    def read(self, n=-1):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestPapers(unittest.TestCase):
    def test_http_429_retries_only_the_rate_limited_status(self):
        import io
        import urllib.error
        from unittest import mock
        from marrow.senses import papers

        request = urllib.request.Request(
            "https://export.arxiv.org/api/query",
            headers={"User-Agent": papers.USER_AGENT},
        )
        errors = [
            urllib.error.HTTPError(
                request.full_url,
                429,
                "Too Many Requests",
                {},
                io.BytesIO(b"rate limited"),
            )
            for _ in range(2)
        ]
        clock = [0.0]

        def sleep(seconds):
            clock[0] += seconds

        with mock.patch.object(papers.time, "monotonic", side_effect=lambda: clock[0]), \
             mock.patch.object(papers.time, "sleep", side_effect=sleep) as sleep_mock, \
             mock.patch("marrow.senses.papers.urllib.request.urlopen",
                        side_effect=[*errors, mock.MagicMock(
                            __enter__=mock.MagicMock(
                                return_value=mock.MagicMock(read=mock.MagicMock(return_value=b"<feed/>"))
                            )
                        )]):
            with mock.patch.object(papers, "_last_request", None):
                body = papers._get(
                    "https://export.arxiv.org/api/query",
                    "application/atom+xml",
                )

        self.assertEqual(body, b"<feed/>")
        self.assertEqual([call.args[0] for call in sleep_mock.call_args_list], [3.0, 3.0])
        self.assertTrue(all(error.fp.closed for error in errors))

    def test_http_errors_other_than_429_are_not_retried(self):
        import io
        import urllib.error
        from unittest import mock
        from marrow.senses import papers

        request = urllib.request.Request("https://export.arxiv.org/api/query")
        error = urllib.error.HTTPError(
            request.full_url, 503, "Unavailable", {}, io.BytesIO(b"try later"),
        )
        with mock.patch.object(papers, "_last_request", None), \
             mock.patch.object(papers, "_respect_rate_limit"), \
             mock.patch.object(papers.time, "sleep") as sleep, \
             mock.patch.object(papers.urllib.request, "urlopen", side_effect=error) as urlopen:
            with self.assertRaises(urllib.error.HTTPError) as caught:
                papers._get(request.full_url, "application/atom+xml")

        self.assertIs(caught.exception, error)
        self.assertEqual(urlopen.call_count, 1)
        sleep.assert_not_called()
        self.assertEqual(caught.exception.read(), b"try later")
        caught.exception.close()

    def test_search_page_requests_the_requested_offset(self):
        from urllib.parse import parse_qs, urlparse
        from unittest import mock
        from marrow.senses import papers

        atom = (
            '<feed xmlns="http://www.w3.org/2005/Atom">'
            '<entry><id>https://arxiv.org/abs/2412.12345v1</id></entry></feed>'
        ).encode()
        with mock.patch.object(papers, "_get", return_value=atom) as get:
            ids = papers.search_page('"intrinsic motivation"', 10)
        query = parse_qs(urlparse(get.call_args.args[0]).query)
        self.assertEqual(query["start"], ["10"])
        self.assertEqual(ids, ["2412.12345v1"])

    def setUp(self):
        from marrow.senses import papers
        self.papers = papers
        papers._last_request = None  # every test starts outside the rate window

    def test_search_returns_arxiv_ids(self):
        ids = self.papers.search("drive reduction")
        self.assertTrue(ids, "arXiv returned no ids; this test needs the network")
        self.assertTrue(all(isinstance(i, str) and (self.papers._NEW_ID.match(i) or self.papers._OLD_ID.match(i)) for i in ids))

    def test_non_arxiv_id_is_refused_before_any_request(self):
        for bad in ("https://example.com/paper.pdf", "2401.012", "2401.012345", "not-an-id", "", None, 2401):
            with self.subTest(id=bad):
                with self.assertRaises(ValueError):
                    self.papers.fetch(bad)
        self.assertIsNone(self.papers._last_request, "no request may be sent for a bad id")

    def test_malformed_queries_are_refused(self):
        for bad in ("", "   ", None, 7):
            with self.subTest(q=bad):
                with self.assertRaises(ValueError):
                    self.papers.search(bad)
        self.assertIsNone(self.papers._last_request)

    def test_rate_limit_refuses_locally_without_a_request(self):
        self.papers._respect_rate_limit()
        with mock.patch.object(self.papers.urllib.request, "urlopen", side_effect=AssertionError("request sent")):
            with self.assertRaises(RuntimeError):
                self.papers.search("drive reduction")

    def test_non_pdf_payload_is_refused(self):
        with mock.patch.object(self.papers.urllib.request, "urlopen", return_value=_FakeResponse(b"<html>nope</html>")):
            with self.assertRaises(ValueError):
                self.papers.fetch("2401.01234")

    def test_fetch_requests_the_pdf_for_the_given_id(self):
        seen = {}

        def fake_urlopen(request, timeout):
            seen["url"] = request.full_url
            seen["timeout"] = timeout
            return _FakeResponse(b"%PDF-1.4 fake")

        with mock.patch.object(self.papers.urllib.request, "urlopen", fake_urlopen):
            self.assertEqual(self.papers.fetch(" 2401.01234v2 "), b"%PDF-1.4 fake")
        self.assertEqual(seen["url"], "https://arxiv.org/pdf/2401.01234v2")
        self.assertGreater(seen["timeout"], 0)


class TestUser(unittest.TestCase):
    def test_reply_and_inbox_replacement_sync_the_parent_directory(self):
        from unittest import mock
        from marrow.senses import user

        with support.isolated_store() as root:
            with mock.patch.object(
                user,
                "fsync_directory",
                wraps=user.fsync_directory,
            ) as sync:
                user.reply("queued")
            sync.assert_called_once_with(root)

            (root / "inbox.json").write_text(json.dumps([
                {"id": "message-1", "text": "hello", "read": False},
            ]), encoding="utf-8")
            from marrow import storage
            with mock.patch.object(
                storage,
                "fsync_directory",
                wraps=storage.fsync_directory,
            ) as sync:
                user.pending()
            sync.assert_called_once_with(root)

    def test_pending_with_nothing_waiting_is_an_empty_list(self):
        from marrow.senses.user import pending
        with support.isolated_store():
            self.assertEqual(pending(), [])

    def test_empty_reply_is_rejected(self):
        from marrow.senses.user import reply
        with support.isolated_store():
            with self.assertRaises(ValueError):
                reply("")
            with self.assertRaises(ValueError):
                reply("   ")
            with self.assertRaises(TypeError):
                reply(None)

    def test_pending_returns_messages_oldest_first_and_marks_them_read(self):
        from marrow.senses.user import pending
        with support.isolated_store() as root:
            (root / "inbox.json").write_text(json.dumps([
                {"id": "msg-2", "text": "second", "read": False},
                {"id": "msg-1", "text": "first", "read": False},
            ]))
            self.assertEqual([message["id"] for message in pending()], ["msg-2", "msg-1"])
            self.assertEqual(pending(), [])

    def test_concurrent_pending_calls_consume_each_message_once(self):
        from marrow.senses import user

        with support.isolated_store() as root:
            (root / "inbox.json").write_text(json.dumps([
                {"id": "message-1", "text": "hello", "read": False},
            ]), encoding="utf-8")
            original_load = user._load
            first_loaded = threading.Event()
            release_first = threading.Event()
            second_started = threading.Event()
            calls = 0
            calls_lock = threading.Lock()

            def delayed_load(path):
                nonlocal calls
                messages = original_load(path)
                with calls_lock:
                    calls += 1
                    is_first = calls == 1
                if is_first:
                    first_loaded.set()
                    if not release_first.wait(5):
                        raise TimeoutError("test did not release first inbox reader")
                return messages

            results = {}
            with mock.patch.object(user, "_load", side_effect=delayed_load):
                first = threading.Thread(target=lambda: results.setdefault("first", user.pending()))
                first.start()
                self.assertTrue(first_loaded.wait(5))

                def read_second():
                    second_started.set()
                    results["second"] = user.pending()

                second = threading.Thread(target=read_second)
                second.start()
                self.assertTrue(second_started.wait(5))
                time.sleep(0.05)
                release_first.set()
                first.join(5)
                second.join(5)

            self.assertFalse(first.is_alive())
            self.assertFalse(second.is_alive())
            self.assertEqual(
                [message["id"] for result in results.values() for message in result],
                ["message-1"],
            )
            self.assertEqual(user.pending(), [])

    def test_reply_is_durable_and_gets_a_distinct_id(self):
        from marrow.senses.user import reply
        with support.isolated_store() as root:
            first = reply("one")
            second = reply("two")
            self.assertNotEqual(first, second)
            delivered = [json.loads(line) for line in (root / "outbox.jsonl").read_text().splitlines()]
            self.assertEqual([record["text"] for record in delivered], ["one", "two"])
            self.assertEqual([record["id"] for record in delivered], [first, second])

    def test_concurrent_replies_keep_unique_delivery_ids_and_all_records(self):
        script = (
            "import sys\n"
            "from marrow.senses.user import reply\n"
            "worker = sys.argv[1]\n"
            "for index in range(8):\n"
            "    print(reply(f'{worker} message {index}'))\n"
        )
        with support.isolated_store() as root:
            processes = [
                subprocess.Popen(
                    [sys.executable, "-c", script, str(worker)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for worker in range(8)
            ]
            results = [process.communicate(timeout=30) for process in processes]
            failures = [
                (process.returncode, stderr)
                for process, (_, stderr) in zip(processes, results)
                if process.returncode != 0
            ]
            ids = [line for stdout, _ in results for line in stdout.splitlines()]
            records = [
                json.loads(line)
                for line in (root / "outbox.jsonl").read_text(encoding="utf-8").splitlines()
            ]

        self.assertEqual(failures, [])
        self.assertEqual(len(records), 64)
        self.assertEqual(len(set(ids)), 64)
        self.assertEqual({record["id"] for record in records}, set(ids))
        self.assertEqual(
            set(ids),
            {f"out-{index}" for index in range(1, 65)},
        )


if __name__ == "__main__":
    unittest.main()
