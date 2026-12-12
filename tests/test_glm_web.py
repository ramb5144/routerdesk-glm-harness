from email.message import Message
import io
import socket
import unittest
from unittest.mock import Mock, patch
from urllib import error, parse

import glm_web


PUBLIC = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


def page(text, kind="text/html", url="https://example.com/path/page", **extra):
    return dict(url=url, status=200, content_type=kind, text=text, truncated=False, **extra)


class Response(io.BytesIO):
    def __init__(self, body, content_type="text/plain; charset=utf-8"):
        super().__init__(body)
        self.status = 200
        self.headers = Message()
        self.headers["Content-Type"] = content_type


class PublicFetchTests(unittest.TestCase):
    def test_rejects_unsafe_urls_and_private_dns_answers(self):
        for url in ["file:///etc/passwd", "http://user:secret@example.com", "http://127.0.0.1",
                    "https://[::1]/", "http://10.0.0.2", "http://169.254.169.254",
                    "http://224.0.0.1", "http://localhost", "http://machine.local", "https://example.com/\nsecret"]:
            with self.subTest(url=url), patch.object(glm_web.socket, "getaddrinfo") as resolver:
                self.assertFalse(glm_web.web_fetch(url)["ok"])
                resolver.assert_not_called()
        mixed = PUBLIC + [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.2", 443))]
        with patch.object(glm_web.socket, "getaddrinfo", return_value=mixed):
            self.assertFalse(glm_web.web_fetch("https://public-name.example/")["ok"])

    def test_connection_uses_validated_address_without_reresolving(self):
        fake_socket = Mock()
        with patch.object(glm_web.socket, "socket", return_value=fake_socket), \
                patch.object(glm_web.socket, "getaddrinfo") as resolver:
            connection = glm_web._PinnedHTTPConnection("example.com", PUBLIC, timeout=10)
            connection.connect()
            fake_socket.connect.assert_called_once_with(("93.184.216.34", 443))
            resolver.assert_not_called()
            self.assertIs(connection.sock, fake_socket)

    def test_redirect_to_private_hostname_is_blocked_before_connection(self):
        headers = Message()
        headers["Location"] = "https://private.example/secret"
        redirect = error.HTTPError("https://example.com", 302, "redirect", headers, None)
        opener = Mock()
        opener.open.side_effect = redirect
        private = [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.7", 443))]
        with patch.object(glm_web.socket, "getaddrinfo", side_effect=[PUBLIC, private]), \
                patch.object(glm_web.request, "build_opener", return_value=opener):
            result = glm_web.web_fetch("https://example.com")
        self.assertFalse(result["ok"])
        self.assertIn("private", result["error"])
        self.assertEqual(opener.open.call_count, 1)

    def test_redirect_limit_and_byte_limit(self):
        headers = Message()
        headers["Location"] = "/again"
        opener = Mock()
        opener.open.side_effect = error.HTTPError("https://example.com", 302, "redirect", headers, None)
        with patch.object(glm_web, "_public_addresses", return_value=PUBLIC), \
                patch.object(glm_web.request, "build_opener", return_value=opener):
            result = glm_web.web_fetch("https://example.com")
        self.assertFalse(result["ok"])
        self.assertIn("Too many redirects", result["error"])
        self.assertEqual(opener.open.call_count, 6)
        opener.open.side_effect = None
        opener.open.return_value = Response(b"x" * 100)
        with patch.object(glm_web, "_public_addresses", return_value=PUBLIC), \
                patch.object(glm_web.request, "build_opener", return_value=opener), \
                patch.object(glm_web, "MAX_BYTES", 64):
            result = glm_web.web_fetch("https://example.com")
        self.assertTrue(result["ok"] and result["truncated"])
        self.assertEqual(len(result["text"]), 64)

    def test_extracts_real_text_title_and_bounded_public_links(self):
        html = "<title>Actual &amp; title</title><nav>Navigation junk</nav><script>secret()</script>"
        html += "<style>bad css</style><main><h1>Visible heading</h1><p>Real <b>page</b> text.</p>"
        html += '<a href="next">Next page</a><a href="http://127.0.0.1/">private</a>'
        html += "".join('<a href="/page{}">Link {}</a>'.format(i, i) for i in range(30)) + "</main>"
        with patch.object(glm_web, "_download", return_value=page(html)):
            result = glm_web.web_fetch("https://example.com/path/page", max_chars=80)
        self.assertTrue(result["ok"] and result["truncated"] and result["untrusted"])
        self.assertFalse(result["javascript_executed"])
        self.assertEqual(result["title"], "Actual & title")
        self.assertIn("Visible heading", result["text"])
        self.assertNotIn("Navigation junk", result["text"])
        self.assertNotIn("secret", result["text"])
        self.assertEqual(len(result["links"]), 20)
        self.assertEqual(result["links"][0], {"title": "Next page", "url": "https://example.com/path/next"})

    def test_slow_trickle_body_stops_at_elapsed_deadline(self):
        response = Mock()
        response.read1.return_value = b"x"
        response.fp.raw._sock = Mock()
        with patch.object(glm_web.time, "monotonic", side_effect=[0.0, 0.8, 1.1]):
            with self.assertRaisesRegex(TimeoutError, "time limit"):
                glm_web._read_bounded(response, deadline=1.0)
        self.assertEqual(response.read1.call_count, 2)
        self.assertAlmostEqual(response.fp.raw._sock.settimeout.call_args[0][0], 0.2)

    def test_json_and_text_supported_binary_and_network_errors_are_explicit(self):
        for kind in ["text/plain", "application/json", "application/ld+json"]:
            with self.subTest(kind=kind), patch.object(glm_web, "_download", return_value=page('{"actual":true}', kind)):
                self.assertEqual(glm_web.web_fetch("https://example.com")["text"], '{"actual":true}')
        with patch.object(glm_web, "_download", return_value=page("PDF bytes", "application/pdf")):
            self.assertIn("Unsupported content type", glm_web.web_fetch("https://example.com")["error"])
        with patch.object(glm_web, "_download", side_effect=error.URLError("offline")):
            self.assertFalse(glm_web.web_fetch("https://example.com")["ok"])
        challenge = '<title>Just a moment...</title><script src="/cdn-cgi/challenge-platform/foo"></script>'
        with patch.object(glm_web, "_download", return_value=page(challenge)):
            self.assertIn("bot challenge", glm_web.web_fetch("https://example.com")["error"])


class SearchTests(unittest.TestCase):
    def test_rss_search_uses_exact_query_and_returns_actual_results(self):
        rss = """<rss><channel>
        <item><title>Python docs</title><link>https://docs.python.org/</link><description>Actual &lt;b&gt;snippet&lt;/b&gt;.</description></item>
        <item><title>Duplicate</title><link>https://docs.python.org/</link></item>
        <item><title>Private</title><link>http://127.0.0.1/</link></item>
        <item><title>Tutorial</title><link>https://docs.python.org/3/tutorial/</link><description>Learn Python.</description></item>
        </channel></rss>"""
        with patch.object(glm_web, "_download", return_value=page(rss, "text/xml")) as download:
            result = glm_web.web_search("Python & documentation", limit=5)
        self.assertTrue(result["ok"])
        self.assertEqual(result["provider"], "Bing RSS")
        self.assertEqual([item["title"] for item in result["results"]], ["Python docs", "Tutorial"])
        self.assertEqual(result["results"][0]["snippet"], "Actual snippet.")
        sent = parse.parse_qs(parse.urlsplit(download.call_args[0][0]).query)
        self.assertEqual(sent, {"q": ["Python & documentation"], "format": ["rss"]})

    def test_blocked_or_invalid_search_never_fabricates_results(self):
        cases = [page('<form id="challenge-form">Blocked</form>'),
                 page("<html>Login required</html>"), page("not xml", "text/xml"),
                 page('<!DOCTYPE rss [<!ENTITY x "boom">]><rss><channel/></rss>', "text/xml")]
        for response in cases:
            with self.subTest(response=response), patch.object(glm_web, "_download", return_value=response):
                result = glm_web.web_search("Python documentation")
                self.assertFalse(result["ok"])
                self.assertEqual(result["results"], [])

    def test_argument_validation_happens_before_network(self):
        with patch.object(glm_web, "_download") as download:
            for query, limit in [("", 5), ("a" * 501, 5), ("query", True), ("query", 6)]:
                self.assertFalse(glm_web.web_search(query, limit)["ok"])
            self.assertFalse(glm_web.web_fetch("https://example.com", max_chars=True)["ok"])
            download.assert_not_called()


if __name__ == "__main__":
    unittest.main()
