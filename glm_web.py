"""Bounded public-web tools. Pages are untrusted data; JavaScript is never run."""

import http.client
from html.parser import HTMLParser
import ipaddress
import re
import socket
import time
from urllib import error, parse, request
from xml.etree import ElementTree


MAX_BYTES = 1024 * 1024
TIMEOUT = 10
MAX_REDIRECTS = 5
SEARCH_URL = "https://www.bing.com/search"
HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; LocalGLMWeb/1.0)",
           "Accept-Encoding": "identity", "Accept": "text/html,application/json,text/plain;q=0.9,*/*;q=0.1"}


def _normalize_url(url):
    if not isinstance(url, str) or not url or len(url) > 8192:
        raise ValueError("URL must be a nonempty string of at most 8192 characters.")
    if any(ord(char) < 33 or ord(char) == 127 for char in url):
        raise ValueError("URL cannot contain whitespace or control characters.")
    parts = parse.urlsplit(url)
    if parts.scheme.lower() not in {"http", "https"} or not parts.hostname:
        raise ValueError("Only public HTTP and HTTPS URLs are supported.")
    if parts.username is not None or parts.password is not None:
        raise ValueError("URLs containing credentials are not supported.")
    host = parts.hostname.rstrip(".").encode("idna").decode("ascii")
    if not host or "%" in host or host == "localhost" or host.endswith((".localhost", ".local")):
        raise ValueError("Local network URLs are not supported.")
    port = parts.port
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Invalid URL port.")
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        pass
    else:
        if not address.is_global or address.is_multicast:
            raise ValueError("Private, loopback, and reserved IP addresses are not supported.")
    authority = "[{}]".format(host) if ":" in host else host
    if port is not None:
        authority += ":" + str(port)
    path = parse.quote(parts.path or "/", safe="/%:@!$&'()*+,;=-._~")
    query = parse.quote(parts.query, safe="/%?:@!$&'()*+,;=-._~")
    return parse.urlunsplit((parts.scheme.lower(), authority, path, query, ""))


def _public_addresses(url):
    parts = parse.urlsplit(url)
    port = parts.port or (443 if parts.scheme == "https" else 80)
    addresses = socket.getaddrinfo(parts.hostname, port, type=socket.SOCK_STREAM)
    if not addresses:
        raise ValueError("The URL hostname has no usable addresses.")
    for _, _, _, _, sockaddr in addresses:
        address = ipaddress.ip_address(sockaddr[0])
        if not address.is_global or address.is_multicast:
            raise ValueError("The hostname resolves to a private or reserved address; request refused.")
    return sorted(addresses, key=lambda item: item[0] != socket.AF_INET)


def _connect(addresses, timeout):
    deadline = time.monotonic() + timeout
    last_error = TimeoutError("Connection timed out.")
    for family, socktype, protocol, _, sockaddr in addresses:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sock = socket.socket(family, socktype, protocol)
        try:
            sock.settimeout(remaining)
            sock.connect(sockaddr)
            return sock
        except OSError as exc:
            sock.close()
            last_error = exc
    raise last_error


class _PinnedHTTPConnection(http.client.HTTPConnection):
    def __init__(self, host, addresses, **kwargs):
        self.addresses = addresses
        super().__init__(host, **kwargs)

    def connect(self):
        self.sock = _connect(self.addresses, self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    def __init__(self, host, addresses, **kwargs):
        self.addresses = addresses
        super().__init__(host, **kwargs)

    def connect(self):
        sock = _connect(self.addresses, self.timeout)
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self.host)
        except BaseException:
            sock.close()
            raise


class _PinnedHTTPHandler(request.HTTPHandler):
    def __init__(self, addresses):
        super().__init__()
        self.addresses = addresses

    def http_open(self, req):
        return self.do_open(lambda host, **kw: _PinnedHTTPConnection(host, self.addresses, **kw), req)


class _PinnedHTTPSHandler(request.HTTPSHandler):
    def __init__(self, addresses):
        super().__init__()
        self.addresses = addresses

    def https_open(self, req):
        return self.do_open(lambda host, **kw: _PinnedHTTPSConnection(host, self.addresses, **kw), req)


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def _read_bounded(response, deadline):
    chunks, size = [], 0
    while size <= MAX_BYTES:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Web download exceeded the time limit.")
        raw = getattr(getattr(response, "fp", None), "raw", None)
        sock = getattr(raw, "_sock", None)
        if sock is not None:
            sock.settimeout(remaining)
        # HTTPResponse.read1 performs at most one underlying read, so a peer
        # trickling bytes cannot keep one large read alive past our deadline.
        chunk = response.read1(min(65536, MAX_BYTES + 1 - size))
        if not chunk:
            break
        chunks.append(chunk)
        size += len(chunk)
    return b"".join(chunks)


def _download(url):
    current = _normalize_url(url)
    deadline = time.monotonic() + TIMEOUT
    for redirects in range(MAX_REDIRECTS + 1):
        # Validate every DNS answer, then pin the socket to those addresses so a
        # second resolution cannot redirect the connection into a private network.
        addresses = _public_addresses(current)
        opener = request.build_opener(request.ProxyHandler({}), _NoRedirect(),
                                      _PinnedHTTPHandler(addresses), _PinnedHTTPSHandler(addresses))
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Web request exceeded the time limit.")
        try:
            response = opener.open(request.Request(current, headers=HEADERS), timeout=remaining)
        except error.HTTPError as exc:
            location, status = exc.headers.get("Location"), exc.code
            if exc.fp is not None:
                exc.close()
            if status in {301, 302, 303, 307, 308} and location:
                if redirects == MAX_REDIRECTS:
                    raise ValueError("Too many redirects (maximum {}).".format(MAX_REDIRECTS))
                current = _normalize_url(parse.urljoin(current, location))
                continue
            raise ValueError("HTTP {} while fetching the URL.".format(status)) from None
        with response:
            encoding = response.headers.get("Content-Encoding", "identity").lower()
            if encoding not in {"", "identity"}:
                raise ValueError("Server returned unsupported compressed content: " + encoding)
            body = _read_bounded(response, deadline)
            charset = response.headers.get_content_charset() or "utf-8"
            try:
                text = body[:MAX_BYTES].decode(charset, errors="replace")
            except LookupError:
                text = body[:MAX_BYTES].decode("utf-8", errors="replace")
            return {"url": current, "status": response.status,
                    "content_type": response.headers.get_content_type(),
                    "text": text, "truncated": len(body) > MAX_BYTES}
    raise ValueError("Redirect handling failed.")


def _clean(text):
    return "\n".join(line.strip() for line in re.sub(r"[^\S\n]+", " ", text).splitlines() if line.strip())


class _PageParser(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "form"}
    BLOCK = {"p", "div", "main", "article", "section", "br", "li", "h1", "h2", "h3", "h4", "tr"}

    def __init__(self, base_url):
        super().__init__(convert_charrefs=True)
        self.base_url = base_url
        self.parts, self.title_parts, self.links, self.skip = [], [], [], []
        self.in_title, self.anchor = False, None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag in self.SKIP:
            self.skip.append(tag)
        if self.skip:
            return
        if tag == "title":
            self.in_title = True
        if tag in self.BLOCK:
            self.parts.append("\n")
        if tag == "a" and attrs.get("href") and len(self.links) < 20:
            try:
                url = _normalize_url(parse.urljoin(self.base_url, attrs["href"]))
            except (ValueError, UnicodeError):
                return
            if not any(link["url"] == url for link in self.links):
                self.anchor = {"url": url, "title": ""}
                self.links.append(self.anchor)

    def handle_endtag(self, tag):
        if tag in self.skip:
            del self.skip[self.skip.index(tag):]
            return
        if self.skip:
            return
        if tag == "title":
            self.in_title = False
        if tag == "a":
            self.anchor = None
        if tag in self.BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self.skip:
            return
        if self.in_title:
            self.title_parts.append(data)
        else:
            self.parts.append(data)
        if self.anchor is not None:
            self.anchor["title"] = (self.anchor["title"] + data)[:160]


def _is_challenge(html):
    lower = html.lower()
    return (any(marker in lower for marker in ("anomaly.js", "anomaly-modal", 'id="challenge-form"',
                                               "unfortunately, bots use duckduckgo"))
            or ("<title>just a moment" in lower and "/cdn-cgi/challenge-platform/" in lower))


def web_fetch(url, max_chars=6000):
    """Read a public URL, returning source text and extracted links without JavaScript."""
    try:
        if type(max_chars) is not int or not 1 <= max_chars <= 16000:
            raise ValueError("max_chars must be an integer between 1 and 16000.")
        page = _download(url)
        kind = page["content_type"]
        title, links = "", []
        if kind in {"text/html", "application/xhtml+xml"}:
            if _is_challenge(page["text"]):
                raise ValueError("The website returned a bot challenge; its content was not retrieved.")
            parser = _PageParser(page["url"])
            parser.feed(page["text"])
            parser.close()
            text, title, links = _clean("".join(parser.parts)), _clean("".join(parser.title_parts)), parser.links
        elif kind.startswith("text/") or kind == "application/json" or kind.endswith("+json"):
            text = page["text"]
        else:
            raise ValueError("Unsupported content type {}. Only HTML, text, and JSON are supported; PDFs and binary files need other tools.".format(kind))
        return {"ok": True, "url": page["url"], "title": title[:300], "text": text[:max_chars],
                "links": links, "truncated": page["truncated"] or len(text) > max_chars,
                "source": "web_fetch", "untrusted": True, "javascript_executed": False}
    except (OSError, ValueError, error.URLError, http.client.HTTPException) as exc:
        return {"ok": False, "error": str(exc), "source": "web_fetch"}


def web_search(query, limit=5):
    """Read Bing's public RSS search results; no API key or remote inference needed."""
    try:
        if not isinstance(query, str) or not query.strip() or len(query) > 500:
            raise ValueError("query must contain between 1 and 500 characters.")
        if type(limit) is not int or not 1 <= limit <= 5:
            raise ValueError("limit must be an integer between 1 and 5.")
        page = _download(SEARCH_URL + "?" + parse.urlencode({"format": "rss", "q": query.strip()}))
        if page["status"] != 200 or _is_challenge(page["text"]):
            raise ValueError("Search provider returned a block or challenge page. No search results were retrieved.")
        if page["truncated"]:
            raise ValueError("Search response exceeded the download limit.")
        if page["content_type"] not in {"text/xml", "application/xml", "application/rss+xml"}:
            raise ValueError("Search provider returned an unsupported response instead of RSS.")
        if any(marker in page["text"].upper() for marker in ("<!DOCTYPE", "<!ENTITY")):
            raise ValueError("Search RSS contains unsupported entity declarations.")
        root = ElementTree.fromstring(page["text"])
        if root.tag != "rss" or root.find("channel") is None:
            raise ValueError("Search provider returned an invalid RSS structure.")
        results, seen = [], set()
        for item in root.findall("./channel/item"):
            title = _clean(item.findtext("title", ""))
            try:
                url = _normalize_url(item.findtext("link", "").strip())
            except (ValueError, UnicodeError):
                continue
            if not title or url in seen:
                continue
            seen.add(url)
            snippet = _PageParser(url)
            snippet.feed(item.findtext("description", ""))
            snippet.close()
            results.append({"title": title[:200], "url": url,
                            "snippet": _clean("".join(snippet.parts))[:600]})
            if len(results) == limit:
                break
        return {"ok": True, "query": query.strip(), "results": results,
                "source": "Bing RSS", "provider": "Bing RSS", "untrusted": True, "javascript_executed": False}
    except (OSError, ValueError, error.URLError, http.client.HTTPException, ElementTree.ParseError) as exc:
        return {"ok": False, "error": str(exc), "source": "Bing RSS", "provider": "Bing RSS", "results": []}
