# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
"""Dependency-free checks for the site's HTML security boundary."""

from __future__ import annotations

import re
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]


class Document(HTMLParser):
    def __init__(self, source):
        super().__init__()
        self.tags = []
        self.feed(source)

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))


class SecurityPolicyTest(unittest.TestCase):
    def test_all_documents_enforce_policy_before_loading_resources(self):
        policies = set()
        for path in sorted(ROOT.rglob("*.html")):
            with self.subTest(page=path.relative_to(ROOT)):
                tags = Document(path.read_text(encoding="utf-8")).tags
                if not any(tag == "head" for tag, _ in tags):
                    continue  # HTML fragments inherit their containing page's CSP.
                csp = [
                    (i, attrs["content"])
                    for i, (tag, attrs) in enumerate(tags)
                    if tag == "meta"
                    and attrs.get("http-equiv", "").lower() == "content-security-policy"
                ]
                self.assertEqual(len(csp), 1)
                index, policy = csp[0]
                policies.add(policy)
                self.assertLess(next(i for i, (tag, _) in enumerate(tags) if tag == "head"), index)
                for tag, attrs in tags[:index]:
                    self.assertNotIn(tag, ("script", "link", "style", "img", "iframe", "base"))
                    self.assertNotEqual(attrs.get("http-equiv", "").lower(), "refresh")
                directives = dict(
                    (parts[0], parts[1:])
                    for directive in policy.split(";")
                    if (parts := directive.split())
                )
                for directive, value in (
                    ("default-src", "'self'"),
                    ("base-uri", "'none'"),
                    ("object-src", "'none'"),
                    ("frame-src", "'none'"),
                    ("script-src-attr", "'none'"),
                ):
                    self.assertEqual(directives[directive], [value])
                for directive in ("script-src", "script-src-elem"):
                    for source in directives.get(directive, []):
                        self.assertTrue(source == "'self'" or source.startswith("https://"))
                        self.assertNotIn("*", source)
                # These directives cannot be enforced by an HTML meta policy.
                self.assertFalse({"frame-ancestors", "sandbox", "report-uri"} & directives.keys())
                self.assertTrue(any(
                    tag == "meta" and attrs.get("name") == "referrer"
                    and attrs.get("content") == "strict-origin-when-cross-origin"
                    for tag, attrs in tags
                ))
        self.assertEqual(len(policies), 1, "Keep the policy consistent across full HTML documents")

    def test_scripts_are_external_and_versioned_cdn_assets_have_integrity(self):
        for path in sorted(ROOT.rglob("*.html")):
            for tag, attrs in Document(path.read_text(encoding="utf-8")).tags:
                with self.subTest(page=path.relative_to(ROOT), tag=tag, source=attrs.get("src")):
                    for name, value in attrs.items():
                        self.assertFalse(name.startswith("on"), "Inline event handler")
                        self.assertFalse(value and re.match(r"\s*javascript:", value, re.I))
                    if tag == "script":
                        self.assertIn("src", attrs, "Move inline code to a local script")
                        url = urlsplit(attrs["src"])
                        if not url.netloc:
                            script = ROOT / url.path.lstrip("/")
                            self.assertTrue(script.is_file(), f"Missing local script: {script}")
                        elif url.hostname != "www.googletagmanager.com":
                            self.assertRegex(attrs.get("integrity", ""), r"^sha384-[A-Za-z0-9+/]{64}$")
                            self.assertEqual(attrs.get("crossorigin"), "anonymous")
                    if tag == "link" and urlsplit(attrs.get("href", "")).hostname in {
                        "cdn.jsdelivr.net", "cdnjs.cloudflare.com"
                    }:
                        self.assertRegex(attrs.get("integrity", ""), r"^sha384-[A-Za-z0-9+/]{64}$")
                        self.assertEqual(attrs.get("crossorigin"), "anonymous")


if __name__ == "__main__":
    unittest.main()
