# Copyright (c) ONNX Project Contributors
# SPDX-License-Identifier: Apache-2.0
from pathlib import Path

from playwright.sync_api import expect

from test_navigation import BrowserTestCase


class SecurityBrowserTest(BrowserTestCase):
    def observe_policy(self):
        self.context.add_init_script("""
            window.policyViolations = [];
            document.addEventListener('securitypolicyviolation', event => {
                window.policyViolations.push({
                    directive: event.effectiveDirective,
                    blocked: event.blockedURI
                });
            });
        """)

    def test_content_pages_work_without_policy_violations(self):
        self.observe_policy()
        errors = []
        self.page.on("pageerror", lambda error: errors.append(str(error)))
        root = Path(__file__).resolve().parents[1]
        pages = [""] + [
            path.relative_to(root).as_posix()
            for path in sorted(root.rglob("*.html"))
            if 'src="/js/custom.js"' in path.read_text(encoding="utf-8")
        ]
        for path in pages:
            with self.subTest(page=path or "/"):
                errors.clear()
                self.page.goto(self.url + "/" + path + "?late-header", wait_until="load")
                expect(self.page.locator("#navigation")).to_be_attached()
                expect(self.page.locator("footer")).to_be_attached()
                expect(self.page.locator("#newsSlider a")).to_be_visible()
                self.page.wait_for_function("typeof bootstrap !== 'undefined'")
                self.assertEqual(self.page.evaluate("window.policyViolations"), [])
                self.assertEqual(errors, [])
        self.page.goto(self.url + "/getting-started.html", wait_until="load")
        expect(self.page).to_have_url(self.url + "/get-started.html")

    def test_policy_blocks_injected_scripts_handlers_and_base(self):
        self.observe_policy()
        self.page.goto(self.url + "/index.html", wait_until="load")
        self.page.evaluate("""() => {
            window.unexpectedExecution = [];
            const inline = document.createElement('script');
            inline.textContent = "window.unexpectedExecution.push('inline')";
            document.body.append(inline);
            const image = document.createElement('img');
            image.setAttribute('onerror', "window.unexpectedExecution.push('handler')");
            document.body.append(image);
            image.dispatchEvent(new Event('error'));
            const external = document.createElement('script');
            external.src = 'https://untrusted.invalid/injected.js';
            document.body.append(external);
            const base = document.createElement('base');
            base.href = 'https://untrusted.invalid/';
            document.head.append(base);
        }""")
        self.page.wait_for_function("window.policyViolations.length >= 4")
        violations = self.page.evaluate("window.policyViolations")
        self.assertEqual(self.page.evaluate("window.unexpectedExecution"), [])
        self.assertEqual(self.page.evaluate("document.baseURI"), self.url + "/index.html")
        self.assertTrue({"script-src-elem", "script-src-attr", "base-uri"}.issubset(
            {violation["directive"] for violation in violations}
        ))
        self.assertTrue(any(v["blocked"] == "https://untrusted.invalid/injected.js" for v in violations))

    def test_integrity_rejects_modified_bootstrap(self):
        self.context.route(
            "https://cdn.jsdelivr.net/npm/bootstrap@5.3.3/dist/js/bootstrap.bundle.min.js",
            lambda route: route.fulfill(
                content_type="text/javascript",
                headers={"Access-Control-Allow-Origin": "*"},
                body="window.modifiedBootstrapExecuted = true;",
            ),
        )
        messages = []
        self.page.on("console", lambda message: messages.append(message.text))
        self.page.goto(self.url + "/index.html", wait_until="load")
        self.assertFalse(self.page.evaluate("Boolean(window.modifiedBootstrapExecuted)"))
        self.assertEqual(self.page.evaluate("typeof bootstrap"), "undefined")
        self.assertTrue(any("integrity" in message.lower() for message in messages))

    def test_template_loader_rejects_cross_origin_includes(self):
        requests = []
        self.context.route(
            "https://untrusted.invalid/**",
            lambda route: (requests.append(route.request.url), route.abort()),
        )
        self.page.evaluate("""() => {
            const fragment = document.createElement('div');
            fragment.id = 'foreign-fragment';
            fragment.setAttribute('data-include-html', 'https://untrusted.invalid/partials/nav.html');
            document.body.append(fragment);
        }""")
        with self.page.expect_console_message(predicate=lambda message: "Unable to load HTML include" in message.text):
            self.page.add_script_tag(url=self.url + "/js/include-html.js")
        self.assertEqual(requests, [])
        expect(self.page.locator("#foreign-fragment")).to_be_empty()
