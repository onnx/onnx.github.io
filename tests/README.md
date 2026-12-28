# Browser regression checks

Serve and exercise the actual website with Playwright:

```sh
python -m pip install playwright
python -m playwright install chromium
python -m unittest discover -s tests -v
```

The tests start their own local HTTP server. Network access is needed for the
website's existing CDN resources. The analytics loader is replaced with an
empty response so tests do not send visitor events. No test dependencies are
shipped to the website.

Both an immediately available navigation template and a delayed HTML include
are exercised, since initialization must work in either loading order.

Security tests exercise all content pages with the HTML CSP active, reject
injected scripts/event handlers and base URLs, and verify that a modified
Bootstrap response fails its integrity check. They also check that the local
fragment loader rejects cross-origin templates.

For the dependency-free checks used in CI, run:

```sh
python -m unittest discover -s tests -p test_security_policy.py -v
```

To use an already installed Chrome or Edge, set `BROWSER_CHANNEL` to `chrome` or
`msedge`; the browser-install command is then unnecessary.
