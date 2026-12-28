# Maintaining the ONNX website

This repository serves `https://onnx.ai/` as static HTML on GitHub Pages.
Shared navigation, footer and partner fragments live in `partials/` and are
loaded by `js/include-html.js`. Project documentation under paths such as
`/onnx/` is published separately; a change here does not update those pages.

## Why the website hardening exists

The December 2026 hardening work addressed protections that can be implemented
in this repository while preparing for OpenSSF Gold's `hardened_site` criterion.
See [website security](docs/website-security.md) for the policy rationale,
resource exceptions, references and remaining hosting work.

Each full HTML document has an early Content Security Policy (CSP) meta tag
and an explicit referrer policy. Inline scripts were moved to local files so
the CSP can reject inline JavaScript and unapproved script sources. A local
fragment loader replaced the third-party HTML-include script, and the pinned
Bootstrap and Font Awesome assets received Subresource Integrity checks.

These are browser protections, not evidence that the full Gold requirement is
met. HSTS, X-Content-Type-Options, X-Frame-Options and the required HTTP CSP
header still need hosting/proxy configuration and production verification.
Do not represent HTML meta tags as implementing header-only protections such
as `frame-ancestors`, or mark `hardened_site` met based only on repository code.

## Preserve these decisions when updating pages

- Keep CSP after the charset and before resource loading or redirects on every
  full HTML document. Keep it consistent across pages; included fragments
  inherit their containing document's policy.
- Put JavaScript in `js/` and load it with `src`. Use event listeners and normal
  links/buttons instead of inline handlers or `javascript:` URLs. Keep script
  sources free of `unsafe-inline`, `unsafe-eval`, wildcard hosts and broad
  scheme sources. Inline CSS remains allowed for existing meetup styles and
  layout behavior; this is a separate, documented compatibility decision.
- Update a pinned CDN URL and its integrity value together. Preserve
  `crossorigin="anonymous"`. Google Fonts and the changing Google Analytics
  loader have explicit source allowances instead of fixed integrity hashes.
  Review and document any new resource source or analytics capability.
- Keep HTML includes restricted to same-origin `/partials/` paths and reject
  redirects. Code that needs shared elements must wait for
  `window.onnxIncludesReady`; a timer or `DOMContentLoaded` alone does not
  establish that fetched fragments are available.
- Use root-relative shared resource and news URLs so nested meetup pages work.
  Escape values interpolated into CSS selectors and handle the `/` route and
  `404.html`; both previously produced invalid navigation selectors.
- When changing one of these decisions, update
  [website security](docs/website-security.md) and its regression checks with
  the reason and any compatibility tradeoff. Keep deployment-specific header
  policies coordinated with the HTML policy and other project sites.

## Validation and contributions

Run the dependency-free policy checks after changing HTML or resource policy:

```sh
python -m unittest discover -s tests -p test_security_policy.py -v
```

For changes to CSP, JavaScript, CDN assets, includes or navigation, also run the
Playwright suite following [tests/README.md](tests/README.md):

```sh
python -m unittest discover -s tests -v
```

Exercise both desktop and mobile layouts and delayed fragment loading. Keep
analytics collection suppressed during tests. A successful local test is not
a check of production HTTP headers; report those validations separately.

Create commits with a DCO sign-off (`git commit -s`).
