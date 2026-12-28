# Website security

Every full HTML document declares a Content Security Policy (CSP) in its head,
after the charset and before resource loading or redirects. This provides
browser-enforced protection on GitHub Pages without a server configuration.
Shared HTML fragments inherit the policy of the page that includes them.

The policy blocks inline JavaScript, inline event handlers, `javascript:` URLs,
JavaScript string evaluation, plugins, embedded frames and changes to the base
URL. Local scripts and the existing Google Analytics and pinned Bootstrap
scripts are allowed. Inline styling remains allowed for the existing meetup
pages and layout behavior; this does not allow inline JavaScript.

The `referrer` meta tag uses `strict-origin-when-cross-origin`, which limits
cross-origin HTTPS referrers to the origin and omits referrers on HTTPS-to-HTTP
navigations.

## Maintaining resources

- Put JavaScript in `js/` and load it with `src`; avoid inline code and event
  attributes. The shared fragment loader only accepts same-origin `/partials/`
  URLs and rejects redirects.
- Bootstrap JS/CSS and Font Awesome CSS are version-pinned and have SHA-384
  integrity attributes with `crossorigin="anonymous"`. When upgrading them,
  review the new version and update both the URL and integrity value. A changed
  CDN response will be rejected by the browser.
- Google Fonts and the Google Analytics loader change independently of this
  repository and do not have fixed integrity values. Their allowed sources are
  explicit. Google Analytics connections follow Google's documented endpoints
  for use without advertising features. Enabling additional analytics features
  requires reviewing and testing their resource needs.
- Images also allow the LF AI & Data wiki and its Atlassian redirect destination
  used for meetup speaker photos.
- Keep the CSP consistent across all full HTML pages. If adding a source,
  identify why it is needed and narrow it to the relevant resource type. Keep
  the script policy free of `unsafe-inline`, `unsafe-eval`, wildcard hosts and
  broad scheme sources.

Run the dependency-free policy checks after changes:

```sh
python -m unittest discover -s tests -p test_security_policy.py -v
```

These checks also run in CI. The [browser tests](../tests/README.md) exercise
navigation and news under the real policy, check content pages for policy
violations, and verify that injected code, a changed base URL, a foreign HTML
include and a modified Bootstrap response are rejected. Test runs stub the
analytics loader to avoid sending visitor events; they do not certify every
remote analytics feature.

## Remaining hosting requirements

This repository change improves the website but does not by itself satisfy
OpenSSF Gold's `hardened_site` requirement for HTTP response headers.

GitHub Pages does not expose custom response-header configuration. The hosting
layer or a proxy must supply `Content-Security-Policy`,
`Strict-Transport-Security`, `X-Content-Type-Options: nosniff` and a restrictive
`X-Frame-Options`. A CSP `frame-ancestors` directive also belongs in an HTTP
header: browsers ignore it in an HTML meta policy. Report-only CSP and the
`sandbox` directive are likewise unsuitable for a meta tag. Do not add meta
tags that claim to implement these header-only protections.

Before enabling a header policy on all of `onnx.ai`, test each project site's
resources, including `/onnx/` documentation produced by a different repository.
The website's meta policy does not apply to those separate documents. When
both header and meta policies exist, browsers enforce both; one cannot loosen
the other.

Verify actual production responses, redirects and error pages before claiming
that the badge's website-header criterion is met.

References:

- [ONNX OpenSSF Gold criteria](https://www.bestpractices.dev/en/projects/3313/gold#hardened_site)
- [MDN Content Security Policy](https://developer.mozilla.org/en-US/docs/Web/HTTP/Reference/Headers/Content-Security-Policy)
- [Google Analytics CSP requirements](https://developers.google.com/tag-platform/security/guides/csp)
- [GitHub Pages header configuration discussion](https://github.com/orgs/community/discussions/54257)
