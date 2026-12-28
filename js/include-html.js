// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

// Only load the site's own reviewed HTML fragments, never a remote template.
window.onnxIncludesReady = Promise.all(Array.from(
    document.querySelectorAll('[data-include-html]'), async function (element) {
        const path = element.getAttribute('data-include-html');
        try {
            const url = new URL(path, location.href);
            if (url.origin !== location.origin || !url.pathname.startsWith('/partials/')) {
                throw new Error('HTML includes must come from this site\'s /partials/ directory');
            }
            const response = await fetch(url, { mode: 'same-origin', redirect: 'error' });
            if (!response.ok) throw new Error('HTML include returned ' + response.status);
            element.innerHTML = await response.text();
            element.removeAttribute('data-include-html');
        } catch (error) {
            console.error('Unable to load HTML include:', path, error);
        }
    }
));
