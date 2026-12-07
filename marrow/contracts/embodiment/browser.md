# embodiment/browser.py

**Purpose:** Automate web navigation, JS execution, AXTree/Set-of-Mark DOM inspection, clicks, typing, and PNG screenshots via headless Chromium CDP or pure-Python DOM.

**Signature:**
- `chromium_available()`
- `BrowserSession(sandbox_root, backend="auto", allow_private=False, timeout=15.0)`

**Inputs:** Confined sandbox root, backend choice (`auto`, `chromium`, `offline`), SSRF private flag, target URLs, CSS selectors, `mark_id`, and viewport coordinates.

**Outputs:** Page titles, HTML/text content, interactive Set-of-Mark elements, AXTree nodes, JS results, and verified PNG screenshots.

**Failure modes:** Disallowed URLs raise `PermissionError`; missing targets raise `KeyError`; process crashes or CDP timeouts raise `RuntimeError`/`TimeoutError`.

**Invariant:** Browser sessions validate every destination URL via `validate_public_url` and terminate Chromium process groups + temporary profiles cleanly on exit.
