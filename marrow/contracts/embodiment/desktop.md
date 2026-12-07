# embodiment/desktop.py

**Purpose:** Inspect active Linux D-Bus/AT-SPI2 desktop sessions, ground GUI widgets via Set-of-Mark coordinates, and dispatch policy-gated GUI interactions.

**Signature:**
- `build_uinput_setup_packet(name="marrow-virtual-hid", vendor=0x1D6B, product=0x0104, version=1)`
- `probe_uinput_capabilities()`
- `probe_desktop_capabilities()`
- `extract_set_of_mark(widgets, width=800, height=600)`
- `DesktopSession(sandbox_root, mode="sandbox_gui", width=640, height=480)`

**Inputs:** Widget descriptors, policy mode (`readonly`, `dry_run`, `sandbox_gui`, `live`), click coordinates/`mark_id`, text input, hotkeys, and notification messages.

**Outputs:** Host desktop/DBus/AT-SPI probe dicts, indexed Set-of-Mark targets, PPM framebuffer snapshots, and audited GUI event records.

**Failure modes:** Out-of-bounds widget boxes raise `ValueError`; mutating calls in `readonly` mode raise `PermissionError`; unknown widgets raise `KeyError`.

**Invariant:** Live OS notifications and cursor/keystroke effects never fire in `readonly`, `dry_run`, or `sandbox_gui` modes.
