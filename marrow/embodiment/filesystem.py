"""Hardened reality filesystem embodiment: CAS writes, chunked reads, magic sniffing, unified patching, Merkle tree digests, and change detection. Contract: contracts/embodiment/filesystem.md"""

import hashlib
import os
import re
import time
from pathlib import Path

from marrow.storage import atomic_write_bytes, atomic_write_text, fsync_directory, mkdir_durable

_HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def _sniff_bytes(data):
    if not data:
        return "application/x-empty"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        return "audio/wav"
    if data.startswith(b"%PDF-"):
        return "application/pdf"
    if data.startswith(b"PK\x03\x04"):
        return "application/zip"
    if data.startswith(b"\x7fELF"):
        return "application/x-elf"
    if data.startswith(b"P6\n") or data.startswith(b"P6\r"):
        return "image/x-portable-pixmap"
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return "application/octet-stream"
    stripped = text.lstrip()
    if stripped.startswith(("{", "[")):
        return "application/json"
    if stripped.startswith(("<!DOCTYPE html", "<html")):
        return "text/html"
    return "text/plain"


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _apply_hunks(orig_lines, patch_lines):
    """Apply parsed unified diff hunks strictly verifying every context/deletion line."""
    result = list(orig_lines)
    idx = 0
    saw_hunk = False
    offset = 0
    while idx < len(patch_lines):
        line = patch_lines[idx]
        if line.startswith(("--- ", "+++ ", "diff ", "index ")):
            idx += 1
            continue
        m = _HUNK_RE.match(line)
        if not m:
            idx += 1
            continue
        saw_hunk = True
        old_start = int(m.group(1))
        pos = max(0, old_start - 1 + offset) if old_start > 0 else 0
        idx += 1
        new_chunk = []
        del_count = 0
        add_count = 0
        cur_pos = pos
        while idx < len(patch_lines):
            pline = patch_lines[idx]
            if pline.startswith("@@ "):
                break
            if pline.startswith("\\ No newline at end of file"):
                idx += 1
                continue
            if not pline:
                tag, body = " ", "\n"
            else:
                tag, body = pline[0], pline[1:]
            if tag == " ":
                if cur_pos >= len(result) or result[cur_pos].rstrip("\r\n") != body.rstrip("\r\n"):
                    raise ValueError(f"patch context mismatch at line {cur_pos + 1}")
                new_chunk.append(result[cur_pos])
                cur_pos += 1
                idx += 1
            elif tag == "-":
                if cur_pos >= len(result) or result[cur_pos].rstrip("\r\n") != body.rstrip("\r\n"):
                    raise ValueError(f"patch deletion mismatch at line {cur_pos + 1}")
                cur_pos += 1
                del_count += 1
                idx += 1
            elif tag == "+":
                new_chunk.append(body if body.endswith("\n") else body + "\n")
                add_count += 1
                idx += 1
            else:
                raise ValueError(f"invalid unified diff prefix {tag!r}")
        result[pos:cur_pos] = new_chunk
        offset += add_count - del_count
    if not saw_hunk:
        raise ValueError("patch contains no @@ unified diff hunks")
    return "".join(result)


class FilesystemSession:
    """Confined, atomic, CAS-guarded, Merkle-hashed filesystem embodiment."""

    def __init__(self, sandbox_root, read_only=False):
        self.root = Path(sandbox_root).resolve()
        mkdir_durable(self.root)
        self.read_only = bool(read_only)

    def confine(self, rel_path="."):
        """Resolve `rel_path` strictly inside `self.root` (rejecting symlink escapes)."""
        if not isinstance(rel_path, str):
            raise TypeError("path must be a string")
        candidate = Path(rel_path)
        if not candidate.is_absolute():
            candidate = self.root / candidate
        resolved = candidate.resolve()
        if resolved != self.root and self.root not in resolved.parents:
            raise PermissionError(f"path {rel_path!r} escapes root {self.root}")
        return resolved

    def _require_writable(self):
        if self.read_only:
            raise PermissionError("FilesystemSession is read-only")

    def stat(self, path="."):
        """Return size, mtime_ns, kind, sha256 (for files), and magic mime type."""
        target = self.confine(path)
        if not target.exists():
            raise FileNotFoundError(str(target))
        st = target.stat()
        kind = "dir" if target.is_dir() else "file" if target.is_file() else "other"
        out = {"path": str(target), "kind": kind, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
        if kind == "file":
            raw = target.read_bytes()
            out["sha256"] = _sha256_bytes(raw)
            out["mime"] = _sniff_bytes(raw[:4096])
        return out

    def read_bytes(self, path):
        target = self.confine(path)
        return target.read_bytes()

    def read(self, path, encoding="utf-8"):
        return self.read_bytes(path).decode(encoding)

    def glob(self, pattern="**/*"):
        """Return sorted relative POSIX paths matching `pattern` strictly within sandbox root."""
        out = []
        for p in sorted(self.root.glob(pattern)):
            if p.is_symlink():
                continue
            resolved = p.resolve()
            if resolved != self.root and self.root not in resolved.parents:
                continue
            out.append(resolved.relative_to(self.root).as_posix())
        return sorted(set(out))

    def search_text(self, pattern, rel_path="."):
        """Regex/literal search across confined UTF-8 files returning `(path, line, text)` matches."""
        rx = re.compile(pattern)
        base = self.confine(rel_path)
        targets = [base] if base.is_file() else [
            self.root / rel for rel in sorted(self.tree_manifest(rel_path)["files"])
        ]
        matches = []
        for t in targets:
            try:
                lines = t.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                continue
            rel = t.relative_to(self.root).as_posix()
            for lineno, line in enumerate(lines, 1):
                if rx.search(line):
                    matches.append({"path": rel, "line": lineno, "text": line})
        return matches

    def read_range(self, path, offset=0, max_bytes=65536):
        """Read a bounded byte slice cleanly with `eof`, `next_offset`, and `total_size`."""
        if offset < 0 or max_bytes < 1:
            raise ValueError("offset >= 0 and max_bytes >= 1 required")
        target = self.confine(path)
        total_size = target.stat().st_size
        with target.open("rb") as handle:
            handle.seek(int(offset))
            chunk = handle.read(int(max_bytes))
        next_off = int(offset) + len(chunk)
        return {
            "path": str(target),
            "offset": int(offset),
            "bytes": len(chunk),
            "total_size": total_size,
            "eof": next_off >= total_size,
            "next_offset": next_off,
            "data_utf8": chunk.decode("utf-8", errors="replace"),
            "mime": _sniff_bytes(chunk[:512]),
        }

    def cas_write(self, path, content, expected_sha256=None):
        """Atomically write text or bytes, enforcing optimistic SHA-256 compare-and-swap."""
        self._require_writable()
        target = self.confine(path)
        if expected_sha256 is not None:
            if expected_sha256 == "":
                if target.exists():
                    raise RuntimeError(f"CAS conflict: {path!r} already exists")
            elif not target.is_file():
                raise RuntimeError(f"CAS conflict: {path!r} missing")
            else:
                cur = _sha256_bytes(target.read_bytes())
                if cur != expected_sha256:
                    raise RuntimeError(f"CAS conflict: expected {expected_sha256}, found {cur}")
        if isinstance(content, bytes):
            atomic_write_bytes(target, content)
            raw = content
        elif isinstance(content, str):
            atomic_write_text(target, content)
            raw = content.encode("utf-8")
        else:
            raise TypeError("content must be str or bytes")
        return {"path": str(target), "bytes": len(raw), "sha256": _sha256_bytes(raw)}

    def apply_unified_patch(self, path, diff_text, expected_sha256=None):
        """Apply unified diff patch to `path` atomically with strict hunk context verification."""
        self._require_writable()
        target = self.confine(path)
        if not target.is_file():
            raise FileNotFoundError(str(target))
        raw = target.read_bytes()
        cur_sha = _sha256_bytes(raw)
        if expected_sha256 is not None and cur_sha != expected_sha256:
            raise RuntimeError(f"CAS conflict before patch: expected {expected_sha256}, found {cur_sha}")
        orig_text = raw.decode("utf-8")
        orig_lines = orig_text.splitlines(keepends=True)
        patched_text = _apply_hunks(orig_lines, diff_text.splitlines())
        atomic_write_text(target, patched_text)
        new_sha = _sha256_bytes(patched_text.encode("utf-8"))
        return {"path": str(target), "before_sha256": cur_sha, "after_sha256": new_sha, "changed": new_sha != cur_sha}

    def delete(self, path):
        """Delete a confined file or empty directory durably."""
        self._require_writable()
        target = self.confine(path)
        if target == self.root:
            raise PermissionError("cannot delete sandbox root")
        if target.is_dir():
            target.rmdir()
        else:
            target.unlink()
        fsync_directory(target.parent)
        return {"path": str(target), "deleted": True}

    def tree_manifest(self, path="."):
        """Compute deterministic file map + Merkle `root_sha256` over confined directory `path`."""
        base = self.confine(path)
        files = {}
        if base.is_file():
            raw = base.read_bytes()
            sha = _sha256_bytes(raw)
            files[base.name] = {"sha256": sha, "size": len(raw)}
        else:
            stack = [base]
            while stack:
                cur = stack.pop()
                with os.scandir(cur) as it:
                    entries = sorted(it, key=lambda e: e.name)
                for entry in entries:
                    if entry.is_symlink():
                        continue
                    if entry.name.startswith(".marrow-") and entry.name.endswith(".tmp"):
                        continue
                    p = Path(entry.path)
                    rel = p.relative_to(base).as_posix()
                    if entry.is_dir(follow_symlinks=False):
                        stack.append(p)
                    elif entry.is_file(follow_symlinks=False):
                        try:
                            raw = p.read_bytes()
                        except FileNotFoundError:
                            continue
                        files[rel] = {"sha256": _sha256_bytes(raw), "size": len(raw)}
        h = hashlib.sha256()
        for rel in sorted(files):
            rec = files[rel]
            h.update(f"{rel}\0{rec['sha256']}\0{rec['size']}\n".encode("utf-8"))
        return {"root": str(base), "files": dict(sorted(files.items())), "root_sha256": h.hexdigest()}

    def diff_trees(self, before_manifest, after_manifest):
        """Compute exact added, removed, and modified paths between two `tree_manifest` outputs."""
        fa = before_manifest.get("files", {})
        fb = after_manifest.get("files", {})
        added = sorted(k for k in fb if k not in fa)
        removed = sorted(k for k in fa if k not in fb)
        modified = sorted(k for k in fa if k in fb and fa[k] != fb[k])
        return {"changed": bool(added or removed or modified), "added": added, "removed": removed, "modified": modified}

    def wait_for_change(self, path=".", baseline=None, timeout=1.0, poll_interval=0.05):
        """Poll `tree_manifest(path)` until a filesystem mutation occurs or `timeout` elapses."""
        base = self.tree_manifest(path) if baseline is None else baseline
        deadline = time.monotonic() + float(timeout)
        while time.monotonic() < deadline:
            cur = self.tree_manifest(path)
            if cur["root_sha256"] != base["root_sha256"]:
                diff = self.diff_trees(base, cur)
                diff["timed_out"] = False
                diff["manifest"] = cur
                return diff
            time.sleep(float(poll_interval))
        return {"changed": False, "added": [], "removed": [], "modified": [], "timed_out": True, "manifest": base}
