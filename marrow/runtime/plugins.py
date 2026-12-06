"""Capability-gated plugin registry with DAG dependency resolution, semver checks, and circuit-breaker isolation. Contract: contracts/runtime/plugins.md"""

import graphlib

from marrow.runtime.versioning import compatible_version, parse_semver


class PluginManifest:
    """Declared plugin metadata, capability permissions, dependency edges, and hook map."""

    def __init__(
        self,
        name,
        version="1.0.0",
        api_requirement=">=1.0.0,<2.0.0",
        permissions=(),
        depends_on=(),
        hooks=None,
    ):
        if not isinstance(name, str) or not name.strip():
            raise ValueError("plugin name must be non-empty")
        parse_semver(version)
        self.name = name.strip()
        self.version = version.strip()
        self.api_requirement = str(api_requirement)
        self.permissions = frozenset(str(p) for p in permissions)
        self.depends_on = tuple(str(d).strip() for d in depends_on if str(d).strip())
        self.hooks = dict(hooks or {})
        for hook_name, fn in self.hooks.items():
            if not isinstance(hook_name, str) or not hook_name.strip() or not callable(fn):
                raise ValueError(f"invalid hook {hook_name!r} in plugin {self.name}")


class PluginManager:
    """Topological, least-privilege plugin lifecycle manager with per-plugin circuit breakers."""

    def __init__(self, allowed_permissions, api_version="1.0.0", failure_limit=3):
        if failure_limit < 1:
            raise ValueError("failure_limit must be >= 1")
        parse_semver(api_version)
        self.allowed_permissions = frozenset(str(p) for p in allowed_permissions)
        self.api_version = api_version
        self.failure_limit = int(failure_limit)
        self._plugins = {}
        self._load_order = []

    def register(self, manifest):
        """Validate version compatibility, permissions, and DAG acyclicity, then activate plugin."""
        if not isinstance(manifest, PluginManifest):
            raise TypeError("manifest must be a PluginManifest")
        if manifest.name in self._plugins:
            raise ValueError(f"plugin {manifest.name!r} is already registered")
        if not compatible_version(manifest.api_requirement, self.api_version):
            raise ValueError(
                f"plugin {manifest.name!r} requires API {manifest.api_requirement}, runtime is {self.api_version}"
            )
        denied = manifest.permissions - self.allowed_permissions
        if denied:
            raise PermissionError(f"plugin {manifest.name!r} requested forbidden permissions: {sorted(denied)}")

        graph = {name: set(rec["manifest"].depends_on) for name, rec in self._plugins.items()}
        graph[manifest.name] = set(manifest.depends_on)
        missing = [dep for dep in manifest.depends_on if dep not in self._plugins]
        if missing:
            raise ValueError(f"plugin {manifest.name!r} has unregistered dependencies: {missing}")
        try:
            order = list(graphlib.TopologicalSorter(graph).static_order())
        except graphlib.CycleError as exc:
            raise ValueError(f"plugin dependency cycle involving {manifest.name!r}") from exc

        self._plugins[manifest.name] = {
            "manifest": manifest,
            "enabled": True,
            "quarantined": False,
            "consecutive_failures": 0,
            "total_calls": 0,
            "last_error": None,
        }
        self._load_order = order
        return {"name": manifest.name, "load_order": list(self._load_order)}

    def enable(self, name):
        rec = self._plugins[name]
        rec["enabled"] = True
        rec["quarantined"] = False
        rec["consecutive_failures"] = 0

    def disable(self, name):
        self._plugins[name]["enabled"] = False

    def unload(self, name):
        """Unload plugin cleanly, blocking if active dependents remain."""
        if name not in self._plugins:
            raise KeyError(name)
        dependents = [
            other
            for other, rec in self._plugins.items()
            if other != name and name in rec["manifest"].depends_on
        ]
        if dependents:
            raise RuntimeError(f"cannot unload {name!r}; required by {sorted(dependents)}")
        del self._plugins[name]
        self._load_order = [n for n in self._load_order if n != name]

    def dispatch_hook(self, hook_name, payload=None):
        """Invoke matching hook across enabled plugins in topological dependency order with containment."""
        results = []
        errors = []
        for name in list(self._load_order):
            rec = self._plugins.get(name)
            if rec is None or not rec["enabled"] or rec["quarantined"]:
                continue
            fn = rec["manifest"].hooks.get(hook_name)
            if fn is None:
                continue
            rec["total_calls"] += 1
            try:
                out = fn(dict(payload or {}))
                rec["consecutive_failures"] = 0
                results.append({"plugin": name, "ok": True, "result": out})
            except Exception as exc:
                rec["consecutive_failures"] += 1
                rec["last_error"] = f"{type(exc).__name__}: {exc}"
                if rec["consecutive_failures"] >= self.failure_limit:
                    rec["quarantined"] = True
                    rec["enabled"] = False
                errors.append({"plugin": name, "error": rec["last_error"], "quarantined": rec["quarantined"]})
        return {"hook": hook_name, "results": results, "errors": errors}

    def status(self):
        return {
            name: {
                "version": rec["manifest"].version,
                "enabled": rec["enabled"],
                "quarantined": rec["quarantined"],
                "permissions": sorted(rec["manifest"].permissions),
                "depends_on": list(rec["manifest"].depends_on),
                "consecutive_failures": rec["consecutive_failures"],
                "total_calls": rec["total_calls"],
                "last_error": rec["last_error"],
            }
            for name, rec in sorted(self._plugins.items())
        }
