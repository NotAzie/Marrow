# runtime/plugins.py

**Purpose:** Enforce capability permissions, semver compatibility, topological DAG loading, and circuit-breaker fault isolation for runtime plugins.

**Signature:**
- `PluginManifest(name, version="1.0.0", api_requirement=">=1.0.0,<2.0.0", permissions=(), depends_on=(), hooks=None)`
- `PluginManager(allowed_permissions, api_version="1.0.0", failure_limit=3)`

**Inputs:** Plugin manifests, allowed permission sets, hook names, and event payloads.

**Outputs:** Topological load orders, hook dispatch summaries, and plugin health/quarantine statuses.

**Failure modes:** Forbidden permissions raise `PermissionError`; cyclic dependencies or incompatible semver constraints raise `ValueError`; unloading a dependency with active dependents raises `RuntimeError`.

**Invariant:** Plugins cannot exceed `allowed_permissions`, and repeated hook failures trigger automatic quarantine without halting core execution.
