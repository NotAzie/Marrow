"""Unified Capability-Gated, Schema-Validated, Transactional Reality Tool Bus covering all Phase 2 modalities. Contract: contracts/embodiment/tools.md"""

import math
import base64
from dataclasses import dataclass
from pathlib import Path

from marrow.embodiment.desktop import DesktopSession, probe_desktop_capabilities
from marrow.embodiment.filesystem import FilesystemSession
from marrow.embodiment.network import CloudStorageClient, HttpClient
from marrow.embodiment.robotics import ActuatorSpec, SafeActuatorBus, planar_fk, planar_ik
from marrow.embodiment.sensors import (
    AudioSensor,
    TouchSensor,
    analyze_audio_pcm,
    probe_hardware_sensors,
    recognize_touch_gestures,
    decode_linux_input_events,
)
from marrow.embodiment.terminal import TerminalSession
from marrow.core.state import State
from marrow.memory.sqlite_store import open_store
from marrow.runtime.actions import ActionExecutor, ActionRequest, action_journal_path


class _EmbodimentActionAdapter:
    adapter_id = "marrow.embodiment.tools.v1"
    effect_guarantee = "irreversible"

    def __init__(self, tool_bus):
        self.tool_bus = tool_bus

    def dispatch(self, request: ActionRequest):
        tool_name = request.payload["tool"]
        spec, fn = self.tool_bus._tools[tool_name]
        if not spec.mutating:
            raise ValueError(f"read-only tool {tool_name!r} cannot use mutation dispatch")
        args = dict(request.payload["args"])
        if "data_base64" in args:
            args["data"] = base64.b64decode(args.pop("data_base64"), validate=True)
        return fn(args)


@dataclass(frozen=True)
class ToolSpec:
    """Typed, capability-gated schema descriptor for a registered embodiment tool."""

    name: str
    capability: str
    description: str
    required_args: tuple
    mutating: bool = False


class EmbodimentToolBus:
    """Schema-validated, capability-gated, transaction-protected tool bus connecting reality modalities."""

    def __init__(
        self,
        sandbox_root,
        data_root,
        kernel=None,
        allow_private_net=False,
        allowed_capabilities=None,
    ):
        data_path = Path(data_root)
        self._owns_action_store = kernel is None
        self._action_store = (
            open_store(action_journal_path(data_path))
            if self._owns_action_store else None
        )
        self.actions = kernel.actions if kernel is not None else ActionExecutor(self._action_store)
        self._action_adapter = _EmbodimentActionAdapter(self)
        self.actions.register(self._action_adapter)
        self.fs = FilesystemSession(sandbox_root)
        cloud_root = (
            data_root / "cloud"
            if hasattr(data_root, "__truediv__")
            else str(data_root) + "_cloud"
        )
        self.cloud = CloudStorageClient(cloud_root)
        self.http = HttpClient(allow_private=allow_private_net)
        self.desktop = DesktopSession(sandbox_root, mode="sandbox_gui")
        self.audio = AudioSensor()
        self.touch = TouchSensor()
        self.robot_bus = SafeActuatorBus([ActuatorSpec("q0"), ActuatorSpec("q1")], watchdog_timeout_s=5.0)
        self.kernel = kernel
        self.allowed_capabilities = set(
            allowed_capabilities
            if allowed_capabilities is not None
            else ("fs", "terminal", "network", "cloud", "desktop", "sensors", "robotics")
        )
        self._terminal = None
        self._tools = {}
        self._register_builtins()

    def _register_builtins(self):
        builtins = [
            (ToolSpec("fs.read", "fs", "Read UTF-8 file inside confined sandbox.", ("path",), False), self._tool_fs_read),
            (ToolSpec("fs.cas_write", "fs", "Atomic CAS write inside confined sandbox.", ("path", "content"), True), self._tool_fs_cas_write),
            (ToolSpec("fs.patch", "fs", "Apply unified diff patch atomically.", ("path", "diff_text"), True), self._tool_fs_patch),
            (ToolSpec("terminal.run", "terminal", "Run command inside interactive sandboxed PTY.", ("command",), True), self._tool_terminal_run),
            (ToolSpec("net.get", "network", "SSRF-validated HTTP GET.", ("url",), False), self._tool_net_get),
            (ToolSpec("cloud.put", "cloud", "Store object into local S3-compatible bucket.", ("bucket", "key", "data"), True), self._tool_cloud_put),
            (ToolSpec("cloud.get", "cloud", "Fetch object from local S3-compatible bucket.", ("bucket", "key"), False), self._tool_cloud_get),
            (ToolSpec("desktop.probe", "desktop", "Inspect host X11/Wayland/D-Bus/AT-SPI capabilities.", (), False), lambda _args: probe_desktop_capabilities()),
            (ToolSpec("desktop.click", "desktop", "Dispatch policy-gated GUI click.", (), True), lambda args: self.desktop.click(**args)),
            (ToolSpec("sensors.probe", "sensors", "Inspect real host V4L2/ALSA/input devices.", (), False), lambda _args: probe_hardware_sensors()),
            (ToolSpec("sensors.analyze_pcm", "sensors", "Analyze PCM16 samples via RMS/VAD/Goertzel.", ("samples",), False), lambda args: analyze_audio_pcm(args["samples"], sample_rate=args.get("sample_rate", 16000))),
            (ToolSpec("sensors.decode_touch", "sensors", "Decode Linux Multi-Touch input_event bytes.", ("raw_bytes",), False), lambda args: recognize_touch_gestures(decode_linux_input_events(args["raw_bytes"]))),
            (ToolSpec("robotics.move_ik", "robotics", "Solve 2-link planar IK and command safety-clamped actuators.", ("target_xy",), True), self._tool_robot_ik),
            (ToolSpec("robotics.estop", "robotics", "Latch hardware E-stop immediately.", (), True), lambda args: self.robot_bus.trigger_estop(args.get("reason", "tool_estop"))),
        ]
        for spec, fn in builtins:
            self._tools[spec.name] = (spec, fn)

    def _tool_fs_read(self, args):
        return {"text": self.fs.read(args["path"])}

    def _tool_fs_cas_write(self, args):
        return self.fs.cas_write(args["path"], args["content"], expected_sha256=args.get("expected_sha256"))

    def _tool_fs_patch(self, args):
        return self.fs.apply_unified_patch(args["path"], args["diff_text"], expected_sha256=args.get("expected_sha256"))

    def _tool_terminal_run(self, args):
        if self._terminal is None:
            self._terminal = TerminalSession(self.fs.root, timeout=10.0)
        return self._terminal.run(args["command"], timeout=args.get("timeout"))

    def _tool_net_get(self, args):
        return self.http.get(args["url"], headers=args.get("headers"))

    def _tool_cloud_put(self, args):
        return self.cloud.put_object(args["bucket"], args["key"], args["data"])

    def _tool_cloud_get(self, args):
        obj = self.cloud.get_object(args["bucket"], args["key"])
        return {"bucket": obj["bucket"], "key": obj["key"], "etag": obj["etag"], "size": obj["size"], "data_utf8": obj["data"].decode("utf-8", errors="replace")}

    def _tool_robot_ik(self, args):
        links = args.get("link_lengths", (0.5, 0.4))
        cur = self.robot_bus.state()["positions"]
        ik = planar_ik(links, args["target_xy"], initial_angles=[cur["q0"], cur["q1"]])
        cmd = self.robot_bus.command_positions({"q0": ik["angles"][0], "q1": ik["angles"][1]}, dt=0.1)
        fk = planar_fk(links, [cmd["positions"]["q0"], cmd["positions"]["q1"]])
        return {"ik": ik, "actuators": cmd, "end_effector": fk["end_effector"]}

    def list_tools(self):
        return [
            {
                "name": spec.name,
                "capability": spec.capability,
                "description": spec.description,
                "required_args": list(spec.required_args),
                "mutating": spec.mutating,
            }
            for spec, _ in sorted(self._tools.values(), key=lambda kv: kv[0].name)
        ]

    def call(self, name, args=None, state=None, dry_run=False, action_id=None, idempotency_key=None):
        """Validate schema + capability, optionally wrap mutation inside `RuntimeKernel` 2PC transaction, and invoke."""
        if name not in self._tools:
            raise KeyError(f"unknown embodiment tool {name!r}")
        spec, fn = self._tools[name]
        if spec.capability not in self.allowed_capabilities:
            raise PermissionError(f"capability {spec.capability!r} denied for tool {name!r}")
        call_args = dict(args or {})
        missing = [k for k in spec.required_args if k not in call_args]
        if missing:
            raise ValueError(f"tool {name!r} missing required arguments: {missing}")
        if dry_run:
            return {"ok": True, "dry_run": True, "tool": name, "capability": spec.capability, "args": call_args}

        if spec.mutating:
            resolved_action_id = self.actions.next_action_id(f"tool:{name}") if action_id is None else action_id
            journal_args = dict(call_args)
            if isinstance(journal_args.get("data"), bytes):
                journal_args["data_base64"] = base64.b64encode(
                    journal_args.pop("data")
                ).decode("ascii")
            receipt = self.actions.execute(
                resolved_action_id,
                self._action_adapter.adapter_id,
                {"tool": name, "args": journal_args},
                idempotency_key=idempotency_key,
            )
            result = receipt.result
            next_state = state
            if self.kernel is not None and isinstance(state, State):
                try:
                    next_state = self.kernel.step_transaction(
                        state,
                        lambda cur_st, _ctx: State(
                            cur_st.drives,
                            cur_st.memory_ref,
                            {**cur_st.self_model, "last_tool": name},
                            cur_st.goal_queue,
                            cur_st.tick + 1,
                            cur_st.seed,
                        ),
                        name=f"tool_{name.replace('.', '_')}",
                    )
                except Exception as exc:
                    raise RuntimeError(
                        f"action {resolved_action_id!r} was acknowledged, "
                        "but the corresponding runtime state transaction failed"
                    ) from exc
            return {
                "ok": True,
                "tool": name,
                "action_id": resolved_action_id,
                "result": result,
                "state": next_state,
            }

        return {"ok": True, "tool": name, "result": fn(call_args), "state": state}

    def close(self):
        if self._terminal is not None:
            self._terminal.close()
            self._terminal = None
        if self._owns_action_store:
            self._action_store.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()
