"""Undo to a checkpoint. Contract: contracts/hands/rollback.md"""

import json


def undo(checkpoint_id):
    """Revert the checkpointed roots to `checkpoint_id`, verify, return its state.

    Raises KeyError for an unknown or already-undone checkpoint. Raises
    RuntimeError rather than returning when residue survives the revert.
    """
    from marrow.hands import checkpoint

    if checkpoint_id not in checkpoint.list():
        raise KeyError(checkpoint_id)

    try:
        saved_state, manifest = checkpoint._revert(checkpoint_id)
    except KeyError:
        raise
    except Exception as exc:
        raise RuntimeError(
            f"rollback to {checkpoint_id} stopped part way; a checkpointed root may hold residue: {exc}"
        ) from exc

    residue = _residue(checkpoint, manifest)
    if residue:
        raise RuntimeError(f"rollback to {checkpoint_id} left residue: {', '.join(residue)}")

    restored = checkpoint.restore(checkpoint_id)
    if _snapshot(restored) != _snapshot(saved_state):
        raise RuntimeError(f"rollback to {checkpoint_id} restored a different state")

    checkpoint._consume(checkpoint_id)
    checkpoint._collect_blobs()  # the undone snapshot's bytes are unreferenced now
    return restored


def _residue(checkpoint, manifest):
    """`root:path` entries that still differ, in either direction.

    Compared as manifests (path -> sha256), so equal bytes count as equal even
    when they were written at different times.
    """
    current = checkpoint._manifest()
    differing = []
    for root_name in sorted(set(current) | set(manifest)):
        before, after = manifest.get(root_name, {}), current.get(root_name, {})
        for name in sorted(set(before) | set(after)):
            if before.get(name) != after.get(name):
                differing.append(f"{root_name}:{name}")
    return differing


def _snapshot(state):
    return json.dumps(_snapshot_of(state), sort_keys=True, allow_nan=False)


def _snapshot_of(state):
    if isinstance(state, dict):
        return state
    return {name: getattr(state, name) for name in sorted(_FIELDS)}


_FIELDS = ("drives", "memory_ref", "self_model", "goal_queue", "tick", "seed")
