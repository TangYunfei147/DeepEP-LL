"""Collective host exchange during native URMA plan creation only."""

from contextvars import ContextVar

_group = ContextVar("megamoe_urma_bootstrap")


def make_plan(group, factory, *args, **kwargs):
    # Never persist the store or a Python object in a cached device plan.
    token = _group.set(group)
    try:
        return factory(*args, **kwargs)
    finally:
        _group.reset(token)


def exchange(payload, stage, rank, world):
    group = _group.get()
    if group.rank() != rank or group.size() != world:
        raise RuntimeError("URMA plan and control group disagree")
    if hasattr(group, "all_gather"):
        records = group.all_gather(payload.hex(), "URMA bootstrap " + stage)
    else:
        # Match validation.collective_check for an explicit ProcessGroup.
        import torch.distributed as dist

        records = [None] * world
        dist.all_gather_object(records, payload.hex(), group=group)
    if len(records) != world or any(len(row) != 2 * len(payload) for row in records):
        raise RuntimeError("Mismatched URMA bootstrap metadata")
    return bytes.fromhex("".join(records))
