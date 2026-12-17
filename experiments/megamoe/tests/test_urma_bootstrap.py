import pytest

from deep_ep_experimental.megamoe.urma_bootstrap import exchange, make_plan


class Group:
    def rank(self):
        return 0

    def size(self):
        return 2

    def all_gather(self, value, stage):
        assert stage == "URMA bootstrap topology"
        return [value, "00ff"]


def test_control_group_scope_and_byte_order():
    assert make_plan(Group(), exchange, b"\xff\x00", "topology", 0, 2) == b"\xff\x00\x00\xff"
    with pytest.raises(RuntimeError, match="metadata"):
        make_plan(Group(), exchange, b"\x00", "topology", 0, 2)
    with pytest.raises(RuntimeError, match="disagree"):
        make_plan(Group(), exchange, b"", "topology", 1, 2)
    with pytest.raises(LookupError):
        exchange(b"", "topology", 0, 2)
