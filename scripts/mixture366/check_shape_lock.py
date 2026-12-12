"""Only synthetic development results may freeze a wider challenger."""

import unittest

import pytest
from shape_lock import choose


class Lock(unittest.TestCase):
    def test_prefer_complete_panel_pass_over_breadth(self):
        safe = (18, 9, 12, 12)
        other = (60, 15, 36, 36)
        panels = [{safe: (0.86, 0.82), other: (0.90, 0.84)} for _ in range(24)]
        panels[-1][other] = (0.849, 0.84)
        assert choose(panels)["primary"] == safe
        with pytest.raises(ValueError, match="development"):
            choose(panels[:-1])
        with pytest.raises(ValueError, match="development"):
            choose(panels + panels[:1])

    def test_fallback_explicit(self):
        k = (18, 9, 12, 12)
        decision = choose([{k: (0.82, 0.81)} for _ in range(24)])
        assert not decision["all_pass"]
        assert decision["primary"] == k
