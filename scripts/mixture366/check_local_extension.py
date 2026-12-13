"""Diagnostic-only feature views may not depend on outcomes or their proxies."""

import unittest
from io import StringIO

import numpy as np
import pytest
from local_extension import titanic


class LocalExtension(unittest.TestCase):
    def test_only_pre_departure_predictors_enter_titanic(self):
        names = (
            "pclass survived name sex age sibsp parch ticket fare cabin "
            "embarked boat body home.dest"
        )
        header = "".join(f"@attribute '{key}' string\n" for key in names.split()) + "@data\n"
        rows = ['1,0,"a,b",male,?,0,0,t,3,c,S,?,4,h', "2,1,c,female,8,1,1,u,6,d,?,b,?,v"]
        original = titanic(StringIO(header + "\n".join(rows)))
        changed = ["1,1,c,male,?,0,0,u,3,d,S,b,?,v", "2,0,a,female,8,1,1,t,6,c,?,?,4,h"]
        np.testing.assert_equal(titanic(StringIO(header + "\n".join(changed))), original)
        assert original.shape == (2, 7)
        assert np.isnan(original[0, 2])
        assert np.isnan(original[1, 6])
        with pytest.raises(ValueError, match="schema"):
            titanic(StringIO(header.replace("survived", "other") + "\n".join(rows)))

    def test_graph_stress_is_separate_and_repeated_tables_are_rejected(self):
        from local_panel import cohorts

        groups = cohorts("classification", {"prior": {}}, {"digits": {}, "ogbn-arxiv": {}})
        assert set(groups["combined"]) == {"prior", "digits"}
        assert set(groups["stress"]) == {"ogbn-arxiv"}
        with pytest.raises(ValueError, match="overlap"):
            cohorts("classification", {"digits": {}}, {"digits": {}, "ogbn-arxiv": {}})

    def test_only_context_categories_affect_descriptors(self):
        from local_extension import view

        x = np.array([[0, 1.0], [15, 2.0], [np.nan, 3.0], [9, 4.0]])
        y = view(x, [0, 1, 2], (0,))
        np.testing.assert_equal(y, np.array([[0, 1.0], [1, 2.0], [np.nan, 3.0]]))
        assert x[1, 0] == 15
