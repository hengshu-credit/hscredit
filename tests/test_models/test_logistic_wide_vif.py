"""宽表逻辑回归的方差膨胀因子与逐列辅助回归一致。"""

import inspect
import warnings

import numpy as np
import pytest
from scipy.linalg import hadamard
from statsmodels.stats.outliers_influence import variance_inflation_factor
from threadpoolctl import threadpool_limits

from hscredit.core.models import LogisticRegression


@pytest.mark.parametrize("singular", [False, True])
def test_wide_vif_matches_independent_regressions(singular):
    rng = np.random.default_rng(291)
    x = rng.normal(size=(240, 35))
    x[:, 2] = 2 * x[:, 0] + 0.1 * x[:, 1] + 0.4 * x[:, 2]
    x += np.linspace(-3, 3, x.shape[1])
    if singular:
        x = np.column_stack([x, x[:, 0], (x[:, 12] > 0), (x[:, 12] <= 0), np.zeros(len(x))])
    design = np.column_stack([np.ones(len(x)), x])
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = LogisticRegression()._compute_vif(design)
        expected = [variance_inflation_factor(design, i) for i in range(design.shape[1])]
    assert len(actual) == len(expected)
    np.testing.assert_allclose(actual, expected, rtol=1e-8, equal_nan=True)
    # 不参与秩亏关系的列仍需计算，不能遇到完全共线就让整份结果留空。
    assert np.isfinite(actual[3]) and actual[3] > 10
    if singular:
        assert actual[1] > 1e14 and actual[-4] > 1e14
        assert np.isnan(actual[-1])


def test_wide_vif_preserves_information_between_rank_cutoffs():
    # 正交列 x、y、z。新增列与 x 的微小差值仍提供 y + z，故 y 的辅助回归 R² 约为 1/2。
    basis = hadamard(128)
    x, y, z = basis[:, 1], basis[:, 2], basis[:, 32]
    design = np.column_stack([basis[:, :32], x + 2.0**-46 * (y + z)])
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = LogisticRegression()._compute_vif(design)
        expected = [variance_inflation_factor(design, i) for i in range(design.shape[1])]
    assert 1.9 < expected[2] < 2.1
    np.testing.assert_allclose(actual, expected, rtol=1e-8, equal_nan=True)


def test_shared_vif_for_many_identical_columns_preserves_estimable_columns():
    # 正交的 x、y 和 z，x、(x + y) 的相关系数为 1/√2，VIF 均为 2。
    x, y, z = np.tile(np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]), (12, 1)).T
    design = np.column_stack([np.ones(len(x)), x, x + y, *([z] * 52)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = LogisticRegression()._compute_vif(design)
    np.testing.assert_allclose(values[1:3], [2.0, 2.0], atol=1e-10)
    if "standardize" in inspect.signature(variance_inflation_factor).parameters:
        assert np.all(values[3:] == 1 / (1 - (1 - 1e-15)))
    else:
        assert np.isinf(values[3:]).all()
