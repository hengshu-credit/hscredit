# -*- coding: utf-8 -*-
"""OptimalBinning2D 二维交互分箱测试."""

from types import SimpleNamespace

import pytest
from sklearn.base import BaseEstimator, TransformerMixin, clone
import numpy as np
import pandas as pd

from hscredit.core.binning import OptimalBinning2D
from hscredit.core.rules import Rule


@pytest.fixture
def sample_df():
    """生成示例数据."""
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame(
        {
            "age": np.random.randint(18, 65, n),
            "income": np.random.randint(3000, 50000, n),
            "target": np.random.randint(0, 2, n),
        }
    )
    return df


@pytest.fixture
def sample_df_with_target():
    """生成包含target列的示例数据."""
    np.random.seed(42)
    n = 1000
    df = pd.DataFrame(
        {
            "age": np.random.randint(18, 65, n),
            "income": np.random.randint(3000, 50000, n),
            "target": np.random.randint(0, 2, n),
        }
    )
    return df


class TestOptimalBinning2DBasic:
    """基础功能测试."""

    def test_basic_fit_transform(self, sample_df):
        """测试基本fit和transform."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        # 测试transform
        result = binner.transform(sample_df[["age", "income"]], metric="indices")

        assert list(result.columns) == ["ageXincome"]
        assert len(result) == len(sample_df)
        assert result["ageXincome"].between(0, binner.n_bins_2d_ - 1).all()

    def test_transform_bins(self, sample_df):
        """测试 metric='bins' 返回标签."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        result = binner.transform(sample_df[["age", "income"]], metric="bins")

        assert list(result.columns) == ["ageXincome"]
        assert len(result) == len(sample_df)
        # 标签应该是字符串
        assert all(isinstance(v, str) for v in result["ageXincome"].values)

    def test_sklearn_style_fit(self, sample_df):
        """测试 sklearn 风格 fit（不传 features，取前两列）."""
        binner = OptimalBinning2D(max_n_bins=4)
        X = sample_df[["age", "income"]].values
        y = sample_df["target"].values

        binner.fit(X, y)

        assert binner._is_fitted
        cross_table = binner.get_cross_table()
        assert len(cross_table) > 0
        # numpy 数组无列名，内部用 feature_0/feature_1 作为特征名
        assert binner.feature_x_ == "feature_0"
        assert binner.feature_y_ == "feature_1"

    def test_sklearn_style_fit_df(self, sample_df):
        """测试 sklearn 风格 fit（DataFrame，不传 features）."""
        binner = OptimalBinning2D(max_n_bins=4)
        X = sample_df[["age", "income"]]

        binner.fit(X, y=sample_df["target"])

        assert binner._is_fitted
        cross_table = binner.get_cross_table()
        assert len(cross_table) > 0

    def test_get_cross_table(self, sample_df):
        """测试获取交叉分箱表."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        cross_table = binner.get_cross_table()

        # 检查列
        expected_cols = [
            "分箱",
            "分箱标签",
            "特征1名称",
            "特征1分箱",
            "特征1标签",
            "特征2名称",
            "特征2分箱",
            "特征2标签",
            "样本总数",
            "好样本数",
            "坏样本数",
            "坏样本率",
            "样本占比",
            "分档WOE值",
            "分档IV值",
            "LIFT值",
        ]
        for col in expected_cols:
            assert col in cross_table.columns, f"缺少列: {col}"

        bin_table = binner.get_bin_table()
        assert list(cross_table.columns[10:]) == list(bin_table.columns[4:])

        # 检查行数（应该是 n_bins1 * n_bins2）
        expected_rows = binner.n_bins_x_ * binner.n_bins_y_
        assert len(cross_table) == expected_rows

    def test_both_tables_use_shared_compute_bin_stats(self, sample_df, monkeypatch):
        binner = OptimalBinning2D(max_n_bins=4)
        original = OptimalBinning2D._compute_bin_stats
        calls = []

        def spy(instance, *args, **kwargs):
            calls.append(np.asarray(args[0]).copy())
            return original(instance, *args, **kwargs)

        monkeypatch.setattr(OptimalBinning2D, "_compute_bin_stats", spy)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        assert len(calls) == 2
        assert list(binner.get_cross_table().columns[10:]) == list(binner.get_bin_table().columns[4:])

    def test_scorecardpipeline_style(self, sample_df_with_target):
        """测试scorecardpipeline风格（target在DataFrame中）."""
        binner = OptimalBinning2D(target="target", max_n_bins=4)
        df = sample_df_with_target.copy()
        df["target"] = sample_df_with_target["target"]

        # 不传入y，从df中提取target
        binner.fit(df, features=["age", "income"])

        assert binner._is_fitted
        cross_table = binner.get_cross_table()
        assert len(cross_table) > 0


class TestOptimalBinning2DMatrices:
    """矩阵获取测试."""

    def test_get_bad_rate_matrix(self, sample_df):
        """测试获取坏样本率矩阵."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        matrix = binner.get_bad_rate_matrix()

        # 检查形状
        assert matrix.shape == (binner.n_bins_x_, binner.n_bins_y_)

        # 检查所有值在0-1之间
        assert matrix.min().min() >= 0
        assert matrix.max().max() <= 1

    def test_get_count_matrix(self, sample_df):
        """测试获取样本数矩阵."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        matrix = binner.get_count_matrix()

        # 检查形状
        assert matrix.shape == (binner.n_bins_x_, binner.n_bins_y_)

        # 检查所有值非负
        assert (matrix >= 0).all().all()

    def test_get_woe_matrix(self, sample_df):
        """测试获取WOE矩阵."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        matrix = binner.get_woe_matrix()

        # 检查形状
        assert matrix.shape == (binner.n_bins_x_, binner.n_bins_y_)

    def test_get_iv_matrix(self, sample_df):
        """测试获取IV矩阵."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        matrix = binner.get_iv_matrix()

        # 检查形状
        assert matrix.shape == (binner.n_bins_x_, binner.n_bins_y_)

        # 检查所有IV值非负
        assert (matrix >= 0).all().all()


class TestOptimalBinning2DPlot:
    """可视化测试（仅检查不报错）."""

    def test_plot_bad_rate(self, sample_df, tmp_path):
        """测试绘制坏样本率热力图."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        # 测试绘制（不检查具体图形内容）
        import matplotlib

        matplotlib.use("Agg")  # 非交互式后端

        fig = binner.plot(metric="bad_rate")
        assert fig is not None

        # 测试保存
        save_path = tmp_path / "test_bad_rate.png"
        binner.plot(metric="bad_rate", save=str(save_path))
        assert save_path.exists()

    def test_plot_count(self, sample_df):
        """测试绘制样本数热力图."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        import matplotlib

        matplotlib.use("Agg")

        fig = binner.plot(metric="count", fmt="d")
        assert fig is not None

    def test_plot_woe(self, sample_df):
        """测试绘制WOE热力图."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        import matplotlib

        matplotlib.use("Agg")

        fig = binner.plot(metric="woe")
        assert fig is not None

    def test_plot_with_custom_title(self, sample_df):
        """测试自定义标题."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        import matplotlib

        matplotlib.use("Agg")

        fig = binner.plot(metric="bad_rate", title="自定义标题")
        assert fig is not None

    def test_plot_summary_is_below_title_and_above_heatmap(self, sample_df):
        """摘要框应位于标题下方、热力图上方，不占用横坐标区域."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        import matplotlib

        matplotlib.use("Agg")

        fig = binner.plot(metric="bad_rate")
        ax = fig.axes[0]
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()

        summary = next(text for text in ax.texts if text.get_text().startswith("总样本:"))
        summary_box = summary.get_window_extent(renderer)
        title_box = ax.title.get_window_extent(renderer)
        axes_box = ax.get_window_extent(renderer)
        xlabel_box = ax.xaxis.label.get_window_extent(renderer)

        assert summary_box.y0 >= axes_box.y1
        assert title_box.y0 >= summary_box.y1
        assert summary_box.y0 > xlabel_box.y1

    def test_plot_axis_labels_follow_bin_indices_when_bin_table_is_shuffled(self, sample_df):
        """分箱表行序变化时，plot 坐标仍应按 -inf 到 +inf 排列."""
        binner = OptimalBinning2D(
            user_splits_x=[25, 35, 45],
            user_splits_y=[10000, 20000, 30000],
            max_n_bins_2d=8,
        )
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])
        expected_x = [binner.binner_x_.bin_tables_["age"].set_index("分箱").loc[i, "分箱标签"] for i in range(binner.n_bins_x_)]
        expected_y = [binner.binner_y_.bin_tables_["income"].set_index("分箱").loc[i, "分箱标签"] for i in range(binner.n_bins_y_)]
        binner.binner_x_.bin_tables_["age"] = binner.binner_x_.bin_tables_["age"].sample(frac=1, random_state=1).reset_index(drop=True)
        binner.binner_y_.bin_tables_["income"] = binner.binner_y_.bin_tables_["income"].sample(frac=1, random_state=2).reset_index(drop=True)

        fig = binner.plot(metric="bad_rate")
        ax = fig.axes[0]

        assert [label.get_text() for label in ax.get_yticklabels()] == expected_x
        assert [label.get_text() for label in ax.get_xticklabels()] == expected_y
        assert expected_x[0].startswith("[-inf,")
        assert expected_x[-1].endswith("+inf)")
        assert expected_y[0].startswith("[-inf,")
        assert expected_y[-1].endswith("+inf)")

    def test_plot2d_delegates_to_bin_2d_plot(self, sample_df, monkeypatch):
        """plot2d 应快捷调用 bin_2d_plot，并透传绘图参数."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])
        expected = object()
        called = {}

        def fake_bin_2d_plot(data, **kwargs):
            called["data"] = data
            called["kwargs"] = kwargs
            return expected

        monkeypatch.setattr("hscredit.core.viz.bin_2d_plot", fake_bin_2d_plot)
        actual = binner.plot2d(
            figsize=(10, 8),
            colors=["#123456"],
            title="二维分箱",
            annot=False,
            fontsize=8,
            save="plot.png",
        )

        assert actual is expected
        assert called["data"] is binner
        assert called["kwargs"] == {
            "figsize": (10, 8),
            "colors": ["#123456"],
            "title": "二维分箱",
            "annot": False,
            "fontsize": 8,
            "save": "plot.png",
        }

    def test_plot2d_not_fitted(self):
        """未拟合时 plot2d 应报错."""
        with pytest.raises(Exception):
            OptimalBinning2D().plot2d()


class TestOptimalBinning2DCustom:
    """自定义参数测试."""

    def test_user_splits(self, sample_df):
        """测试用户自定义分箱规则."""
        binner = OptimalBinning2D(user_splits_x=[25, 35, 45], user_splits_y=[5000, 10000, 20000])
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        # 检查分箱数
        assert binner.n_bins_x_ == 4  # 3个切分点 -> 4个分箱
        assert binner.n_bins_y_ == 4

    def test_strict_axis_user_splits_preserve_range_and_precision(self, sample_df):
        """二维分箱应能显式把两轴规则传递为固定分箱。"""
        splits_x = [10.123456, 35.000001, 80.987654]
        splits_y = [-1000.25, 10000.125, 60000.75]
        binner = OptimalBinning2D(
            user_splits_x=splits_x,
            user_splits_y=splits_y,
            user_splits_fixed_x=True,
            user_splits_fixed_y=True,
            n_jobs=2,
        ).fit(sample_df, y=sample_df["target"], features=["age", "income"])

        np.testing.assert_array_equal(binner.splits_x_, np.asarray(splits_x))
        np.testing.assert_array_equal(binner.splits_y_, np.asarray(splits_y))

    def test_axis_fit_is_one_parallel_batch_and_child_config_has_priority(self, sample_df, monkeypatch):
        """X/Y 轴同批提交，子级显式并行配置不被父级覆盖。"""
        original = OptimalBinning2D._parallel_execute
        submissions = []

        def recording_execute(self, function, tasks, **kwargs):
            task_list = list(tasks)
            submissions.append((function.__name__, task_list, dict(kwargs)))
            return original(self, function, task_list, **kwargs)

        monkeypatch.setattr(OptimalBinning2D, "_parallel_execute", recording_execute)
        binner = OptimalBinning2D(
            n_jobs=2,
            parallel_backend="threading",
            x_params={"n_jobs": 1, "parallel_backend": "loky"},
        ).fit(sample_df, y=sample_df["target"], features=["age", "income"])

        assert len(submissions) == 1
        function_name, tasks, options = submissions[0]
        workload = options.pop("workload")
        assert (function_name, tasks, options) == (
            "_fit_axis_binner",
            [True, False],
            {
                "task_labels": ["age", "income"],
                "default_backend": "threading",
                "has_parallel_children": True,
            },
        )
        assert workload.task_count == 2
        assert workload.rows == len(sample_df)
        assert workload.columns == 2
        assert workload.operation == "二维分箱轴拟合"
        assert binner.binner_x_.n_jobs == 1
        assert binner.binner_x_.parallel_backend == "loky"
        assert binner.binner_y_.n_jobs == 2
        assert binner.binner_y_.parallel_backend == "threading"

    def test_user_splits_nan_maps_missing_to_selected_ordinary_bin(self, sample_df):
        """用户规则中的 np.nan 应选择普通箱，而不是预留独立缺失箱."""
        binner = OptimalBinning2D(
            user_splits_x=[25, 35, 45],
            user_splits_y=[5000, 10000, 20000, np.nan],
            max_n_bins_2d=20,
        )
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        cross = binner.get_cross_table()
        missing_y = cross["特征2分箱"] == -1
        assert not missing_y.any()
        assert binner.binner_y_._user_missing_bin_targets_["income"] == 3
        assert binner.solution_.shape == (binner.n_bins_x_, binner.n_bins_y_)

        table = binner.get_bin_table()
        missing_bins = table["分箱标签"].str.endswith(" × 缺失值")
        assert not missing_bins.any()

        future = sample_df[["age", "income"]].iloc[[0]].copy()
        future["income"] = np.nan
        indices = binner.transform(future, metric="indices").iloc[0, 0]
        woe = binner.transform(future, metric="woe").iloc[0, 0]
        assert indices >= 0
        assert not np.isnan(woe)

    @pytest.mark.parametrize(
        "global_value, x_value, y_value, expected_x, expected_y",
        [
            (True, False, None, False, True),
            (False, True, None, True, False),
            (True, None, False, True, False),
        ],
    )
    def test_axis_missing_separate_overrides_global(
        self,
        sample_df,
        global_value,
        x_value,
        y_value,
        expected_x,
        expected_y,
    ):
        """x/y 缺失值配置应覆盖全局配置，并分别控制缺失行列."""
        df = sample_df.copy()
        df.loc[df.index[:20], "age"] = np.nan
        df.loc[df.index[20:40], "income"] = np.nan
        binner = OptimalBinning2D(
            max_n_bins=4,
            missing_separate=global_value,
            missing_separate_x=x_value,
            missing_separate_y=y_value,
        )
        binner.fit(df, y=df["target"], features=["age", "income"])

        cross = binner.get_cross_table()
        assert binner.binner_x_.missing_separate is expected_x
        assert binner.binner_y_.missing_separate is expected_y
        assert bool((cross["特征1分箱"] == -1).any()) is expected_x
        assert bool((cross["特征2分箱"] == -1).any()) is expected_y
        assert cross["样本总数"].sum() == len(df)

        transformed = binner.transform(df[["age", "income"]], metric="indices")
        assert transformed.iloc[:, 0].ge(0).all()

        rules = binner.export_rules()
        assert any(pd.isna(value) for value in rules["age"]) is (not expected_x)
        assert any(pd.isna(value) for value in rules["income"]) is (not expected_y)

    def test_method_parameter(self, sample_df):
        """测试不同分箱方法."""
        methods = ["quantile", "uniform"]

        for method in methods:
            binner = OptimalBinning2D(method=method, max_n_bins=4)
            binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

            assert binner._is_fitted
            cross_table = binner.get_cross_table()
            assert len(cross_table) > 0

    def test_monotonic_constraint(self, sample_df):
        """测试单调性约束."""
        binner = OptimalBinning2D(monotonic="descending", max_n_bins=5)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        assert binner._is_fitted
        cross_table = binner.get_cross_table()
        assert len(cross_table) > 0

    def test_x1_y_params(self, sample_df):
        """测试 x_params / y_params 扩展参数."""
        binner = OptimalBinning2D(
            max_n_bins=5,
            max_n_bins_x=3,
            max_n_bins_y=4,
            min_bin_size_x=0.01,
            min_bin_size_y=0.01,
            x_params={"monotonic": "descending"},
            y_params={"method": "uniform"},
        )
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        assert binner._is_fitted
        # 特征1应使用 max_n_bins_x=3
        assert binner.n_bins_x_ <= 3
        # 特征2应使用 max_n_bins_y=4
        assert binner.n_bins_y_ <= 4
        cross_table = binner.get_cross_table()
        assert len(cross_table) == binner.n_bins_x_ * binner.n_bins_y_

    def test_individual_bin_params(self, sample_df):
        """测试特征独立的分箱参数（max_n_bins_x / max_n_bins_y 等）."""
        binner = OptimalBinning2D(
            max_n_bins_x=3,
            max_n_bins_y=2,
            min_bin_size_x=0.05,
            min_bin_size_y=0.1,
            method_x="uniform",
            method_y="quantile",
        )
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        assert binner._is_fitted
        assert binner.n_bins_x_ == 3
        assert binner.n_bins_y_ == 2
        cross_table = binner.get_cross_table()
        assert len(cross_table) == 3 * 2

    def test_explicit_axis_params_override_params_and_global(self):
        """显式轴向参数应覆盖轴向 params 和全局参数."""
        binner = OptimalBinning2D(
            max_n_bins=8,
            method="quantile",
            monotonic="descending",
            max_n_bins_x=3,
            method_x="uniform",
            monotonic_x="ascending",
            x_params={
                "max_n_bins": 4,
                "method": "mdlp",
                "monotonic": "descending",
                "min_n_bins": 1,
            },
        )

        axis_binner = binner._create_binner(is_x=True)

        assert axis_binner.max_n_bins == 3
        assert axis_binner.method == "uniform"
        assert axis_binner.monotonic == "ascending"
        assert axis_binner.min_n_bins == 1

    def test_axis_params_override_global_when_explicit_axis_params_are_absent(self):
        """未传显式轴向参数时，轴向 params 应覆盖全局参数."""
        binner = OptimalBinning2D(
            max_n_bins=8,
            method="quantile",
            monotonic=False,
            y_params={
                "max_n_bins": 4,
                "method": "uniform",
                "monotonic": "descending",
            },
        )

        axis_binner = binner._create_binner(is_x=False)

        assert axis_binner.max_n_bins == 4
        assert axis_binner.method == "uniform"
        assert axis_binner.monotonic == "descending"

    def test_explicit_axis_param_replaces_invalid_params_value_before_validation(self):
        """被显式轴向值覆盖的非法 params 值不应参与最终配置校验."""
        binner = OptimalBinning2D(
            max_n_bins_x=3,
            x_params={"max_n_bins": 0},
        )

        axis_binner = binner._create_binner(is_x=True)

        assert axis_binner.max_n_bins == 3


class TestOptimalBinning2DEdgeCases:
    """边界情况测试."""

    def test_empty_features(self, sample_df):
        """测试空特征列表."""
        binner = OptimalBinning2D()

        with pytest.raises(ValueError):
            binner.fit(sample_df, y=sample_df["target"], features=[])

    def test_single_feature(self, sample_df):
        """测试只有一个特征."""
        binner = OptimalBinning2D()

        with pytest.raises(ValueError):
            binner.fit(sample_df, y=sample_df["target"], features=["age"])

    def test_invalid_feature(self, sample_df):
        """测试无效特征名."""
        binner = OptimalBinning2D()

        with pytest.raises(Exception):
            binner.fit(sample_df, y=sample_df["target"], features=["invalid_col", "income"])

    def test_not_fitted_error(self):
        """测试未拟合时的错误."""
        binner = OptimalBinning2D()

        with pytest.raises(Exception):
            binner.get_cross_table()

    def test_transform_not_fitted(self):
        """测试未拟合时transform的错误."""
        binner = OptimalBinning2D()

        df = pd.DataFrame({"age": [25, 30], "income": [5000, 6000]})
        with pytest.raises(Exception):
            binner.transform(df)

    def test_axis_handle_unknown_raise_is_propagated(self):
        """二维分箱必须把轴向 raise 策略传递给内部一维分箱器。"""
        X = pd.DataFrame({"city": ["A", "B", "A", "B"] * 20, "income": np.arange(80, dtype=float)})
        y = pd.Series([0, 1, 0, 1] * 20, name="target")
        binner = OptimalBinning2D(
            max_n_bins=2,
            x_params={"handle_unknown": "raise"},
        ).fit(X, y)

        with pytest.raises(ValueError, match="特征 'city'.*未知类别.*'C'"):
            binner.transform(pd.DataFrame({"city": ["C"], "income": [10.0]}))


class TestOptimalBinning2DStats:
    """统计指标测试."""

    def test_iv_interaction(self, sample_df):
        """测试交互IV值计算."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        # IV应该是正数
        assert binner.iv_interaction_ >= 0

        # IV应该等于合并后二维分箱的分档IV之和
        binning_table = binner.get_bin_table()
        iv_sum = binning_table.loc[binning_table["分箱"] >= 0, "分档IV值"].sum()
        assert abs(binner.iv_interaction_ - iv_sum) < 1e-6

    def test_bad_rate_range(self, sample_df):
        """测试坏样本率范围."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        cross_table = binner.get_cross_table()

        # 有样本的箱坏样本率应该在0-1之间
        non_empty = cross_table[cross_table["样本总数"] > 0]
        assert (non_empty["坏样本率"] >= 0).all()
        assert (non_empty["坏样本率"] <= 1).all()

    def test_sample_count_sum(self, sample_df):
        """测试样本数总和."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        cross_table = binner.get_cross_table()
        total = cross_table["样本总数"].sum()

        # 总样本数应该等于有效样本数
        assert total > 0


class TestOptimalBinning2DRepr:
    """字符串表示测试."""

    def test_repr_not_fitted(self):
        """测试未拟合时的repr."""
        binner = OptimalBinning2D()
        repr_str = repr(binner)
        assert "OptimalBinning2D" in repr_str
        assert "fitted=False" in repr_str

    def test_repr_fitted(self, sample_df):
        """测试拟合后的repr."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        repr_str = repr(binner)
        assert "OptimalBinning2D" in repr_str
        assert "fitted=True" in repr_str
        assert "age" in repr_str
        assert "income" in repr_str


class TestOptimalBinning2DExport:
    """导出功能测试."""

    def test_export_rules(self, sample_df):
        """缺失独立箱由配置表达，导出规则不再用 NaN 冒充普通箱位置."""
        binner = OptimalBinning2D(max_n_bins=4, missing_separate=True)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        rules = binner.export_rules()

        assert "age" in rules
        assert "income" in rules
        assert isinstance(rules["age"], list)
        assert isinstance(rules["income"], list)
        assert len(rules["age"]) > 0
        assert len(rules["income"]) > 0
        assert not any(pd.isna(value) for value in rules["age"])
        assert not any(pd.isna(value) for value in rules["income"])

    def test_import_rules(self, sample_df):
        """导入规则必须重拟合轴分箱并立即改变 transform 使用的状态."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        before = binner.transform(sample_df[["age", "income"]], metric="indices")
        rules = {"age": [np.nan, 25, 35], "income": [5000, 10000]}
        binner.import_rules(rules, X=sample_df[["age", "income"]], y=sample_df["target"])

        after = binner.transform(sample_df[["age", "income"]], metric="indices")
        assert pd.isna(binner.user_splits_x[0])
        assert binner.user_splits_x[1:] == [25, 35]
        assert binner.user_splits_y == [5000, 10000]
        assert binner.user_splits_fixed_x is True
        assert binner.user_splits_fixed_y is True
        assert binner.splits_x_.tolist() == [25.0, 35.0]
        assert binner.splits_y_.tolist() == [5000.0, 10000.0]
        assert not before.equals(after)

    def test_missing_without_merge_target_remains_separate_in_2d(self):
        """missing_separate=False 且不存在普通箱时，二维分箱不能把 -1 强制改成 0."""
        df = pd.DataFrame(
            {
                "x": [np.nan, np.nan, np.nan, np.nan],
                "y": [1.0, 2.0, 3.0, 4.0],
                "target": [0, 1, 0, 1],
            }
        )
        binner = OptimalBinning2D(max_n_bins=2, missing_separate=False)

        binner.fit(df, y=df["target"], features=["x", "y"])

        assert binner.binner_x_.transform(df[["x"]]).iloc[:, 0].eq(-1).all()
        assert binner._has_missing_x_ is True

    def test_get_bin_table_cross(self, sample_df):
        """测试 get_bin_table() 默认返回合并后二维分箱表."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        table = binner.get_bin_table()
        cross = binner.get_cross_table()
        assert len(table[table["分箱"] >= 0]) == binner.n_bins_2d_
        assert list(table.columns[:6]) == ["指标名称", "指标含义", "分箱", "分箱标签", "样本总数", "样本占比"]
        assert table["指标名称"].eq("ageXincome").all()
        assert table["指标含义"].isna().all()
        assert {"分箱", "分箱标签"}.issubset(cross.columns)


class TestOptimalBinning2DMerge:
    """最终二维合并分箱测试."""

    def test_auto_monotonic_direction_reuses_fitted_axis_trend(self):
        """自动方向应复用一维分箱器的实际识别结果."""
        binner = OptimalBinning2D(monotonic="auto_asc_desc")
        binner.feature_x_ = "x"
        binner.binner_x_ = SimpleNamespace(
            monotonic="auto_asc_desc",
            monotonic_trend_={"x": "descending"},
            bin_tables_={},
        )

        assert binner._resolve_axis_monotonic_trend(is_x=True) == "descending"

    def test_non_directional_axis_trend_is_not_reinterpreted(self):
        """峰谷趋势不得由二维逻辑重新解释为单增或单减."""
        binner = OptimalBinning2D(monotonic="auto")
        binner.feature_y_ = "y"
        binner.binner_y_ = SimpleNamespace(
            monotonic="auto",
            monotonic_trend_={"y": "peak"},
            bin_tables_={},
        )

        assert binner._resolve_axis_monotonic_trend(is_x=False) is None

    def test_direction_names_follow_base_binning_bad_rate_contract(self):
        """ascending/descending 应沿用坏样本率随分箱索引变化的定义."""
        solution = np.array([[0], [1]])
        ascending_counts = {0: (1.0, 9.0), 1: (8.0, 2.0)}
        descending_counts = {0: (8.0, 2.0), 1: (1.0, 9.0)}
        binner = OptimalBinning2D()
        binner.n_bins_x_ = 2
        binner.n_bins_y_ = 1

        assert not binner._monotonic_violations(solution, ascending_counts, "ascending", None)
        assert not binner._monotonic_violations(solution, descending_counts, "descending", None)
        assert binner._monotonic_violations(solution, ascending_counts, "descending", None)

    def test_merge_limit_and_connected_regions(self, sample_df):
        binner = OptimalBinning2D(max_n_bins=5, max_n_bins_2d=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        assert 1 <= binner.n_bins_2d_ <= 4
        for bin_id in range(binner.n_bins_2d_):
            cells = set(map(tuple, np.argwhere(binner.solution_ == bin_id)))
            visited = {next(iter(cells))}
            pending = list(visited)
            while pending:
                i, j = pending.pop()
                for neighbour in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                    if neighbour in cells and neighbour not in visited:
                        visited.add(neighbour)
                        pending.append(neighbour)
            assert visited == cells

    def test_transform_uses_merged_solution(self, sample_df):
        binner = OptimalBinning2D(max_n_bins=4, max_n_bins_2d=3)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        x_bins = binner.binner_x_.transform(sample_df[["age"]], metric="indices")["age"].to_numpy()
        y_bins = binner.binner_y_.transform(sample_df[["income"]], metric="indices")["income"].to_numpy()
        expected = binner.solution_[x_bins, y_bins]
        actual = binner.transform(sample_df[["age", "income"]], metric="indices")["ageXincome"].to_numpy()
        np.testing.assert_array_equal(actual, expected)

        woe = binner.transform(sample_df[["age", "income"]], metric="woe")["ageXincome"].to_numpy()
        np.testing.assert_allclose(woe, binner._woe_2d_[expected])

    def test_transform_maps_observed_missing_bin_metrics(self, sample_df):
        """训练中出现的缺失箱应返回其统计值，而不是 NaN."""
        df = sample_df.copy()
        df.loc[df.index[:20], "age"] = np.nan
        binner = OptimalBinning2D(max_n_bins=4, missing_separate=True)
        binner.fit(df, y=df["target"], features=["age", "income"])

        transformed = {metric: binner.transform(df[["age", "income"]], metric=metric)["ageXincome"] for metric in ("indices", "bins", "woe", "event_rate")}
        missing = df["age"].isna()

        assert (transformed["indices"][missing] >= 0).all()
        assert (transformed["indices"][~missing] >= 0).all()
        assert transformed["bins"][missing].str.startswith("缺失值 × ").all()
        assert transformed["woe"][missing].notna().all()
        assert transformed["event_rate"][missing].notna().all()
        table = binner.get_bin_table().set_index("分箱")
        expected_woe = transformed["indices"][missing].map(table["分档WOE值"])
        expected_rate = transformed["indices"][missing].map(table["坏样本率"])
        np.testing.assert_allclose(transformed["woe"][missing], expected_woe)
        np.testing.assert_allclose(transformed["event_rate"][missing], expected_rate)

    def test_binning_table_uses_hscredit_metrics(self, sample_df):
        binner = OptimalBinning2D(max_n_bins=4, max_n_bins_2d=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])
        table = binner.get_bin_table()

        expected_columns = [
            "指标名称",
            "指标含义",
            "分箱",
            "分箱标签",
            "样本总数",
            "样本占比",
            "好样本数",
            "坏样本数",
            "坏样本率",
            "分档WOE值",
            "分档IV值",
            "指标IV值",
            "LIFT值",
            "坏账改善",
            "风险拒绝比",
            "累积LIFT值",
            "分档KS值",
        ]
        assert set(expected_columns).issubset(table.columns)
        assert table["样本总数"].sum() == len(sample_df)

    def test_missing_bins_form_cartesian_product_in_required_order(self, sample_df):
        df = sample_df.copy()
        df.loc[df.index[:40], "age"] = np.nan
        df.loc[df.index[40:80], "income"] = np.nan
        df.loc[df.index[80:100], ["age", "income"]] = np.nan

        binner = OptimalBinning2D(max_n_bins=4, max_n_bins_2d=5, missing_separate=True)
        binner.fit(df, y=df["target"], features=["age", "income"])
        cross = binner.get_cross_table()

        assert len(cross) == (binner.n_bins_x_ + 1) * (binner.n_bins_y_ + 1)
        assert cross["样本总数"].sum() == len(df)
        assert binner.get_bin_table()["样本总数"].sum() == len(df)

        groups = np.select(
            [
                (cross["特征1分箱"] >= 0) & (cross["特征2分箱"] >= 0),
                (cross["特征1分箱"] >= 0) & (cross["特征2分箱"] == -1),
                (cross["特征1分箱"] == -1) & (cross["特征2分箱"] >= 0),
            ],
            [0, 1, 2],
            default=3,
        )
        assert groups.tolist() == sorted(groups.tolist())
        assert cross.loc[cross["特征1分箱"] == -1, "特征1标签"].eq("缺失值").all()
        assert cross.loc[cross["特征2分箱"] == -1, "特征2标签"].eq("缺失值").all()
        assert cross["分箱"].ge(0).all()
        assert cross["分箱标签"].notna().all()
        assert list(cross.columns[10:]) == list(binner.get_bin_table().columns[4:])

    def test_missing_row_and_column_follow_non_missing_axis_monotonicity(self, sample_df):
        df = sample_df.copy()
        df.loc[df.index[:120], "age"] = np.nan
        df.loc[df.index[120:240], "income"] = np.nan
        binner = OptimalBinning2D(
            max_n_bins=4,
            max_n_bins_2d=6,
            monotonic_x="ascending",
            monotonic_y="descending",
            missing_separate=True,
        )
        binner.fit(df, y=df["target"], features=["age", "income"])
        table = binner.get_bin_table().set_index("分箱")
        counts = {int(bin_id): (float(row["坏样本数"]), float(row["好样本数"])) for bin_id, row in table.iterrows()}
        assert not binner._monotonic_violations(binner.solution_, counts, "ascending", "descending")

    def test_axis_monotonic_constraint(self):
        rng = np.random.RandomState(7)
        n = 2500
        age = rng.uniform(18, 70, n)
        income = rng.uniform(2000, 50000, n)
        probability = 1 / (1 + np.exp(-(-5 + age / 18 + income / 25000)))
        target = rng.binomial(1, probability)
        df = pd.DataFrame({"age": age, "income": income, "target": target})

        binner = OptimalBinning2D(
            max_n_bins=5,
            max_n_bins_2d=6,
            monotonic_x="ascending",
            monotonic_y="ascending",
        )
        binner.fit(df, y=df["target"], features=["age", "income"])
        normal = binner.get_bin_table().query("分箱 >= 0")
        counts = {int(row["分箱"]): (float(row["坏样本数"]), float(row["好样本数"])) for _, row in normal.iterrows()}
        assert not binner._monotonic_violations(binner.solution_, counts, "ascending", "ascending")

    def test_monotonic_hard_constraint_on_noisy_data(self):
        """硬约束：即便目标完全随机（非单调），合并结果也必须零单调违例."""
        rng = np.random.RandomState(123)
        n = 1500
        df = pd.DataFrame(
            {
                "a": rng.rand(n),
                "c": rng.rand(n),
                "target": rng.randint(0, 2, n),  # 与特征无关，天然非单调
            }
        )

        for trend_x, trend_y in [("ascending", "ascending"), ("descending", "descending"), ("ascending", "descending")]:
            binner = OptimalBinning2D(
                max_n_bins=5,
                max_n_bins_2d=8,
                monotonic_x=trend_x,
                monotonic_y=trend_y,
            )
            binner.fit(df, y=df["target"], features=["a", "c"])
            normal = binner.get_bin_table().query("分箱 >= 0")
            counts = {int(row["分箱"]): (float(row["坏样本数"]), float(row["好样本数"])) for _, row in normal.iterrows()}
            # 硬约束：合并后必须零违例（软约束在随机数据上通常无法保证）
            assert not binner._monotonic_violations(binner.solution_, counts, trend_x, trend_y), f"单调硬约束未满足: trend_x={trend_x}, trend_y={trend_y}"
            # 仍保持连通区域
            for bin_id in range(binner.n_bins_2d_):
                cells = set(map(tuple, np.argwhere(binner.solution_ == bin_id)))
                visited = {next(iter(cells))}
                pending = list(visited)
                while pending:
                    i, j = pending.pop()
                    for nb in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                        if nb in cells and nb not in visited:
                            visited.add(nb)
                            pending.append(nb)
                assert visited == cells

    def test_get_bin_table_feature(self, sample_df):
        """测试 get_bin_table(feature) 返回独立分箱表."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        table_x = binner.get_bin_table("age")
        assert "分箱" in table_x.columns or "分箱标签" in table_x.columns
        assert len(table_x) == binner.n_bins_x_

        table_y = binner.get_bin_table("income")
        assert len(table_y) == binner.n_bins_y_

    def test_get_stats(self, sample_df):
        """测试 get_stats 方法."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        stats = binner.get_stats()
        assert "age" in stats
        assert "income" in stats
        assert "n_bins_" in stats["age"]
        assert "bin_table" in stats["age"]

        s = binner.get_stats("age")
        assert "n_bins_" in s
        assert "bin_table" in s

    def test_get_splits(self, sample_df):
        """测试 get_splits 方法."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        splits = binner.get_splits()
        assert "age" in splits
        assert "income" in splits

        import numpy as np

        splits_x = binner.get_splits("age")
        assert isinstance(splits_x, np.ndarray) or isinstance(splits_x, list)

    def test_get_marginal_stats(self, sample_df):
        """测试获取边缘分箱统计."""
        binner = OptimalBinning2D(max_n_bins=4)
        binner.fit(sample_df, y=sample_df["target"], features=["age", "income"])

        marginal = binner.get_marginal_stats()

        assert "age" in marginal
        assert "income" in marginal
        assert isinstance(marginal["age"], pd.DataFrame)
        assert isinstance(marginal["income"], pd.DataFrame)


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


def test_inherits_sklearn_estimator_and_transformer():
    binner = OptimalBinning2D(x_params={"method": "quantile"})
    assert isinstance(binner, BaseEstimator)
    assert isinstance(binner, TransformerMixin)
    assert not [name for name in vars(binner) if name.endswith("_") and not name.startswith("_")]
    cloned = clone(binner)
    assert cloned.get_params(deep=False) == binner.get_params(deep=False)


def test_sklearn_feature_metadata_and_artifact(tmp_path):
    X = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6], "y": [6, 5, 4, 3, 2, 1]})
    target = pd.Series([0, 0, 0, 1, 1, 1])
    binner = OptimalBinning2D(max_n_bins=2).fit(X, target)

    assert binner.n_features_in_ == 2
    assert binner.feature_names_in_.tolist() == ["x", "y"]
    assert binner.get_feature_names_out().tolist() == ["xXy"]

    path = binner.save_artifact(tmp_path / "binning_2d.joblib")
    restored = OptimalBinning2D.load_artifact(path)
    pd.testing.assert_frame_equal(restored.transform(X), binner.transform(X))


def test_dataframe_without_features_requires_exactly_two_columns():
    """未指定 features 时不得静默截取 DataFrame 前两列。"""
    frame = pd.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "y": [4, 3, 2, 1],
            "unused": [9, 9, 8, 8],
        }
    )
    target = pd.Series([0, 0, 1, 1], name="目标")

    with pytest.raises(ValueError, match="恰好包含 2 个特征"):
        OptimalBinning2D(max_n_bins=2).fit(frame, target)


@pytest.mark.parametrize(
    ("features", "message"),
    [
        (["x"], "必须包含两个特征名"),
        (["x", "x"], "两个特征必须不同"),
    ],
)
def test_features_must_name_two_distinct_columns(features, message):
    frame = pd.DataFrame({"x": [1, 2, 3, 4], "y": [4, 3, 2, 1]})
    target = pd.Series([0, 0, 1, 1], name="目标")

    with pytest.raises(ValueError, match=message):
        OptimalBinning2D(max_n_bins=2).fit(frame, target, features=features)


def test_input_rejects_misaligned_target_length_and_index():
    frame = pd.DataFrame({"x": range(6), "y": range(6)}, index=range(10, 16))

    with pytest.raises(ValueError, match="长度不一致"):
        OptimalBinning2D(max_n_bins=2).fit(frame, np.array([0, 1, 0]))
    with pytest.raises(ValueError, match="索引不一致"):
        OptimalBinning2D(max_n_bins=2).fit(frame, pd.Series([0, 1, 0, 1, 0, 1]))


def test_input_requires_zero_one_binary_target():
    frame = pd.DataFrame({"x": range(6), "y": range(6)})

    with pytest.raises(ValueError, match="0/1 二分类"):
        OptimalBinning2D(max_n_bins=2).fit(frame, pd.Series([1, 2, 1, 2, 1, 2]))


def test_explicit_axis_dtype_controls_child_binner_type():
    frame = pd.DataFrame(
        {
            "code": [1, 2, 3, 1, 2, 3] * 20,
            "amount": [str(value) for value in range(1, 121)],
        }
    )
    target = pd.Series(([0, 1, 0, 1, 0, 1] * 20), name="目标")
    binner = OptimalBinning2D(
        max_n_bins=3,
        min_bin_size=0.01,
        dtype_x="categorical",
        dtype_y="numerical",
    ).fit(frame, target)

    assert binner.binner_x_.feature_types_["code"] == "categorical"
    assert binner.binner_y_.feature_types_["amount"] == "numerical"
    assert binner.transform(frame).notna().all().all()


def test_invalid_axis_dtype_and_unknown_child_parameter_raise():
    frame = pd.DataFrame({"x": range(20), "y": range(20)})
    target = pd.Series([0, 1] * 10, name="目标")

    with pytest.raises(ValueError, match="dtype_x"):
        OptimalBinning2D(dtype_x="number").fit(frame, target)
    with pytest.raises(ValueError, match="x_params.*not_a_parameter"):
        OptimalBinning2D(x_params={"not_a_parameter": 1}).fit(frame, target)


@pytest.mark.parametrize("invalid", [-0.2, 0, True, np.nan, "0.1", 1.5])
def test_invalid_2d_min_bin_size_raises_chinese_error(invalid):
    frame = pd.DataFrame({"x": range(20), "y": range(20)[::-1]})
    target = pd.Series([0, 1] * 10, name="目标")

    with pytest.raises(ValueError, match="min_bin_size 必须是"):
        OptimalBinning2D(max_n_bins=2, min_bin_size=invalid).fit(frame, target)


def test_grid_table_keeps_cell_metrics_separate_from_final_2d_bins(sample_df):
    """网格单元编号不得被最终二维区域编号覆盖。"""
    binner = OptimalBinning2D(max_n_bins=4, max_n_bins_2d=2).fit(
        sample_df,
        sample_df["target"],
        features=["age", "income"],
    )

    grid = binner.get_cross_table()
    assert grid.equals(binner.grid_table_)
    assert binner.cross_table_.equals(binner.grid_table_)
    assert {"分箱", "分箱标签", "二维分箱", "二维分箱标签"}.issubset(grid.columns)
    assert grid["分箱"].is_unique
    assert grid["分箱"].tolist() == list(range(len(grid)))
    assert grid["二维分箱"].nunique() == binner.n_bins_2d_

    x_bins = binner.binner_x_.transform(sample_df[["age"]], metric="indices")["age"]
    y_bins = binner.binner_y_.transform(sample_df[["income"]], metric="indices")["income"]
    first = grid.iloc[0]
    mask = (x_bins == first["特征1分箱"]) & (y_bins == first["特征2分箱"])
    assert first["样本总数"] == int(mask.sum())
    if mask.any():
        assert first["坏样本率"] == pytest.approx(float(sample_df.loc[mask, "target"].mean()))


def test_binning_table_label_exactly_describes_non_rectangular_region():
    """阶梯形二维箱不能被轴投影标签错误扩大成完整矩形。"""
    frame = pd.DataFrame(
        {
            "x": np.repeat([0.5, 1.5, 2.5], 30),
            "y": np.tile(np.repeat([0.5, 1.5, 2.5], 10), 3),
        }
    )
    target = pd.Series([0, 1] * 45, name="目标")
    binner = OptimalBinning2D(
        max_n_bins=3,
        max_n_bins_2d=3,
        min_bin_size=0.01,
        user_splits_x=[1.0, 2.0],
        user_splits_y=[1.0, 2.0],
        user_splits_fixed_x=True,
        user_splits_fixed_y=True,
        retain_training_data=True,
    ).fit(frame, target)

    # 手工构造一个阶梯形区域 0；其精确范围由三个矩形条带组成。
    binner.solution_ = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 2, 1],
        ]
    )
    binner.n_bins_2d_ = 3
    binner._compute_binning_table()

    labels = binner.binning_table_.set_index("分箱")["分箱标签"]
    assert labels.loc[0] == ("[-inf, 1) × [-inf, +inf) ∪ " "[1, 2) × [-inf, 2) ∪ " "[2, +inf) × [-inf, 1)")
    assert labels.loc[1] == "[1, +inf) × [2, +inf)"
    assert labels.loc[2] == "[2, +inf) × [1, 2)"


def test_binning_table_label_keeps_interval_shaped_categories_literal():
    """形似区间的类别文本不能按数值边界拆分或改写。"""
    frame = pd.DataFrame(
        {
            "x": ["(A,B)", "(C,D)"] * 60,
            "y": np.tile([0.5, 1.5, 2.5, 3.5], 30),
        }
    )
    target = pd.Series([0, 1, 1, 0] * 30, name="目标")
    binner = OptimalBinning2D(
        max_n_bins=2,
        max_n_bins_2d=2,
        dtype_x="categorical",
        user_splits_x=[["(A,B)"], ["(C,D)"]],
        user_splits_y=[2.0],
        user_splits_fixed_x=True,
        user_splits_fixed_y=True,
        retain_training_data=True,
    ).fit(frame, target)

    binner.solution_ = np.array([[0, 1], [0, 1]])
    binner.n_bins_2d_ = 2
    binner._compute_binning_table()

    labels = binner.binning_table_.set_index("分箱")["分箱标签"]
    assert labels.loc[0] == "((A,B) ∪ (C,D)) × [-inf, 2)"
    assert labels.loc[1] == "((A,B) ∪ (C,D)) × [2, +inf)"


def test_max_n_bins_2d_counts_observed_missing_regions():
    rng = np.random.RandomState(2026)
    size = 480
    frame = pd.DataFrame({"x": rng.normal(size=size), "y": rng.normal(size=size)})
    frame.loc[:39, "x"] = np.nan
    frame.loc[40:79, "y"] = np.nan
    frame.loc[80:119, ["x", "y"]] = np.nan
    target = pd.Series(rng.randint(0, 2, size), name="目标")

    binner = OptimalBinning2D(
        max_n_bins=3,
        max_n_bins_2d=4,
        min_bin_size=0.01,
        missing_separate=True,
    ).fit(frame, target)

    assert binner.n_bins_2d_ <= 4
    assert binner.get_bin_table().query("分箱 >= 0")["分箱"].nunique() <= 4


def _assert_grid_rule_coverage(binner, frame, expected):
    """每个交叉格必须只命中一条可执行规则，且规则编号和转换结果与预期一致。"""
    np.testing.assert_array_equal(binner.transform(frame, metric="indices").iloc[:, 0], expected)
    expressions = binner.region_expressions()
    assert set(expected) <= set(expressions) == set(binner.get_bin_table()["分箱"])
    for region, expression in expressions.items():
        np.testing.assert_array_equal(Rule(expression).predict(frame), expected == region)


def test_empty_missing_row_cells_share_observed_region_without_changing_counts():
    """甲缺失时仅观测到乙也缺失，另外两个空格仍应归入同一缺失行的已有区域。"""
    # 每个坐标取一个代表值，包含恰好落在切点上的样本以及全部缺失组合。
    cells = pd.DataFrame(
        [(x, y) for x in (6.0, 6.5, 7.5, np.nan) for y in (1800.0, 1826.3395, np.nan)],
        columns=["甲", "乙"],
    )
    counts = np.array([3, 12, 5858, 0, 0, 98, 0, 1, 25, 0, 0, 4515])
    bads = np.array([1, 1, 1530, 0, 0, 16, 0, 0, 3, 0, 0, 1485])
    frame = cells.loc[cells.index.repeat(counts)].reset_index(drop=True)
    target = pd.Series(np.concatenate([np.arange(n) < bad for n, bad in zip(counts, bads)]).astype(int))
    binner = OptimalBinning2D(
        user_splits_x=[6.5, 7.5],
        user_splits_y=[1826.3395],
        user_splits_fixed_x=True,
        user_splits_fixed_y=True,
        max_n_bins_2d=5,
        min_bin_size=1,
        n_jobs=1,
    ).fit(frame, target)

    expected = np.array([[0, 0, 2], [0, 0, 3], [0, 1, 3], [4, 4, 4]])
    np.testing.assert_array_equal(binner.solution_, expected)
    order = pd.MultiIndex.from_product([[0, 1, 2, -1], [0, 1, -1]])
    grid = binner.get_cross_table().set_index(["特征1分箱", "特征2分箱"]).loc[order]
    np.testing.assert_array_equal(grid["二维分箱"], expected.ravel())
    np.testing.assert_array_equal(grid["样本总数"], counts)
    np.testing.assert_array_equal(grid["坏样本数"], bads)
    table = binner.get_bin_table().set_index("分箱")
    assert table["样本总数"].to_dict() == {0: 15, 1: 1, 2: 5858, 3: 123, 4: 4515}
    assert table["坏样本数"].to_dict() == {0: 2, 1: 0, 2: 1530, 3: 19, 4: 1485}
    assert table.loc[4, "分箱标签"] == "缺失值 × ([-inf, +inf) ∪ 缺失值)"
    _assert_grid_rule_coverage(binner, cells, expected.ravel())
    for metric, col in [("bins", "分箱标签"), ("woe", "分档WOE值"), ("event_rate", "坏样本率")]:
        np.testing.assert_array_equal(binner.transform(cells, metric=metric).iloc[:, 0], table.loc[expected.ravel(), col])

    evaluated = binner.evaluate_grid(cells, pd.Series([0, 1] * 6))
    assert evaluated.get_bin_table().set_index("分箱")["样本总数"].to_dict() == {0: 5, 1: 1, 2: 1, 3: 2, 4: 3}


def test_unobserved_missing_combination_does_not_consume_bin_budget():
    rng = np.random.RandomState(2030)
    size = 360
    frame = pd.DataFrame({"x": rng.normal(size=size), "y": rng.normal(size=size)})
    frame.loc[:39, "x"] = np.nan
    frame.loc[40:79, "y"] = np.nan
    target = pd.Series(rng.randint(0, 2, size), name="目标")

    binner = OptimalBinning2D(
        max_n_bins=3,
        max_n_bins_2d=3,
        min_bin_size=0.01,
        missing_separate=True,
    ).fit(frame, target)

    assert binner.n_bins_2d_ <= 3
    unseen_combination = pd.DataFrame({"x": [np.nan], "y": [np.nan]})
    # 两个轴都已有独立缺失箱，双缺失格属于已拟合网格，必须由相邻已有区域覆盖。
    region = binner.solution_[-1, -1]
    assert region >= 0 and region in (binner.solution_[-1, -2], binner.solution_[-2, -1])
    assert binner.get_bin_table()["样本总数"].gt(0).all()
    _assert_grid_rule_coverage(binner, unseen_combination, np.array([region]))


def test_impossible_2d_constraints_raise_clear_errors():
    frame = pd.DataFrame(
        {
            "x": [1.0, np.nan, 2.0, np.nan] * 20,
            "y": [1.0, 2.0, np.nan, np.nan] * 20,
        }
    )
    target = pd.Series([0, 1, 0, 1] * 20, name="目标")

    with pytest.raises(ValueError, match="缺失值语义组数量"):
        OptimalBinning2D(max_n_bins=2, max_n_bins_2d=3, min_bin_size=0.01).fit(frame, target)

    ordinary = pd.DataFrame({"x": np.arange(80), "y": np.arange(80)[::-1]})
    with pytest.raises(ValueError, match="min_bin_size.*无法满足"):
        OptimalBinning2D(max_n_bins=2, min_bin_size=1000).fit(ordinary, target)


def test_special_values_are_included_in_tables_and_joint_iv():
    rng = np.random.RandomState(17)
    size = 240
    frame = pd.DataFrame({"x": rng.normal(size=size), "y": rng.normal(size=size)})
    frame.loc[:29, "x"] = -999
    target = pd.Series(rng.randint(0, 2, size), name="目标")
    binner = OptimalBinning2D(
        max_n_bins=3,
        max_n_bins_2d=3,
        min_bin_size=0.01,
        special_codes_x=[-999],
    ).fit(frame, target)

    final_table = binner.get_bin_table()
    grid_table = binner.get_cross_table()
    assert final_table["样本总数"].sum() == size
    assert grid_table["样本总数"].sum() == size
    assert final_table.loc[final_table["分箱"] == -2, "样本总数"].item() == 30
    assert grid_table.loc[grid_table["分箱"] == -2, "样本总数"].item() == 30
    expected_iv = float(final_table["分档IV值"].sum())
    assert binner.iv_2d_ == pytest.approx(expected_iv)
    assert binner.iv_joint_ == pytest.approx(expected_iv)
    assert final_table["指标IV值"].iloc[0] == pytest.approx(expected_iv)


def test_all_special_values_fit_without_empty_grid_crash():
    size = 80
    frame = pd.DataFrame({"x": [-999] * size, "y": [-888] * size})
    target = pd.Series([0, 1] * (size // 2), name="目标")
    binner = OptimalBinning2D(
        max_n_bins=2,
        special_codes_x=[-999],
        special_codes_y=[-888],
    ).fit(frame, target)

    transformed = binner.transform(frame, metric="indices")
    assert transformed.iloc[:, 0].eq(-2).all()
    assert binner.get_bin_table()["样本总数"].sum() == size
    assert binner.get_cross_table()["样本总数"].sum() == size
    assert binner.get_bin_table().set_index("分箱")["样本总数"].to_dict() == {0: 0, -2: size}
    assert binner.get_bin_table().set_index("分箱").loc[0, "分箱标签"] == "[-inf, +inf) × [-inf, +inf)"
    future = pd.DataFrame({"x": [1, -999, 1, -999], "y": [2, 2, -888, -888]})
    _assert_grid_rule_coverage(binner, future, np.array([0, -2, -2, -2]))


def test_unknown_category_has_complete_neutral_metric_fallbacks():
    frame = pd.DataFrame(
        {
            "city": ["A", "B", "A", "B"] * 30,
            "amount": np.arange(120, dtype=float),
        }
    )
    target = pd.Series([0, 1, 0, 1] * 30, name="目标")
    binner = OptimalBinning2D(max_n_bins=2, min_bin_size=0.01).fit(frame, target)
    unseen = pd.DataFrame({"city": ["C"], "amount": [12.0]})

    assert binner.transform(unseen, metric="indices").iloc[0, 0] == -3
    assert binner.transform(unseen, metric="bins").iloc[0, 0] == "未知值"
    assert binner.transform(unseen, metric="woe").iloc[0, 0] == pytest.approx(0.0)
    assert binner.transform(unseen, metric="event_rate").iloc[0, 0] == pytest.approx(float(target.mean()))


def test_unobserved_single_axis_missing_uses_unknown_fallbacks():
    frame = pd.DataFrame({"x": np.arange(80, dtype=float), "y": np.arange(80, dtype=float)})
    target = pd.Series([0, 1] * 40, name="目标")
    binner = OptimalBinning2D(max_n_bins=3).fit(frame, target)
    unseen = pd.DataFrame({"x": [np.nan, 10.0], "y": [10.0, np.nan]})

    assert binner.transform(unseen, metric="indices").iloc[:, 0].eq(-3).all()
    assert binner.transform(unseen, metric="bins").iloc[:, 0].eq("未知值").all()
    assert binner.transform(unseen, metric="woe").iloc[:, 0].eq(0.0).all()
    assert binner.transform(unseen, metric="event_rate").iloc[:, 0].eq(float(target.mean())).all()


def test_solver_metadata_does_not_claim_global_optimality(sample_df):
    binner = OptimalBinning2D(max_n_bins=3).fit(
        sample_df,
        sample_df["target"],
        features=["age", "income"],
    )

    assert binner.optimization_status_ == "HEURISTIC"
    assert binner.is_optimal_ is False
    assert binner.iv_joint_ == pytest.approx(binner.iv_2d_)
    assert binner.iv_interaction_ == pytest.approx(binner.iv_joint_)


def test_training_data_retention_is_opt_in_and_never_serialized(tmp_path):
    frame = pd.DataFrame({"x": range(40), "y": range(40)[::-1]})
    target = pd.Series([0, 1] * 20, name="目标")

    default_binner = OptimalBinning2D(max_n_bins=2).fit(frame, target)
    assert default_binner._X is None
    assert default_binner._y is None

    retained = OptimalBinning2D(max_n_bins=2, retain_training_data=True).fit(frame, target)
    assert retained._X is not None
    assert retained._y is not None
    path = retained.save_artifact(tmp_path / "retained.joblib")
    restored = OptimalBinning2D.load_artifact(path)
    assert restored._X is None
    assert restored._y is None
    pd.testing.assert_frame_equal(restored.transform(frame), retained.transform(frame))


def test_categorical_rules_round_trip_with_explicit_training_data():
    frame = pd.DataFrame(
        {
            "city": ["北京", "上海", "广州", "深圳"] * 30,
            "amount": np.tile([1000.0, 2000.0, 3000.0, 4000.0], 30),
        }
    )
    target = pd.Series([0, 0, 1, 1] * 30, name="目标")
    binner = OptimalBinning2D(max_n_bins=3, min_bin_size=0.01).fit(frame, target)
    rules = binner.export_rules()

    assert isinstance(rules["city"][0], list)
    with pytest.raises(ValueError, match="训练数据已释放"):
        binner.import_rules(rules)

    before = binner.transform(frame, metric="indices")
    binner.import_rules(rules, X=frame, y=target)
    after = binner.transform(frame, metric="indices")
    assert binner.binner_x_.feature_types_["city"] == "categorical"
    assert binner.export_rules()["city"] == rules["city"]
    pd.testing.assert_frame_equal(after, before)
