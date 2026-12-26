"""二分类模型在同分、边界权重与极端原始分数下的回归测试。"""

import numpy as np
import pytest

from hscredit import get_loss, get_metric
from hscredit.core.models.losses import BaseMetric
from hscredit.core.models.losses.adapters import TabNetLossAdapter


@pytest.mark.parametrize("result", [True, np.array(False), "0.5", [0.5], np.array([1]), (0.9, "auc")])
def test_custom_metric_implementations_must_return_a_numeric_scalar(result):
    class InvalidMetric(BaseMetric):
        def __call__(self, y_true, y_pred):
            return result

    for metric in (InvalidMetric(), get_metric(lambda y, p: result, greater_is_better=False)):
        with pytest.raises(ValueError, match="单个有限数值"):
            metric.evaluate([0, 1], [0.2, 0.8])


@pytest.mark.parametrize("name", [" KS ", " GiniMetric "])
def test_registry_accepts_class_names_and_weighted_single_class(name):
    metric = get_metric(name)
    prediction = [[0.8, 0.2], [0.1, 0.9]]
    assert metric([0, 1], prediction) == 1.0
    assert metric.evaluate([0, 1], prediction, [0, 2]) == 0
    assert metric.to_lightgbm()([0, 0], [0.2, 0.9], [1, 1])[1] == 0
    with pytest.raises(ValueError):
        metric.evaluate([0, 0], prediction, [0, 0])


@pytest.mark.parametrize("percent", [1, 3, 5, 10])
def test_lift_aliases_have_explicit_names_and_fixed_quotas(percent):
    y = np.zeros(100)
    y[-1] = 1
    p = np.arange(100) / 100
    for alias in (f"lift_{percent}", f" LIFT@{percent}% "):
        metric = get_metric(alias)
        assert metric.name == f"LIFT@{percent}%"
        assert metric(y, p) == pytest.approx(100 / percent)
        assert get_metric(alias, name="头部", top_ratio=percent / 100).name == "头部"
        with pytest.raises(ValueError, match="top_ratio"):
            get_metric(alias, top_ratio=0.2)
    assert get_metric("lift").name == "LIFT@10%"


def test_brier_registry_and_derived_metric_agree():
    metric = get_metric(" BRIER ")
    loss = get_loss(" brierLOSS ")
    assert metric.name == loss.metric().name == "概率均方误差"
    # 加权平方误差 = (0.1² + 3 × 0.3²) / 4
    for obj in (metric, loss, get_loss(" BRIER_LOSS ")):
        assert obj.evaluate([0, 1], [0.1, 0.7], [1, 3]) == pytest.approx(0.07)


def test_business_counts_and_constraints_respect_exact_decimal_boundaries():
    # 100 人的 7% 正好 7 人；二进制浮点乘法会产生 7.000000000000001。
    probability = np.arange(1, 101) / 101
    labels = np.zeros(100)
    labels[7] = 1
    assert get_metric("bad_debt", approval_rate=0.07)(labels, probability) == 0
    assert get_metric("topk_capture", top_ratio=0.07)(labels, probability[::-1]) == 0
    assert get_metric("topk_lift", top_ratio=0.07)(labels, probability[::-1]) == 0
    loss = get_loss("bad_debt", target_approval_rate=0.07)
    bce = np.mean(-np.log(np.where(labels, probability, 1 - probability)))
    assert loss(labels, probability) == pytest.approx(bce)

    # 有且仅有全通过时符合约束，29 / 100 == 0.29。
    labels[:29] = 1
    approval = get_loss("approval_rate", target_bad_debt_rate=0.29)
    assert approval.approval_rate(labels, probability) == 1
    assert approval.metric(kind="business")(labels, probability) == 1
    assert approval.metric(kind="business")(labels, probability, np.full(100, 0.1)) == 1
    assert get_metric("approval_rate", target_bad_debt_rate=0.28999)(labels, probability) == 0


def test_lift_training_loss_shares_head_slots_at_the_boundary():
    # 头部 2 个名额，同分 3 人各占 2/3。头部好样本权重 4，坏样本权重 8，普通权重 1。
    y = np.array([0, 1, 0, 1])
    p = np.array([0.7, 0.7, 0.7, 0.2])
    weights = np.array([3, 17 / 3, 3, 1])
    loss = get_loss("lift_focused", top_ratio=0.5, penalty_factor=4, positive_class_boost=2)
    expected = np.average(-np.log([0.3, 0.7, 0.3, 0.2]), weights=weights)
    assert loss(y, p) == pytest.approx(expected)
    np.testing.assert_allclose(loss.gradient(y, p), (p - y) / (p * (1 - p)) * weights / weights.mean())


@pytest.mark.parametrize(
    "loss",
    [
        get_loss("lift_focused", top_ratio=0.25),
        get_loss("topk_bad_capture", top_ratio=0.25),
        get_loss("ranking_auc_proxy", hard_mining_ratio=0.25),
    ],
)
def test_initial_tree_gradients_share_ties_without_using_row_order(loss):
    y = np.array([0, 0, 1, 1])
    x = np.zeros(4)
    p = np.full(4, 0.5)
    # 首轮所有预测相同，同类样本应具有相同的梯度和二阶导。
    for values in (loss.gradient(y, p), loss.hessian(y, p)):
        np.testing.assert_allclose(values, values[[1, 0, 3, 2]])
    order = [3, 1, 0, 2]
    for objective in (loss.to_xgboost(api="sklearn"), loss.to_lightgbm()):
        grad, hess = objective(y, x)
        reordered = objective(y[order], x)
        np.testing.assert_allclose(reordered[0], grad[order])
        np.testing.assert_allclose(reordered[1], hess[order])


def test_rank_proxy_hard_mining_shares_only_the_tied_part_of_its_quota():
    # 违反间隔分别为 0.8、0.6、0.6、0.2，两个名额分配为 1、0.5、0.5、0。
    loss = get_loss("ranking_auc_proxy", hard_mining_ratio=0.5, bce_weight=0, margin=0.2)
    y = [1, 0, 0, 0, 0]
    p = [0.2, 0.8, 0.6, 0.6, 0.2]
    assert loss(y, p) == pytest.approx((0.8**2 + 0.6**2) / 2)
    np.testing.assert_allclose(loss.gradient(y, p), [-7, 4, 1.5, 1.5, 0])
    np.testing.assert_allclose(loss.hessian(y, p), [10, 5, 2.5, 2.5, 0])


@pytest.mark.parametrize("tabnet", [False, True])
def test_extremely_wrong_logits_still_have_weighted_bce_gradients(tabnet):
    torch = pytest.importorskip("torch")
    loss = get_loss("weighted_bce", pos_weight=2, neg_weight=3)
    target = torch.tensor([0, 1])
    logits = torch.tensor([[0.0, 100.0], [0.0, -100.0]] if tabnet else [100.0, -100.0], requires_grad=True)
    criterion = TabNetLossAdapter(loss).loss_fn() if tabnet else loss.to_torch(reduction="mean")
    value = criterion(logits, target)
    value.backward()
    assert value.item() == pytest.approx(250)
    expected = [[-1.5, 1.5], [1, -1]] if tabnet else [1.5, -1]
    np.testing.assert_allclose(logits.grad.numpy(), expected)
    with pytest.raises(ValueError, match="有限"):
        criterion(logits.detach() * float("inf"), target)


@pytest.mark.parametrize(
    "loss",
    [
        get_loss("weighted_bce", pos_weight=2, neg_weight=0.7),
        get_loss("cost_sensitive", fn_cost=4, fp_cost=2),
        get_loss("amount_weighted"),
        get_loss("profit_max", interest_income=4),
        get_loss("expected_profit", revenue=3, default_cost=5),
        get_loss("focal", gamma=0.5),
        get_loss("asymmetric_focal", clip_value=0.1, gamma_neg=0.3),
        get_loss("balanced_focal", auto_alpha=False, label_smoothing=0.2),
        get_loss("brier_loss"),
    ],
)
def test_torch_native_values_and_gradient_match_finite_differences(loss):
    torch = pytest.importorskip("torch")
    target = np.array([0, 1, 0, 1])
    x = np.array([-3.5, -1.2, 1.5, 2.0])
    logits = torch.tensor(x, requires_grad=True)
    values = loss.to_torch()(logits, torch.tensor(target))
    values.sum().backward()

    def reference(margin):
        return loss.loss_values(target, 1 / (1 + np.exp(-margin)))

    np.testing.assert_allclose(values.detach().numpy(), reference(x), atol=1e-12)
    np.testing.assert_allclose(logits.grad.numpy(), (reference(x + 1e-5) - reference(x - 1e-5)) / 2e-5, atol=1e-8)

    extreme = torch.tensor([100.0, -100.0, -100.0, 100.0], requires_grad=True, dtype=torch.float64)
    extreme_values = loss.to_torch()(extreme, torch.tensor(target))
    extreme_values.sum().backward()
    assert torch.isfinite(extreme.grad).all()
    weights = np.array([1, 2, 3, 4])
    assert loss.evaluate(target, extreme.detach().numpy(), weights, raw_score=True) == pytest.approx(np.average(extreme_values.detach().numpy(), weights=weights))


def test_hard_approval_rules_do_not_clip_genuine_probability_differences():
    y = [0, 1]
    p = [0, 1e-9]
    assert get_loss("approval_rate", target_bad_debt_rate=0).approval_rate(y, p) == 0.5
    assert get_loss("bad_debt", target_approval_rate=0.5)(y, p) == pytest.approx(get_loss("weighted_bce")(y, p))


def test_multiclass_fractional_focal_preserves_finite_gradient_at_saturation():
    torch = pytest.importorskip("torch")
    from hscredit.core.models.net._training import _multiclass_focal

    logits = torch.tensor([[100.0, -100.0, -100.0], [100.0, -100.0, -100.0]], requires_grad=True)
    values = _multiclass_focal(logits, torch.tensor([0, 1]), gamma=0.5, weight=torch.tensor([3.0, 2.0, 1.0]))
    values.sum().backward()
    torch.testing.assert_close(values, torch.tensor([0.0, 400.0]))
    torch.testing.assert_close(logits.grad, torch.tensor([[0.0, 0.0, 0.0], [2.0, -2.0, 0.0]]))


@pytest.mark.parametrize("scale", [1.0, 10.0])
def test_approval_constraint_is_invariant_to_unit_of_exposure(scale):
    weights = np.array([0.1, 1.8, 0.1, 1.8]) * scale
    metric = get_metric("approval_rate", target_bad_debt_rate=0.5)
    assert metric([1, 1, 0, 0], [0.1, 0.2, 0.3, 0.4], weights) == 1.0


def test_lift_keeps_extreme_probability_ranking_in_loss_and_tree_derivatives():
    y = np.array([0, 1])
    p = np.array([1 - 1e-9, 1.0])
    loss = get_loss("lift_focused", top_ratio=0.5)
    # 两行只有第二行入选头部；计算 BCE 时才做数值截断。
    clipped = 1 - 1e-7
    assert loss(y, p) == pytest.approx((-np.log1p(-clipped) - 4.5 * np.log(clipped)) / 5.5)
    scale = np.array([1.0, 4.5]) / 2.75
    np.testing.assert_allclose(loss.gradient(y, p), scale * np.array([1 / (1 - clipped), -1 / clipped]))
    np.testing.assert_allclose(loss.hessian(y, p), scale * np.array([1 / (1 - clipped) ** 2, 1 / clipped**2]))
    grad, _ = loss.to_lightgbm()(y, [20, 30])
    np.testing.assert_allclose(grad, scale * (clipped - y))


def test_raw_score_metrics_preserve_extreme_logits_without_changing_probability_contract():
    loss = get_loss("weighted_bce", neg_weight=3, pos_weight=2)
    y, raw, weight = [0, 1], [100.0, -100.0], [1, 4]
    assert loss.evaluate(y, raw, raw_score=True) == pytest.approx(250.0)
    assert loss.evaluate(y, raw, weight, raw_score=True) == pytest.approx(220.0)
    assert loss.metric().to_lightgbm(raw_score=True)(y, raw, weight)[1] == pytest.approx(220.0)
    assert loss.metric().to_xgboost(api="sklearn", raw_score=True)(y, raw, weight) == pytest.approx(220.0)
    assert loss(y, [1, 0]) == pytest.approx(-2.5 * np.log(1e-7))
