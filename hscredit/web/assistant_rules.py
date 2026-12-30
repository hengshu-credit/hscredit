"""仅使用数值门槛和内部列名比较独立规则、串行增量及组合效果。"""

from math import isfinite

from ..core.rules.rule import Rule
from .assistant_tools import _FIELD, _LABEL, _label_config, _tool, read_skill_frame, validate_features
from .targets import label_map

_CONDITION = {
    "type": "object",
    "additionalProperties": False,
    "required": ["feature", "operator", "threshold"],
    "properties": {
        "feature": {**_FIELD, "description": "决策时可用的数值字段"},
        "operator": {"type": "string", "enum": ["<", "<=", ">", ">=", "==", "!="]},
        "threshold": {"type": "number", "minimum": -1e15, "maximum": 1e15},
    },
}
RULE_TOOL = _tool(
    "hscredit_rule_compare",
    "比较 1 至 5 条数值门槛的独立命中、按输入顺序新增命中、任一命中与剩余客群。缺失特征不命中。给出 amount 时另算金额口径。",
    {
        "rules": {"type": "array", "items": _CONDITION, "minItems": 1, "maxItems": 5},
        "amount": {**_FIELD, "description": "有效标签样本中非空、有限、非负的金额字段"},
        **_LABEL,
    },
    "rules",
    "target",
)
_AMOUNTS = {"样本总数": "金额合计", "样本占比": "金额占比", "坏样本数": "坏样本金额", "坏样本占比": "坏样本金额占比", "坏样本率": "金额坏率"}


def _report(data, expression, *, combined=False):
    """每种口径单独以全体有效标签为基准。只选取对应口径的指标，避免混用按件分类指标。"""
    rule = Rule(expression, n_jobs=1)
    groups = {"命中": {}, "未命中": {}, "合计": {}} if combined else {"命中": {}}
    for unit, amount in [("件数", None), ("金额", "amount")]:
        if amount and amount not in data:
            continue
        table = rule.report(data, target="label", amount=amount, margins=combined, round_digits=False)
        for row in table.to_dict("records"):
            group = row["分箱"]
            if group in groups:
                keys = [*_AMOUNTS, "LIFT值"]
                if group == "命中":
                    keys.extend(["坏账改善", "风险拒绝比"])
                groups[group][unit] = {(_AMOUNTS.get(k, k) if amount else k): row[k] if isfinite(row[k]) else None for k in keys}
    return groups


def _compare(data, args, labels):
    name, target = next(iter(label_map(data, labels).items()))
    if not target.notna().any():
        raise ValueError("无有效标签")
    rules, amount = args["rules"], args.get("amount")
    aliases = {field: f"f{i}" for i, field in enumerate(dict.fromkeys(rule["feature"] for rule in rules))}
    frame = data.loc[target.notna(), list(aliases)].rename(columns=aliases)
    frame.attrs.clear()
    frame["label"] = target
    if amount:
        frame["amount"] = data[amount]
    prior, details = [], []
    for rule in rules:
        feature, op, threshold = rule["feature"], rule["operator"], rule["threshold"]
        field = aliases[feature]
        # 仅把安全别名、枚举比较符和已校验的有限数值放入表达式，显式排除 NaN != x。
        expr = f"({field}.notna() & ({field} {op} {threshold}))"
        independent = _report(frame, expr)["命中"]
        # 不使用 prior_rules 过滤数据，否则分母会变成应用此前规则后的剩余客群。
        extra = _report(frame, f"{expr} & ~({' | '.join(prior)})")["命中"] if prior else independent
        details.append({"字段": feature, "比较符": op, "阈值": threshold, "独立命中": independent, "增量命中": extra})
        prior.append(expr)
    union = _report(frame, " | ".join(prior), combined=True)
    result = {
        "标签": name,
        "剔除标签缺失数": int(target.isna().sum()),
        "总体": union["合计"],
        "规则对比": details,
        "组合命中": union["命中"],
        "剩余": union["未命中"],
        "口径": "特征缺失不命中。增量指本条命中且此前各条均未命中，组合指任一命中。占比以全部有效标签样本的对应总量为分母，坏率以组内总量为分母。",
    }
    if amount:
        result["金额字段"] = amount
    return result


def _compare_rules(workspace, meta, args):
    """校验通过工具模式的规则列表，只投影本次比较需要的字段。"""
    rules, target, amount = args["rules"], args["target"], args.get("amount")
    if any(not isfinite(r["threshold"]) for r in rules):
        raise ValueError("规则门槛必须是有限数值")
    fields = list(dict.fromkeys([r["feature"] for r in rules] + ([amount] if amount else [])))
    validate_features(meta, fields, target)
    numeric = {c["name"] for c in meta["columns"] if c["kind"] == "numeric"}
    if not numeric.issuperset(fields):
        raise ValueError("规则与金额只能使用数值字段")
    # 每条规则最多计算独立和增量两张表，金额需要另算。限制累计扫描量。
    scans = len(rules) * (4 if amount else 2)
    if meta["rows"] * max(len(fields) + 1, scans) > 5_000_000:
        raise ValueError("规则评估规模过大，请减少规则数量或使用平台后台任务")
    labels = _label_config(args)
    data = read_skill_frame(workspace, meta, [*fields, target], args, action="规则对比")
    try:
        return {"数据版本": meta.get("revision", 1), **_compare(data, args, labels)}
    except Exception:
        raise ValueError("规则对比失败，请核对数据版本、有效标签与坏样本条件。金额须是非空有限非负数。") from None
