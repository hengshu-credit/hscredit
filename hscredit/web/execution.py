"""统一业务任务和画布的字段投影、样本隔离与训练输入约定。"""

import hashlib

import numpy as np
import pandas as pd

from .targets import source_columns


def reject_shared_vectors(config, multiple):
    """位置向量只对单份快照有意义，外部数据必须独立求值。"""
    target = config.get("target")
    if multiple and isinstance(target, dict) and any(isinstance(v, list) for v in target.values()):
        raise ValueError("标签向量只能用于单份数据集及其内部划分。外部测试、评估或批量任务请改用每份数据各自的标签字段或条件。")


def selected_columns(config, *, training=True):
    """只加载执行所需字段，拟合权重等参数不要求评估集也具备。"""
    fields = [*config.get("features", []), *source_columns(config)]
    if config.get("kind") == "ruleset":
        fields.extend(rule_fields(config["selected_rules"]))
        fields.extend(config.get("library_params", {}).get("swap_report", {}).get("features") or [])
    fields.extend(config.get(k) for k in ("date", "amount", "group", "sample_key"))
    if config.get("kind") == "strategy":
        fields.append(config.get("library_params", {}).get("trend_plot", {}).get("sort_by"))
    if training:
        from hscredit.core.models._contracts import SAMPLE_PARAMETER_NAMES
        from .parameters import report_identifiers

        fields.extend(report_identifiers(config))
        for params in config.get("model_fit_params", {}).values():
            fields.extend(params[k] for k in SAMPLE_PARAMETER_NAMES & params.keys() if isinstance(params[k], str))
    return list(dict.fromkeys(c for c in fields if c))


def rule_fields(items):
    from hscredit.core.rules.rule import get_columns_from_query

    return sorted({c for item in items for c in get_columns_from_query(item["expression"])})


def validate_target_features(config):
    if set(config.get("features", ())).intersection(source_columns(config)) and not config.get("include_target_features"):
        raise ValueError("标签来源字段默认不入选，请在字段选择中明确勾选后再提交")


def reference_bins(train, labels, params):
    """评分报告只在训练集拟合数值分箱，供所有评估样本共用。"""
    from hscredit.core.binning import OptimalBinning

    numeric = train.select_dtypes(include="number")
    if numeric.empty:
        return {}
    binner = OptimalBinning(**{"min_n_bins": 1, "min_bin_size": 1, "n_jobs": 1, **params, "target": None}).fit(numeric, labels)
    return {name: list(binner.splits_[name]) for name in numeric}


def feature_report(data, *, features, config, labels, save, output_dir, **options):
    """单任务和多表工作簿共享同一分箱参数、报告参数和完整性检查。"""
    from hscredit.report import auto_feature_analysis
    from .dictionary_labels import with_feature_map
    from .parameters import binning_params, library_options

    report = with_feature_map({"binning_fallback": True, **library_options(config, "feature_report"), **options}, data, features)
    result = auto_feature_analysis(
        data,
        features=features,
        **labels,
        save=save,
        output_dir=str(output_dir),
        date=config.get("date"),
        amount=config.get("amount"),
        freq=config["freq"],
        corr=config["corr"],
        pictures=list(config["pictures"]),
        dropna=config["dropna"],
        margins=config["margins"],
        long_format=config["long_format"],
        bin_params={**binning_params(config), **library_options(config, "feature_bins")},
        n_jobs=1,
        show_progress=False,
        mode="strict",
        return_result=True,
        **report,
    )
    result.ensure_publishable()
    return result


def rules_predictor(rules, logic, name, description=""):
    from hscredit.core.models import RulesClassifier, combine_rules

    return RulesClassifier(combine_rules(*rules, logic=logic, name=name, description=description, n_jobs=1), n_jobs=1)


def split_fields(config, columns):
    """划分仅依赖条件、分层、时间及分组字段。无条件随机划分保留一列用于行计数。"""
    names = set()
    stack = [config]
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if key in ("field", "stratify", "time_col", "group_col") and isinstance(value, str):
                    names.add(value)
                elif isinstance(value, (list, dict)):
                    stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)
    return [c["name"] for c in columns if c["name"] in names] or [columns[0]["name"]]


def complete_preview(workspace, meta, parts, preview):
    """所有结果只回读展示的五行，合并读取避免逐分区重复解压。"""
    positions = [i for _, frame in parts for i in frame.index[:5]]
    if positions:
        from .storage import records

        rows = records(workspace.read_rows(meta, np.asarray(positions)))
        offset = 0
        for summary in preview["parts"]:
            count = min(summary["rows"], 5)
            summary["preview"] = rows[offset : offset + count]
            offset += count
    return preview


def plan_inputs(steps, workspace, sources):
    """在画布已展开的实际端口上识别取数投影和可证明重叠的外部样本。"""
    if workspace is None:
        return
    bindings, projections = {}, {}
    definitions = {node.id: params for node, params, _, _ in steps if node.op == "label_definition"}
    temporal_fields = {
        node.id: [
            *params["features"],
            params["target"],
            params["time_col"],
            params["cutoff_col"],
            params["user_col"],
            *params["report_fields"],
        ]
        for node, params, _, _ in steps
        if node.op == "temporal_graph"
    }
    consumers = {}
    if temporal_fields:
        for node, _, edges, _ in steps:
            for edge in edges:
                consumers.setdefault(edge.source, []).append(node.id)
    for node, params, edges, _ in steps:
        if node.op in sources and node.op != "graph_dataset":
            bindings[node.id] = workspace.dataset_version(params["dataset_id"], params["revision"], include_examples=False)
            continue
        inputs = [e for e in edges if e.target_port not in {"labels", "tuning", "reference", "unlabeled"}]
        # 未拆行的标签、字段选择和衍生路径继承来源；拆分后由执行阶段按实际索引校验。
        if len(inputs) == 1 and node.op in {"field_set", "label_definition", "derive_feature"}:
            parent = inputs[0].source
            if parent in bindings:
                bindings[node.id] = bindings[parent]
        if any(e.target_port == "test" for e in inputs):
            tables = [bindings[e.source] for e in inputs if e.source in bindings]
            if len(tables) == 2:
                check_disjoint(workspace, *tables)
        # 同一来源还可能作为 PSI 对照或预训练输入；有任意未知需求就不裁剪。
        for edge in edges:
            if edge.source not in bindings:
                continue
            required = temporal_fields.get(node.id)
            # 起步流程先定义标签。仅当标签表的所有消费者都明确选择了构图字段时才向上投影。
            children = consumers.get(node.id)
            if node.op == "label_definition" and params.get("label_mode") != "python" and children:
                if all(child in temporal_fields for child in children):
                    required = source_columns(params) + [field for child in children for field in temporal_fields[child]]
            if node.op == "field_set" and params["mode"] == "keep":
                required = [*params["fields"], params["date"], params["amount"], *params["group"], *params["report_fields"]]
                for link in edges:
                    if link.target_port == "labels":
                        definition = definitions.get(link.source)
                        if not definition or definition.get("label_mode") == "python":
                            required = None
                            break
                        required.extend(source_columns(definition))
            projections.setdefault(edge.source, []).append(required)
    for node, params, _, _ in steps:
        demands = projections.get(node.id)
        if node.op in sources and demands and all(demands):
            columns = {key for group in demands for key in group if key}
            params["projection"] = [c["name"] for c in bindings[node.id]["columns"] if c["name"] in columns]


def frame_identity(frame):
    """识别重复导入的整表。排序摘要只用于判定整表相同，位置摘要用于对齐子集。"""
    hashes = pd.util.hash_pandas_object(frame, index=False).to_numpy()
    header = repr(list(zip(frame.columns, map(str, frame.dtypes)))).encode()
    digest = hashlib.sha256(header)
    ordered = digest.copy()
    ordered.update(hashes)
    digest.update(np.sort(hashes))
    return {"row_origin": ordered.hexdigest(), "row_set": digest.hexdigest()}


def sample_rows(workspace, metadata):
    """将任意深度子集的位置映射至共同根表，避免加载业务字段。"""
    root, indices = workspace.subsets.resolve(metadata)
    if root.get("origin_indices"):
        path = workspace.path("datasets", root["id"]) / "origin.npy"
        original = np.load(path, allow_pickle=False)
        indices = original if indices is None else original[indices]
    return root.get("row_origin", root["id"]), indices


def check_disjoint(workspace, source, evaluation):
    left, a = sample_rows(workspace, source)
    right, b = sample_rows(workspace, evaluation)
    identical = source.get("row_set") and source["row_set"] == evaluation.get("row_set")
    if identical or (left == right and (a is None or b is None or np.intersect1d(a, b, assume_unique=True).size)):
        raise ValueError(f"「{workspace.subsets.display_path(source)}」与「{workspace.subsets.display_path(evaluation)}」样本重叠，请使用互斥的训练、测试和评估分区")


def check_frame_overlap(train, test):
    """画布的分区保留原始索引，检查不同取数节点或拆分路径带入的重复行。"""
    if test is None or test.empty:
        return
    left, right = (df.attrs.get("_hs_rows") for df in (train, test))
    if left and right and left["origin"] == right["origin"]:

        def indices(df, info):
            values = df.index.to_numpy()
            if "positions" in info:
                return np.frombuffer(bytes.fromhex(info["positions"]), dtype=np.int32)[values]
            return values

        if np.intersect1d(indices(train, left), indices(test, right)).size:
            raise ValueError("训练集和评估集样本重叠，请使用互斥的分区")
