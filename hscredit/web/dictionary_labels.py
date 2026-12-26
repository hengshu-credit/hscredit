"""在平台的分析与报告边界解析数据字典，计算始终使用原字段。"""

import pandas as pd


class _Dictionary(dict):
    """只读快照，宽表取列时避免 pandas 为每个 Series 深拷贝整份字典。"""

    def __deepcopy__(self, memo):
        return self


def attach_dictionary(frame, mapping):
    """将当前投影的字段说明附在内存数据上，替换上游遗留的旧字典。"""
    entries = _Dictionary()
    for field, item in mapping.items():
        if field not in frame:
            continue
        if isinstance(item, str):
            item = {"name": item}
        if item.get("name"):
            entries[field] = (item["name"], item.get("description", ""), item.get("unit", ""))
    if entries:
        frame.attrs["_hs_dictionary"] = entries
    else:
        frame.attrs.pop("_hs_dictionary", None)
    return frame


def dictionary_entries(source, fields=None):
    """只返回所选字段，兼容数据版本元数据和已投影的数据表。"""
    if isinstance(fields, str):
        fields = [fields]
    if isinstance(source, pd.DataFrame):
        snapshot = source.attrs.get("_hs_dictionary")
        if not snapshot:
            return []
        return [dict(field=field, name=snapshot[field][0], description=snapshot[field][1], unit=snapshot[field][2]) for field in (source.columns if fields is None else fields) if field in snapshot and field in source]
    entries = source.get("dictionary", [])
    if fields is None:
        return entries
    selected = set(fields)
    return [entry for entry in entries if entry["field"] in selected]


def feature_map(source, fields=None, overrides=None):
    """任务手填名称逐字段覆盖已保存名称，未标注字段沿用下游默认值。"""
    names = {entry["field"]: entry["name"] for entry in dictionary_entries(source, fields)}
    if overrides is not None:
        if not isinstance(overrides, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in overrides.items()):
            raise ValueError("字段含义映射 feature_map 需要字段名到中文名称的字典")
        names.update(overrides)
    return names


def with_feature_map(options, source, fields=None):
    names = feature_map(source, fields, options.get("feature_map"))
    return {**options, "feature_map": names} if names else dict(options)


def model_dictionary_options(options, source, fields, *, frame=None):
    """按入模顺序补充部署信息，保留用户自定义的完整部署表。"""
    result = with_feature_map(options, source, fields)
    if result.get("feature_info") is not None or not result.get("feature_map"):
        return result
    entries = {e["field"]: e for e in dictionary_entries(source, fields)}
    if any(e.get("description") or e.get("unit") for e in entries.values()):
        frame = source if frame is None else frame
        result["feature_info"] = pd.DataFrame(
            [
                {
                    "序号": index,
                    "特征名称": field,
                    "特征含义": result["feature_map"].get(field, ""),
                    "字段类型": str(frame[field].dtype),
                    "缺失值处理": "默认处理",
                    "业务说明": entries.get(field, {}).get("description", ""),
                    "单位 / 取值": entries.get(field, {}).get("unit", ""),
                }
                for index, field in enumerate(fields, 1)
            ]
        )
    return result


def bin_options(options, source, features):
    """一维统计支持字段映射，二维统计只接受一段指标含义。"""
    desc = options.get("desc")
    if desc is not None and not isinstance(desc, dict):
        return dict(options)
    names = feature_map(source, features, desc)
    if any(field in names for field in features):
        return {**options, "desc": " × ".join(names.get(field, field) for field in features)}
    return {**options, "desc": None} if isinstance(desc, dict) else dict(options)


def rule_options(options, source, rule):
    if options.get("desc") is not None:
        return dict(options)
    fields = list(rule.feature_names_in_)
    names = feature_map(source, fields)
    if not names:
        return dict(options)
    return {**options, "desc": "、".join(names.get(field, field) for field in fields)}


def swap_options(options, source, fields, *, targets=()):
    """规则说明与变量分箱说明分开传递，标签同时保留原名以区分同名别名。"""
    result = dict(options)
    bins = result.get("bin_params") or {}
    names = feature_map(source, result.get("features") or fields)
    if names and (bins.get("desc") is None or isinstance(bins["desc"], dict)):
        result["bin_params"] = {**bins, "desc": {**names, **(bins.get("desc") or {})}}
    labels = {k: f"{k}（{v}）" for k, v in feature_map(source, targets).items() if v != k}
    if labels:
        result["target_names"] = {**labels, **(result.get("target_names") or {})}
    return result


def combined_dictionary(*frames, renames=()):
    """按输入顺序合并字典，同名字段优先使用第一份定义，关联后按实际列名匹配。"""
    entries = {}
    for index, frame in enumerate(frames):
        mapping = renames[index] if renames else {}
        for entry in dictionary_entries(frame):
            field = mapping.get(entry["field"], entry["field"])
            if field not in entries:
                entries[field] = {**entry, "field": field} if field != entry["field"] else entry
    return entries


def report_dictionary(*frames, overrides=None):
    """合并同一报告可用的字段说明，节点中手动设置的含义优先。"""
    entries = combined_dictionary(*frames)
    for field, name in (overrides or {}).items():
        entries[field] = {**entries.get(field, {}), "field": field, "name": name}
    return {"dictionary": list(entries.values())}


def apply_summary_labels(summary, source):
    """给单层或多标签概况补充字典列，保留特征名、指标顺序及未标注字段。"""
    rows = summary["summary"]
    if not rows or not summary.get("summary_columns"):
        return summary
    columns = summary["summary_columns"]
    grouped = "children" in columns[0]
    details = columns[0]["children"] if grouped else columns
    field = details[0]["key"]
    entries = {entry["field"]: entry for entry in dictionary_entries(source, [row[field] for row in rows])}
    if not entries:
        return summary
    prefix = columns[0]["label"] + " / " if grouped else ""
    fields = (("name", "中文名称"), ("description", "业务说明"), ("unit", "单位 / 取值"))
    labels = [(key, label) for key, label in fields if any(entry.get(key) for entry in entries.values())]
    extra = [{"key": prefix + label, "label": label} for _, label in labels]
    details = [details[0], *extra, *details[1:]]
    columns = [{**columns[0], "children": details}, *columns[1:]] if grouped else details
    annotated = []
    for row in rows:
        entry = entries.get(row[field], {})
        values = {prefix + label: entry.get(key, "") for key, label in labels}
        annotated.append({field: row[field], **values, **row})
    return {**summary, "summary": annotated, "summary_columns": columns}
