"""生成已发布预测服务的 OpenAPI 文档和示例报文。"""

from copy import deepcopy


OUTPUT_FIELDS = {"predict": "prediction", "predict_proba": "probabilities", "predict_score": "score"}


def input_field(dtype):
    kind = dtype.lower()
    schema = {"description": dtype or "模型输入字段，使用发布时的字段名"}
    if kind.startswith(("int", "uint")):
        schema.update(type="integer", examples=[0])
    elif kind.startswith(("float", "double")):
        schema.update(type="number", examples=[0.0])
    elif kind.startswith("bool"):
        schema.update(type="boolean", examples=[False])
    elif kind.startswith("date"):
        schema.update(type="string", examples=["2025-01-01"])
    elif kind.startswith(("str", "string")):
        schema.update(type="string", examples=["示例"])
    else:
        schema["examples"] = ["示例" if kind in {"category", "object"} else 0]
    return schema


def prediction_document(metadata, request_model, base_url):
    methods = metadata["methods"]
    classes = metadata.get("classes")
    inputs = {name: input_field(metadata.get("field_types", {}).get(name, "")) for name in metadata["features"]}
    # Pydantic v1 缓存生成结果，不能把某个服务的输入字段写入共享 Schema。
    request = deepcopy(request_model.model_json_schema() if hasattr(request_model, "model_json_schema") else request_model.schema())
    records = request["properties"]["records"]
    records.update(description="待预测的记录，按输入顺序返回结果。")
    records["items"].update(properties=inputs, required=list(inputs))
    request_example = {"records": [{name: field["examples"][0] for name, field in inputs.items()}]}

    scalar = {"type": ["string", "number", "boolean"]}
    outputs = {
        "predict": {**scalar, "description": "分类标签或回归预测值"},
        "predict_proba": {"type": "array", "items": {"type": "number"}, "description": "各类别的预测概率，顺序对应 classes"},
        "predict_score": {"type": "number", "description": "模型输出的评分"},
    }
    row = {"type": "object", "minProperties": 1, "additionalProperties": False,
           "properties": {OUTPUT_FIELDS[m]: {**outputs[m], "x-method": m} for m in methods},
           "description": "method=all 返回本服务支持的全部字段，指定方法时仅返回对应字段。"}
    success = {"type": "object", "required": ["service_id", "classes", "predictions"], "properties": {
        "service_id": {"type": "string", "description": "当前服务的唯一标识"},
        "classes": {"type": ["array", "null"], "items": scalar, "description": "概率列的类别顺序；模型未提供类别时为 null"},
        "predictions": {"type": "array", "items": row, "description": "每条输入记录对应一个结果，顺序与 records 相同"},
    }}
    values = {"predict": classes[-1] if classes else 1, "predict_score": 600,
              "predict_proba": [0.0] * ((len(classes) if classes else 2) - 1) + [1.0]}
    examples = {}
    for method in ["all", *methods]:
        selected = methods if method == "all" else [method]
        examples[method] = {"summary": "全部输出" if method == "all" else method, "value": {
            "service_id": metadata["id"], "classes": classes,
            "predictions": [{OUTPUT_FIELDS[m]: values[m] for m in selected}],
        }}
    responses = {"200": {"description": "预测成功", "content": {"application/json": {"schema": success, "examples": examples}}}}
    error_schema = {"type": "object", "required": ["detail"], "properties": {"detail": {"type": "string", "description": "失败原因"}}}
    for status, message in {"400": "请求体无法解析", "401": "服务令牌无效", "404": "服务不存在", "422": "样本缺少模型所需字段，请查看接口文档", "503": "服务已下线"}.items():
        responses[status] = {"description": message, "content": {"application/json": {"schema": error_schema, "example": {"detail": message}}}}
    for status, response in responses.items():
        if status != "404":
            response["headers"] = {"X-Request-ID": {"description": "调用编号，可用于查询平台调用记录", "schema": {"type": "string"}}}

    operation = {
        "operationId": "predict_" + metadata["id"], "summary": "批量预测", "tags": ["预测服务"],
        "security": [{"serviceToken": []}],
        "parameters": [{"name": "method", "in": "query", "required": False, "description": "默认返回全部输出，也可指定单个方法。",
                        "schema": {"type": "string", "enum": ["all", *methods], "default": "all"}}],
        "requestBody": {"required": True, "content": {"application/json": {"schema": request, "example": request_example}}},
        "responses": responses,
    }
    return {"openapi": "3.1.0", "info": {"title": metadata["name"], "version": "2.0.0"}, "servers": [{"url": base_url}],
            "paths": {metadata["endpoint"]: {"post": operation}},
            "components": {"securitySchemes": {"serviceToken": {"type": "http", "scheme": "bearer", "description": "当前服务的独立令牌"}}},
            "x-model-type": metadata["model_type"], "x-required-features": list(inputs), "x-classes": classes}
