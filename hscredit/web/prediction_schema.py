"""生成已发布预测服务的 OpenAPI 文档和示例报文。"""

from copy import deepcopy

from .prediction_response import PlatformCode, response_code_table
from .service_auth import DEFAULT_USERNAME, ServiceCredentials, TOKEN_LIFETIME, TOKEN_GRACE

OUTPUT_FIELDS = {"predict": "prediction", "predict_proba": "probabilities", "predict_score": "score"}
EXAMPLE_TRACE_ID = "f1b2c3d4e5f647089abcdef012345678"


def response_schema(statuses, data_schema):
    successful = statuses == [PlatformCode.SUCCESS]
    properties = {
        "success": {"type": "boolean", "const": successful, "description": "调用是否成功"},
        "code": {"type": "string", "enum": [s.code for s in statuses], "description": "六位标准响应码，000000 表示成功"},
        "message": {"type": "string", "enum": [s.message for s in statuses], "description": "标准响应码对应的固定描述"},
        "detail": {"type": ["string", "null"], "description": "本次请求的具体原因，无补充说明时为 null"},
        "traceId": {"type": "string", "description": "本次请求的跟踪编号，与响应头 X-Trace-Id 一致"},
        "data": data_schema,
    }
    return {"type": "object", "additionalProperties": False, "required": list(properties), "properties": properties}


def add_error_responses(responses, errors, *, record_calls):
    for http_status in sorted({s.http_status for s in errors}):
        statuses = [s for s in errors if s.http_status == http_status]
        error_data = {
            "type": "object",
            "required": ["errorCode", "errorMessage"],
            "properties": {
                "errorCode": {"type": "string", "description": "与外层 code 相同"},
                "errorMessage": {"type": "string", "description": "与外层 message 相同"},
            },
        }
        media = {"schema": response_schema(statuses, error_data), "examples": {s.code: {"summary": s.message, "value": s.envelope(EXAMPLE_TRACE_ID, detail=errors[s])} for s in statuses}}
        responses[str(http_status)] = {"description": "、".join(s.message for s in statuses), "content": {"application/json": media}}
    for status, response in responses.items():
        response["headers"] = {"X-Trace-Id": {"description": "与响应体 traceId 一致", "schema": {"type": "string"}}}
        if record_calls and status not in {"403", "404", "405"}:
            response["headers"]["X-Request-ID"] = {"description": "已记录的预测调用编号，与 traceId 相同", "schema": {"type": "string"}}


def input_field(dtype):
    kind = dtype.lower()
    schema = {"description": dtype or "模型输入字段，使用发布时的字段名"}
    if kind.startswith(("int", "uint")):
        schema.update(type="integer", examples=[0])
    elif kind.startswith(("float", "double")):
        schema.update(type="number", examples=[0.0])
    elif kind.startswith("bool"):
        schema.update(type="boolean", examples=[False])
    elif kind.startswith("datetime64") and "," in kind:
        schema.update(type="string", format="date-time", examples=["2025-01-01T00:00:00+00:00"])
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
    for name, example in metadata.get("field_examples", {}).items():
        if name in inputs:
            inputs[name]["examples"] = [example]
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
    row = {"type": "object", "minProperties": 1, "additionalProperties": False, "properties": {OUTPUT_FIELDS[m]: {**outputs[m], "x-method": m} for m in methods}, "description": "method=all 返回本服务支持的全部字段，指定方法时仅返回对应字段。"}
    success = {
        "type": "object",
        "required": ["service_id", "classes", "predictions"],
        "properties": {
            "service_id": {"type": "string", "description": "当前服务的唯一标识"},
            "classes": {"type": ["array", "null"], "items": scalar, "description": "概率列的类别顺序；模型未提供类别时为 null"},
            "predictions": {"type": "array", "items": row, "description": "每条输入记录对应一个结果，顺序与 records 相同"},
        },
    }
    values = {"predict": classes[-1] if classes else 1, "predict_score": 600, "predict_proba": [0.0] * ((len(classes) if classes else 2) - 1) + [1.0]}
    examples = {}
    for method in ["all", *methods]:
        selected = methods if method == "all" else [method]
        examples[method] = {
            "summary": "全部输出" if method == "all" else method,
            "value": PlatformCode.SUCCESS.envelope(
                EXAMPLE_TRACE_ID,
                {
                    "service_id": metadata["id"],
                    "classes": classes,
                    "predictions": [{OUTPUT_FIELDS[m]: values[m] for m in selected}],
                },
            ),
        }
    responses = {"200": {"description": "预测成功", "content": {"application/json": {"schema": response_schema([PlatformCode.SUCCESS], success), "examples": examples}}}}
    errors = {
        PlatformCode.PARAMETER_INVALID: "参数格式或范围不正确：method",
        PlatformCode.REQUIRED_FIELD_MISSING: "样本缺少模型所需字段，请查看接口文档",
        PlatformCode.MALFORMED_REQUEST: "请求体无法解析为 JSON",
        PlatformCode.TOKEN_INVALID: "服务令牌无效",
        PlatformCode.DOMAIN_RESTRICTED: "仅允许本机地址访问",
        PlatformCode.RESOURCE_NOT_FOUND: "服务不存在",
        PlatformCode.METHOD_NOT_ALLOWED: None,
        PlatformCode.MEDIA_TYPE_UNSUPPORTED: "请使用 application/json",
        PlatformCode.PAYLOAD_TOO_LARGE: "请拆分批次后重试",
        (PlatformCode.RESULT_ERROR if metadata["model_type"] == "RulesClassifier" else PlatformCode.MODEL_EXECUTION_ERROR): "输入数据无法预测",
        PlatformCode.SERVICE_UNAVAILABLE: "服务已下线",
        PlatformCode.SYSTEM_ERROR: None,
    }
    add_error_responses(responses, errors, record_calls=True)

    operation = {
        "operationId": "predict_" + metadata["id"],
        "summary": "批量预测",
        "tags": ["预测服务"],
        "security": [{"serviceToken": []}],
        "parameters": [{"name": "method", "in": "query", "required": False, "description": "默认返回全部输出，也可指定单个方法。", "schema": {"type": "string", "enum": ["all", *methods], "default": "all"}}],
        "requestBody": {"required": True, "content": {"application/json": {"schema": request, "example": request_example}}},
        "responses": responses,
        "x-response-codes": response_code_table([PlatformCode.SUCCESS, *errors]),
    }
    token_path = f"/services/{metadata['id']}/token"
    token_values = {"access_token": "<SERVICE_TOKEN>", "token_type": "Bearer", "expires_in": TOKEN_LIFETIME, "grace_period": TOKEN_GRACE}
    token_data = {
        "type": "object",
        "required": list(token_values),
        "properties": {
            "access_token": {"type": "string", "description": "该服务的访问令牌"},
            "token_type": {"type": "string", "const": "Bearer"},
            "expires_in": {"type": "integer", "const": TOKEN_LIFETIME, "description": "签发后开始换新的秒数"},
            "grace_period": {"type": "integer", "const": TOKEN_GRACE, "description": "到期后旧令牌仍可使用的秒数"},
        },
    }
    token_responses = {"200": {"description": "获取令牌成功", "content": {"application/json": {"schema": response_schema([PlatformCode.SUCCESS], token_data), "example": PlatformCode.SUCCESS.envelope(EXAMPLE_TRACE_ID, token_values)}}}}
    token_errors = {s: detail for s, detail in errors.items() if s.http_status not in {401, 422}}
    token_errors.update({PlatformCode.PARAMETER_INVALID: "参数格式或范围不正确：username", PlatformCode.REQUIRED_FIELD_MISSING: "缺少必填参数：password", PlatformCode.CREDENTIAL_INVALID: "服务账号或密码错误"})
    add_error_responses(token_responses, token_errors, record_calls=False)
    credential_schema = ServiceCredentials.model_json_schema() if hasattr(ServiceCredentials, "model_json_schema") else ServiceCredentials.schema()
    token_op = {
        "operationId": "token_" + metadata["id"],
        "summary": "使用服务账密获取令牌",
        "security": [],
        "tags": ["服务鉴权"],
        "description": "签发后 30 分钟开始换新，旧令牌在第 33 分钟失效。保存服务账密后须重新取令牌。",
        "requestBody": {"required": True, "content": {"application/json": {"schema": credential_schema, "example": {"username": metadata.get("username", DEFAULT_USERNAME), "password": "<服务密码>"}}}},
        "responses": token_responses,
        "x-response-codes": response_code_table([PlatformCode.SUCCESS, *token_errors]),
    }
    expiry_data = {"type": "object", "required": ["expires_at", "valid_until"], "properties": {key: {"type": "string", "format": "date-time", "description": label} for key, label in (("expires_at", "正常有效期截止时间"), ("valid_until", "宽限期结束时间，到此时令牌失效"))}}
    expiry_responses = {"200": {"description": "已校验当前服务令牌", "content": {"application/json": {"schema": response_schema([PlatformCode.SUCCESS], expiry_data)}}}}
    add_error_responses(expiry_responses, {s: errors[s] for s in (PlatformCode.TOKEN_INVALID, PlatformCode.SERVICE_UNAVAILABLE, PlatformCode.RESOURCE_NOT_FOUND)}, record_calls=False)
    expiry_op = {"operationId": "token_expiry_" + metadata["id"], "summary": "查询当前令牌的有效期", "tags": ["服务鉴权"], "security": [{"serviceToken": []}], "responses": expiry_responses}
    return {
        "openapi": "3.1.0",
        "info": {"title": metadata["name"], "version": "4.0.0"},
        "servers": [{"url": base_url}],
        "paths": {token_path: {"post": token_op}, token_path + "/expiry": {"get": expiry_op}, metadata["endpoint"]: {"post": operation}},
        "components": {"securitySchemes": {"serviceToken": {"type": "http", "scheme": "bearer", "description": f"使用服务账密 POST {token_path} 获取 data.access_token"}}},
        "x-model-type": metadata["model_type"],
        **({"x-artifact-sha256": metadata["artifact_sha256"]} if metadata.get("artifact_sha256") else {}),
        "x-required-features": list(inputs),
        "x-classification-threshold": metadata.get("threshold"),
        "x-classes": classes,
    }
