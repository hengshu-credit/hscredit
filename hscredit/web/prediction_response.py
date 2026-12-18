"""PaaS 对外 HTTP 响应，采用天枢 OpenResponseRenderer 的默认报文及 PlatformCode 标准码。"""

from enum import Enum
from uuid import uuid4

from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException


class PlatformCode(Enum):
    SUCCESS = ("000000", "成功", 200, "取令牌成功时返回 data.access_token，预测成功时按输入顺序返回 data.predictions。")
    PARAMETER_INVALID = ("100001", "入参校验失败", 400, "参数类型、数量或取值不符合接口约定，例如 method 指定了服务不支持的预测方法。")
    REQUIRED_FIELD_MISSING = ("100002", "必填字段缺失", 400, "请求缺少 records，或其中的记录缺少发布时声明的输入字段。")
    MALFORMED_REQUEST = ("100003", "请求格式无效", 400, "请求体无法解析，请检查 JSON 语法。")
    METHOD_NOT_ALLOWED = ("100004", "请求方法不支持", 405, "HTTP 方法与路由不匹配。调用预测接口使用 POST，获取 OpenAPI 文档使用 GET。")
    MEDIA_TYPE_UNSUPPORTED = ("100005", "请求内容类型不支持", 415, "预测请求需要 JSON 内容，请使用 Content-Type: application/json。")
    PAYLOAD_TOO_LARGE = ("100006", "请求正文过大", 413, "请求正文最多 8 MiB，请拆分批次。")
    RESULT_ERROR = ("200001", "规则执行失败", 422, "规则集计算失败，请结合 detail 核对规则表达式与输入值。")
    MODEL_EXECUTION_ERROR = ("202001", "模型执行失败", 422, "模型预测失败，请结合 detail 核对输入字段类型和值。")
    TOKEN_INVALID = ("300001", "Token 已过期或失效", 401, "缺少有效的服务令牌。请使用该服务当前的 Bearer 令牌。")
    CREDENTIAL_INVALID = ("300002", "鉴权凭据无效", 401, "获取服务令牌时提供的账号或密码错误，请核对该服务的账密。")
    DOMAIN_RESTRICTED = ("300004", "域名不在访问白名单", 403, "当前访问主机不在平台允许的范围内，请核对请求地址。")
    RESOURCE_NOT_FOUND = ("501001", "资源不存在", 404, "未找到对应的服务或路由，请核对服务 ID 和接口路径。")
    SYSTEM_ERROR = ("900001", "系统执行异常", 500, "平台处理请求时出现内部异常，可使用 traceId 查询调用记录。")
    SERVICE_UNAVAILABLE = ("900002", "服务暂不可用", 503, "服务已下线、尚未配置独立账密或请求过多，请查看详情。")

    def __new__(cls, code, message, http_status, description):
        member = object.__new__(cls)
        member._value_ = (code, message, http_status)
        return member

    def __init__(self, code, message, http_status, description):
        self.code, self.message, self.http_status = code, message, http_status
        self.description = description

    def envelope(self, trace_id, data=None, detail=None):
        success = self is PlatformCode.SUCCESS
        return {"success": success, "code": self.code, "message": self.message, "detail": detail, "traceId": trace_id, "data": data if success else {"errorCode": self.code, "errorMessage": self.message}}


def response_code_table(statuses=PlatformCode):
    """按业务码返回标准 message、HTTP 状态与适用情形。"""
    return [{"code": s.code, "message": s.message, "http_status": s.http_status, "description": s.description} for s in sorted(statuses, key=lambda item: item.code)]


def platform_response(request, status, data=None, detail=None, headers=None):
    trace_id = getattr(request.state, "prediction_call_id", None) or uuid4().hex
    payload = status.envelope(trace_id, data, detail)
    response_headers = {**(headers or {}), "X-Trace-Id": trace_id}
    try:
        return JSONResponse(payload, status_code=status.http_status, headers=response_headers)
    except TypeError:
        # 令牌有效期等响应仍需处理日期等特殊类型。
        return JSONResponse(jsonable_encoder(payload), status_code=status.http_status, headers=response_headers)


class PredictionError(Exception):
    def __init__(self, status, detail, headers=None):
        super().__init__(detail)
        self.status, self.headers = status, headers


async def prediction_error(request, exc):
    return platform_response(request, exc.status, detail=str(exc), headers=exc.headers)


async def invalid_request(request, exc):
    errors = exc.errors()
    kinds = {error["type"] for error in errors}
    media = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media and media != "application/json" and not media.endswith("+json"):
        status, detail = PlatformCode.MEDIA_TYPE_UNSUPPORTED, "请使用 application/json"
    elif kinds & {"json_invalid", "value_error.jsondecode"}:
        status, detail = PlatformCode.MALFORMED_REQUEST, "请求体无法解析为 JSON"
    else:
        missing = [e for e in errors if e["type"] in {"missing", "value_error.missing"}]
        fields = ", ".join(".".join(map(str, e["loc"][1:])) or "请求体" for e in (missing or errors))
        if missing:
            status, detail = PlatformCode.REQUIRED_FIELD_MISSING, f"缺少必填参数：{fields}"
        else:
            status, detail = PlatformCode.PARAMETER_INVALID, f"参数格式或范围不正确：{fields}"
    return platform_response(request, status, detail=detail)


async def framework_error(request, exc):
    # 路由和请求体解析可能在进入预测函数前失败。
    status = {400: PlatformCode.MALFORMED_REQUEST, 404: PlatformCode.RESOURCE_NOT_FOUND, 405: PlatformCode.METHOD_NOT_ALLOWED, 413: PlatformCode.PAYLOAD_TOO_LARGE, 415: PlatformCode.MEDIA_TYPE_UNSUPPORTED}.get(exc.status_code, PlatformCode.SYSTEM_ERROR)
    return platform_response(request, status, headers=exc.headers)


async def internal_error(request, exc):
    return platform_response(request, PlatformCode.SYSTEM_ERROR)


PREDICTION_ERROR_HANDLERS = {PredictionError: prediction_error, RequestValidationError: invalid_request, HTTPException: framework_error, Exception: internal_error}
