"""模型与 RuleSet 服务发布、独立令牌鉴权及接口说明。"""

import ast
import hashlib
import io
import json
import shutil
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, FastAPI, File, Form, Header, Query, Request, UploadFile
from pydantic import BaseModel, Field, conint
from sklearn.pipeline import Pipeline
from typing import Any, Dict, List, Literal, Optional

from hscredit.core.models._contracts import validate_probability_matrix
from hscredit.exceptions import SerializationError
from hscredit.utils.json import json_safe
from hscredit.utils.serialization import ARTIFACT_FORMAT, artifact_sha256, unpack_artifact
from .cache import ReadCache
from .inference_batch import PredictionBatches
from .prediction_input import input_schema, prediction_frame
from .prediction_schema import OUTPUT_FIELDS, prediction_document
from .prediction_response import PREDICTION_ERROR_HANDLERS, PlatformCode, PredictionError, platform_response, response_code_table
from .storage import now, write_json
from .service_calls import PredictionBodyLimit, RecordPrediction, ServiceCalls
from .service_auth import DEFAULT_PASSWORD, DEFAULT_USERNAME, TOKEN_GRACE, TOKEN_LIFETIME, ServiceCredentials, credentials_match, issue_token, new_credentials, token_issued_at, uses_default_password


def validated_rules(items):
    """HTTP 输入只开放 Rule 的声明式条件子集，拒绝任意函数与属性调用。"""
    from hscredit.core.rules import Rule
    from hscredit.core.rules.rule import _replace_backtick_columns

    if not items or len(items) > 200:
        raise ValueError("规则集需要 1 到 200 条规则")
    rules, names = [], set()
    allowed = (ast.Expression, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Compare, ast.Name, ast.Load, ast.Constant, ast.List, ast.Tuple, ast.And, ast.Or, ast.Not, ast.BitAnd, ast.BitOr, ast.Invert, ast.USub, ast.UAdd, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn, ast.Call, ast.Attribute)
    for item in items:
        name, expression = item.get("name", ""), item.get("expression", "")
        if not name.strip() or name in names or len(name) > 100 or not expression or len(expression) > 20000:
            raise ValueError("规则名称不能为空或重复，表达式长度不能超过 20000")
        parsed, _ = _replace_backtick_columns(expression)
        try:
            tree = ast.parse(parsed, mode="eval")
        except SyntaxError as exc:
            raise ValueError("规则表达式语法不正确") from exc
        nodes = list(ast.walk(tree))
        if len(nodes) > 2000:
            raise ValueError("规则表达式过于复杂")
        for node in nodes:
            if not isinstance(node, allowed):
                raise ValueError("规则仅支持字段比较、集合、空值判断和布尔组合")
            if isinstance(node, ast.Attribute) and (node.attr not in {"isna", "notna", "isin", "between"} or not isinstance(node.value, ast.Name)):
                raise ValueError("规则不允许访问该属性")
            if isinstance(node, ast.Call) and (not isinstance(node.func, ast.Attribute) or node.keywords):
                raise ValueError("规则不允许调用函数")
        names.add(name)
        rules.append(Rule(expression, name=name, n_jobs=1))
    return rules


def job_model_path(workspace, identifier, filename):
    metadata = workspace.get("jobs", identifier)
    if metadata["status"] != "成功" or filename not in metadata["artifacts"] or not filename.startswith("model") or not filename.endswith(".joblib") or "/" in filename or "\\" in filename:
        raise ValueError("请选择成功任务中可下载的模型文件")
    return workspace.path("jobs", identifier) / filename


class ServiceRequest(BaseModel):
    class Config:
        extra = "forbid"

    name: str = Field(min_length=1, max_length=100)
    source_job: Optional[str] = None
    model_file: str = "model.joblib"
    rules: List[Dict[str, str]] = Field(default_factory=list, max_items=200)
    logic: Literal["or", "and"] = "or"
    processing: Optional[Dict[str, Any]] = None


class PredictRequest(BaseModel):
    class Config:
        extra = "forbid"

    records: List[Dict[str, Any]] = Field(min_items=1, max_items=10000)


class ServiceState(BaseModel):
    class Config:
        extra = "forbid"

    enabled: bool


class CallRetention(BaseModel):
    class Config:
        extra = "forbid"

    retention_days: Optional[conint(strict=True, ge=1, le=36500)] = Field(...)


PredictionMethod = Literal["all", "predict", "predict_proba", "predict_score"]


def _load_service_model(source, *, publishing=False):
    payload = joblib.load(source)
    # 旧裸对象与带协议包络的 save_artifact 文件都可用于发布；包络在首次发布时校验。
    envelope = isinstance(payload, dict) and payload.get("format") == ARTIFACT_FORMAT
    return unpack_artifact(payload, metadata_policy="strict" if publishing and envelope else "ignore")


def _read_only_model(model):
    """只允许已知的只读推理路径跨请求共享。自定义对象、规则及未知变换仍按请求加载。"""
    from sklearn.compose import ColumnTransformer
    from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
    from sklearn.tree import DecisionTreeClassifier
    from .analysis import normalize_model_input

    if type(model) is Pipeline:
        return all(_read_only_model(step) for _, step in model.steps)
    if type(model) is ColumnTransformer:
        return all(_read_only_model(step) for _, step, _ in model.transformers_)
    if type(model) is FunctionTransformer:
        return model.func is normalize_model_input
    cls = type(model)
    if cls.__module__.startswith("hscredit.core.models.classical."):
        return cls.__name__ in {"LogisticRegression", "RandomForest", "ExtraTrees", "GradientBoosting", "DecisionTreeClassifier"}
    return cls in {LogisticRegression, RandomForestClassifier, ExtraTreesClassifier, GradientBoostingClassifier, DecisionTreeClassifier, SimpleImputer, StandardScaler, OneHotEncoder}


class ModelCache:
    """按服务和制品文件身份缓存，容量按文件字节估算。"""

    def __init__(self):
        self.cache = ReadCache(16, 256 * 1024**2)

    def load(self, path, digest):
        stat = path.stat()
        key = (path, digest, stat.st_ino, stat.st_mtime_ns, stat.st_size)
        private = []

        def load_once():
            model = _load_service_model(path)
            if _read_only_model(model):
                return model
            # 只缓存“必须隔离”的判断。并发等待者拿不到首次加载的可变对象。
            private.append(model)
            return None

        model = self.cache.get(key, load_once, lambda obj: stat.st_size if obj is not None else 1)
        if model is not None:
            return model
        return private[0] if private else _load_service_model(path)


def model_methods(model):
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if getattr(estimator, "objective_", None) == "regression":
        return ["predict"]
    methods = [name for name in OUTPUT_FIELDS if callable(getattr(model, name, None))]
    if isinstance(model, Pipeline) and "predict_score" not in methods and callable(getattr(model.steps[-1][1], "predict_score", None)):
        methods.append("predict_score")
    return methods


def model_classes(model):
    from hscredit.core.models import RulesClassifier

    classes = getattr(model, "classes_", None)
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    if classes is None and isinstance(estimator, RulesClassifier):
        # 手写规则可在未 fit 时发布，概率两列固定为未命中、命中。
        return [0, 1]
    return classes


def describe_model(model):
    estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
    classes = model_classes(model)
    return {"model_type": type(estimator).__name__, "methods": model_methods(model), "classes": None if classes is None else np.asarray(classes).tolist()}


def prediction_column(values, frame):
    column = np.asarray(values)
    if column.shape == (len(frame), 1):
        column = column[:, 0]
    if column.shape != (len(frame),) or (np.issubdtype(column.dtype, np.number) and not np.isfinite(column).all()):
        raise ValueError("模型输出需要为每条记录返回一个有效的预测值")
    return column


def _probability_classifiers():
    from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
    from sklearn.tree import DecisionTreeClassifier

    return (RandomForestClassifier, ExtraTreesClassifier, DecisionTreeClassifier)


def predict_records(model, frame, method, threshold):
    methods = model_methods(model)
    if method != "all" and method not in methods:
        raise PredictionError(PlatformCode.PARAMETER_INVALID, f"此服务不支持 {method}，可用方法：{', '.join(methods)}")
    outputs = methods if method == "all" else [method]
    classes = model_classes(model)
    use_threshold = "predict" in outputs and threshold is not None and "predict_proba" in methods
    result = {}
    if "predict_proba" in outputs or use_threshold:
        probabilities = validate_probability_matrix(model.predict_proba(frame), classes=classes, n_samples=len(frame))
        if classes is None and threshold is not None and probabilities.shape[1] == 2:
            classes = [0, 1]
        if use_threshold and (classes is None or set(classes) != {0, 1}):
            raise ValueError("服务的分类阈值要求模型类别为 0 和 1")
    if "predict" in outputs:
        if use_threshold:
            predictions = (probabilities[:, list(classes).index(1)] >= threshold).astype(int)
        elif "predict_proba" in outputs and type(model) in _probability_classifiers():
            # sklearn 树分类器的 predict 使用同一次概率计算的最大值位置，平局取首项。
            predictions = np.asarray(classes).take(probabilities.argmax(axis=1))
        else:
            predictions = prediction_column(model.predict(frame), frame)
        result[OUTPUT_FIELDS["predict"]] = predictions.tolist()
    if "predict_proba" in outputs:
        result[OUTPUT_FIELDS["predict_proba"]] = probabilities.tolist()
    if "predict_score" in outputs:
        if callable(getattr(model, "predict_score", None)):
            scores = model.predict_score(frame)
        else:
            inputs = model[:-1].transform(frame) if len(model.steps) > 1 else frame
            scores = model.steps[-1][1].predict_score(inputs)
        result[OUTPUT_FIELDS["predict_score"]] = prediction_column(scores, frame).tolist()
    return {"classes": np.asarray(classes).tolist() if classes is not None else None, "predictions": [dict(zip(result, row)) for row in zip(*result.values())]}


def install_serving(app, workspace, *, local_only, record_bodies, inference_only=False):
    management = APIRouter()
    calls = ServiceCalls(workspace)
    models = ModelCache()
    metadata_cache = ReadCache(256, 8 * 1024**2)

    def needs_credentials(metadata):
        return not local_only and uses_default_password(metadata.get("service_auth", {}))

    def public(metadata):
        settings = metadata.get("service_auth", {})
        pending = needs_credentials(metadata)
        return {**{k: v for k, v in metadata.items() if k not in {"token_hash", "service_auth"}}, "username": settings.get("username", DEFAULT_USERNAME), "enabled": metadata["enabled"] and not pending, "default_credentials": not pending and "password_hash" not in settings, "credentials_required": pending}

    def publish(name, model, *, source=None, model_file=None, model_key=None, input_fields=None, field_types=None, threshold=None, uploaded_content=None, digest=None):
        name = name.strip()
        if not name:
            raise ValueError("服务名称不能为空")
        if isinstance(model, Pipeline) and not model.steps:
            raise ValueError("模型流水线缺少预测步骤")
        estimator = model.steps[-1][1] if isinstance(model, Pipeline) else model
        if getattr(estimator, "is_graph_model", False):
            raise ValueError("图模型需要图结构输入；当前预测服务仅接收表格记录，请在 Python 或图工作流中推理")
        contract = getattr(model, "hscredit_inference_", {})
        recipe = contract.get("processing")
        if contract.get("threshold") is not None:
            threshold = contract["threshold"]
            if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
                raise ValueError("制品分类阈值须在 0 和 1 之间")
        description = describe_model(model)
        if not description["methods"]:
            raise ValueError("文件不包含可预测的模型")
        identifier = uuid4().hex
        directory = workspace.path("services", identifier)
        directory.mkdir()
        try:
            if uploaded_content is None:
                joblib.dump(model, directory / "model.joblib")
            else:
                # 输入已经以服务相同的加载器读取。保留原制品，避免损坏自定义 Pipeline。
                (directory / "model.joblib").write_bytes(uploaded_content)
            schema = input_schema(model)
            model_fields = getattr(model, "feature_names_in_", None)
            if schema is not None:
                features = list(schema.names)
            elif model_fields is not None and len(model_fields):
                features = list(model_fields)
            else:
                features = list(input_fields or [])
            if not features and hasattr(model, "rules"):
                from hscredit.core.rules.rule import get_columns_from_query

                def dependencies(rule):
                    if hasattr(rule, "expr"):
                        return get_columns_from_query(rule.expr)
                    return [c for r in rule.rules for c in dependencies(r)]

                components = model.rules if isinstance(model.rules, list) else [model.rules]
                features = sorted(set(c for rule in components for c in dependencies(rule)))
            names = [str(f) for f in features]
            if len(names) != len(set(names)):
                raise ValueError("模型字段转换为 JSON 名称后重复")
            types = {str(f): field_types[f] for f in features if field_types and f in field_types}
            examples = {}
            if schema is not None:
                for field, dtype in zip(names, schema.dtypes):
                    types[field] = str(dtype)
                    if isinstance(dtype, pd.CategoricalDtype):
                        try:
                            examples[field] = json_safe(dtype.categories[0]) if len(dtype.categories) else None
                        except TypeError as exc:
                            raise ValueError(f"字段 {field} 的类别无法表示为 JSON 值") from exc
            if recipe:
                names = recipe["fields"]
                types = recipe["types"]
                examples = {k: v for k, v in examples.items() if k in names and k not in recipe["output"]}
            metadata = {
                **description,
                "id": identifier,
                "name": name,
                "created_at": now(),
                "enabled": local_only,
                "features": names,
                "field_types": types,
                "field_examples": examples,
                "source": source,
                "model_file": model_file,
                "model_key": model_key,
                "artifact_sha256": digest or artifact_sha256(directory / "model.joblib"),
                "threshold": threshold,
                "endpoint": f"/services/{identifier}/predict",
                "service_auth": new_credentials(),
            }
            with workspace.lock:
                write_json(directory / "metadata.json", metadata)
                if not local_only:
                    calls.set_retention(identifier, 30)
        except Exception:
            shutil.rmtree(directory)
            raise
        return public(metadata)

    def service_metadata(identifier):
        try:
            # 保留每次签名、有效期和上下线检查。轮换凭据或替换文件立即切换缓存键。
            path = workspace.path("services", identifier) / "metadata.json"
            stat = path.stat()
            key = (identifier, workspace.service_epoch, stat.st_ino, stat.st_mtime_ns, stat.st_size)
            return metadata_cache.get(key, lambda: workspace.get("services", identifier), lambda _: stat.st_size)
        except FileNotFoundError as exc:
            raise PredictionError(PlatformCode.RESOURCE_NOT_FOUND, "服务不存在") from exc
        except ValueError as exc:
            if isinstance(exc, json.JSONDecodeError):
                raise
            raise PredictionError(PlatformCode.PARAMETER_INVALID, str(exc)) from exc

    def authenticate(identifier, authorization, metadata=None):
        if metadata is None:
            metadata = service_metadata(identifier)
        issued_at = token_issued_at(metadata, authorization)
        if issued_at is None:
            raise PredictionError(PlatformCode.TOKEN_INVALID, "服务令牌无效", headers={"WWW-Authenticate": "Bearer"})
        if needs_credentials(metadata):
            raise PredictionError(PlatformCode.SERVICE_UNAVAILABLE, "共享服务须先设置独立账密")
        if not metadata["enabled"]:
            raise PredictionError(PlatformCode.SERVICE_UNAVAILABLE, "服务已下线")
        return metadata, issued_at

    @management.get("/api/services/response-codes")
    def service_response_codes():
        return response_code_table()

    @management.get("/api/services")
    def services():
        return [public(item) for item in workspace.list("services")]

    @management.get("/api/services/{identifier}/calls")
    def list_calls(identifier: str, page: int = Query(1, ge=1, le=2147483647), page_size: int = Query(20, ge=1, le=100), failed_only: bool = False, call_id: str = Query("", max_length=32)):
        workspace.get("services", identifier)
        return calls.page(identifier, page, page_size, failed_only, call_id)

    @management.put("/api/services/{identifier}/retention")
    def save_retention(identifier: str, request: CallRetention):
        workspace.get("services", identifier)
        calls.set_retention(identifier, request.retention_days)
        return {"retention_days": request.retention_days}

    @management.get("/api/services/{identifier}/calls/{call_id}")
    def call_detail(identifier: str, call_id: str):
        workspace.get("services", identifier)
        return calls.detail(identifier, call_id)

    @management.post("/api/services", status_code=201)
    def create_service(request: ServiceRequest):
        from .execution import rules_predictor

        if bool(request.source_job) == bool(request.rules):
            raise ValueError("请选择任务模型或填写 RuleSet，两种来源只能选择一种")
        if request.source_job and request.processing is not None:
            raise ValueError("任务制品已绑定输入加工步骤")
        if request.source_job:
            model = joblib.load(job_model_path(workspace, request.source_job, request.model_file))
        else:
            model = rules_predictor(validated_rules(request.rules), request.logic, request.name)
            if request.processing is not None:
                from .deployment import rule_recipe
                from .execution import rule_fields

                model.hscredit_inference_ = {"processing": rule_recipe(request.processing, rule_fields(request.rules))}
        if request.source_job:
            job = workspace.get("jobs", request.source_job)
            fields = job["config"]["features"] if job["kind"] == "model" else None
            if job["kind"] == "model" and job["config"].get("selector") == "iv_batch":
                info = workspace.path("jobs", request.source_job) / "model_metadata.json"
                fields = json.loads(info.read_text(encoding="utf-8"))["features"]
            if job["kind"] == "flow" and not hasattr(model, "rules"):
                result_file = workspace.path("jobs", request.source_job) / "result.json"
                result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else {}
                fields = result.get("model_features", {}).get(request.model_file)
                if fields is None:
                    fields = next((n["params"]["features"] for n in job["config"]["flow_graph"]["nodes"] if n["op"] == "read_source"), None)
            try:
                dataset = workspace.dataset_version(job["dataset_id"], job.get("dataset_revision"), include_examples=False)
                types = {col["name"]: col["dtype"] for col in dataset["columns"]}
            except (FileNotFoundError, ValueError):
                types = {}
            key = None
            if job["kind"] == "model":
                if request.model_file.startswith("model_"):
                    key = request.model_file[6:-7]
                elif "model_metadata.json" in job["artifacts"]:
                    info = workspace.path("jobs", request.source_job) / "model_metadata.json"
                    if info.is_file():
                        key = json.loads(info.read_text(encoding="utf-8")).get("best_model")
            return publish(request.name, model, source=request.source_job, model_file=request.model_file, model_key=key, input_fields=fields, field_types=types, threshold=job["config"]["threshold"] if job["kind"] == "model" else None)
        return publish(request.name, model)

    @management.post("/api/services/upload", status_code=201)
    def upload_model(file: UploadFile = File(...), name: str = Form(...), trusted: bool = Form(False), expected_sha256: Optional[str] = Form(None)):
        if not trusted:
            raise ValueError("模型反序列化会执行文件中的代码，仅可导入您信任的 hscredit 模型")
        if not name.strip() or len(name) > 100:
            raise ValueError("请填写 1 到 100 字的服务名称")
        content = file.file.read(100 * 1024 * 1024 + 1)
        if len(content) > 100 * 1024 * 1024:
            raise ValueError("模型文件不能超过 100 MB")
        digest = hashlib.sha256(content).hexdigest()
        if expected_sha256 is not None and digest != expected_sha256.lower():
            raise ValueError("上传模型的 SHA-256 与指定的制品摘要不一致")
        try:
            model = _load_service_model(io.BytesIO(content), publishing=True)
        except SerializationError as exc:
            raise ValueError(f"制品校验失败：{exc}") from exc
        except Exception as exc:
            raise ValueError("无法读取模型，请上传 hscredit 导出的可信 pickle/joblib 制品") from exc
        return publish(name, model, source="手工上传", model_file=Path((file.filename or "").replace("\\", "/")).name, uploaded_content=content, digest=digest)

    @management.patch("/api/services/{identifier}")
    def update_service(identifier: str, request: ServiceState):
        with workspace.lock:
            if request.enabled and needs_credentials(workspace.get("services", identifier)):
                raise ValueError("共享服务须先设置独立账密再上线")
            return public(workspace.update("services", identifier, enabled=request.enabled))

    @management.put("/api/services/{identifier}/credentials")
    def set_credentials(identifier: str, credentials: ServiceCredentials):
        if not local_only and credentials.password == DEFAULT_PASSWORD:
            raise ValueError("共享服务须设置独立密码")
        settings = new_credentials(credentials)
        with workspace.lock:
            state = {"enabled": False} if needs_credentials(workspace.get("services", identifier)) else {}
            return public(workspace.update("services", identifier, service_auth=settings, **state))

    @management.get("/api/services/{identifier}/schema")
    def service_schema(identifier: str, request: Request):
        metadata = public(workspace.get("services", identifier))
        # 旧服务没有记录制品类型和方法，从已部署的独立副本读取。
        if "methods" not in metadata:
            metadata.update(describe_model(_load_service_model(workspace.path("services", identifier) / "model.joblib")))
        if metadata.get("model_type") == "RulesClassifier" and metadata.get("classes") is None:
            metadata["classes"] = [0, 1]
        return prediction_document(metadata, PredictRequest, str(request.base_url).rstrip("/"))

    if not inference_only:
        app.include_router(management)

    # 独立进程只挂载 /services，不注册管理接口。
    from fastapi.middleware.cors import CORSMiddleware

    inference = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, exception_handlers=PREDICTION_ERROR_HANDLERS)
    inference.add_middleware(PredictionBodyLimit)
    cors = CORSMiddleware(inference, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["Authorization", "Content-Type"], expose_headers=["X-Trace-Id", "X-Request-ID"])
    app.mount("/services", RecordPrediction(cors, workspace, calls, record_bodies=record_bodies))

    @inference.post("/{identifier}/token")
    def service_token(identifier: str, request: Request, credentials: ServiceCredentials):
        metadata = service_metadata(identifier)
        if needs_credentials(metadata):
            raise PredictionError(PlatformCode.SERVICE_UNAVAILABLE, "共享服务须先设置独立账密再上线")
        if "service_auth" not in metadata:
            if inference_only:
                raise PredictionError(PlatformCode.SERVICE_UNAVAILABLE, "请先在工作台为历史服务设置独立账密")
            # 旧服务第一次换取令牌时建立签名密钥；并发调用共用同一份配置。
            with workspace.lock:
                metadata = service_metadata(identifier)
                if "service_auth" not in metadata:
                    metadata = workspace.update("services", identifier, service_auth=new_credentials())
        if not credentials_match(metadata["service_auth"], credentials):
            raise PredictionError(PlatformCode.CREDENTIAL_INVALID, "服务账号或密码错误")
        if not metadata["enabled"]:
            raise PredictionError(PlatformCode.SERVICE_UNAVAILABLE, "服务已下线")
        return platform_response(request, PlatformCode.SUCCESS, data=issue_token(metadata), headers={"Cache-Control": "no-store"})

    @inference.get("/{identifier}/token/expiry")
    def service_token_expiry(identifier: str, request: Request, authorization: Optional[str] = Header(None)):
        _, issued_at = authenticate(identifier, authorization)
        expires_at = issued_at + timedelta(seconds=TOKEN_LIFETIME)
        return platform_response(request, PlatformCode.SUCCESS, data={"expires_at": expires_at, "valid_until": expires_at + timedelta(seconds=TOKEN_GRACE)}, headers={"Cache-Control": "no-store"})

    @inference.get("/{identifier}/openapi.json")
    def external_schema(identifier: str, request: Request, authorization: Optional[str] = Header(None)):
        authenticate(identifier, authorization)
        return service_schema(identifier, request)

    def score(model, metadata, records, method):
        try:
            frame = prediction_frame(model, records, metadata["features"])
        except ValueError as exc:
            raise PredictionError(PlatformCode.PARAMETER_INVALID, str(exc)) from exc
        try:
            return predict_records(model, frame, method, metadata.get("threshold"))
        except PredictionError:
            raise
        except Exception as exc:
            status = PlatformCode.RESULT_ERROR if metadata.get("model_type", type(model).__name__) == "RulesClassifier" else PlatformCode.MODEL_EXECUTION_ERROR
            raise PredictionError(status, f"输入数据无法预测：{exc}") from exc

    def run_predictions(identifier, method, items):
        metadata = service_metadata(identifier)
        required = set(metadata["features"])
        valid, results = [], [None] * len(items)
        for i, (records, authorization) in enumerate(items):
            try:
                authenticate(identifier, authorization, metadata)
                if any(not required.issubset(row) for row in records):
                    raise PredictionError(PlatformCode.REQUIRED_FIELD_MISSING, "样本缺少模型所需字段，请查看接口文档")
            except PredictionError as exc:
                results[i] = exc
            else:
                valid.append(i)
        if not valid:
            return results

        if len(valid) > 1 and metadata.get("model_type") == "RulesClassifier":
            return results
        model = models.load(workspace.path("services", identifier) / "model.joblib", metadata.get("artifact_sha256"))
        if len(valid) == 1:
            i = valid[0]
            try:
                results[i] = score(model, metadata, items[i][0], method)
            except PredictionError as exc:
                results[i] = exc
            return results
        # 不让同一批中的其它记录影响未知变换、规则或自定义模型的输出。
        if not _read_only_model(model) or getattr(model, "hscredit_inference_", {}).get("processing"):
            return results
        combined = [row for i in valid for row in items[i][0]]
        try:
            data = score(model, metadata, combined, method)
        except PredictionError:
            # 单行非法值不能使整批失败，也不能把别人的报错返回给当前请求。
            return results
        pos = 0
        for i in valid:
            end = pos + len(items[i][0])
            results[i] = {"classes": data["classes"], "predictions": data["predictions"][pos:end]}
            pos = end
        return results

    batches = app.state.prediction_batches = PredictionBatches(run_predictions)

    @inference.post("/{identifier}/predict")
    async def predict(identifier: str, request: Request, payload: PredictRequest, method: PredictionMethod = "all", authorization: Optional[str] = Header(None)):
        data = await batches.submit(identifier, method, payload.records, authorization, getattr(app.state, "prediction_slots", None))
        return platform_response(request, PlatformCode.SUCCESS, data={"service_id": identifier, **data})

    return calls
