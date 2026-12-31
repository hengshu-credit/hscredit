"""风控平台 HTTP 接口、后台任务调度和静态前端资源。"""

import asyncio
import json
import mimetypes
import os
import shutil
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Literal, Optional, Union
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, conint, validator

from .form_catalog import JOB_FEATURE_LIMIT, form_catalog
from .parameters import OptimalBinning, parameter_catalog, validate_library_params
from .models import model_catalog
from .targets import LabelDictionary, TargetOptions, label_map, overdue_options, preview_counts, source_columns, training_label, validate_columns
from .dataset_targets import TargetUpdate, dataset_detail, save_dataset_target, with_dataset_targets
from .exploration import bind_psi_dataset, explore_dataset, explore_target_view, preview_exploration, selected_field_summary
from .explore_time import exploration_offset
from .interactions import exploration_group_labels
from .storage import Workspace, now, upload_stream, write_json
from .processing import DatasetConflict, FUNCTIONS, OPERATORS, compile_rules, parse_expression_text, process_frame, preview_result
from .profiles import column_profile
from .correlation import CorrelationFields, dataset_correlation
from .database_import import DatabaseConnectionRequest, DatabaseImportRequest, SQLFormatRequest, check_database_connection, format_sql, import_database_dataset
from .execution import check_disjoint, complete_preview, split_fields, reject_shared_vectors, rule_fields, selected_columns, validate_target_features
from .preview import PreviewFilter, preview_page, preview_values
from .pivot import PivotRequest, pivot_table
from .splitting import SplitRequest, split_frame, split_preview
from .split_tree import SplitTreeRequest, execute_tree, replace_group_tree, validate_tree
from .jobs import MAX_ACTIVE_JOBS, JobManager, read_chart_index
from .jupyter import install_jupyter
from .job_canvas import canvas_results, install_job_canvas, task_request
from .job_output import read_flow_result, read_output, SUMMARY_FILE
from .cache import ReadCache
from .flow_field_preview import FramePortRequest, port_columns
from .flow import FlowGraph, FlowPreview, code_variable_names, draft_steps, flow_code, operator_catalog, plan_graph
from .http_guard import install_guard
from .python_processing import install_python_processing, python_available

MODEL_CATALOG = model_catalog()


class LabelCodeRequest(BaseModel):
    code: str = Field(max_length=32000)


class PythonFormatRequest(BaseModel):
    code: str = Field(max_length=200000)


class TargetPreviewRequest(TargetOptions):
    class Config:
        extra = "forbid"

    targets: List[str] = Field(default_factory=list)
    target: Optional[LabelDictionary] = None
    positive_labels: Dict[str, Any] = Field(default_factory=dict)


class DatasetBinding(BaseModel):
    """按标识和可选版本引用一个平台数据集。"""

    class Config:
        extra = "forbid"

    id: str
    revision: Optional[int] = Field(default=None, ge=1)


class ExploreRequest(TargetPreviewRequest):
    """字段探索配置，支持各标签独立指定坏样本取值。"""

    library_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    feature: Optional[str] = None
    psi_dataset: Optional[DatasetBinding] = None
    other: Optional[str] = None
    bins: int = Field(default=20, ge=2, le=100)
    freq: str = Field(default="M", min_length=1, max_length=32)


class FieldSummaryRequest(BaseModel):
    class Config:
        extra = "forbid"

    revision: int = Field(ge=1)
    features: List[str] = Field(min_items=1, max_items=3)
    group: Optional[str] = Field(default=None, min_length=1)
    group_time: Optional[str] = Field(default=None, min_length=1, max_length=32)
    labels: TargetPreviewRequest = Field(default_factory=TargetPreviewRequest)
    psi_dataset: Optional[DatasetBinding] = None
    library_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)


class AxisOptions(BaseModel):
    """单个分析字段的分布设置，省略参数时沿用任务默认值。"""

    class Config:
        extra = "forbid"

    bins: Optional[int] = Field(default=None, ge=2, le=100)
    freq: Optional[str] = Field(default=None, min_length=1, max_length=32)
    top_n: Optional[int] = Field(default=None, ge=1, le=30)


class ExplorePreviewRequest(BaseModel):
    axis_options: Dict[str, AxisOptions] = Field(default_factory=dict)
    library_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)

    class Config:
        extra = "forbid"

    revision: int = Field(ge=1)
    features: List[str] = Field(min_items=1, max_items=3)
    group: Optional[str] = None
    group_time: Optional[str] = Field(default=None, min_length=1, max_length=32)
    bins: int = Field(default=20, ge=2, le=100)
    freq: str = Field(default="M", min_length=1, max_length=32)
    labels: TargetPreviewRequest = Field(default_factory=TargetPreviewRequest)
    pivot: Optional[PivotRequest] = None


class JobRequest(TargetOptions):
    """来自页面的受约束任务参数，拒绝任意代码与未知配置。"""

    class Config:
        extra = "forbid"

    kind: Literal["strategy", "model", "third_party", "explore", "interaction", "ruleset", "explain", "flow"]
    flow_graph: Optional[FlowGraph] = None
    primary_index: int = Field(default=0, ge=0)
    axis_options: Dict[str, AxisOptions] = Field(default_factory=dict)
    workflow: bool = False
    include_target_features: bool = False
    sample_key: Optional[str] = Field(None, min_length=1)
    strategy_mode: Literal["single", "pair", "binary", "multiway"] = "single"
    model_mode: Literal["experiment", "compare"] = "experiment"
    evaluation_datasets: List[Dict[str, Any]] = Field(default_factory=list, max_items=20)
    psi_dataset: Optional[DatasetBinding] = None
    test_dataset: Optional[Dict[str, Any]] = None
    evaluation_targets: List[str] = Field(default_factory=list, max_items=10)
    use_holdout: bool = True
    selector: Literal["none", "null", "iv", "iv_batch"] = "none"
    selector_threshold: float = Field(default=0.02, ge=0, le=1)
    scorecard: bool = False
    pdo: float = Field(default=20, gt=0)
    base_score: float = Field(default=600)
    explain: bool = False
    source_job: Optional[str] = None
    model_file: str = "model.joblib"
    sample_rows: List[int] = Field(default_factory=list, max_items=10)
    tree_depth: int = Field(default=3, ge=1, le=10)
    tree_min_samples: int = Field(default=10, ge=1)
    tree_node_order: Literal["native", "level"] = "native"
    tree_edits: List[Dict[str, Any]] = Field(default_factory=list)
    selected_rules: List[Dict[str, str]] = Field(default_factory=list, max_items=200)
    rule_logic: Literal["or", "and"] = "or"
    rule_name: str = Field(default="规则集", max_length=100)
    group: Optional[str] = None
    group_time: Optional[str] = Field(default=None, min_length=1, max_length=32)
    dataset_id: str
    dataset_revision: Optional[int] = Field(default=None, ge=1)
    features: List[str] = Field(default_factory=list)
    feature: Optional[str] = None
    other: Optional[str] = None
    bins: int = Field(default=20, ge=2, le=100)
    targets: List[str] = Field(default_factory=list, max_items=30)
    positive_labels: Dict[str, Any] = Field(default_factory=dict)
    target: Optional[Union[str, LabelDictionary]] = None
    positive_label: Any = 1
    method: str = "quantile"
    library_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    max_n_bins: int = Field(default=5, ge=2, le=50)
    min_n_bins: int = Field(default=1, ge=1, le=50)
    min_bin_size: float = Field(default=1, gt=0, le=1000000)
    mining: bool = True
    min_lift: float = Field(default=1.1, ge=0, le=100)
    min_samples: int = Field(default=10, ge=1)
    top_n: int = Field(default=30, ge=1, le=500)
    models: List[str] = Field(default_factory=lambda: ["logistic", "random_forest"], min_items=1, max_items=50)
    model_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    model_fit_params: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    search_spaces: Dict[str, Dict[str, List[Any]]] = Field(default_factory=dict)
    search: bool = False
    n_iter: int = Field(default=10, ge=1, le=100)
    cv: Optional[conint(strict=True, ge=2, le=10)] = None
    test_size: float = Field(default=0.25, ge=0.1, le=0.5)
    threshold: float = Field(default=0.5, gt=0, lt=1)
    random_state: int = Field(default=42, ge=0, le=2147483647)
    date: Optional[str] = None
    amount: Optional[str] = None
    freq: str = Field(default="M", min_length=1, max_length=32)
    pictures: List[Literal["ks", "hist", "bin"]] = Field(default_factory=lambda: ["bin", "ks"])
    corr: bool = False
    dropna: bool = False
    margins: bool = True
    long_format: bool = False

    @validator("features")
    def validate_feature_count(cls, features, values):
        if not values.get("workflow") and values.get("kind") != "third_party" and len(features) > JOB_FEATURE_LIMIT:
            raise ValueError(f"当前任务最多支持 {JOB_FEATURE_LIMIT} 个特征")
        return features


class ParameterCheckRequest(JobRequest):
    """编辑时复用任务参数约束，无须指定或读取数据集。"""

    dataset_id: str = ""


class RenameRequest(BaseModel):
    name: str = Field(min_length=1, max_length=150)


class CopyDatasetRequest(BaseModel):
    expected_revision: int = Field(ge=1)


class ProcessingRequest(BaseModel):
    class Config:
        extra = "forbid"

    rules: List[Dict[str, Any]] = Field(min_items=1, max_items=30)
    expected_revision: int = Field(ge=1)
    save_as: bool = False
    name: Optional[str] = Field(default=None, max_length=150)


class RestoreRequest(BaseModel):
    class Config:
        extra = "forbid"

    revision: int = Field(ge=1)
    expected_revision: int = Field(ge=1)


class ExpressionParseRequest(BaseModel):
    class Config:
        extra = "forbid"

    text: str = Field(min_length=1, max_length=10000)
    expected_revision: int = Field(ge=1)
    prior_rules: List[Dict[str, Any]] = Field(default_factory=list, max_items=29)


class DatasetRunBinding(DatasetBinding):
    revision: int = Field(ge=1)


class BatchJobRequest(BaseModel):
    class Config:
        extra = "forbid"

    config: JobRequest
    datasets: List[DatasetRunBinding] = Field(min_items=1)


def validate_job(data, config, columns=None):
    fields_available = data if columns is None else set(columns)
    if config.get("selector") == "iv_batch" and (not config.get("workflow") or config["kind"] != "model" or config["cv"] or config["search"] or len(config["models"]) != 1):
        raise ValueError("分批 IV 预筛仅用于单模型直接训练。交叉验证、调参和模型对比请使用折内 IV 筛选，避免验证集参与预筛。")
    config["method"] = OptimalBinning.validate_method(config.get("method", "quantile"))
    validate_library_params(config, columns=fields_available)
    if config["kind"] == "interaction":
        validate_columns(fields_available, config["features"])
        if len(config["features"]) > 3:
            raise ValueError("最多选择三个交互变量")
        if config["target"]:
            validate_columns(fields_available, [config["target"]])
            if config["target"] in config["features"]:
                raise ValueError("标签不能同时作为交互变量")
        return
    if config["kind"] == "explain":
        if not config["source_job"] or not config["sample_rows"] or any(i < 0 or i >= len(data) for i in config["sample_rows"]):
            raise ValueError("请选择模型任务及有效样本行号")
        return
    if config.get("workflow"):
        from .serving import validated_rules

        if config["kind"] == "model" and config["model_mode"] == "experiment" and len(config["models"]) != 1:
            raise ValueError("模型实验每次只能选择一个模型")
        if config["kind"] == "strategy":
            validate_columns(fields_available, config["features"])
            count = {"single": 1, "pair": 2}.get(config["strategy_mode"])
            if count and len(config["features"]) != count:
                raise ValueError(f"当前挖掘模式需要选择 {count} 个变量")
            if config["strategy_mode"] == "binary" and any(not pd.api.types.is_numeric_dtype(data[c]) for c in config["features"]):
                raise ValueError("手工二叉树需要数值特征；类别特征可使用多叉树或先加工编码")
        if config["kind"] == "ruleset":
            rules = validated_rules(config["selected_rules"])
            for rule in rules:
                try:
                    rule.predict(data.head(5))
                except Exception as exc:
                    raise ValueError(f"规则“{rule.name}”不能在当前训练集上执行：{exc}") from exc
        if config.get("group"):
            validate_columns(fields_available, [config["group"]])
    if config["kind"] == "explore":
        for options in config.get("axis_options", {}).values():
            if options.get("freq"):
                exploration_offset(options["freq"])
        if config.get("workflow") and config["features"]:
            fields = config["features"]
            validate_columns(fields_available, fields)
            if len(fields) > 3:
                raise ValueError("最多选择三个探索字段")
            if config.get("group") in fields:
                raise ValueError("分组标签不能同时作为探索字段")
        for field in (config["feature"], config["other"]):
            if field:
                validate_columns(fields_available, [field])
        if config["other"] and (not config["feature"] or any(not pd.api.types.is_numeric_dtype(data[c]) for c in (config["feature"], config["other"]))):
            raise ValueError("散点图需要两个数值字段")
        if config["label_mode"] == "overdue":
            overdue_options(data, config)
        else:
            label_map(data, config)
        return
    if config["min_n_bins"] > config["max_n_bins"]:
        raise ValueError("最小分箱数不能大于最大分箱数")
    validate_columns(fields_available, config["features"])
    validate_target_features(config)
    if config["kind"] == "third_party" and config["label_mode"] == "overdue":
        overdue_options(data, config)
    elif config["kind"] in {"third_party", "ruleset"}:
        label_map(data, config, evaluation=config["kind"] == "ruleset")
    else:
        training_label(label_map(data, config, evaluation=True))
    for key in ("date", "amount", "group"):
        if config[key]:
            validate_columns(fields_available, [config[key]])
    _validate_model_options(config, fields_available, len(data))


def _validate_model_options(config, fields_available=None, row_count=None):
    """表单预检和任务提交共用参数校验，样本字段及长度在提交时核对。"""
    if len(config["models"]) != len(set(config["models"])):
        raise ValueError("模型列表不能重复")
    for key in config["models"]:
        if key not in MODEL_CATALOG:
            raise ValueError(f"未知模型：{key}")
        if config["kind"] == "model" and not MODEL_CATALOG[key]["available"]:
            raise ValueError(f"{MODEL_CATALOG[key]['name']}：{MODEL_CATALOG[key]['reason']}")
    for model, params in config.get("model_fit_params", {}).items():
        if config["kind"] != "model" or model not in config["models"]:
            raise ValueError(f"拟合参数未绑定到所选模型：{model}")
        unknown = params.keys() - MODEL_CATALOG[model]["fit_params"].keys()
        if unknown:
            raise ValueError(f"{model} 不支持拟合参数：{'、'.join(sorted(unknown))}")
        for key in params.keys() & {"sample_weight", "base_margin", "init_score", "baseline"}:
            value = params[key]
            if isinstance(value, str):
                if fields_available is not None:
                    validate_columns(fields_available, [value])
            elif value is not None and (not isinstance(value, list) or (row_count is not None and len(value) != row_count)):
                raise ValueError(f"{model} 的 {key} 需要字段名或与原样本等长的数组")
    for model, params in config["model_params"].items():
        if model not in config["models"]:
            raise ValueError(f"构造参数未绑定到所选模型：{model}")
        unknown = params.keys() - (MODEL_CATALOG[model]["params"].keys() | MODEL_CATALOG[model]["extra_params"].keys())
        if unknown:
            raise ValueError(f"{model} 的模型参数不在支持范围内：{'、'.join(sorted(unknown))}")
        for key, value in params.items():
            _validate_model_value(model, key, value)
    for model, space in config["search_spaces"].items():
        if model not in config["models"] or space.keys() - (MODEL_CATALOG[model]["params"].keys() | MODEL_CATALOG[model]["extra_params"].keys()):
            raise ValueError("搜索参数不在当前模型支持的配置范围内")
        for key, values in space.items():
            if not values or len(values) > 100:
                raise ValueError("每个搜索参数需要 1 到 100 个候选值")
            for value in values:
                _validate_model_value(model, key, value)


def _validate_model_value(model, key, value, entry=None):
    entry = entry or MODEL_CATALOG[model]
    key = entry.get("parameter_aliases", {}).get(key, key)
    if key in entry["extra_params"]:
        # 可选参数常有联合类型，具体值交给当前版本的底层估计器校验。
        if key == "class_weight" and isinstance(value, dict) and not set(value) <= {"0", "1"}:
            raise ValueError("类别权重的键应为 0 或 1")
        return
    if key == "max_depth" and (value is None or (model == "lightgbm" and value == -1)):
        return
    if key == "min_samples_leaf" and type(value) is float and 0 < value <= 1:
        return
    default = entry["params"][key]
    choices = entry["choices"].get(key)
    if choices:
        if value not in choices:
            raise ValueError(f"模型参数 {key} 不在可选值中")
        return
    if isinstance(default, str):
        if not isinstance(value, str) or len(value) > 200:
            raise ValueError(f"模型参数 {key} 必须为有效字符串")
        return
    limits = {"C": (0, 1000000), "max_iter": (1, 10000), "n_estimators": (1, 1000), "max_depth": (1, 30), "min_samples_leaf": (1, 100000), "learning_rate": (0, 1), "max_epochs": (1, 1000), "batch_size": (2, 8192), "calib_ratio": (0.05, 0.5)}
    if isinstance(default, bool):
        if not isinstance(value, bool):
            raise ValueError(f"模型参数 {key} 必须为布尔值")
        return
    low, high = limits.get(key, (-float("inf"), float("inf")))
    if key in {"C", "learning_rate"} and isinstance(value, (int, float)) and value <= 0:
        raise ValueError(f"模型参数 {key} 必须大于 0")
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not low <= value <= high:
        raise ValueError(f"模型参数 {key} 必须在 {low} 到 {high} 之间")
    if isinstance(default, int) and not isinstance(value, int):
        raise ValueError(f"模型参数 {key} 必须为整数")


def create_app(data_dir=None, *, token=None, max_concurrent_jobs=None, local_only=None, record_prediction_bodies=None, serve_frontend=True):
    """创建本地工作台应用；同一数据目录同时只允许一个实例。"""
    # Windows 注册表可能将 SVG 登记为 image/svg，浏览器在 nosniff 下无法显示。
    mimetypes.add_type("image/svg+xml", ".svg")
    if any(option is not None and not isinstance(option, bool) for option in (local_only, record_prediction_bodies)):
        raise ValueError("local_only 和 record_prediction_bodies 必须是布尔值")
    local_only = not token if local_only is None else local_only
    if not local_only and (not isinstance(token, str) or len(token) < 16):
        raise ValueError("非本机模式必须配置至少 16 位的平台访问令牌")
    workspace = Workspace(data_dir)
    manager = JobManager(workspace, max_concurrent_jobs)

    @asynccontextmanager
    async def lifespan(app):
        # OS 文件锁在进程退出时自动释放，避免多个实例改写同一任务清单。
        lock_file = (workspace.root / "server.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                lock_file.seek(0)
                if not lock_file.read(1):
                    lock_file.write(b"0")
                    lock_file.flush()
                lock_file.seek(0)
                msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            lock_file.close()
            raise RuntimeError("该数据目录已有运行中的平台，请使用其他 data_dir") from exc
        try:
            manager.restore(workspace.list("jobs"))
            from anyio import CapacityLimiter

            app.state.preview_slots = CapacityLimiter(4)
            app.state.strategy_preview_slots = asyncio.Semaphore(2)
            # Python 3.9 在构造信号量时绑定事件循环，须在服务启动后初始化。
            app.state.assistant_slots = asyncio.Semaphore(3)
            async with calls.running(app), app.state.jupyter.running():
                manager.start()
                yield
        finally:
            try:
                try:
                    await asyncio.to_thread(app.state.assistant_web.close)
                finally:
                    await asyncio.to_thread(manager.close)
            finally:
                lock_file.close()

    app = FastAPI(title="hscredit 风控平台", docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    app.state.workspace = workspace
    app.state.jobs = manager

    install_guard(app, local_only=local_only, token=token)
    install_jupyter(app, workspace, local_only)

    @app.exception_handler(ValueError)
    async def value_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(DatasetConflict)
    async def dataset_conflict(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(FileNotFoundError)
    async def not_found(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        fields = ", ".join(".".join(str(i) for i in e["loc"][1:]) for e in exc.errors())
        return JSONResponse({"detail": f"参数格式或范围不正确：{fields}"}, status_code=422)

    @app.get("/api/health")
    def health(request: Request):
        instance = getattr(request.app.state, "dev_instance", None)
        if instance:
            return {"status": "正常", "instance": instance}
        return {"status": "正常"}

    @app.get("/api/catalog")
    def catalog(connection: Request):
        return {"models": MODEL_CATALOG, "parameters": {**parameter_catalog(), **form_catalog(JobRequest), "strategy_preview": True, "tree_node_order": "level"}, "max_upload_mb": None, "processing": {"functions": FUNCTIONS, "operators": OPERATORS, "python": python_available(connection, local_only)}}

    @app.post("/api/parameters/validate")
    def validate_parameters(request: ParameterCheckRequest):
        config = request.dict()
        config["method"] = OptimalBinning.validate_method(config["method"])
        if config["min_n_bins"] > config["max_n_bins"]:
            raise ValueError("最小分箱数不能大于最大分箱数")
        validate_library_params(config)
        if config["model_params"] or config["model_fit_params"] or config["search_spaces"]:
            _validate_model_options(config)
        return {"valid": True}

    @app.get("/api/datasets")
    def datasets():
        with workspace.lock:
            return with_dataset_targets(workspace, workspace.subsets.datasets_with_groups())

    @app.put("/api/datasets/{identifier}/target")
    def update_dataset_target(identifier: str, request: TargetUpdate):
        return save_dataset_target(workspace, identifier, request)

    @app.post("/api/datasets")
    def upload(file: UploadFile = File(...), name: str = Form(""), encoding: str = Form("utf-8-sig"), sheet: str = Form("")):
        from .flow_sources import read_table

        data = read_table(upload_stream(file), file.filename or "", encoding, sheet)
        return workspace.add_dataset(data, name.strip() or Path(file.filename).stem)

    @app.post("/api/datasets/graph")
    def upload_graph(file: UploadFile = File(...), name: str = Form("")):
        try:
            payload = json.loads(upload_stream(file).read().decode("utf-8-sig"))
        except (UnicodeError, ValueError) as exc:
            raise ValueError("图文件必须是 UTF-8 编码的 JSON") from exc
        return workspace.add_graph_dataset(payload, name.strip() or Path(file.filename or "图数据集").stem)

    @app.post("/api/datasets/graph/demo")
    def demo_graph():
        from .graph_datasets import karate_dataset

        return workspace.add_graph_dataset(karate_dataset(), "Zachary 空手道俱乐部")

    @app.post("/api/datasets/database")
    async def database_dataset(request: DatabaseImportRequest):
        return await import_database_dataset(workspace, request)

    @app.post("/api/datasets/database/test")
    async def database_connection(request: DatabaseConnectionRequest):
        return await check_database_connection(request)

    @app.post("/api/datasets/demo")
    def demo_dataset():
        from .demo import load_demo

        return load_demo(workspace)

    from .data_dictionary import install_dictionary

    install_dictionary(app, workspace)

    @app.get("/api/datasets/{identifier}")
    def dataset(identifier: str, revision: Optional[int] = Query(None, ge=1)):
        return dataset_detail(workspace, identifier, revision)

    @app.patch("/api/datasets/{identifier}")
    def rename(identifier: str, request: RenameRequest):
        if not request.name.strip():
            raise ValueError("数据集名称不能为空")
        return workspace.update("datasets", identifier, name=request.name.strip())

    @app.post("/api/datasets/{identifier}/copy")
    def copy_dataset(identifier: str, request: CopyDatasetRequest):
        return workspace.copy_dataset(identifier, request.expected_revision)

    @app.delete("/api/datasets/{identifier}")
    def delete(identifier: str):
        workspace.delete_dataset(identifier)
        return {"message": "数据集已删除，历史报告仍保留"}

    async def load_preview(identifier, revision, page, page_size, query, filters, columns=None):
        from functools import partial
        from anyio.to_thread import run_sync

        read = partial(preview_page, workspace, identifier, revision, page, page_size, query, filters, columns, encoded=True)
        body = await run_sync(read, limiter=getattr(app.state, "preview_slots", None))
        return Response(body, media_type="application/json")

    @app.get("/api/datasets/{identifier}/preview")
    async def preview(identifier: str, page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100), query: str = ""):
        return await load_preview(identifier, None, page, page_size, query, {})

    @app.post("/api/datasets/{identifier}/preview")
    async def filtered_preview(identifier: str, request: PreviewFilter, page: int = Query(1, ge=1), page_size: int = Query(20, ge=1, le=100), revision: Optional[int] = Query(None, ge=1)):
        return await load_preview(identifier, revision, page, page_size, request.query, request.filters, request.columns)

    @app.get("/api/datasets/{identifier}/preview-values")
    def dataset_preview_values(identifier: str, field: str, query: str = "", revision: Optional[int] = Query(None, ge=1)):
        metadata = workspace.dataset_version(identifier, revision, include_examples=False)
        if field not in {c["name"] for c in metadata["columns"]}:
            raise ValueError("请选择数据集中存在的字段")
        data = workspace.read_dataset(identifier, metadata.get("revision", 1), columns=[field])
        return preview_values(data[field], query)

    @app.get("/api/datasets/{identifier}/summary")
    def dataset_summary(identifier: str, revision: Optional[int] = Query(None, ge=1)):
        metadata = dataset_detail(workspace, identifier, revision, include_examples=False)
        definition = dict(metadata.get("target_definition") or {})
        # 概况按定义顺序计算所有标签，训练主标签的选择不改变各列的统计结果。
        definition.pop("primary_index", None)
        return explore_dataset(workspace, identifier, revision=metadata.get("revision", 1), summary_only=True, include_target_fields=bool(definition), **definition)

    @app.get("/api/datasets/{identifier}/correlation")
    def correlation(identifier: str, revision: Optional[int] = Query(None, ge=1), row_page: int = Query(1, ge=1), column_page: int = Query(1, ge=1), page_size: int = Query(16, ge=1, le=64)):
        return dataset_correlation(workspace, identifier, revision, row_page, column_page, page_size)

    @app.post("/api/datasets/{identifier}/correlation")
    def selected_correlation(identifier: str, payload: CorrelationFields, revision: Optional[int] = Query(None, ge=1)):
        return dataset_correlation(workspace, identifier, revision, selection=payload)

    @app.get("/api/datasets/{identifier}/explore")
    def exploration(identifier: str, feature: Optional[str] = None, other: Optional[str] = None, bins: int = Query(20, ge=2, le=100), freq: str = Query("M", min_length=1, max_length=32)):
        return explore_dataset(workspace, identifier, feature, other, bins, freq=freq)

    @app.post("/api/datasets/{identifier}/target-preview")
    def preview_targets(identifier: str, request: TargetPreviewRequest, revision: Optional[int] = Query(None, ge=1)):
        config = dict(request.dict(), kind="explore")
        fields = source_columns(config)
        metadata = workspace.dataset_version(identifier, revision)
        if fields or not isinstance(config.get("target"), dict):
            validate_columns({c["name"] for c in metadata["columns"]}, fields)
            frame = workspace.read_dataset(identifier, metadata.get("revision", 1), columns=fields)
        else:
            frame = pd.DataFrame(index=pd.RangeIndex(metadata["rows"]))
        return list(preview_counts(frame, config, detailed=True))

    @app.get("/api/datasets/{identifier}/column-profile")
    def preview_column_profile(identifier: str, column: str, revision: Optional[int] = Query(None, ge=1), method: Optional[str] = None, max_n_bins: Optional[int] = Query(None, ge=2, le=100)):
        metadata = dataset_detail(workspace, identifier, revision, include_examples=False)
        field = next((item for item in metadata["columns"] if item["name"] == column), None)
        if field is None:
            raise ValueError("请选择数据集中存在的字段")
        version = metadata.get("revision", 1)
        definition = dict(metadata.get("target_definition") or {}, kind="explore")
        fields = list(dict.fromkeys([column, *source_columns(definition)]))
        data = workspace.read_snapshot_columns(metadata, fields)
        # 先保留定义顺序，主标签只决定弹窗初始选中项。
        primary = definition.pop("primary_index", 0)
        labels = label_map(data, definition, evaluation=True)
        return {**column_profile(data, column, field["kind"], labels=labels, primary=primary, method=method, max_n_bins=max_n_bins), "revision": version}

    @app.post("/api/datasets/{identifier}/explore")
    def configured_exploration(identifier: str, request: ExploreRequest):
        return explore_dataset(workspace, identifier, **request.dict())

    @app.post("/api/datasets/{identifier}/field-summary")
    def field_summary(identifier: str, request: FieldSummaryRequest):
        return selected_field_summary(workspace, identifier, **request.dict())

    def preview_strategy(request):
        from hscredit.exceptions import HSCreditError
        from .workflows import strategy_preview

        config = request.model_dump() if hasattr(request, "model_dump") else request.dict()
        if config["kind"] != "strategy" or not config["workflow"]:
            raise ValueError("请选择策略挖掘任务")
        metadata = workspace.dataset_version(request.dataset_id, request.dataset_revision, include_examples=False)
        fields = list(dict.fromkeys([*request.features, *source_columns(config), *[config[k] for k in ("date", "group", "amount") if config[k]]]))
        validate_columns({c["name"] for c in metadata["columns"]}, fields)
        data = workspace.read_dataset(request.dataset_id, metadata.get("revision", 1), columns=fields)
        validate_job(data, config)
        for scope in ("binning", "pair_binning"):
            if scope in config["library_params"]:
                config["library_params"][scope]["n_jobs"] = 1
        try:
            return strategy_preview(data, config)
        except (HSCreditError, TypeError, KeyError) as exc:
            raise ValueError(f"策略预览失败：{exc}") from exc

    @app.post("/api/strategy-preview")
    async def strategy_field_preview(request: JobRequest, connection: Request):
        # 排队期间已经切换配置的预览无需再启动拟合。
        async with app.state.strategy_preview_slots:
            if await connection.is_disconnected():
                return Response(status_code=204)
            return await asyncio.to_thread(preview_strategy, request)

    @app.post("/api/datasets/{identifier}/explore-preview")
    def field_preview(identifier: str, request: ExplorePreviewRequest, target: Optional[str] = None, population: Literal["valid", "good", "bad"] = "valid"):
        labels = dict(request.labels.dict(), kind="explore")
        return preview_exploration(
            workspace,
            identifier,
            request.revision,
            request.features,
            request.group,
            request.bins,
            request.freq,
            labels,
            target,
            population,
            request.pivot,
            request.dict(exclude_none=True)["axis_options"],
            request.library_params,
            group_time=request.group_time,
        )

    def processing_input(identifier, request, *, preview=False):
        with workspace.lock:
            metadata = workspace.dataset_version(identifier, include_examples=False)
            revision = metadata.get("revision", 1)
            if revision != request.expected_revision:
                raise DatasetConflict("数据集已被更新，请刷新后重新预览")
            projection = None
            if preview and isinstance(request, ProcessingRequest):
                types = {c["name"]: "boolean" if "bool" in c["dtype"].lower() else "numeric" if c["kind"] == "numeric" else "date" if c["dtype"].startswith("datetime") else "string" for c in metadata["columns"]}
                _, _, _, plan = compile_rules(types, request.rules)
                projection = list(dict.fromkeys(name for step in plan for name in [*step["references"], step["target"]] if name in types)) or list(types)[:1]
            elif preview:
                projection = split_fields(request.dict(), metadata["columns"])
            return metadata, workspace.read_dataset(identifier, revision, columns=projection)

    def splitting_input(identifier, request, plan_id, plan_revision, *, preview=False):
        metadata, data = processing_input(identifier, request, preview=preview)
        if "group_path" in metadata:
            raise ValueError("请通过分组的划分入口更新所属方案")
        workspace.check_split_names(identifier, plan_id, plan_revision, [part.name.strip() for part in request.parts], request.dict())
        parts = split_frame(data, request)
        return metadata, data, parts

    @app.post("/api/datasets/{identifier}/split/preview")
    def splitting_preview(identifier: str, request: SplitRequest, plan_id: Optional[str] = None, plan_revision: Optional[int] = Query(None, ge=1)):
        meta, data, parts = splitting_input(identifier, request, plan_id, plan_revision, preview=True)
        return complete_preview(workspace, meta, parts, split_preview(data, parts, request))

    def tree_input(identifier, request, plan_id, plan_revision, groups=None):
        with workspace.lock:
            metadata = workspace.dataset_version(identifier, include_examples=False)
            if metadata.get("revision", 1) != request.expected_revision:
                raise DatasetConflict("数据集已更新，请刷新后重新预览")
            branch = "group_path" in metadata
            if branch:
                info = metadata["splitting"]
                if (plan_id, plan_revision) != (info["plan_id"], info["plan_revision"]):
                    raise DatasetConflict("划分方案已更新，请重新打开后调整")
                validate_tree(request.tree, request.expected_revision)
                members = workspace.subsets.plan_members(metadata["parent_id"], plan_id, plan_revision, workspace.list("datasets", include_examples=False), workspace.subsets.load())
                tree = replace_group_tree(metadata, request.tree, members)
                isolation = request.isolation if "isolation" in request.__fields_set__ else info["config"].get("isolation")
                request = SplitTreeRequest(expected_revision=info["source_revision"], tree=tree, isolation=isolation)
                metadata = workspace.dataset_version(info["source_dataset_id"], info["source_revision"], include_examples=False)
            names = validate_tree(request.tree, request.expected_revision)
            workspace.check_split_names(metadata["id"], plan_id, plan_revision, names, request.dict())
            projection = split_fields(request.dict(), metadata["columns"]) if groups is None else None
            data = workspace.read_dataset(metadata["id"], request.expected_revision, columns=projection)
        parts, result = execute_tree(data, request, metadata["columns"], groups)
        if groups is None:
            complete_preview(workspace, metadata, parts, result)
        return metadata, parts, result, request, branch

    @app.post("/api/datasets/{identifier}/split-tree/preview")
    def tree_preview(identifier: str, request: SplitTreeRequest, plan_id: Optional[str] = None, plan_revision: Optional[int] = Query(None, ge=1)):
        return tree_input(identifier, request, plan_id, plan_revision)[2]

    @app.post("/api/datasets/{identifier}/split-tree/apply")
    def tree_apply(identifier: str, request: SplitTreeRequest, plan_id: Optional[str] = None, plan_revision: Optional[int] = Query(None, ge=1)):
        groups = []
        metadata, parts, result, request, branch = tree_input(identifier, request, plan_id, plan_revision, groups)
        config = request.model_dump() if hasattr(request, "model_dump") else request.dict()
        result["datasets"] = workspace.add_split_datasets(parts, source=metadata, config=config, excluded_rows=result["excluded_rows"], paths={p["name"]: p["path"] for p in result["parts"]}, plan_id=plan_id, plan_revision=plan_revision, groups=groups, pinned=branch)
        return result

    @app.post("/api/datasets/{identifier}/split/apply")
    def splitting_apply(identifier: str, request: SplitRequest, plan_id: Optional[str] = None, plan_revision: Optional[int] = Query(None, ge=1)):
        metadata, data, parts = splitting_input(identifier, request, plan_id, plan_revision)
        result = split_preview(data, parts, request)
        config = request.model_dump() if hasattr(request, "model_dump") else request.dict()
        result["datasets"] = workspace.add_split_datasets(parts, source=metadata, config=config, excluded_rows=result["excluded_rows"], plan_id=plan_id, plan_revision=plan_revision)
        return result

    @app.delete("/api/datasets/{identifier}/split-plans/{plan_id}")
    def remove_plan(identifier: str, plan_id: str, plan_revision: int = Query(..., ge=1)):
        workspace.subsets.remove_plan(identifier, plan_id, plan_revision)
        return {"message": "已移除划分方案及当前子集"}

    install_python_processing(app, workspace, local_only)

    @app.post("/api/datasets/{identifier}/processing/preview")
    def processing_preview(identifier: str, request: ProcessingRequest):
        metadata, data = processing_input(identifier, request, preview=True)
        result, plan, stats = process_frame(data, request.rules)
        return preview_result(data, result, plan, stats, metadata.get("revision", 1))

    @app.post("/api/datasets/{identifier}/processing/parse")
    def processing_parse(identifier: str, request: ExpressionParseRequest):
        metadata = workspace.get("datasets", identifier)
        if metadata.get("revision", 1) != request.expected_revision:
            raise DatasetConflict("数据集已更新，请重新打开字段加工后编辑")
        fields = {c["name"]: "boolean" if "bool" in c["dtype"].lower() else "numeric" if c["kind"] == "numeric" else "date" if c["kind"] == "date" else "string" for c in metadata["columns"]}
        fields, _, _, _ = compile_rules(fields, request.prior_rules)
        return parse_expression_text(request.text, fields)

    @app.post("/api/datasets/{identifier}/processing/apply")
    def processing_apply(identifier: str, request: ProcessingRequest):
        metadata, data = processing_input(identifier, request)
        result, plan, stats = process_frame(data, request.rules, freeze=True)
        processing = {"frozen": result.attrs.pop("_hs_frozen"), "source_dataset_id": identifier, "source_revision": request.expected_revision, "rules": request.rules, "plan": plan, "statistics": stats, "description": f"字段加工：{len(request.rules)} 个步骤", "engine": "NumExprDerive", "at": now()}
        if request.save_as:
            if not request.name or not request.name.strip():
                raise ValueError("另存时请填写数据集名称")
            return workspace.add_dataset(result, request.name, processing=processing, defaults=metadata)
        return workspace.replace_dataset(identifier, result, expected_revision=request.expected_revision, processing=processing)

    @app.post("/api/datasets/{identifier}/processing/restore")
    def processing_restore(identifier: str, request: RestoreRequest):
        with workspace.lock:
            template = workspace.dataset_version(identifier, request.revision)
            data = workspace.read_dataset(identifier, request.revision)
        return workspace.replace_dataset(identifier, data, expected_revision=request.expected_revision, processing={"description": f"恢复到版本 {request.revision}", "restored_revision": request.revision, "rules": [], "at": now()}, template=template)

    from .flow_sources import install_flow_sources

    install_flow_sources(app, workspace)
    from .flow_library import execution_source, install_flow_library, summary as flow_summary

    save_flow = install_flow_library(app, workspace)

    @app.get("/api/flow/operators")
    def flow_operators():
        return operator_catalog()

    @app.post("/api/flow/label-dictionary")
    def inspect_label_dictionary(request: LabelCodeRequest):
        from .flow_target_code import parse_target_program

        program = parse_target_program(request.code)
        return {"names": program.names, "sources": program.sources, "opaque": program.opaque}

    @app.post("/api/flow/fields")
    def flow_fields_preview(request: FramePortRequest):
        return {"columns": port_columns(workspace, request)}

    @app.get("/api/flow/python-api")
    def flow_python_api():
        from .flow_python_api import completion_catalog

        return completion_catalog()

    @app.post("/api/code/format-sql")
    def format_sql_code(request: SQLFormatRequest):
        return {"code": format_sql(request)}

    @app.post("/api/code/format-python")
    def format_python_code(request: PythonFormatRequest):
        try:
            import black
        except ImportError:
            raise HTTPException(status_code=503, detail='缺少 Python 格式化组件，请安装 "hscredit[web]"') from None
        try:
            code = black.format_file_contents(request.code, fast=False, mode=black.Mode())
        except black.NothingChanged:
            code = request.code
        except black.InvalidInput as exc:
            raise ValueError(f"Python 语法有误，无法格式化：{exc}") from None
        return {"code": code}

    @app.post("/api/flow/preview")
    def preview_flow(request: FlowPreview):
        source = workspace.dataset_version(request.dataset_id, request.dataset_revision, include_examples=False)
        error = None
        frame_fields = {}
        try:
            steps = plan_graph(request.flow_graph, {c["name"] for c in source["columns"]}, (request.dataset_id, request.dataset_revision), workspace, frame_fields=frame_fields)
        except ValueError as exc:
            error = str(exc)
            frame_fields.clear()
            steps = draft_steps(request.flow_graph)
        steps = list(steps)
        names = code_variable_names(steps)
        frame_fields = {names[key.split(".")[0]] + key[len(key.split(".")[0]) :]: fields for key, fields in frame_fields.items()}
        frame_nodes = {names[step_id]: node.id for node, _, _, step_id in steps if names[step_id] in frame_fields or names[step_id] + ".out" in frame_fields}
        return {"error": error, "frame_fields": frame_fields, "frame_nodes": frame_nodes, "code": flow_code(steps, workspace.root, request.dataset_id, request.dataset_revision, error)}

    def prepare_job(config, source):
        config["dataset_revision"] = source.get("revision", 1)
        if config["kind"] == "flow":
            if not config["flow_graph"]:
                raise ValueError("请配置流程画布")
            plan_graph(FlowGraph(**config["flow_graph"]), {c["name"] for c in source["columns"]}, (config["dataset_id"], config["dataset_revision"]), workspace)
            return job_metadata({k: config[k] for k in ("kind", "dataset_id", "dataset_revision", "flow_graph")}, source)
        config.pop("flow_graph", None)
        columns = [c["name"] for c in source["columns"]]
        reject_shared_vectors(config, config.get("test_dataset") or config.get("evaluation_datasets"))
        if config["kind"] == "ruleset":
            from .serving import validated_rules

            validated_rules(config["selected_rules"])
            config["features"] = rule_fields(config["selected_rules"])
        if config.get("workflow") and config["kind"] == "model" and not config["features"]:
            excluded = set(source_columns(config))
            config["features"] = [c for c in source.get("default_features", columns) if c not in excluded]
        # 入队仅需标签值、规则试算和数值类型校验。其他字段只核对快照模式。
        fields = [c for c in source_columns(config) if c]
        group = config.get("group") if config["kind"] == "explore" and config.get("workflow") and config["features"] else None
        if config.get("group_time") is not None and not group:
            raise ValueError("请先选择探索字段和时间分组标签")
        if group:
            fields.append(group)
        sample_key = config.get("sample_key")
        if sample_key:
            fields.append(sample_key)
        if config["kind"] == "ruleset" or (config["kind"] == "strategy" and config["strategy_mode"] == "binary"):
            fields.extend(config["features"])
        if config.get("other"):
            fields.extend(c for c in (config["feature"], config["other"]) if c)
        fields = list(dict.fromkeys(fields))
        if fields:
            validate_columns(columns, fields)
        data = workspace.read_dataset(source["id"], config["dataset_revision"], columns=fields) if fields else pd.DataFrame(index=pd.RangeIndex(source["rows"]))
        validate_job(data, config, columns)
        if group:
            # 批量运行时各样本的分组数量可能不同，逐个核对后再入队。
            exploration_group_labels(data, group, config.get("group_time"), {c["name"]: c["kind"] for c in source["columns"]})
        if sample_key and data[sample_key].isna().any():
            raise ValueError("样本隔离字段不能有缺失值")
        used_keys = set(data[sample_key].astype("string")) if sample_key else set()
        if config.get("psi_dataset"):
            if config["kind"] != "explore":
                raise ValueError("PSI 对照样本仅用于字段概况")
            config["psi_dataset"], _ = bind_psi_dataset(workspace, source, config["psi_dataset"], source_columns(config))
        bound_ids = {config["dataset_id"]}
        bound_sources = [source]
        for binding in [*config["evaluation_datasets"], *([config["test_dataset"]] if config["test_dataset"] else [])]:
            if set(binding) - {"id", "revision"} or not binding.get("id"):
                raise ValueError("数据集绑定格式不正确")
            if not isinstance(binding["id"], str) or binding["id"] in bound_ids:
                raise ValueError("训练、测试与评估不能重复绑定同一数据集")
            bound_ids.add(binding["id"])
            version = workspace.dataset_version(binding["id"], binding.get("revision"), include_examples=False)
            binding["revision"] = version.get("revision", 1)
            if config["kind"] in ("model", "strategy"):
                for other in bound_sources:
                    check_disjoint(workspace, other, version)
                bound_sources.append(version)
            available = {col["name"] for col in version["columns"]}
            missing = [col for col in selected_columns(config, training=False) if col not in available]
            if missing:
                raise ValueError(f"数据集「{workspace.subsets.display_path(version)}」缺少字段：{'、'.join(missing)}")
            try:
                evaluation = workspace.read_dataset(binding["id"], binding["revision"], columns=list(dict.fromkeys([*source_columns(config), *([sample_key] if sample_key else [])])))
                if sample_key:
                    keys = evaluation[sample_key]
                    if keys.isna().any():
                        raise ValueError("样本隔离字段不能有缺失值")
                    ids = set(keys.astype("string"))
                    if ids.intersection(used_keys):
                        raise ValueError(f"样本隔离字段「{sample_key}」存在重叠，请检查样本划分")
                    used_keys.update(ids)
                labels = label_map(evaluation, config, evaluation=True)
                if config["kind"] == "model" and binding is config["test_dataset"]:
                    training_label(labels)
            except ValueError as exc:
                raise ValueError(f"数据集「{workspace.subsets.display_path(version)}」：{exc}") from exc
        if config["kind"] == "explain":
            from .serving import job_model_path

            job_model_path(workspace, config["source_job"], config["model_file"])
        return job_metadata(config, source)

    def job_metadata(config, source):
        return {"id": uuid4().hex, "kind": config["kind"], "dataset_id": source["id"], "dataset_revision": config["dataset_revision"], "dataset_name": source["name"], "status": "排队中", "progress": 0, "message": "等待执行", "created_at": now(), "config": config, "artifacts": []}

    def create_jobs(request, bindings, connection, *, batch=False, saved_flow=None):
        layout = None
        if request.kind == "flow" and request.flow_graph and any(n.op.startswith("custom_") or n.params.get("label_mode") == "python" or (n.op == "configure_search" and n.params.get("metric") == "custom") for n in request.flow_graph.nodes):
            if not connection.client or connection.client.host not in {"127.0.0.1", "::1"}:
                raise HTTPException(403, "请在平台所在的本机运行自定义 Python 算子、标签字典或选模指标")
        if request.kind == "flow" and request.flow_graph and any(n.op == "task_result" for n in request.flow_graph.nodes):
            layout = request.flow_graph
            request = task_request(layout)
            if not batch and bindings[0] != (request.dataset_id, request.dataset_revision):
                raise ValueError("画布数据源与任务绑定的快照不一致，请重新选择版本")
        with workspace.lock:
            if manager.closed:
                raise HTTPException(503, "任务执行器正在关闭，请重启服务后重试")
            pending = len(manager.index.active) + manager.reserved
            if pending + len(bindings) > MAX_ACTIVE_JOBS:
                raise HTTPException(429, f"队列当前可接收 {max(0, MAX_ACTIVE_JOBS - pending)} 个任务，本次需要 {len(bindings)} 个，请稍后提交或减少所选数据集")
            manager.reserved += len(bindings)
        try:
            jobs = prepare_submission(request, bindings, batch)
        except BaseException:
            with workspace.lock:
                manager.reserved -= len(bindings)
            raise
        with workspace.lock:
            manager.reserved -= len(bindings)
            return publish_jobs(jobs, saved_flow, layout)

    def prepare_submission(request, bindings, batch):
        # 副本、标签、权重等校验可能需要读大列。校验期间不持有全局元数据锁。
        with manager.validation_slots:
            jobs = []
            batch_id = uuid4().hex if batch else None
            for index, (identifier, revision) in enumerate(bindings):
                config = request.model_dump() if hasattr(request, "model_dump") else request.dict()
                config["dataset_id"] = identifier
                source = workspace.dataset_version(identifier, revision, include_examples=False)
                reject_shared_vectors(config, len(bindings) > 1)
                try:
                    metadata = prepare_job(config, source)
                except ValueError as exc:
                    if batch:
                        raise ValueError(f"数据集「{workspace.subsets.display_path(source)}」：{exc}") from exc
                    raise
                if batch:
                    metadata.update(batch_id=batch_id, batch_position=index)
                jobs.append(metadata)
            return jobs

    def publish_jobs(jobs, saved_flow, layout):
        with workspace.lock:
            if manager.closed:
                raise HTTPException(503, "任务执行器正在关闭，请重启服务后重试")
            # 检查校验期间没有删除依赖的快照。已固定的历史版本仍可重放。
            for job in jobs:
                cfg = job["config"]
                references = [(job["dataset_id"], job["dataset_revision"])]
                references.extend((b["id"], b.get("revision")) for b in [cfg.get("test_dataset"), cfg.get("psi_dataset"), *cfg.get("evaluation_datasets", [])] if b)
                if job["kind"] == "flow":
                    references.extend((n["params"]["dataset_id"], n["params"].get("revision", 1)) for n in cfg["flow_graph"]["nodes"] if n["params"].get("dataset_id"))
                paths = {}
                for identifier, revision in set(references):
                    item = workspace.dataset_version(identifier, revision, include_examples=False)
                    paths[f"{identifier}/{item.get('revision', 1)}"] = workspace.subsets.display_path(item)
                job["dataset_paths"] = paths
            if saved_flow is not None and workspace.get("flows", saved_flow["id"])["revision"] != saved_flow["revision"]:
                raise HTTPException(409, "画布已更新，请核对最新版本后重新运行")
            # 全部样本通过校验并写完任务清单后，再唤醒工作进程。
            directories = []
            try:
                for job in jobs:
                    directory = workspace.path("jobs", job["id"])
                    directory.mkdir()
                    directories.append(directory)
                    if manager.dev_supervisor:
                        job["dev_supervisor"] = manager.dev_supervisor
                    if job["kind"] != "flow":
                        from .task_flow import save_task_graph

                        save_task_graph(directory, job["config"], layout)
                    write_json(directory / "metadata.json", job)
                if saved_flow is not None:
                    workspace.update("flows", saved_flow["id"], job_id=jobs[0]["id"], revision=saved_flow["revision"] + 1, updated_at=now())
            except Exception:
                for directory in directories:
                    shutil.rmtree(directory)
                raise
            manager.index.publish(jobs)
            for job in jobs:
                manager.enqueue(job["id"])
            return jobs

    @app.post("/api/flows/{identifier}/run", status_code=202)
    def run_saved_flow(identifier: str, connection: Request, expected_revision: int = Query(..., ge=1)):
        with workspace.lock:
            flow = workspace.get("flows", identifier)
            if flow["revision"] != expected_revision:
                raise HTTPException(409, "画布已更新，请核对最新版本后重新运行")
            source = execution_source(flow)
            if not source:
                raise ValueError("请先编辑画布并绑定数据来源，再运行流程")
            request = JobRequest(kind="flow", dataset_id=source["id"], dataset_revision=source["revision"], flow_graph=flow["graph"])
        (job,) = create_jobs(request, [(source["id"], source["revision"])], connection, saved_flow=flow)
        return {"job": job, "flow": flow_summary(workspace.get("flows", identifier))}

    @app.post("/api/jobs/batch", status_code=202)
    def submit_batch(request: BatchJobRequest, connection: Request):
        bindings = [(item.id, item.revision) for item in request.datasets]
        if len({identifier for identifier, _ in bindings}) != len(bindings):
            raise ValueError("同一数据集不能在一批任务中重复选择")
        if request.config.dataset_id != bindings[0][0]:
            raise ValueError("配置使用的数据集必须是第一个选中的数据集")
        return {"jobs": create_jobs(request.config, bindings, connection, batch=True)}

    @app.post("/api/jobs", status_code=202)
    def submit(request: JobRequest, connection: Request):
        return create_jobs(request, [(request.dataset_id, request.dataset_revision)], connection)[0]

    from .assistant import install_assistant

    def plan_job(payload):
        request = JobRequest(**payload)
        return prepare_submission(request, [(request.dataset_id, request.dataset_revision)], False)[0]

    install_assistant(app, workspace, lambda payload, connection: submit(JobRequest(**payload), connection), save_flow, run_saved_flow, plan_job)

    @app.get("/api/jobs")
    def jobs(request: Request):
        etag, body = manager.index.snapshot(request.headers.get("if-none-match"))
        return Response(content=body, status_code=304 if body is None else 200, media_type="application/json", headers={"ETag": etag})

    @app.post("/api/jobs/{identifier}/stop", status_code=202)
    def stop_job(identifier: str):
        return manager.stop(identifier)

    @app.get("/api/jobs/{identifier}/progress")
    def job_progress(identifier: str, offset: Optional[int] = Query(None, ge=0), preview_version: str = ""):
        # 活跃任务的最新快照已由调度器发布，避免每次轮询解析完整配置。
        with workspace.lock:
            metadata = manager.index.active.get(identifier) or workspace.get("jobs", identifier)
        state = {key: metadata[key] for key in ("id", "status", "progress", "message", "flow_execution") if key in metadata}
        if offset is not None:
            state.update({key: metadata[key] for key in ("started_at", "finished_at") if key in metadata})
            state["output"] = read_output(workspace.path("jobs", identifier), metadata, offset, preview_version)
        return state

    # 结果只读，详情与分页请求复用解析结果；按源文件字节数限制缓存，大任务只供本次请求使用。
    flow_results = ReadCache(4, 8 * 1024**2)

    def flow_result(path):
        stat = path.stat()
        return flow_results.get((path, stat.st_size, stat.st_mtime_ns), lambda: read_flow_result(path), weight=lambda _: stat.st_size)

    install_job_canvas(app, workspace, save_flow, prepare_submission, flow_result)

    @app.get("/api/jobs/{identifier}")
    def job(identifier: str, view: Literal["full", "report"] = "full"):
        metadata = workspace.get("jobs", identifier)
        result = workspace.path("jobs", identifier) / "result.json"
        if view == "full" and metadata["kind"] == "third_party" and metadata["status"] == "运行中":
            try:
                metadata["summary_preview"] = json.loads(result.with_name(SUMMARY_FILE).read_text(encoding="utf-8"))
            except FileNotFoundError:
                pass
        if metadata["status"] in {"成功", "失败"} and result.exists():
            # 工作簿按页独立读取，任务详情只加载对比摘要、失败明细、画布节点和调参表。
            if view == "full" or metadata["status"] == "失败":
                metadata["result"] = json.loads(result.read_text(encoding="utf-8"))
            elif metadata["kind"] == "model":
                comparison = result.with_name("comparison.json")
                if comparison.is_file():
                    metadata["result"] = {"model_comparison": json.loads(comparison.read_text(encoding="utf-8"))}
            elif metadata["kind"] == "flow":
                data = flow_result(result)
                metadata["result"] = {
                    "node_outputs": data.get("node_outputs", {}),
                    "tables": {name: rows for name, rows in data.get("tables", {}).items() if name.endswith((" / 最佳参数", " / 搜索试验"))},
                }
            if legacy_report(metadata):
                metadata["artifacts"] = [*metadata["artifacts"], "report.xlsx"]
        return metadata

    @app.get("/api/jobs/{identifier}/node-table")
    def node_table(identifier: str, node_id: str = Query(..., min_length=1, max_length=80), table: str = Query(..., min_length=1), offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        """通过节点的表名索引读取预览，保持异构行的列顺序和空表结果。"""
        metadata = workspace.get("jobs", identifier)
        outputs, tables = canvas_results(workspace.path("jobs", identifier), metadata, flow_result, table=table)
        output = outputs.get(node_id, {})
        rows = tables.get(table)
        if table not in output.get("tables", []) or not isinstance(rows, list):
            raise HTTPException(404, "该节点没有对应的结果表")
        columns = list(dict.fromkeys(key for row in rows for key in row))
        return {"columns": columns, "rows": rows[offset : offset + limit], "total": len(rows)}

    @app.get("/api/jobs/{identifier}/charts")
    def job_charts(identifier: str):
        """展开图表后按需读取目录，避免传输特征明细、预测序列等大表。"""
        metadata = workspace.get("jobs", identifier)
        path = workspace.path("jobs", identifier) / "result.json"
        if metadata["status"] != "成功" or not path.is_file():
            return []
        return read_chart_index(path.parent)

    @app.post("/api/jobs/{identifier}/pivot")
    def job_pivot(identifier: str, request: PivotRequest):
        return pivot_table(workspace, job(identifier), request)

    @app.get("/api/jobs/{identifier}/target-view")
    def job_target_view(identifier: str, target: Optional[str] = None, population: Literal["valid", "good", "bad"] = "valid"):
        return explore_target_view(workspace, job(identifier), target, population)

    report_lock = Lock()

    def legacy_report(metadata):
        return metadata["status"] == "成功" and not any(name.endswith(".xlsx") for name in metadata["artifacts"])

    def artifact_path(identifier, filename):
        metadata = workspace.get("jobs", identifier)
        directory = workspace.path("jobs", identifier)
        path = directory / filename
        if filename == "report.xlsx" and legacy_report(metadata):
            from .job_reports import write_result_workbook

            path = directory / "history-report.xlsx"
            with report_lock:
                if not path.is_file():
                    write_result_workbook(directory, json.loads((directory / "result.json").read_text(encoding="utf-8")), path.name)
        elif metadata["status"] != "成功" or filename not in metadata["artifacts"]:
            raise HTTPException(404, "该任务没有可下载的文件")
        if not path.is_file():
            raise HTTPException(404, "任务文件不存在")
        if filename == "report.xlsx" and metadata.get("kind") in {"explore", "strategy"}:
            from .job_reports import grouped_report_path

            with report_lock:
                return grouped_report_path(path, metadata["kind"])
        return path

    def workbook_path(identifier, filename):
        if not filename.endswith(".xlsx"):
            raise HTTPException(404, "请选择 Excel 报告")
        return artifact_path(identifier, filename)

    @app.get("/api/jobs/{identifier}/workbooks/{filename}")
    def preview_workbook(identifier: str, filename: str, sheet: Optional[str] = None, page: int = Query(1, ge=1), column_page: int = Query(1, ge=1), first_col: Optional[int] = Query(None, ge=1, le=16384), column_count: int = Query(30, ge=1, le=64), include_catalog: bool = True):
        from .job_reports import workbook_page

        return workbook_page(workbook_path(identifier, filename), sheet, page, column_page, first_col=first_col, column_count=column_count, include_catalog=include_catalog)

    @app.get("/api/jobs/{identifier}/workbooks/{filename}/locate")
    def locate_field(identifier: str, filename: str, sheet: str, field: str = Query(..., min_length=1)):
        from .job_reports import locate_workbook_field

        return locate_workbook_field(workbook_path(identifier, filename), sheet, field)

    @app.get("/api/jobs/{identifier}/workbooks/{filename}/images/{index}")
    def preview_workbook_image(identifier: str, filename: str, index: int, sheet: str, thumbnail: bool = False):
        from .job_reports import image_thumbnail, workbook_image

        path = workbook_path(identifier, filename)
        if thumbnail:
            return Response(image_thumbnail(path, sheet, index), media_type="image/png")
        data, media_type = workbook_image(path, sheet, index)
        return Response(data, media_type=media_type)

    @app.get("/api/jobs/{identifier}/files/{filename}")
    def download(identifier: str, filename: str, inline: bool = False, thumbnail: bool = False):
        path = artifact_path(identifier, filename)
        if thumbnail:
            from .job_reports import image_thumbnail

            return Response(image_thumbnail(path), media_type="image/png")
        return FileResponse(path, filename=filename, content_disposition_type="inline" if inline and filename.endswith(".png") else "attachment")

    from .serving import install_serving

    calls = install_serving(app, workspace, local_only=local_only, record_bodies=local_only if record_prediction_bodies is None else record_prediction_bodies)
    if not serve_frontend:
        return app

    static = Path(__file__).resolve().parent.parent / "resources" / "platform"
    if static.exists():
        app.mount("/", StaticFiles(directory=static, html=True), name="平台页面")
    else:

        @app.get("/")
        def missing_frontend():
            raise HTTPException(503, "缺少前端资源，请在 web 中执行 npm ci && npm run build")

    return app
