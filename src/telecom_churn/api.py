import logging
import os
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pandas as pd
import psycopg
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from telecom_churn.modeling import load_model
from telecom_churn.monitoring import drift_report
from telecom_churn.outcomes import record_predictions
from telecom_churn.schema import Prediction, PredictRequest, validate_features
from telecom_churn.scoring import score_customers
from telecom_churn.web_reports import reports_router
from telecom_churn.web_workflow import workflow_router

# 创建了一个用来记录日志的对象
logger = logging.getLogger("telecom_churn.api")

# 前端代码所在的具体目录位置
STATIC = Path(__file__).parent / "static"


def create_app(
    model_path: Path | None = None, api_key: str | None = None, *, data_dir: Path = Path("data")
) -> FastAPI:
    # 模型的路径，我门需要执行之前cli的部分，将模型训练好并保存
    path = model_path or Path(os.getenv("CHURN_MODEL_PATH", "artifacts"))
    # .evn中获取模型的key
    expected_key = api_key if api_key is not None else os.getenv("CHURN_API_KEY", "")
    database_url = os.getenv("CHURN_DATABASE_URL")

    @asynccontextmanager  # 将下面的函数转换为异步上下文管理器，注册为fastapi的生命周期
    async def lifespan(app: FastAPI):
        # 初始化应用程序的全局状态，用于存储模型及相关信息
        app.state.bundle = None
        # 检查模型在不在
        try:
            app.state.bundle = load_model(path)
            logger.info("model_loaded version=%s", app.state.bundle["metadata"]["model_version"])
        except FileNotFoundError, ValueError, KeyError:
            logger.exception("model_load_failed")

        # 程序进入运行阶段
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="churn-workflow") as executor:
            app.state.workflow_executor = executor
            yield

        # FastAPI关闭时，清除全局状态中的模型引用
        app.state.bundle = None

    app = FastAPI(title="Telecom Churn Prediction", version="0.1.0", lifespan=lifespan)

    def authenticate(x_api_key: str | None = Header(default=None)):
        # 使用compare_digest进行安全比较，降低时序攻击风险
        if expected_key and not secrets.compare_digest(x_api_key or "", expected_key):
            raise HTTPException(status_code=401, detail="Invalid API key")

    def get_bundle():
        # 通过python的反射功能getattr，取出存在于fastapi中的bundle
        bundle = getattr(app.state, "bundle", None)
        if bundle is None:
            raise HTTPException(status_code=503, detail="Model unavailable")
        return bundle

    @app.middleware("http")  # 注册HTTP中间件，每次HTTP请求都会经过该函数
    async def request_metrics(request: Request, call_next):
        request_id = uuid4().hex  # 随机生成一个uuid
        started = time.perf_counter()  # 记录请求开始时间（秒为单位）
        response = await call_next(
            request
        )  # 将请求传递给下游中间件或对应的路由函数，等处理完成获取响应结果
        if request.url.path in workbench_paths or request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-store"
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"  # 禁止浏览器自行猜测响应内容类型
        logger.info(
            "request_id=%s method=%s path=%s status=%s duration_ms=%.2f",
            request_id,
            request.method,  # GET/POST...
            request.url.path,  # 记录一下请求的URL
            response.status_code,  # 记录一下响应编码
            (time.perf_counter() - started) * 1000,
        )
        return response

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(bundle=Depends(get_bundle)):  # 依赖注入
        # bundle是一个变量名，Depends告诉fastapi去哪里给这个变量赋值
        return {"status": "ready", "model_version": bundle["metadata"]["model_version"]}

    @app.get("/api/v1/model", dependencies=[Depends(authenticate)])
    def model_info(bundle=Depends(get_bundle)):
        return bundle["metadata"]

    @app.post(
        "/api/v1/predict", response_model=list[Prediction], dependencies=[Depends(authenticate)]
    )
    def predict(payload: PredictRequest, bundle=Depends(get_bundle)):
        frame = pd.DataFrame([row.model_dump() for row in payload.customers])
        try:
            scores = score_customers(frame, bundle)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        if database_url:
            try:
                record_predictions(
                    database_url, scores, frame, bundle["metadata"]["thresholds"]["high"]
                )
            except psycopg.Error as exc:
                logger.error("prediction_history_write_failed error_type=%s", type(exc).__name__)
                raise HTTPException(
                    status_code=503, detail="Prediction history unavailable"
                ) from exc
        return scores.to_dict("records")

    @app.post("/api/v1/monitor", dependencies=[Depends(authenticate)])
    def monitor(payload: PredictRequest, bundle=Depends(get_bundle)):
        frame = pd.DataFrame([row.model_dump() for row in payload.customers])
        try:
            report = drift_report(validate_features(frame), bundle["reference"])
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {**report, "model_version": bundle["metadata"]["model_version"]}

    app.include_router(reports_router(authenticate, get_bundle, data_dir, database_url))
    app.include_router(workflow_router(app, authenticate, path, data_dir, bool(expected_key)))

    # include_in_schema=False不将该接口纳入OpenAPI Schema
    workbench_paths = ("/", "/overview", "/scoring", "/risk-list", "/reports", "/workflow")

    def index():
        return FileResponse(STATIC / "index.html")

    for route in workbench_paths:
        app.add_api_route(route, index, methods=["GET"], include_in_schema=False)

    # 用于FastAPI挂载静态文件目录，让浏览器可以直接访问服务器上的CSS、JS、图片等文件
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    # 到这里为止，FastAPI的app对象已经彻底准备好，直接返回即可
    return app
