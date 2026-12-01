# 电信客户流失预测

一个完整的机器学习应用：读取客户业务表，计算历史特征，训练未来 30 天流失预测模型，再把结果做成评分文件、回访名单和 HTTP 接口。

## 要做出什么

训练时使用已经发生的历史记录和未来结果，学习哪些行为与流失有关；评分时只输入当时已知的特征，输出风险分数。客户编号用于关联记录，不用于预测。

| 部分 | 要实现的内容 |
|---|---|
| 数据处理 | 读取客户、使用、账单、投诉和终止事件五张表，检查字段与日期 |
| 特征与标签 | 汇总评分日前 30 / 90 天的记录，标记未来 30 天是否主动流失 |
| 模型训练 | 按时间划分训练、验证、测试集，在验证集选模型与阈值 |
| 结果保存 | 保存模型、评估结果、数据来源和版本，供后续评分复用 |
| 客户评分 | 复用训练时的处理步骤，输出风险分数、等级和业务信号 |
| 回访名单 | 结合客户授权、联系间隔和人数上限筛选名单 |
| 接口和页面 | 通过 FastAPI 提供预测接口，用网页查看结果 |
| 工程检查 | 使用测试、静态检查、打包和 GitHub CI 检查修改 |

风险评分帮助安排回访顺序，不直接证明客户一定会流失。名单导出也不会自动发送短信或拨打电话。

## 数据材料

原始数据位于 `data/bundled/`：200,000 名客户、约 7,959 万条使用明细，按客户分成 20 片。开发与测试先使用 `tests/data/` 中的 160 客户固定样本。各表字段、分片规则和生成文件的区别见[数据说明](docs/data-contract.md)，规模见[数据说明](data/bundled/README.md)。

数据范围、行数和文件清单见配套 `metadata.json`。

## 开发顺序

先独立安装 uv，由它安装 Python 3.14；再创建项目与依赖配置，生成环境和锁文件，依次编写这些模块：

| 模块 | 负责什么 | 放在这个位置的原因 |
|---|---|---|
| `schema.py` | 字段、类型与输入校验 | 后面的模块使用同一套数据规则 |
| `features.py` | 历史窗口聚合与标签 | 给训练和评分准备输入 |
| `metrics.py` | 评估指标 | 给模型比较提供统一计算方法 |
| `monitoring.py` | 参考分布与漂移检查 | 训练时就要保存参考信息 |
| `modeling.py` | 时间切分、训练与保存 | 前面的数据与评估函数已可用 |
| `scoring.py` | 评分、风险信号与名单筛选 | 使用已训练模型，并接入联系资格 |
| `cli.py` | 终端命令 | 把已经验证的函数串起来 |
| `api.py`、`static/` | HTTP 接口与网页 | 复用评分函数，再增加交互入口 |

每写完一部分就添加测试。到命令行模块完成后，才在项目配置中注册 `churn`；全部本地检查通过后，再创建 Makefile、GitHub 工作流和容器配置。

## 运行

```bash
uv sync --frozen
uv run --frozen churn --help
make lint
make test
make build
```

完成 `demo` 命令后，可以用它串联全量特征、训练、评分、监控和名单输出：

```bash
uv run --frozen churn demo
uv run --frozen churn serve
```

`demo` 会生成或覆盖同名的派生文件，并新增模型版本。网页地址为 `http://127.0.0.1:8000`，接口文档为 `/docs`。如果只想练习一个阶段，按教程分别执行，不必每次重跑全流程。

本地启动服务后，可以在网页完成日常操作：

- 在「评分与漂移」载入内置示例或导入客户特征 JSON。评分结果可导出 CSV，漂移报告可导出 JSON。
- 在「特征与训练」构建训练特征或使用已有的 `data/features.csv`。网页构建的特征与来源记录保存在 `data/web-features.zip`，训练优先使用该文件。
- 训练完成后，服务会启用新模型并更新页面指标。全量构建和训练可能耗时，运行期间可继续使用已加载的模型评分，刷新页面后也可查看任务状态。

特征构建和训练使用本地开发模式。生产 Compose 服务使用只读模型挂载，网页仍支持评分和漂移检查。




typer工具+uv的pyproject.toml文件+cli.py

uv run --frozen churn train
和之前学习的下面的命令不一样
uv run python cli.py --name Alice

原因在pyproject.toml文件的里面有一段内容
[project.scripts]  # 配置安装后可执行的命令行入口
churn = "telecom_churn.cli:app"  # 将 churn 命令映射到 cli.py 中的 app 对象


Makefile


mac 需要单独执行下面的命令保证找到c++依赖的lib
export DYLD_LIBRARY_PATH="$PWD/.venv/lib/python3.14/site-packages/sklearn/.dylibs${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"


为了让项目可以顺利运行，我门需要依次执行
make install
	这个步骤结束后，.venv中应该使用uv安装了项目全部的依赖

make features
	在data文件夹下生成features.csv和features.metadata.json文件
	这里放的是训练模型的时候所需要的特征

make train
	在artifacts/”版本“下生成模型，主要是model.joblib文件

make serve
	可以检验8000端口项目运行了


到目前为止，项目已经可以在本地正常运行了。


docker compose build   # 根据 Dockerfile 构建镜像
docker save

然后将生成的tar拷贝到另一个只有linux和docker的服务器上，
scp 远程拷贝
docker load xxx
docker compose up -d   # 根据 compose.yaml 创建并启动容器
docker compose down

scp model.joblib 及其metadata
但是训练好的模型也要拷贝到服务器上，数据不用
