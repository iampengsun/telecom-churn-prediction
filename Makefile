# 如果未定义，则将 uv 缓存目录设为当前目录下的 .uv-cache
UV_CACHE_DIR ?= $(CURDIR)/.uv-cache
export UV_CACHE_DIR  # 将缓存目录变量传递给子进程

CHURN := uv run --frozen churn
ifeq ($(shell uname -s),Darwin)
LIBOMP := $(firstword $(wildcard .venv/lib/python*/site-packages/sklearn/.dylibs/libomp.dylib))
ifneq ($(LIBOMP),)
# 在配方中设置路径，供 macOS 上启动的 Python 加载 OpenMP。
CHURN := DYLD_LIBRARY_PATH="$(abspath $(dir $(LIBOMP)))$${DYLD_LIBRARY_PATH:+:$$DYLD_LIBRARY_PATH}" $(CHURN)
endif
endif

# 默认执行 help 目标
.DEFAULT_GOAL := help
.PHONY: help install features demo train serve test lint format build  # 声明这些目标不是实际文件名

help:  # 显示所有可用命令
	@echo "Targets: install features train demo serve test lint format build"  # @ 表示执行时不显示命令本身

features:  # 构建机器学习特征数据
	$(CHURN) build-features --data-end 2026-02-01  # 以指定截止日期生成特征，使用锁定依赖

format:  # 自动格式化 Python 代码
	uv run --frozen ruff format src tests  # 格式化 src 和 tests 目录

install:  # 安装项目依赖
	uv sync --frozen  # 按 uv.lock 同步依赖，不允许修改锁文件

demo:  # 运行项目演示
	$(CHURN) demo  # 执行 churn 命令行工具的 demo 子命令

train:  # 训练机器学习模型
	$(CHURN) train  # 执行模型训练命令

serve:  # 启动模型服务
	$(CHURN) serve  # 启动项目定义的服务

test:  # 执行自动化测试
	uv run --frozen pytest --cov=telecom_churn --cov-report=term-missing  # 运行测试并显示未覆盖的代码行

lint:  # 检查代码质量与格式
	uv run --frozen ruff check src tests  # 检查代码错误、导入顺序等问题
	uv run --frozen ruff format --check src tests  # 检查格式是否符合规范，不修改文件

build:  # 构建项目发布包
	uv build  # 生成 Wheel 和源码分发包
