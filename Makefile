.PHONY: help up down install env index rebuild ask chat ui test lint eval clean

help:
	@echo "make up       启动 Milvus (docker compose)"
	@echo "make down     停止 Milvus"
	@echo "make install  安装依赖"
	@echo "make env      从 .env.example 创建 .env"
	@echo "make index    增量同步索引"
	@echo "make rebuild  全量重建索引"
	@echo "make chat     交互式问答"
	@echo "make ui       启动 Streamlit 界面"
	@echo "make eval     运行检索评测"
	@echo "make test     运行单元测试"
	@echo "make lint     运行 ruff 检查"

up:
	docker compose up -d

down:
	docker compose down

install:
	pip install -e ".[dev,ui]"

env:
	cp .env.example .env

index:
	python scripts/build_index.py

rebuild:
	python scripts/build_index.py --rebuild

chat:
	python -m rag_qa.cli chat

ui:
	streamlit run app/streamlit_app.py

eval:
	python scripts/evaluate.py

test:
	pytest -q

lint:
	ruff check src tests scripts app

clean:
	rm -rf data_manifest.json .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -exec rm -rf {} +
