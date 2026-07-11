.PHONY: install lint test run docker-build docker-run

install:
	pip install -e ".[dev]"

lint:
	ruff check .

test:
	pytest --cov=ragserve --cov-report=term-missing

run:
	uvicorn ragserve.api:create_app --factory --reload

docker-build:
	docker build -t ragserve .

docker-run:
	docker run --rm -p 8000:8000 ragserve
