# One-command entry points. `make run` is the evaluation command.
IMAGE  ?= yubi-bondengine:1.0.0
OUT    ?= $(CURDIR)/out

.PHONY: run test local local-test lint bench clean

## Build the container and run the full pipeline on the sample data (< 3 min).
run:
	docker build -t $(IMAGE) .
	mkdir -p $(OUT) && chmod 777 $(OUT)
	docker run --rm -v $(OUT):/app/out $(IMAGE)
	@echo "Report: $(OUT)/report.html"

## Run the full automated test suite inside the container.
test:
	docker build --target test -t $(IMAGE)-test .
	docker run --rm $(IMAGE)-test

## Same pipeline without Docker (needs uv: https://docs.astral.sh/uv/).
local:
	uv sync --frozen
	uv run bondengine run --out $(OUT)

local-test:
	uv sync --frozen
	uv run pytest -p no:cacheprovider --cov=bondengine --cov-report=term-missing

lint:
	uv run ruff check src tests && uv run ruff format --check src tests && uv run mypy src

bench:
	uv run bondengine bench --bonds 100000 --ticks 1000000

clean:
	rm -rf out .pytest_cache .hypothesis .mypy_cache .ruff_cache .coverage
