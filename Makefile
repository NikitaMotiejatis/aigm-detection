GIT_COMMIT := $(shell git rev-parse HEAD)
GIT_DIRTY := $(shell test -n "$$(git status --porcelain)" && echo true || echo false)
IMAGE_TAG := $(shell git rev-parse --short=12 HEAD)$(if $(filter true,$(GIT_DIRTY)),-dirty)
IMAGE := aigm:$(IMAGE_TAG)

.PHONY: lint test image submit report mlflow-up mlflow-down mlflow-mirror mlflow-mirror-down

lint:
	uv run ruff check .

test:
	uv run pytest -q

image:
	docker build --build-arg GIT_COMMIT=$(GIT_COMMIT) --build-arg GIT_DIRTY=$(GIT_DIRTY) \
		--build-arg IMAGE_TAG=$(IMAGE_TAG) -t $(IMAGE) .
	@# reached only after a successful build; an image still used by a container is kept
	@docker images aigm --format '{{.Repository}}:{{.Tag}}' | grep -vxF '$(IMAGE)' \
		| xargs -r docker rmi 2>/dev/null || true

submit:
	uv run python scripts/submit.py $(EXP) --image $(IMAGE) $(ARGS)

report:
	uv run aigm report --tables

mlflow-up:
	mkdir -p mlflow-data
	docker compose up -d mlflow

mlflow-down:
	docker compose down

mlflow-mirror:
	docker compose --profile mirror up -d mlflow-mirror

mlflow-mirror-down:
	docker compose --profile mirror rm -sf mlflow-mirror
