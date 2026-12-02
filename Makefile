include .env

.PHONY: run-api-class run-api-yolo \
        docker-build-local-class docker-build-local-yolo \
        docker-run-class docker-run-yolo \
        docker-build-cloud-class docker-build-cloud-yolo \
        docker-push-class docker-push-yolo \
        docker-deploy-class docker-deploy-yolo

# Both images live in the same Artifact Registry repository, next to each other
GCP_REPO_URL    = $(GCP_REGION)-docker.pkg.dev/$(GCP_PROJECT_ID)/$(GCP_REPOSITORY)
GCP_IMAGE_CLASS = $(GCP_REPO_URL)/$(DOCKER_IMAGE_NAME_CLASS):$(DOCKER_IMAGE_TAG)
GCP_IMAGE_YOLO  = $(GCP_REPO_URL)/$(DOCKER_IMAGE_NAME_YOLO):$(DOCKER_IMAGE_TAG)

# ---------- Local API (no Docker) ----------
run-api-class:
	uv run uvicorn api_class.fast:app --reload --port 8080

run-api-yolo:
	uv run uvicorn api_yolo.fast:app --reload --port 8081

# ---------- Local Docker ----------
docker-build-local-class:
	docker build -f Dockerfile.classifier -t $(DOCKER_IMAGE_NAME_CLASS):dev .

docker-build-local-yolo:
	docker build -f Dockerfile.yolo -t $(DOCKER_IMAGE_NAME_YOLO):dev .

docker-run-class:
	docker run -it --rm -p 8080:8080 $(DOCKER_IMAGE_NAME_CLASS):dev

docker-run-yolo:
	docker run -it --rm -p 8081:8080 $(DOCKER_IMAGE_NAME_YOLO):dev

# ---------- Cloud (Artifact Registry + Cloud Run) ----------
docker-build-cloud-class:
	docker buildx build --platform linux/amd64 -f Dockerfile.classifier -t $(GCP_IMAGE_CLASS) --load .

docker-build-cloud-yolo:
	docker buildx build --platform linux/amd64 -f Dockerfile.yolo -t $(GCP_IMAGE_YOLO) --load .

docker-push-class:
	docker push $(GCP_IMAGE_CLASS)

docker-push-yolo:
	docker push $(GCP_IMAGE_YOLO)

# TensorFlow + model need more than Cloud Run's default 512 MiB
docker-deploy-class:
	gcloud run deploy $(GCP_SERVICE_CLASS) \
	    --image $(GCP_IMAGE_CLASS) \
	    --region $(GCP_REGION) \
	    --project $(GCP_PROJECT_ID) \
	    --port 8080 \
	    --memory 2Gi \
	    --allow-unauthenticated

# PyTorch + YOLO also need more than the default
docker-deploy-yolo:
	gcloud run deploy $(GCP_SERVICE_YOLO) \
	    --image $(GCP_IMAGE_YOLO) \
	    --region $(GCP_REGION) \
	    --project $(GCP_PROJECT_ID) \
	    --port 8080 \
	    --memory 2Gi \
	    --allow-unauthenticated


docker-update-class:
	make docker-build-cloud-class
	make docker-push-class
	make docker-deploy-class

docker-update-yolo:
	make docker-build-cloud-yolo
	make docker-push-yolo
	make docker-deploy-yolo
