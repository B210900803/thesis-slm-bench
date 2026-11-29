# Router үйлчилгээний image. Repo-ийн үндсэн хавтаснаас build хийнэ:
#   docker build -f k8s/Dockerfile -t slm-router:1.2 .
#   (хөнгөн хувилбар: docker build -f k8s/Dockerfile --build-arg BACKEND=tfidf -t slm-router:1.2 .)
FROM python:3.12-slim

ARG BACKEND=hybrid
ENV PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1 HF_HOME=/app/hf ROUTER_PATH=/app/router.joblib PORT=8080
WORKDIR /app

# CPU-ийн torch (GPU хэрэггүй) + router, API-ийн сангууд
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install fastapi uvicorn httpx scikit-learn scipy numpy joblib transformers sentencepiece

COPY 01_queries.py 02_router_data.py 03_router.py 04_power.py ./

# Router-ийг image дотор сургана: sklearn-ийн хувилбар зөрөхгүй, e5 загвар урьдчилан татагдана,
# тиймээс pod эхлэхдээ интернэт шаардахгүй.
RUN python 03_router.py train --backend ${BACKEND} --no-measure --out router.joblib

# Үйлчилгээний код ба вэб интерфэйсийг сүүлд хуулна: эдгээр өөрчлөгдвөл сургалт дахин хийгдэхгүй (хурдан build)
COPY 10_router_service.py ./
COPY ui/ ./ui/

EXPOSE 8080
CMD ["python", "10_router_service.py"]
