FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt ./
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
 && pip install -r requirements.txt
COPY src/ ./src/
COPY data/ ./data/
RUN python -c "from src.data import build_cache; build_cache()"
COPY artifacts/ ./artifacts/
COPY app/ ./app/
COPY docs/figures/ ./docs/figures/
COPY tests/ ./tests/
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/health',timeout=4)"
CMD ["python", "-m", "app.server", "--host", "0.0.0.0", "--port", "8000"]
