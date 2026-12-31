FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements-api.txt ./
RUN pip install --no-cache-dir -r requirements-api.txt
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
# Dependencies come only from the pinned list above.
RUN pip install --no-cache-dir --no-deps . && useradd --create-home --uid 10001 app

# The model is mounted at run time: weights are released separately from the code.
ENV POTHOLE_MODEL=/models/pothole-v2.onnx
USER app
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=15s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz', timeout=2)"]
CMD ["uvicorn", "pothole.api:app", "--host", "0.0.0.0", "--port", "8000"]
