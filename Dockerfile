FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860

WORKDIR /app

# Create non-root user (UID 1000 matches Hugging Face Spaces Docker runtime)
RUN useradd -m -u 1000 user

COPY --chown=user:user requirements-backend.txt /app/requirements-backend.txt
RUN pip install --upgrade pip && pip install -r /app/requirements-backend.txt

COPY --chown=user:user api/ /app/api/
COPY --chown=user:user Training/ /app/Training/
COPY --chown=user:user Mojo/ /app/Mojo/
COPY --chown=user:user MAX/ /app/MAX/
COPY --chown=user:user Models/ /app/Models/
COPY --chown=user:user dataset/features/ /app/dataset/features/
COPY --chown=user:user dataset/cloud_visuals/ /app/dataset/cloud_visuals/
COPY --chown=user:user dataset/inspected/ /app/dataset/inspected/
COPY --chown=user:user results/metrics/ /app/results/metrics/

RUN mkdir -p /app/results/experiments /app/results/logs && chown -R user:user /app/results /app/dataset

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn backend.app:app --host 0.0.0.0 --port ${PORT:-7860}"]
