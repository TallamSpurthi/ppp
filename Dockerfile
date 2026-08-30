FROM python:3.9-slim

WORKDIR /app

COPY pyproject.toml setup.py ./
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/

RUN pip install --no-cache-dir -e ".[all]"

ENTRYPOINT ["python"]
CMD ["scripts/train.py", "--config", "configs/default.yaml"]
