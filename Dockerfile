FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    ESTATE_TOUR_DB=/app/data/estate_tour.db \
    ESTATE_TOUR_SNAPSHOT=/app/data/tour_strategy_snapshot.json

WORKDIR /app

COPY pyproject.toml requirements.txt README.md ./
COPY configs ./configs
COPY sample_data ./sample_data
COPY src ./src
COPY docs ./docs
COPY tests ./tests

RUN mkdir -p /app/data

EXPOSE 8000

CMD ["python3", "-m", "estate_tour_rank.server", "--listen-host", "0.0.0.0", "--listen-port", "8000"]
