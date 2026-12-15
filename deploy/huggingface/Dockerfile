# Squirrel Scanner online (Hugging Face Space, Docker). Built by deploy/make_space.py.
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 && rm -rf /var/lib/apt/lists/*
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
COPY requirements-app.txt .
RUN pip install --no-cache-dir -r requirements-app.txt
COPY --chown=user . .
USER user
ENV SQUIRREL_WEB=1 SQUIRREL_DATA=/tmp/squirrel_scanner SQUIRREL_MAX_UPLOAD_MB=500 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["python", "-m", "app.server", "--web", "--host", "0.0.0.0", "--port", "7860"]
