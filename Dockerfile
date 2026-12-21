# The chat service image, for ECS Fargate behind the shared AWS load balancer (eu-west-1).
#   docker buildx build --platform linux/arm64 -t kc-chat-service .
FROM public.ecr.aws/docker/library/python:3.12-slim

WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/
COPY functions/ functions/

ENV PORT=8080 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
EXPOSE 8080
# One process per task; Fargate scales by adding tasks. Async, so one worker handles many open streams.
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT} --proxy-headers"]
