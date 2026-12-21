# kc-chat-service

The backend chat service for the PDP AI chat assistant: one shopper question in, one streamed answer out. It is a
chat service, not an agent. Scope and order follow the M1 POC plan agreed with Ramy on 21 Dec 2026 (one brand,
2 to 3 products, OpenAI only).

Status: **POC steps 1 to 3.** It streams a fake answer, or a real OpenAI answer when `MODEL_PROVIDER=openai`, and
remembers the conversation per `sessionId` so follow-up questions work. Manuals, product data, rules and cost logging come next (see [Roadmap](#roadmap)).

## Run it locally

```bash
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env                                    # MODEL_PROVIDER=fake needs no key
uvicorn app.main:app --port 8080 --reload
```

In a second terminal:

```bash
./scripts/try_chat.sh                                   # English, fake answer, words arrive one by one
./scripts/try_chat.sh http://localhost:8080 ar "هل هو مقاوم للماء؟"
```

For a real answer, set `MODEL_PROVIDER=openai` and `OPENAI_API_KEY` in `.env` and restart. Run the tests with
`pytest -q`.

## Sessions

The service keeps the last 10 turns of each conversation, keyed by `sessionId`, and forgets it 30 minutes after the
last message. Each turn sends that history to the model with the new question. A session belongs to one product: the
same `sessionId` on another product starts a new conversation. Only complete answers are saved.

With `REDIS_URL` empty (local runs) sessions live in memory: lost on restart and not shared between tasks. On AWS,
`REDIS_URL` points at ElastiCache, which Ramy's setup session covers.

## The API

`POST /chat`

```json
{
  "brandDomain": "clara.example",
  "productId": "8123456789",
  "sessionId": "random-id-from-the-browser",
  "language": "ar",
  "message": "Is this waterproof?"
}
```

| Field | Meaning |
|---|---|
| `brandDomain` | First part of the store's URL, unique per brand (used instead of a brand id) |
| `productId` | External e-commerce product id (Shopify or Salla), the only id the widget sees |
| `sessionId` | Created by the front-end and kept in `sessionStorage`; any value is accepted |
| `language` | `en` or `ar` |
| `message` | The shopper's question, up to 2,000 characters |

The answer streams back as Server-Sent Events (`text/event-stream`):

```
data: {"delta": "It is "}
data: {"delta": "waterproof."}
event: done
data: {}
```

If the model fails mid-answer, the stream ends with `event: error` and a polite message instead of `done`.
A missing or invalid field returns `422` before anything streams.

`GET /health` returns `{"status": "ok"}` for the load balancer.

## Layout

```
app/
  main.py               # the /chat and /health endpoints, streaming, per-turn log line
  schemas.py            # the request contract
  prompt.py             # builds the model messages (full template in step 8)
  sessions.py           # session store: Redis, or in-memory when REDIS_URL is empty
  settings.py           # environment variables
  providers/            # model adapters behind one interface
    base.py             #   ModelAdapter, ChatMessage, Usage
    fake.py             #   step 1: canned answer
    openai_adapter.py   #   step 2: OpenAI, streamed, with token usage
functions/
  get_context/          # step 6: manual chunk search (stub)
  get_product_data/     # step 7: kc-newadventure product data (stub)
scripts/try_chat.sh     # send a test question, print the stream
Dockerfile              # image for ECS Fargate
```

Adding a model provider means one new file in `app/providers/` with a `stream()` method, plus one line in
`get_adapter()`.

## Deploying (not set up yet)

Target: ECS Fargate in eu-west-1, behind the shared AWS load balancer, managed with Terraform like the other KC
services. Ramy's setup session covers the details. Points to settle there:

- An ECR repository, an ECS service and task definition, and a target group and listener rule on the shared load
  balancer, health check on `/health`.
- ElastiCache (Redis) for sessions, reachable from the ECS tasks, passed as `REDIS_URL`.
- The OpenAI key in Secrets Manager, passed to the task as `OPENAI_API_KEY`.
- The load balancer's idle timeout (60 seconds today). A streamed answer keeps sending data so it stays open, but a
  long silent gap would cut it.
- CORS: `CORS_ORIGINS` set to the dev PDP's origin if the browser calls the service directly.
- A GitHub Actions deploy workflow, like images-functions' `deploy-aws-dev.yml`.

## Roadmap

| # | Step | Done when | Status |
|---|---|---|---|
| 1 | Service skeleton streaming a fake answer | Words arrive one by one | Done locally |
| 2 | OpenAI adapter with streaming, behind a generic interface | A real answer streams end to end | Done, needs a key to try |
| 3 | Session store in ElastiCache (Redis), by `sessionId`, 30-minute expiry | A follow-up sees earlier turns | Done; in-memory locally, Redis needs `REDIS_URL` |
| 4 | RDS PostgreSQL + pgvector via Terraform: chunks and cost log tables | Tables exist in dev | |
| 5 | Init script: manual PDFs from S3 → chunks → multilingual embeddings | Test questions find the right pages | |
| 6 | `get_context`: vector + keyword search, filtered by brand and product | Right chunks with pages | |
| 7 | `get_product_data`: new kc-newadventure endpoint, cached | Product facts and reviews in answers | |
| 8 | Prompt template, rule-based input validation, content rules | Attack and off-topic questions refused | |
| 9 | Cost and history per question and per session in Postgres | Every question has a cost row | |
| 10 | Run the test questions end to end, hand the API to Adham | Demo to the team | |
