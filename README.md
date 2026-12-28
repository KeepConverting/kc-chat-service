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
`pytest -q`. The Postgres test runs when `TEST_DATABASE_URL` points at a database with pgvector (CI does this).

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

### Document endpoints (called by n8n)

n8n downloads a document (a manual today) from S3, extracts the text, describes the images and sends each prepared
page here. Only this service talks to the database (agreed with Ramy): n8n never connects to Postgres. All three
endpoints need the `X-Api-Key` header, one of `INGEST_API_KEYS`; with no keys configured they answer `503`.

A document is named by `brandDomain` + `productId` + `originalContentKey` (its S3 key). Each language version of a
manual is its own document, with its own key and `language`.

**`PUT /documents/pages`**: one page per request.

```json
{
  "brandDomain": "clara",
  "productId": "8123456789",
  "originalContentKey": "manuals/clara/8123456789-en.pdf",
  "language": "en",
  "page": 1,
  "content": "Page text...\n\n[Image: exploded view of the blade assembly]"
}
```

Answer: `{"documentId": 7, "page": 1, "chunks": 2, "replaced": 2}`.

- Creates the brand, product and document rows the first time they are seen.
- Splits the page into passages of up to about 2,000 characters (about 500 tokens), neighbours sharing about 200.
- Embeds them (`EMBEDDING_PROVIDER`, `EMBEDDING_MODEL`), then **replaces that page's passages in one transaction**.
  If embedding or saving fails, the page stays as it was and n8n can re-send just that page.
- A blank page is allowed and clears that page. Sending the same page again replaces it.
- Pages that no longer exist in a new version are not removed here: n8n deletes the document first (below).

**`GET /documents?brandDomain=…&productId=…[&originalContentKey=…]`**: what is stored for a product, or one document.

```json
{"brandDomain": "clara", "productId": "8123456789", "documents": [
  {"documentId": 7, "originalContentKey": "manuals/clara/8123456789-en.pdf", "kind": "manual", "language": "en",
   "pages": 40, "lastPage": 40, "chunks": 95, "updatedAt": "2026-12-28T10:52:20Z"}
]}
```

**`DELETE /documents?brandDomain=…&productId=…&originalContentKey=…`**: removes the document and all its passages.
Answer `{"documentId": 7, "deletedChunks": 95}`, or `404` if it isn't stored. To replace a manual with a new version,
n8n deletes it, then sends the new pages.

**Tables** (`migrations/001_schema.sql`): `brands` → `products` → `documents` → `chunks`, linked by foreign keys (deleting
a document deletes its chunks). The database refuses a repeated brand domain, product per brand, document key per
product, and page + `chunk_index` per document. Chunks have a cosine HNSW index for search. The vector size must match
`EMBEDDING_DIMENSIONS`. Run the migration before the service starts: the service needs the `vector` type to exist when
it connects. With `DATABASE_URL` empty, documents are kept in memory (local runs only).

### Logs

Every log line is one JSON object with `event` (a stable id per kind of line, listed in `app/logs.py`), `level`,
`message`, `requestId`, and dimensions such as `brandDomain`, `productId`, `page` and `documentId` as their own
fields. `requestId` is the same on every line of one HTTP request and comes back as the `X-Request-Id` response
header; a caller such as n8n can send its own `X-Request-Id` to tie its logs to ours. Requests rejected for bad fields
(`request.invalid`) and wrong keys (`auth.rejected`) are logged as warnings with the brand and product when the caller
sent them, and the field names at fault, never the values. In CloudWatch
Logs Insights, for example: `filter event = "ingest.embedding.failed" and brandDomain = "clara"`. Alerts should key on
`event`, so event ids are never renamed. `LOG_LEVEL=DEBUG` shows the debug lines, which are hidden by default.

`GET /health` returns `{"status": "ok"}` for the load balancer.

## Layout

```
app/
  main.py               # the /chat and /health endpoints, streaming, per-turn log line
  schemas.py            # the request contract
  prompt.py             # builds the model messages (full template in step 8)
  documents/            # PUT/GET/DELETE /documents: generic documents (manuals today), splitting, embeddings, stores
    api.py              #   the three endpoints
    schemas.py          #   their request and response shapes
    chunking.py         #   splits pages into passages
    embeddings/         #   Embedder interface; fake.py, openai_embedder.py
    stores/             #   DocumentStore interface; in_memory.py, postgres.py
  logs.py               # structured JSON logs and the list of event ids
  sessions.py           # session store: Redis, or in-memory when REDIS_URL is empty
  settings.py           # environment variables
  providers/            # model adapters behind one interface
    base.py             #   ModelAdapter, ChatMessage, Usage
    fake.py             #   step 1: canned answer
    openai_adapter.py   #   step 2: OpenAI, streamed, with token usage
functions/
  get_context/          # step 6: manual chunk search (stub)
  get_product_data/     # step 7: kc-newadventure product data (stub)
migrations/             # SQL for the Postgres tables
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
- RDS PostgreSQL with pgvector, private, reachable only from the ECS tasks; run `migrations/001_schema.sql`;
  pass it as `DATABASE_URL`.
- An ingest API key for n8n in Secrets Manager (`INGEST_API_KEYS`), and how n8n reaches `/documents`.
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
| 5 | Manual ingest: n8n prepares each page, `PUT /documents/pages` splits, embeds and saves it | Test questions find the right pages | Endpoint built; needs RDS and the n8n workflow |
| 6 | `get_context`: vector + keyword search, filtered by brand and product | Right chunks with pages | |
| 7 | `get_product_data`: new kc-newadventure endpoint, cached | Product facts and reviews in answers | |
| 8 | Prompt template, rule-based input validation, content rules | Attack and off-topic questions refused | |
| 9 | Cost and history per question and per session in Postgres | Every question has a cost row | |
| 10 | Run the test questions end to end, hand the API to Adham | Demo to the team | |
