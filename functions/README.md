# functions

The two inputs gathered before every model call. They run inside the chat service, not as separate cloud
functions; the folder layout follows the images-functions repo so each can be tested on its own.

| Input | What it does | POC step |
|---|---|---|
| `get_context/` | Searches the manual chunks in Postgres + pgvector, filtered by brand and product | 6 |
| `get_product_data/` | Calls the new kc-newadventure endpoint by brand domain and external product id (with reviews), cached a few minutes | 7 |
