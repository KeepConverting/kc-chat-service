"""OpenAI embeddings, sent in batches."""

# OpenAI accepts up to 2,048 inputs per request; smaller batches keep each request quick.
BATCH_SIZE = 100


class OpenAIEmbedder:
    def __init__(self, api_key: str, model: str, dimensions: int, client=None):
        if not api_key and client is None:
            raise ValueError("OPENAI_API_KEY is not set")
        from openai import AsyncOpenAI

        self.model = model
        self.dimensions = dimensions
        self.client = client or AsyncOpenAI(api_key=api_key)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), BATCH_SIZE):
            response = await self.client.embeddings.create(
                model=self.model, input=texts[start:start + BATCH_SIZE], dimensions=self.dimensions
            )
            vectors += [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        return vectors
