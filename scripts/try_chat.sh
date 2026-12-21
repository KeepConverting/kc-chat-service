#!/usr/bin/env bash
# Sends one test question and prints the streamed answer as it arrives.
#   ./scripts/try_chat.sh                          (local, English)
#   ./scripts/try_chat.sh http://localhost:8080 ar "هل هو مقاوم للماء؟"
URL="${1:-http://localhost:8080}"
LANG_CODE="${2:-en}"
MESSAGE="${3:-Is this waterproof?}"
python3 - "$URL" "$LANG_CODE" "$MESSAGE" <<'PY'
import json, sys, urllib.request
url, lang, message = sys.argv[1:4]
body = json.dumps({"brandDomain": "test-brand", "productId": "test-product", "sessionId": "try-chat",
                   "language": lang, "message": message}).encode()
req = urllib.request.Request(url.rstrip("/") + "/chat", data=body, headers={"Content-Type": "application/json"})
event = None
with urllib.request.urlopen(req) as resp:
    for raw in resp:
        line = raw.decode().rstrip("\n")
        if line.startswith("event: "):
            event = line[7:]
        elif line.startswith("data: "):
            data = json.loads(line[6:])
            if event is None:
                print(data["delta"], end="", flush=True)
            elif event == "error":
                print("\n[error]", data["message"])
            event = None
print()
PY
