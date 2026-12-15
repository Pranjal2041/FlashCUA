import json, sys
from transformers import AutoTokenizer
D = "/scratch/pranjala/gym-ril-rl-20261017/sft-thinking-ril-27b-20261118"
tok = AutoTokenizer.from_pretrained(D + "/processor")
row = json.load(open(sys.argv[1]))
print("chunks:", [(c["type"], len(c.get("tokens", [])) if c["type"] == "text" else {k: (v if not isinstance(v, (list, dict)) else type(v).__name__ + str(len(v))) for k, v in c.items() if k != "type"}) for c in row["prompt"]][:14])
for i, c in enumerate(row["prompt"]):
    if c["type"] == "text":
        t = tok.decode(c["tokens"])
        if i == 0:
            print(f"--- chunk {i} text ({len(c['tokens'])} tok), head:\n{t[:1500]}\n   ...TAIL:\n{t[-700:]}")
        else:
            print(f"--- chunk {i} text ({len(c['tokens'])} tok):\n{t[:900]}{' ...[cut]... ' + t[-300:] if len(t) > 1200 else ''}")
    else:
        print(f"--- chunk {i}: {json.dumps(c)[:300]}")
print("=== TARGET tokens", len(row["tokens"]), "\n" + tok.decode(row["tokens"])[:300], "\n ...TAIL:", repr(tok.decode(row["tokens"])[-260:]))
print("first 6 target ids", row["tokens"][:6], [tok.decode([i]) for i in row["tokens"][:6]], "last 4", [tok.decode([i]) for i in row["tokens"][-4:]])
