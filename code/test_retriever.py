from retriever import get_retriever

r = get_retriever()

passages = r.retrieve("how to cancel subscription", domain="hackerrank", top_k=3)
for p in passages:
    print(f"Score={p['score']:.3f} | {p['title']} [{p['domain']}]")

print()
passages2 = r.retrieve("visa card stolen", domain="visa", top_k=3)
for p in passages2:
    print(f"Score={p['score']:.3f} | {p['title']} [{p['domain']}]")

print()
passages3 = r.retrieve("claude not responding all requests failing", domain="claude", top_k=3)
for p in passages3:
    print(f"Score={p['score']:.3f} | {p['title']} [{p['domain']}]")
