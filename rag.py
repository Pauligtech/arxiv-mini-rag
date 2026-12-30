"""Ask questions about recent arXiv abstracts, with citations. Standard library only."""
import argparse
import json
import math
import os
import re
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from collections import Counter

ATOM = {"a": "http://www.w3.org/2005/Atom"}
STOP = set("a an and are as at be by can do for from how in is it of on or that the this to we what which with".split())


def tokenize(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOP]


def parse_feed(xml):
    """Turn an arXiv Atom feed into a list of papers."""
    papers = []
    for entry in ET.fromstring(xml).findall("a:entry", ATOM):
        def field(name):
            return " ".join(entry.findtext(f"a:{name}", "", ATOM).split())
        papers.append({"title": field("title"), "abstract": field("summary"), "url": field("id")})
    return papers


def fetch(topic, limit, attempts=3):
    """Download recent papers from arXiv, retrying if it is slow."""
    query = urllib.parse.urlencode({"search_query": f'all:"{topic}"', "max_results": limit,
                                    "sortBy": "submittedDate", "sortOrder": "descending"})
    request = urllib.request.Request(f"https://export.arxiv.org/api/query?{query}",
                                     headers={"User-Agent": "arxiv-mini-rag/0.1"})
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(request, timeout=90) as r:
                return parse_feed(r.read())
        except OSError as error:
            if attempt == attempts:
                raise
            print(f"arXiv request failed ({error}), retrying...", file=sys.stderr)
            time.sleep(5 * attempt)


def search(question, papers, k=3, k1=1.5, b=0.75):
    """Rank papers with BM25. Papers sharing no terms with the question are dropped."""
    if not papers:
        return []
    docs = [Counter(tokenize(p["title"] + " " + p["abstract"])) for p in papers]
    average = sum(sum(d.values()) for d in docs) / len(docs) or 1
    scores = [0.0] * len(docs)
    for term in set(tokenize(question)):
        df = sum(term in d for d in docs)
        idf = math.log(1 + (len(docs) - df + 0.5) / (df + 0.5))
        for i, d in enumerate(docs):
            tf = d[term]
            if tf:
                scores[i] += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * sum(d.values()) / average))
    ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
    return [papers[i] for i in ranked[:k] if scores[i] > 0]


def build_prompt(question, hits):
    sources = "\n\n".join(f"[{n}] {p['title']}\n{p['abstract']}" for n, p in enumerate(hits, 1))
    return ("Answer using only the sources below and cite them like [1]. "
            "If they do not contain the answer, say so.\n\n"
            f"{sources}\n\nQuestion: {question}\nAnswer:")


def generate(prompt, model):
    host = os.getenv("OLLAMA_URL", "http://localhost:11434")
    body = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode()
    request = urllib.request.Request(f"{host}/api/generate", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=300) as r:
        return json.load(r)["response"].strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("question")
    parser.add_argument("--topic", required=True, help='e.g. "brain-computer interface"')
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--model", default="llama3.2:3b")
    parser.add_argument("--search-only", action="store_true", help="skip the LLM")
    args = parser.parse_args()

    try:
        papers = fetch(args.topic, args.limit)
    except OSError as error:
        sys.exit(f"Could not reach arXiv: {error}")

    hits = search(args.question, papers)
    if not hits:
        sys.exit("No matching papers. Try a broader topic or different wording.")

    if not args.search_only:
        try:
            print(generate(build_prompt(args.question, hits), args.model) + "\n")
        except OSError as error:
            sys.exit(f"Could not reach Ollama: {error}")

    for n, p in enumerate(hits, 1):
        print(f"[{n}] {p['title']}\n    {p['url']}")


if __name__ == "__main__":
    main()