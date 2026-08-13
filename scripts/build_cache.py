#!/usr/bin/env python3
"""Build a static ngram cache file in the exact binary format that
common_ngram_cache_load() expects (see common/ngram-cache.cpp):

for each ngram (1..4 tokens):
    write common_ngram struct = 4 x int32 (tokens, LLAMA_TOKEN_NULL = -1 for unused)
    write int32 ntokens (number of distinct following tokens)
    for each following token: write int32 token, int32 count
"""
import ast
import sys
import struct

def parse_ids(path):
    with open(path) as f:
        content = f.read()
    # file is like "[a, b, c, ...]" possibly multiple lines; parse as python list
    data = ast.literal_eval(content)
    return data

def main():
    ids_path = sys.argv[1]
    out_path = sys.argv[2]
    ids = parse_ids(ids_path)
    print(f"tokens: {len(ids)}", file=sys.stderr)

    NULL = -1
    # ngram -> {next_token: count}
    tables = [dict(), dict(), dict(), dict()]  # index ngram_len-1

    for n in range(1, 5):
        table = tables[n - 1]
        for i in range(len(ids) - n):
            key = tuple(ids[i:i + n])
            nxt = ids[i + n]
            d = table.setdefault(key, dict())
            d[nxt] = d.get(nxt, 0) + 1

    with open(out_path, "wb") as f:
        total_entries = 0
        for n in range(1, 5):
            table = tables[n - 1]
            for key, nxt_counts in table.items():
                # build common_ngram: 4 int32, pad with NULL
                gram = list(key) + [NULL] * (4 - n)
                f.write(struct.pack('<4i', *gram))
                f.write(struct.pack('<i', len(nxt_counts)))
                for tok, cnt in nxt_counts.items():
                    f.write(struct.pack('<ii', tok, cnt))
                total_entries += 1
        print(f"entries written: {total_entries}", file=sys.stderr)

if __name__ == "__main__":
    main()
