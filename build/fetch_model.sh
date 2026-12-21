#!/bin/bash
# Fetch the publisher's files at the pinned revision into $1 (default ./model) and check every sha256.
# Set SKIP_GGUF=1 to leave the 6.9 GB weights out (enough for the unit tests of service/).
set -euo pipefail
DEST="${1:-model}"
REV=fae554a1c08d675c1a4cfda91f3106bef101b604
BASE="https://huggingface.co/t-tech/T-Decision-1-9B-GGUF/resolve/$REV"
FILES="
012114fc738decb68edfb3ec072d3a7691c74ec41108c75e5306982dfa65328e src/tdecision_adapter.py
5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42 tokenizer/tokenizer.json
7419191ca6eab0052bac819d0b113dc500eb84d1be1ea6437651577ce75f94cc tokenizer/new256-profile.json
a4aee8afcf2e0711942cf848899be66016f8d14a889ff9ede07bca099c28f715 tokenizer/chat_template.jinja
9dd7c9703ccd8192a582e41e9282bc25b8f26570b559fd87a18024777162f159 tokenizer/config.json
3a159dfec9978a186a72ba085e0ad6a050f3968d8b364218d7bd13f5c89381f2 tokenizer/preprocessor_config.json
c5a9103c1eacb9dd3452601ffc3e29734c38aa9e4035b2246844d127c0ddfde8 tokenizer/processor_config.json
316230d6a809701f4db5ea8f8fc862bc3a6f3229c937c174e674ff3ca0a64ac8 tokenizer/tokenizer_config.json
"
if [ -z "${SKIP_GGUF:-}" ]; then
  FILES="$FILES
f08ee0f121ad7eb4ca7bdd611e7dc0b87c9313571a4bf3b4373c0b4397aa7e5e T-Decision-1-9B-Q4_K_M.gguf
"
fi
echo "$FILES" | while read -r sum path; do
  [ -n "$path" ] || continue
  mkdir -p "$DEST/$(dirname "$path")"
  sha() { sha256sum "$1" 2>/dev/null | cut -d' ' -f1 || shasum -a 256 "$1" | cut -d' ' -f1; }
  # a file that is there but does not match was left half downloaded: it is fetched again, once
  if [ ! -f "$DEST/$path" ] || [ "$(sha "$DEST/$path")" != "$sum" ]; then
    rm -f "$DEST/$path.part"
    curl -fsSL --retry 3 -o "$DEST/$path.part" "$BASE/$path"
    mv "$DEST/$path.part" "$DEST/$path"
  fi
  got=$(sha "$DEST/$path")
  [ "$got" = "$sum" ] || { echo "CHECKSUM MISMATCH: $path (got $got, expected $sum)" >&2; exit 1; }
  echo "ok  $path"
done
