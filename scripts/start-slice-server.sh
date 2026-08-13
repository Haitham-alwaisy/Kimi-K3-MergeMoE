#!/bin/bash
# Start the llama-server for the 8-layer serving slice.
# Replace the placeholders below with your local paths.
exec <LLAMA_SERVER_BIN> \
  -m <SLICE_PATH> \
  --host 127.0.0.1 --port 8080 -np 1 \
  -t 6 -tb 8 -td 2 -c 8192 -b 2048 -ub 1024 \
  --jinja \
  --lora-init-without-apply \
  --sleep-idle-seconds 300 \
  >> <SERVER_LOG> 2>&1
