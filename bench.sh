#!/usr/bin/env bash
# Usage: ./bench.sh FILE [FILE...]
# Compresses each file, decompresses it, checks the round trip, and prints
# size, bits per byte and time. Run on the 1MB and 10MB slices for quick
# experiments, and on enwik8 for a real score.
set -euo pipefail
make -s tinycm
for f in "$@"; do
  start=$(date +%s.%N)
  ./tinycm c "$f" /tmp/bench.tcm > /dev/null
  mid=$(date +%s.%N)
  ./tinycm d /tmp/bench.tcm /tmp/bench.out > /dev/null
  end=$(date +%s.%N)
  cmp -s "$f" /tmp/bench.out || { echo "ROUND TRIP FAILED: $f"; exit 1; }
  in=$(wc -c < "$f"); out=$(wc -c < /tmp/bench.tcm)
  awk -v f="$f" -v i="$in" -v o="$out" -v c="$(echo "$mid - $start" | bc)" -v d="$(echo "$end - $mid" | bc)" \
    'BEGIN { printf "%-12s %12d -> %11d  %.4f bpb  comp %.1fs  decomp %.1fs\n", f, i, o, 8*o/i, c, d }'
done
