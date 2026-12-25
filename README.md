# tinycm

A small, readable context-mixing compressor for English Wikipedia text,
built as a starting point for the Hutter Prize (enwik9).

The idea: compression is prediction. The program guesses the next bit, and an
arithmetic coder charges -log2(p) bits for what actually comes. Better guesses
mean a smaller file. No weights are shipped. The decompressor makes the same
guesses and learns from the same bits in the same order, so it rebuilds the
same model as it goes. All model math is integer, so both sides agree exactly.

## Build and run

```
make
./tinycm c input output.tcm      # compress
./tinycm d output.tcm restored   # decompress
./tinycm peek input 300          # cost in bits of each of the last 300 bytes
./bench.sh data/enwik6 data/enwik7
```

## Test data

enwik8 is the first 100,000,000 bytes of the March 2006 English Wikipedia
dump (SHA-1 `57b8363b814821dc9d47aa4d41f58733519076b2`). enwik9 is the first
10^9 bytes. Both are on Matt Mahoney's Large Text Compression Benchmark page.
For quick experiments, slice it:

```
head -c 1000000  data/enwik8 > data/enwik6
head -c 10000000 data/enwik8 > data/enwik7
```

## How it works

1. **Context models** (16): orders 0 to 6 and 8, word unigram/bigram/trigram,
   a sparse context (the two bytes before the last), the byte above in the
   previous line, two indirect contexts (what followed this byte or these two
   bytes last time), and a markup context (last `[ { < | =` plus the word).
   Each is a hashed table of 64-byte buckets. One bucket holds the slots for
   3 bits of a byte (a 7-node bit tree), so a context costs 3 memory lookups
   per byte instead of 8. Buckets are two-way: a new context replaces the
   less-used of a pair. A slot holds a slow and a fast bit probability plus a
   count, and gives the mixer three inputs.
2. **Match model**: finds the longest earlier repeat and bets on the bit that
   followed it, more confidently the longer the match.
3. **Mixer, layer 1**: four one-layer networks over the logits, with weights
   chosen by (a) the partial byte, (b) the match length, (c) the previous byte
   plus bit position, (d) character classes of the last two bytes plus bit
   position. Trained online by gradient descent on coding cost.
4. **Mixer, layer 2**: blends the four, with weights chosen by the partial byte
   and the match model's prediction.
5. **APM/SSE**: final correction curves, by partial byte and by last two bytes.
6. **Arithmetic coder**: 32-bit, carryless.

## Results

Sizes in bytes. Speed is single-core compression on the test machine.

| Version | enwik6 (1MB) | enwik7 (10MB) | enwik8 (100MB) | Speed |
|---|---|---|---|---|
| v1: one mixer, 8 contexts | 238,094 | 2,233,774 | | ~3 s/MB |
| v2: 2-layer mixer + APM | 233,106 | 2,169,391 | | ~5 s/MB |
| v3: + sparse and column contexts | 230,871 | 2,147,704 | 20,450,846 | ~5 s/MB |
| v4: + two-rate slots, order 0 and 8 | 226,789 | 2,097,128 | | ~6 s/MB |
| v5: + 4th mixer, indirect, markup, count cap 255 | 224,223 | 2,071,756 | 19,667,374 | ~8 s/MB |
| v6: + word trigram, match-aware layer 2 | 223,632 | 2,062,724 | 19,587,984* | ~10 s/MB |
| v7: 64-byte two-way buckets (cache layout) | 223,567 | 2,061,215 | 19,484,488 | ~4.7 s/MB |

\* v6 enwik8 was compressed only; its round trip was checked on enwik6 and enwik7.
v3, v5 and v7 were round-trip checked on all of enwik8.

For scale on enwik8: zip is 35.0MB and bzip2 is 29.0MB (from the benchmark's
test data page), and the 2017 enwik8 Hutter Prize record was 15.28MB in total.

## Tried and dropped

- Learning-rate changes (layer 1 up or down, layer 2 up): all slightly worse.
- Fast slot rate 1/8 instead of 1/4: worse.
- An APM keyed by match state: no change.
- APM rate 1/64 instead of 1/128: no change.
- Bit-history per slot (last 7 bits mapped through an adaptive table): -0.05%,
  not worth it next to the two-rate slots.
- Capital-letter transform (escape byte + lowercase), for all capitals or
  only word-initial ones: +0.15 to +0.2%, worse. The escape byte breaks up the
  short contexts more than shared statistics help.
- An APM keyed by the previous byte: no change.
- Float mixer laid out for 8-wide SIMD: 2% faster at most. Time goes to
  memory waits, not mixer math.

## Ideas to try

- Bit-history states (paq-style state machines) instead of plain probabilities.
- Capital-letter and dictionary preprocessing, as the record holders use.
- More mixer selectors, and a larger APM chain.
- Speed: prefetch the next bucket for both possible values of the next bit.
  The prize allows roughly 49 hours for enwik9 on one laptop core, 10GB RAM
  and no GPU. At ~5 s/MB this would take about 1.3 hours, so there is ~35x
  headroom to spend on more models.
- A small learned model (LSTM or tiny transformer) as one more mixer input.
