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
   Each is a hashed table of slots. A slot holds a slow and a fast bit
   probability plus a count, and gives the mixer three inputs.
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

\* v6 enwik8 was compressed only; its round trip was checked on enwik6 and enwik7.
v3 and v5 were round-trip checked on all of enwik8.

For scale on enwik8: zip is 35.0MB and bzip2 is 29.0MB (from the benchmark's
test data page), and the 2017 enwik8 Hutter Prize record was 15.28MB in total.

## Tried and dropped

- Learning-rate changes (layer 1 up or down, layer 2 up): all slightly worse.
- Fast slot rate 1/8 instead of 1/4: worse.
- An APM keyed by match state: no change.
- APM rate 1/64 instead of 1/128: no change.

## Ideas to try

- Bit-history states (paq-style state machines) instead of plain probabilities.
- Capital-letter and dictionary preprocessing, as the record holders use.
- More mixer selectors, and a larger APM chain.
- Speed: SIMD mixer dot products, fewer cache misses (put all 8 bit slots for
  a byte context in one 64-byte line), then spend the time on more models.
  The prize allows roughly 49 hours for enwik9 on one laptop core, 10GB RAM
  and no GPU. At ~10 s/MB this would take about 3 hours, so there is room.
- A small learned model (LSTM or tiny transformer) as one more mixer input.
