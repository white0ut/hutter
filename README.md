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

1. **Context models** (26): orders 0 to 6, 8, 10 and 16, word
   unigram/bigram/trigram, a word skip-gram (current word plus the one two
   back), a word indirect context (the word that followed the previous word
   last time), order 2 plus the previous word, a sparse context
   (the two bytes before the last), the byte above in the previous line, two
   indirect contexts (what followed this byte or these two bytes last time),
   and Wikipedia-structure contexts: last markup character plus word, nesting
   depth inside `[[links]]` and `{{templates}}` (with the word, and with the
   last two bytes), the text since the last `[ { |`, and the first two bytes
   of the line plus the word. The full list is commented in `byte_done`.
   Each is a hashed table of 32-byte buckets. One bucket holds the slots for
   3 bits of a byte (a 7-node bit tree), so a context costs 3 memory lookups
   per byte instead of 8. Two buckets share a 64-byte cache line as a two-way
   pair: a new context replaces the less-used one. A slot holds a slow 16-bit
   and a fast 8-bit bit probability plus a count, and gives the mixer three
   inputs.
   **Run model:** the first bucket of each byte also remembers the last byte
   that followed this context and how many times in a row. While that byte
   still fits the bits seen so far, it bets on its next bit (a fourth input).
2. **Match models**: two of them find earlier repeats (by hashing the last 6
   and the last 16 bytes) and bet on the bit that followed, more confidently
   the longer the match.
3. **Mixer, layer 1**: six one-layer networks over the logits, with weights
   chosen by (a) the partial byte, (b) the match length, (c) the previous byte
   plus bit position, (d) character classes of the last two bytes plus bit
   position, (e) nesting depth, last markup character and bit position,
   (f) how many of the order 1-6/8/10/16 contexts were seen before, plus the
   partial byte.
   Trained online by gradient descent on coding cost. The learning rate starts
   at 4x and decays toward 1x as data accumulates.
4. **Mixer, layer 2**: blends the six, with weights chosen by the partial byte
   and the match model's prediction.
5. **APM/SSE**: final correction curves, by partial byte, by last two bytes,
   and by last three bytes.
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
| v8: + orders 10/16, nesting, link text, order 2 + word, 3-byte APM | 221,373 | 2,033,133 | 19,163,437* | ~7 s/MB |
| v9: + nesting mixer, line-start context, slower decaying learning rate | 219,645 | 1,999,253 | 18,731,434* | ~8.5 s/MB |
| v10: 32-byte buckets (2x slots, same memory), run model, count/fast-rate tweaks | 217,096 | | 18,476,767 | ~8.5 s/MB |
| v11: + seen-before mixer, skip-gram, word indirect, 2nd match model, layer-1 rate {3,2} | 216,183 | | 17,993,266 | ~12 s/MB |

\* v6, v8 and v9 enwik8 were compressed only; their round trips were checked
on enwik6 and enwik7. (v8's enwik8 decompression was killed for lack of
memory while other experiments ran alongside it; v9's was skipped because v10
replaced it.)
v3, v5, v7, v10 and v11 were round-trip checked on all of enwik8.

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
- A context keyed by the byte the match model expects: +0.08%, worse.
- More sparse contexts (byte 3 back, bytes 3-4 back, bytes 1 and 3): worse.
- Context for the current XML tag name: worse.
- Word length and first letter: -0.04%, not worth the slot.
- The seen-before count as a layer-2 selector or an APM key: no change (it
  only helps as a layer-1 mixer selector).
- A 4-byte APM: worse than the 3-byte one.

## Lessons so far

- Tune on 10MB, not 1MB. On 1MB the original learning rates looked best; on
  10MB a quarter of that rate was 1.3% better. Small files reward fast
  learning, big ones reward stable weights, hence the decaying schedule.
- The biggest single wins come from Wikipedia's structure, not generic
  contexts: link/template nesting alone was -0.73%.
- Adding inputs is not free. Weak contexts dilute the mixer and can make
  things worse.
- Table size matters even at 10MB: halving the tables cost 0.7%. Packing the
  fast probability into 8 bits fit twice the slots in the same memory, worth
  0.84%. The prize machine allows 10GB, so enwik9 should get bigger tables than
  this 7GB test box can hold.

## Ideas to try

Queued (tested on 10MB, not yet run on enwik8):
- Final blend `(p2 + 3*q2 + 4*q3) / 8`, dropping the partial-byte APM: -0.19%.

Bigger levers:
- **Table size.** enwik9 is 10x enwik8, and table size already mattered at
  10MB. The prize allows 10GB; v11 uses about 3.4GB. Try 2^25 and 2^26 slot
  tables on a machine with the RAM.
- **Dictionary preprocessing**, as the record holders do: replace frequent
  words with short codes before modeling. (A plain capital-letter escape was
  tested and hurt; a real dictionary transform needs contexts built for it.)
- **An LSTM or small transformer as one more mixer input.** This is the core of
  cmix and the recent records. Expensive, but the time budget allows ~49 hours
  for enwik9 and this runs at about 3.4 hours.
- More Wikipedia-structure contexts: these gave the biggest single wins.
- Prefetch the next bucket for both possible values of the next bit.
