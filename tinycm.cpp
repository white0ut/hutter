// tinycm: a tiny text compressor that is really a next-bit predictor.
//
//   build:       g++ -O3 -march=native -o tinycm tinycm.cpp
//   compress:    ./tinycm c input output.tcm
//   decompress:  ./tinycm d output.tcm restored
//   look inside: ./tinycm peek input 300    (cost in bits of the last 300 bytes)
//
// How it fits together:
//   1. 26 context models each guess P(next bit = 1) from a different context
//      (last 1 byte, last 2 bytes, ..., the current word, link nesting depth).
//      Each gives the mixer four inputs: slow and fast probability, a
//      count-weighted probability, and a run model (the byte that last
//      followed this context). Two match models bet on earlier repeats
//      (found by hashing the last 6 and the last 16 bytes).
//   2. Two layers of mixers (small neural nets, trained online) combine the
//      guesses, then APM stages correct the final probability.
//   3. An arithmetic coder turns the final probability into bits.
//      A bit that was given probability p costs -log2(p) bits.
//   4. Every model then learns from the real bit.
//
// No weights are shipped. The decompressor makes the same guesses and learns
// from the same bits in the same order, so it rebuilds the same model as it
// goes. All model math is integer, so both sides agree exactly.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
using std::vector;
typedef uint8_t u8; typedef uint32_t u32; typedef uint64_t u64;

// ---- probability <-> logit -------------------------------------------------
// Probabilities are 12-bit (0..4095). Logits are ln(p/(1-p)) scaled by 256.
static int squash_t[4096];
static int stretch_t[4096];
static int squash(int x) { return squash_t[std::min(2047, std::max(-2048, x)) + 2048]; }
static int stretch(int p) { return stretch_t[p]; }

static void init_tables() {
    // Interpolated from fixed integers, so there is no floating point involved.
    static const int t[33] = {1,2,3,6,10,16,27,45,73,120,194,310,488,747,1101,1546,
        2047,2549,2994,3348,3607,3785,3901,3975,4022,4050,4068,4079,4085,4089,4092,4093,4094};
    for (int x = -2048; x < 2048; x++) {
        int i = (x + 2048) >> 7, w = (x + 2048) & 127;
        squash_t[x + 2048] = (t[i] * (128 - w) + t[i + 1] * w + 64) >> 7;
    }
    int pi = 0;
    for (int x = -2048; x < 2048; x++)
        for (int v = squash_t[x + 2048]; pi <= v; pi++) stretch_t[pi] = x;
    for (; pi < 4096; pi++) stretch_t[pi] = 2047;
}

// ---- the predictor ---------------------------------------------------------
// A bucket holds the slots for up to 3 bits of a byte in 32 bytes, so each
// context costs 3 memory lookups per byte instead of 8. Bits 0-2 of a byte use
// one bucket (7 tree nodes: 1+2+4), bits 3-5 a second, bits 6-7 a third (3
// nodes). Each slot: slow P(1) (16-bit), fast P(1) (8-bit), times seen.
// Two buckets share one 64-byte cache line and form a two-way pair.
struct Bucket {
    u8 check; u8 n[7]; uint16_t p[7]; u8 q[7];
    u8 run_byte, run_cnt, pad;                 // run model (first bucket of a byte only)
    void reset(u8 c) { check = c; for (int k = 0; k < 7; k++) { n[k] = 0; p[k] = 32768; q[k] = 128; } run_byte = run_cnt = pad = 0; }
};
struct alignas(64) Pair { Bucket b[2]; };

// APM ("adaptive probability map", also called SSE): a final correction stage.
// For each context it learns a curve mapping "the mixer said p" to "the bit
// was actually 1 this often". It fixes systematic over- or under-confidence.
struct APM {
    vector<uint16_t> t; int idx = 0;
    explicit APM(int contexts) : t(size_t(contexts) * 33) {
        for (size_t i = 0; i < t.size(); i++) t[i] = uint16_t(squash(int(i % 33 - 16) * 128) * 16);
    }
    int pp(int pr, int cx) {
        int s = stretch(pr) + 2048, lo = s >> 7, w = s & 127;
        idx = cx * 33 + lo + (w >> 6);                 // nearest point learns
        return (t[cx * 33 + lo] * (128 - w) + t[cx * 33 + lo + 1] * w) >> 11;
    }
    void update(int bit) { int target = bit ? 65535 : 0; t[idx] += (target - t[idx]) >> 7; }
};

struct Predictor {
    static const int ORDERS = 25;              // see byte_done for the list of contexts
    static const int INPUTS = 4 * ORDERS + 3;  // four per context, match model, bias
    static const int MINLEN = 6;               // bytes hashed to find a repeat

    int bits;                                  // log2 of bucket pairs per context table
    vector<Pair> table[ORDERS];
    Bucket* bk[ORDERS];
    Bucket* bk0[ORDERS] = {};                  // this byte's first bucket (holds the run)
    int found = 0;                             // byte-order contexts seen before (orders 1-6, 8, 10, 16)
    uint16_t run_p[ORDERS][16]; int run_bit[ORDERS] = {}, run_ix[ORDERS] = {};
    int node = 0;                              // which slot in the bucket
    u32 ctx[ORDERS] = {};

    int in[INPUTS] = {};
    // Layer 1: six mixers, each picking its weight set by a different context.
    static const int MIX = 6;
    vector<int> w[MIX];                        // 16.16 fixed point
    int sel[MIX] = {}, s[MIX] = {}, pm[MIX] = {};
    // Layer 2: a small mixer that blends the six layer-1 outputs.
    vector<int> w2; int x2[MIX + 1] = {}, s2 = 0, p2 = 2048, l2s = 0;
    APM a1{256}, a2{65536}, a3{1 << 18};

    vector<u8> hist;                           // everything seen so far
    vector<u32> last;                          // hash of recent bytes -> position
    u32 match_ptr = 0; int match_len = 0, match_bit = -1;
    vector<u32> last2; u32 m2_ptr = 0; int m2_len = 0, m2_bit = -1; uint16_t m2_p[32];
    uint16_t match_p[64];

    u32 c0 = 1;                                // bits of the current byte so far
    u64 c8 = 0;                                // last 8 whole bytes
    int depth_link = 0, depth_tmpl = 0;
    u32 bracket_text = 0;
    u32 line_head = 0;
    u32 word = 0, prev_word = 0, pp_word = 0; u8 mark = 0;
    vector<u32> wnext = vector<u32>(size_t(1) << 20);   // word that followed a word last time
    uint16_t ind1[256] = {}; vector<uint16_t> ind2 = vector<uint16_t>(65536);
    size_t line_start = 0, prev_line_start = 0;
    int pr = 2048;
    int rate[256];

    explicit Predictor(int table_bits) : bits(table_bits - 3) {
        Pair fresh; for (auto& b : fresh.b) b.reset(0);
        for (auto& t : table) t.assign(size_t(1) << bits, fresh);
        const int sets[MIX] = {256, 64, 2048, 512, 2048, 2560};
        for (int k = 0; k < MIX; k++) w[k].assign(size_t(sets[k]) * INPUTS, 65536 / 5);
        w2.assign(768 * (MIX + 1), 0);
        for (int c = 0; c < 768; c++) for (int k = 0; k < MIX; k++) w2[c * (MIX + 1) + k] = 65536 / MIX;
        last.assign(size_t(1) << 20, 0);
        last2.assign(size_t(1) << 22, 0);
        for (auto& p : m2_p) p = 49152;
        for (auto& r : run_p) for (auto& x : r) x = 49152;
        for (auto& p : match_p) p = 49152;
        for (int i = 0; i < 256; i++) rate[i] = 65536 / (i + 2);
        predict();
    }

    int match_bucket() const { return match_bit < 0 ? 0 : std::min(63, match_len); }

    void predict() {
        int bitpos = 31 - __builtin_clz(c0);           // bits of this byte known so far
        if (bitpos == 0 || bitpos == 3 || bitpos == 6) {
            for (int i = 0; i < ORDERS; i++) {         // new bucket: hash context + known bits
                u32 h = (ctx[i] + c0 * 0x9E3779B1u) * 0x2C1B3C6Du;
                h ^= h >> 15; h *= 0x297A2D39u;
                // Two-way: try both buckets of a pair (one cache line). On a
                // miss, replace the one whose first slot has seen fewer bits.
                Bucket* b = table[i][h >> (32 - bits)].b;
                u8 c = u8(h) | 1;                      // 0 marks an empty bucket
                if (bitpos == 0 && i == 0) found = 0;
                bool hit = true;
                if (b[0].check == c) bk[i] = &b[0];
                else if (b[1].check == c) bk[i] = &b[1];
                else { hit = false; Bucket* v = b[0].n[0] <= b[1].n[0] ? &b[0] : &b[1]; v->reset(c); bk[i] = v; }
                if (bitpos == 0) { bk0[i] = bk[i]; if (hit && (i < 6 || i == 11 || i == 16 || i == 17)) found++; }
            }
        }
        int j = bitpos >= 6 ? bitpos - 6 : bitpos >= 3 ? bitpos - 3 : bitpos;
        node = (1 << j) - 1 + int(c0 & ((1u << j) - 1));
        for (int i = 0; i < ORDERS; i++) {
            // Run model: if the byte that last followed this context still fits
            // the bits seen so far, bet on its next bit.
            run_bit[i] = -1; in[3*ORDERS + i] = 0;
            if (const Bucket* r = bk0[i]; r && r->run_cnt && ((r->run_byte | 256u) >> (8 - bitpos)) == c0) {
                run_bit[i] = (r->run_byte >> (7 - bitpos)) & 1;
                run_ix[i] = std::min<int>(r->run_cnt, 15);
                int m = stretch(run_p[i][run_ix[i]] >> 4);
                in[3*ORDERS + i] = run_bit[i] ? m : -m;
            }
            const Bucket* b = bk[i];
            int n = b->n[node];
            if (n == 0) { in[3*i] = in[3*i+1] = in[3*i+2] = 0; continue; }  // never seen: abstain
            int p = b->p[node] >> 4;
            in[3*i] = stretch(p);
            in[3*i+1] = (p - 2048) * std::min(n, 32) / 32;  // trust grows with count
            in[3*i+2] = stretch(b->q[node] << 4 | 8);
        }
        // Longest-repeat model: bet on whatever followed last time.
        match_bit = -1;
        if (match_len > 0) {
            u32 expect = hist[match_ptr] | 256u;
            int left = 8 - (31 - __builtin_clz(c0));   // bits still to come in this byte
            if ((expect >> left) == c0) match_bit = (expect >> (left - 1)) & 1;
        }
        int m = 0;
        if (match_bit >= 0) {
            m = stretch(match_p[match_bucket()] >> 4);
            if (!match_bit) m = -m;
        }
        in[4*ORDERS] = m;
        in[4*ORDERS+1] = 256;
        // Second match model (repeats of 16+ bytes).
        m2_bit = -1; in[4*ORDERS+2] = 0;
        if (m2_len > 0) {
            u32 expect = hist[m2_ptr] | 256u;
            int left = 8 - (31 - __builtin_clz(c0));
            if ((expect >> left) == c0) {
                m2_bit = (expect >> (left - 1)) & 1;
                int m2 = stretch(m2_p[std::min(31, m2_len >> 4)] >> 4);
                in[4*ORDERS+2] = m2_bit ? m2 : -m2;
            }
        }

        // Layer 1: each mixer is a weighted sum of logits. Which weights it uses
        // depends on its context: the bits of this byte so far, the match
        // length, the previous byte plus bit position, character classes,
        // nesting state, or how many high-order contexts were seen before.
        sel[0] = int(c0);
        sel[1] = match_bucket();
        sel[2] = int((c8 & 255) << 3) | bitpos;
        sel[3] = (cclass(u8(c8)) * 8 + cclass(u8(c8 >> 8))) * 8 + bitpos;
        sel[4] = ((std::min(depth_link, 3) * 4 + std::min(depth_tmpl, 3)) * 16 + (mark & 15)) * 8 + bitpos;
        sel[5] = found * 256 + int(c0);
        for (int k = 0; k < MIX; k++) {
            const int* wk = &w[k][size_t(sel[k]) * INPUTS];
            int64_t x = 0;
            for (int i = 0; i < INPUTS; i++) x += int64_t(wk[i]) * in[i];
            s[k] = clamp_logit(x >> 16);
            pm[k] = squash(s[k]);
            x2[k] = s[k];
        }
        // Layer 2: blend the six opinions.
        x2[MIX] = 256;
        l2s = int(c0) + 256 * (match_bit + 1);
        const int* v = &w2[l2s * (MIX + 1)];
        int64_t y = 0;
        for (int k = 0; k <= MIX; k++) y += int64_t(v[k]) * x2[k];
        s2 = clamp_logit(y >> 16);
        p2 = squash(s2);
        // Final correction: one curve per partial byte, one per (last 2 bytes, partial byte).
        int q1 = a1.pp(p2, int(c0));
        int q2 = a2.pp(p2, int((((u32(c8 & 0xFFFF) << 8) | c0) * 0x9E3779B1u) >> 16));
        int q3 = a3.pp(p2, int((((u32(c8 & 0xFFFFFF) << 8) | c0) * 0x9E3779B1u) >> 14));
        pr = std::min(4095, std::max(1, (2 * p2 + 2 * q1 + 2 * q2 + 2 * q3 + 4) >> 3));
    }

    static int cclass(u8 c) {
        if (c >= 'a' && c <= 'z') return 0;
        if (c >= 'A' && c <= 'Z') return 1;
        if (c >= '0' && c <= '9') return 2;
        if (c == ' ') return 3;
        if (c == '\n') return 4;
        if (c == '[' || c == ']' || c == '{' || c == '}' || c == '|' || c == '<' || c == '>') return 5;
        if (c >= 128) return 6;
        return 7;
    }
    static int clamp_logit(int64_t x) { return int(std::min<int64_t>(2047, std::max<int64_t>(-2047, x))); }

    int p() const { return pr; }                       // P(next bit = 1), 12-bit

    void update(int bit) {
        // Mixer: gradient descent on coding cost. The gradient is (error * input),
        // the same as for softmax with cross-entropy loss.
        static const int lr1[MIX] = {3, 2, 2, 2, 2, 2};
        // Learning-rate schedule: 4x at the start, falling toward 1x as data accumulates.
        int lr_boost = 16 + int((u64(48) << 20) / ((u64(1) << 20) + hist.size()));
        for (int k = 0; k < MIX; k++) {
            int e = ((bit << 12) - pm[k]) * lr1[k] * lr_boost >> 4;
            int* wk = &w[k][size_t(sel[k]) * INPUTS];
            for (int i = 0; i < INPUTS; i++) wk[i] += (in[i] * e + 0x8000) >> 16;
        }
        int e2 = (bit << 12) - p2;
        int* v = &w2[l2s * (MIX + 1)];
        for (int k = 0; k <= MIX; k++) v[k] += (x2[k] * e2 + 0x2000) >> 14;
        a1.update(bit); a2.update(bit); a3.update(bit);
        // Context models: move P(1) toward the bit, fast at first and then slower.
        int target = bit ? 65535 : 0;
        for (int i = 0; i < ORDERS; i++) {
            Bucket* b = bk[i];
            uint16_t& p = b->p[node]; u8& q = b->q[node]; u8& n = b->n[node];
            p = uint16_t(p + int((int64_t(target - p) * rate[n]) >> 16));
            q = u8(q + (((bit ? 255 : 0) - q) * 3 >> 3));
            if (n < 255) n++;
        }
        for (int i = 0; i < ORDERS; i++) if (run_bit[i] >= 0) {
            uint16_t& r = run_p[i][run_ix[i]];
            if (run_bit[i] == bit) r += (65535 - r) >> 6; else r -= r >> 6;
        }
        if (c0 >= 128) {                               // byte complete: update each context's run
            u8 c = u8(c0 * 2 + bit);
            for (int i = 0; i < ORDERS; i++) if (Bucket* r = bk0[i]) {
                if (r->run_cnt && r->run_byte == c) { if (r->run_cnt < 255) r->run_cnt++; }
                else { r->run_byte = c; r->run_cnt = 1; }
            }
        }
        if (m2_bit >= 0) {
            uint16_t& r = m2_p[std::min(31, m2_len >> 4)];
            if (m2_bit == bit) r += (65535 - r) >> 6; else r -= r >> 6;
        }
        if (match_bit >= 0) {
            uint16_t& q = match_p[match_bucket()];
            if (match_bit == bit) q += (65535 - q) >> 6; else q -= q >> 6;
        }
        c0 = c0 * 2 + bit;
        if (c0 >= 256) { byte_done(u8(c0)); c0 = 1; }
        predict();
    }

    void byte_done(u8 c) {
        if (m2_len > 0 && hist[m2_ptr] == c) { m2_len = std::min(m2_len + 1, 65535); m2_ptr++; } else m2_len = 0;
        if (match_len > 0 && hist[match_ptr] == c) { match_len = std::min(match_len + 1, 65535); match_ptr++; }
        else match_len = 0;
        hist.push_back(c);
        c8 = c8 << 8 | c;

        u32 mh = u32(((c8 & 0xFFFFFFFFFFFFull) * 0x9E3779B97F4A7C15ull) >> 44);
        if (hist.size() >= (size_t)MINLEN) {
            if (match_len == 0 && last[mh]) {
                match_ptr = last[mh];
                while (match_len < 400 && u32(match_len) < match_ptr &&
                       hist[match_ptr - 1 - match_len] == hist[hist.size() - 1 - match_len]) match_len++;
                if (match_len < MINLEN) match_len = 0;
            }
            last[mh] = u32(hist.size());
        }
        if (hist.size() >= 16) {
            u64 h = 0; size_t n = hist.size();
            for (size_t k = 1; k <= 16; k++) h = (h + hist[n - k] + 1) * 0x9E3779B97F4A7C15ull;
            u32 slot = u32(h >> 42);
            if (m2_len == 0 && last2[slot]) {
                m2_ptr = last2[slot];
                while (m2_len < 1000 && u32(m2_len) < m2_ptr && hist[m2_ptr - 1 - m2_len] == hist[n - 1 - m2_len]) m2_len++;
                if (m2_len < 16) m2_len = 0;
            }
            last2[slot] = u32(n);
        }

        u8 l = (c >= 'A' && c <= 'Z') ? c + 32 : c;
        if ((l >= 'a' && l <= 'z') || c >= 128) word = (word + l + 1) * 0x2F0B4C47u;
        else if (word) { pp_word = prev_word; prev_word = word; word = 0; wnext[pp_word >> 12] = prev_word; }

        // ---- contexts for the next byte (26 in all) ----
        // 0-5: the last 1 to 6 bytes.
        for (int i = 0; i < 6; i++) {
            u64 k = c8 & ((u64(1) << (8 * (i + 1))) - 1);
            ctx[i] = u32(((k + 1) * 0x9E3779B97F4A7C15ull) >> 32) + i;
        }
        // 6-7: the current word; the current and previous words.
        ctx[6] = (word + c * 0x3D4D51CBu) * 0x9E3779B1u + 77;
        ctx[7] = (word * 31 + prev_word + c) * 0x6F4F2A35u + 99;
        // 8: sparse, the two bytes before the last one (skips a typo or a digit).
        ctx[8] = u32((((c8 >> 8) & 0xFFFF) + 1) * 0x7FEB352Du) + 123;
        // 10: order 0 (no context, just the bits of this byte). 11: the last 8 bytes.
        ctx[10] = 0x5bd1e995u;
        ctx[11] = u32(((c8 + 1) * 0xC2B2AE3D27D4EB4Full) >> 32) + 11;
        { u32 p1 = (c8 >> 8) & 255, p2b = (c8 >> 8) & 0xFFFF;
          // 12-13: indirect, what followed the last times we saw this byte / these 2 bytes.
          ind1[p1] = uint16_t(ind1[p1] << 8 | c); ind2[p2b] = uint16_t(ind2[p2b] << 8 | c);
          u32 k1 = u32(c8 & 255), k2 = u32(c8 & 0xFFFF);
          ctx[12] = ((k1 << 16 | ind1[k1]) * 0x9E3779B1u) + 0x1234567u;
          ctx[13] = ((k2 * 0x85EBCA6Bu) ^ (ind2[k2] * 0xC2B2AE35u)) + 0x7654321u; }
        // 14: markup, the most recent [ { < | = or newline, plus the current word.
        if (c == '[' || c == '{' || c == '<' || c == '|' || c == '=' || c == '\n') mark = c;
        ctx[14] = (word + mark * 0x1000193u) * 0x5851F42Du + 13;
        // 15: word trigram.
        ctx[15] = ((word * 0x2545F491u + prev_word) * 0x9E3779B1u + pp_word) * 0x632BE5ABu + 15;
        // 16-17: the last 10 and 16 bytes.
        { u64 h10 = 0, h16 = 0; size_t n = hist.size();
          for (size_t k = 1; k <= 16 && k <= n; k++) { h16 = (h16 + hist[n - k] + 1) * 0x9E3779B97F4A7C15ull; if (k == 10) h10 = h16; }
          ctx[16] = u32(h10 >> 32) + 16; ctx[17] = u32(h16 >> 32) + 17; }
        // 18: nesting depth inside [[links]] and {{templates}}, plus the current word.
        if (c == '[') depth_link++; else if (c == ']' && depth_link > 0) depth_link--;
        else if (c == '{') depth_tmpl++; else if (c == '}' && depth_tmpl > 0) depth_tmpl--;
        else if (c == '\n') depth_link = depth_tmpl = 0;
        ctx[18] = (word + u32(std::min(depth_link, 3) * 4 + std::min(depth_tmpl, 3)) * 0x27D4EB2Fu + c) * 0x165667B1u + 21;
        // 19: the last 2 bytes plus the previous word.
        ctx[19] = (prev_word + u32(c8 & 0xFFFF) * 0x2545F491u) * 0x9E3779B1u + 51;
        // 20: the last 2 bytes plus nesting depth.
        ctx[20] = (u32(c8 & 0xFFFF) * 0x01000193u + u32(std::min(depth_link, 3) * 4 + std::min(depth_tmpl, 3)) * 0x9E3779B1u) * 0x85EBCA6Bu + 61;
        // 21: everything since the last [ { | or newline (link targets and template names repeat).
        if (c == '[' || c == '{' || c == '|' || c == '\n') bracket_text = c; else bracket_text = (bracket_text + c + 1) * 0x2F0B4C47u;
        ctx[21] = bracket_text * 0x9E3779B1u + 62;
        // 22: the first two bytes of the line (list *, heading ==, table |) plus the current word.
        ctx[22] = (word + line_head * 0x9E3779B1u + c) * 0x2C1B3C6Du + 71;
        // 23: skip-gram, the current word plus the word two back.
        ctx[23] = (word * 0x2545F491u + pp_word * 0x9E3779B1u + c) * 0x85EBCA6Bu + 81;
        // 24: word indirect, the word that followed the previous word last time, plus the current partial word.
        ctx[24] = (wnext[prev_word >> 12] * 0x2545F491u + word * 0x9E3779B1u + c) * 0x27D4EB2Fu + 91;
        // 9: column, the byte above in the previous line (wiki tables, lists).
        if (c == '\n') { prev_line_start = line_start; line_start = hist.size(); }
        size_t col = hist.size() - line_start;
        if (col == 0) line_head = 0; else if (col <= 2) line_head = line_head << 8 | c;
        u32 above = prev_line_start + col < line_start ? hist[prev_line_start + col] : 0;
        ctx[9] = ((above << 8 | c) * 0x846CA68Bu) + u32(std::min<size_t>(col, 31)) * 0x1B873593u + 7;
    }
};

// ---- arithmetic coder ------------------------------------------------------
// The whole file becomes one number in [0,1). Each bit narrows the interval
// [lo,hi] in proportion to its probability. Leading bytes that can no longer
// change are written out.
struct Encoder {
    u32 lo = 0, hi = 0xFFFFFFFF; vector<u8>& out;
    explicit Encoder(vector<u8>& o) : out(o) {}
    void encode(int bit, int p) {
        u32 mid = lo + u32((u64(hi - lo) * p) >> 12);
        if (bit) hi = mid; else lo = mid + 1;
        while (((lo ^ hi) >> 24) == 0) { out.push_back(hi >> 24); lo <<= 8; hi = hi << 8 | 255; }
    }
    void finish() { for (int i = 0; i < 4; i++) { out.push_back(lo >> 24); lo <<= 8; } }
};

struct Decoder {
    u32 lo = 0, hi = 0xFFFFFFFF, x = 0; const vector<u8>& in; size_t pos;
    Decoder(const vector<u8>& i, size_t start) : in(i), pos(start) { for (int k = 0; k < 4; k++) x = x << 8 | next(); }
    u8 next() { return pos < in.size() ? in[pos++] : 0; }
    int decode(int p) {
        u32 mid = lo + u32((u64(hi - lo) * p) >> 12);
        int bit = x <= mid;
        if (bit) hi = mid; else lo = mid + 1;
        while (((lo ^ hi) >> 24) == 0) { lo <<= 8; hi = hi << 8 | 255; x = x << 8 | next(); }
        return bit;
    }
};

// ---- files and commands ----------------------------------------------------
static vector<u8> read_file(const char* name) {
    FILE* f = fopen(name, "rb");
    if (!f) { perror(name); exit(1); }
    vector<u8> d; u8 buf[65536]; size_t n;
    while ((n = fread(buf, 1, sizeof buf, f)) > 0) d.insert(d.end(), buf, buf + n);
    fclose(f);
    return d;
}
static void write_file(const char* name, const vector<u8>& d) {
    FILE* f = fopen(name, "wb");
    if (!f) { perror(name); exit(1); }
    bool ok = fwrite(d.data(), 1, d.size(), f) == d.size();
    if (fclose(f) != 0 || !ok) { fprintf(stderr, "write failed: %s\n", name); exit(1); }
}
// Bigger files get bigger tables. Memory per context is 8 * 2^b bytes, in 2^(b-3)
// 64-byte pairs of 7-slot buckets: about 1.75 * 2^b slots.
static int table_bits(u64 size) { int b = 20; while (b < 24 && (u64(1) << b) < size * 4) b++; return b; }

int main(int argc, char** argv) {
    init_tables();
    std::string cmd = argc > 1 ? argv[1] : "";

    if (cmd == "c" && argc == 4) {
        vector<u8> in = read_file(argv[2]), out;
        for (int i = 0; i < 8; i++) out.push_back(u8(u64(in.size()) >> (8 * i)));
        Predictor m(table_bits(in.size()));
        Encoder e(out);
        for (u8 c : in) for (int i = 7; i >= 0; i--) { int b = c >> i & 1; e.encode(b, m.p()); m.update(b); }
        e.finish();
        write_file(argv[3], out);
        printf("%zu -> %zu bytes  (%.3f bits per byte, %.2fx)\n", in.size(), out.size(),
               in.empty() ? 0 : 8.0 * out.size() / in.size(), double(in.size()) / out.size());
        return 0;
    }
    if (cmd == "d" && argc == 4) {
        vector<u8> in = read_file(argv[2]), out;
        if (in.size() < 12) { fprintf(stderr, "not a tinycm file\n"); return 1; }
        u64 n = 0; for (int i = 0; i < 8; i++) n |= u64(in[i]) << (8 * i);
        Predictor m(table_bits(n));
        Decoder d(in, 8);
        for (u64 k = 0; k < n; k++) { int c = 0; for (int i = 0; i < 8; i++) { int b = d.decode(m.p()); m.update(b); c = c * 2 + b; } out.push_back(u8(c)); }
        write_file(argv[3], out);
        printf("%zu -> %zu bytes\n", in.size(), out.size());
        return 0;
    }
    if (cmd == "peek" && argc == 4) {
        // Learn from the whole file, then print what each of the last N bytes cost.
        vector<u8> in = read_file(argv[2]);
        size_t n = strtoull(argv[3], 0, 10), start = in.size() > n ? in.size() - n : 0;
        Predictor m(table_bits(in.size()));
        for (size_t k = 0; k < in.size(); k++) {
            double cost = 0;
            for (int i = 7; i >= 0; i--) {
                int b = in[k] >> i & 1;
                cost -= std::log2((b ? m.p() : 4096 - m.p()) / 4096.0);
                m.update(b);
            }
            if (k < start) continue;
            char show[8];
            if (in[k] == '\n') strcpy(show, "\\n");
            else if (in[k] < 32 || in[k] > 126) snprintf(show, sizeof show, "x%02X", in[k]);
            else snprintf(show, sizeof show, "'%c'", in[k]);
            printf("%-4s %5.2f  %s\n", show, cost, std::string(size_t(cost * 3 + 0.5), '#').c_str());
        }
        return 0;
    }
    fprintf(stderr, "usage: tinycm c IN OUT | d IN OUT | peek IN N\n");
    return 1;
}
