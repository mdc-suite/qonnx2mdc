// Stream words of S values: lane i of a word holds element i, lane 0 in the least significant bits.
// The width converter regroups a stream of IN_LANES-wide words into OUT_LANES-wide words, in order.
// Taken from E2CViT (hls_v2/include/axi_full_width_linear.hpp, StreamWidthConvert).
#ifndef STREAM_WIDTH_CONVERT_H
#define STREAM_WIDTH_CONVERT_H
// window and weight words of a parallel pe can be wider than the default 1024 bits; must come before
// the first ap_int/ap_fixed include, so every actor that uses wide words includes this header first
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 4096
#endif
#include <hls_stream.h>
#include <ap_int.h>

constexpr int ct_gcd(int a, int b) { return (b == 0) ? a : ct_gcd(b, a % b); }
constexpr int ct_lcm(int a, int b) { return (a / ct_gcd(a, b)) * b; }

// lane i of a word of S elements of type T
template<typename T, int S>
T get_lane(const ap_uint<S * T::width> &word, int i) {
#pragma HLS INLINE
    T v;
    v.range() = word.range((i + 1) * T::width - 1, i * T::width);
    return v;
}

template<typename T, int S>
void set_lane(ap_uint<S * T::width> &word, int i, const T &v) {
#pragma HLS INLINE
    word.range((i + 1) * T::width - 1, i * T::width) = v.range();
}

// a fixed-point value from its raw bits (the weight and bias ROMs store plain integers, see raw_rom)
template<typename T, typename R>
T from_raw(R r) {
#pragma HLS INLINE
    T t;
    t.range() = ap_uint<T::width>(r);
    return t;
}

// read side: packs lcm(IN, OUT)/IN input words into one block
template<typename ElemT, int IN_LANES, int OUT_LANES, int TOTAL_ELEMS>
static void width_convert_read_blocks(hls::stream<ap_uint<IN_LANES * ElemT::width> > &input,
                                      hls::stream<ap_uint<ct_lcm(IN_LANES, OUT_LANES) * ElemT::width> > &blocks) {
#pragma HLS INLINE off
    constexpr int COMMON_LANES = ct_lcm(IN_LANES, OUT_LANES);
    constexpr int IN_WORDS_PER_BLOCK = COMMON_LANES / IN_LANES;
    constexpr int IN_BITS = IN_LANES * ElemT::width;
    constexpr int TOTAL_WORDS = TOTAL_ELEMS / COMMON_LANES * IN_WORDS_PER_BLOCK;
    ap_uint<COMMON_LANES * ElemT::width> block = 0;
read_blocks:
    for (int idx = 0; idx < TOTAL_WORDS; ++idx) {
#pragma HLS PIPELINE II=1
        const int i = idx % IN_WORDS_PER_BLOCK;
        const ap_uint<IN_BITS> word = input.read();
        block.range((i + 1) * IN_BITS - 1, i * IN_BITS) = word;
        if (i == IN_WORDS_PER_BLOCK - 1) blocks.write(block);
    }
}

// write side: unpacks each block into lcm(IN, OUT)/OUT output words
template<typename ElemT, int IN_LANES, int OUT_LANES, int TOTAL_ELEMS>
static void width_convert_write_blocks(hls::stream<ap_uint<ct_lcm(IN_LANES, OUT_LANES) * ElemT::width> > &blocks,
                                       hls::stream<ap_uint<OUT_LANES * ElemT::width> > &output) {
#pragma HLS INLINE off
    constexpr int COMMON_LANES = ct_lcm(IN_LANES, OUT_LANES);
    constexpr int OUT_WORDS_PER_BLOCK = COMMON_LANES / OUT_LANES;
    constexpr int OUT_BITS = OUT_LANES * ElemT::width;
    constexpr int TOTAL_WORDS = TOTAL_ELEMS / COMMON_LANES * OUT_WORDS_PER_BLOCK;
    ap_uint<COMMON_LANES * ElemT::width> block = 0;
write_blocks:
    for (int idx = 0; idx < TOTAL_WORDS; ++idx) {
#pragma HLS PIPELINE II=1
        const int i = idx % OUT_WORDS_PER_BLOCK;
        if (i == 0) block = blocks.read();
        output.write(ap_uint<OUT_BITS>(block.range((i + 1) * OUT_BITS - 1, i * OUT_BITS)));
    }
}

template<typename ElemT, int IN_LANES, int OUT_LANES, int TOTAL_ELEMS>
struct StreamWidthConverter {
    static void run(hls::stream<ap_uint<IN_LANES * ElemT::width> > &input,
                    hls::stream<ap_uint<OUT_LANES * ElemT::width> > &output) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
        static_assert(TOTAL_ELEMS % ct_lcm(IN_LANES, OUT_LANES) == 0,
                      "TOTAL_ELEMS must be divisible by lcm(IN_LANES, OUT_LANES)");
        hls::stream<ap_uint<ct_lcm(IN_LANES, OUT_LANES) * ElemT::width> > blocks("width_blocks");
#pragma HLS STREAM variable=blocks depth=2
        width_convert_read_blocks<ElemT, IN_LANES, OUT_LANES, TOTAL_ELEMS>(input, blocks);
        width_convert_write_blocks<ElemT, IN_LANES, OUT_LANES, TOTAL_ELEMS>(blocks, output);
    }
};

// equal widths: a copy, no block register
template<typename ElemT, int LANES, int TOTAL_ELEMS>
struct StreamWidthConverter<ElemT, LANES, LANES, TOTAL_ELEMS> {
    static void run(hls::stream<ap_uint<LANES * ElemT::width> > &input,
                    hls::stream<ap_uint<LANES * ElemT::width> > &output) {
#pragma HLS INLINE off
copy_words:
        for (int i = 0; i < TOTAL_ELEMS / LANES; ++i) {
#pragma HLS PIPELINE II=1
            output.write(input.read());
        }
    }
};
#endif
