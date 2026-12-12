# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)

"""Width converter actor: regroups a stream of words of IN values into words of OUT values.

It goes between two actors whose stream words carry a different number of values (S channels of one
pixel per word, lane 0 in the least significant bits). It does no arithmetic. It is not an ONNX node:
the backend creates it for an edge whose producer and consumer use different widths.
"""
import math
import os
import re
import shutil

TEMPLATE = os.path.join(os.path.dirname(__file__), "..", "templates", "stream_width_convert.h")


def type_bits(elem_type):
    """Total bits of an ap_fixed/ap_int/ap_uint type text such as "ap_fixed< 9, 4, AP_RND_CONV, AP_SAT>"."""
    return int(re.search(r"ap_u?(?:fixed|int)\s*<\s*(\d+)", elem_type).group(1))


class WidthConverterWriter:

    operation = "WidthConverter"

    def __init__(self, name, elem_type, in_lanes, out_lanes, total):
        """`elem_type`: C++ type of one value; `total`: values per image, a multiple of lcm(in, out)."""
        lcm = in_lanes * out_lanes // math.gcd(in_lanes, out_lanes)
        assert total % lcm == 0, f"{name}: {total} values are not a multiple of lcm({in_lanes}, {out_lanes})"
        self.name = name
        self.elem_type = elem_type
        self.in_lanes = in_lanes
        self.out_lanes = out_lanes
        self.total = total
        self.bits = type_bits(elem_type)

    def write_CAL(self, path):
        with open(os.path.join(path, self.name + ".cal"), "w") as f:
            f.write(f"""package actors;

actor {self.name}()
        int(size={self.in_lanes * self.bits}) input_0
        ==>
        int(size={self.out_lanes * self.bits}) output_0 :
end""")

    def write_HLS(self, path):
        n = self.name
        shutil.copy(TEMPLATE, os.path.join(path, "stream_width_convert.h"))
        with open(os.path.join(path, f"my_types_{n}.h"), "w") as f:
            f.write(f"""#ifndef MY_TYPES_{n}_H
#define MY_TYPES_{n}_H
#include <ap_fixed.h>
#include <ap_int.h>
typedef {self.elem_type} ELEM_{n};
typedef ap_uint<{self.in_lanes * self.bits}> WORD_IN_{n};     // {self.in_lanes} values
typedef ap_uint<{self.out_lanes * self.bits}> WORD_OUT_{n};    // {self.out_lanes} values
#endif
""")
        with open(os.path.join(path, f"{n}.h"), "w") as f:
            f.write(f"""#ifndef {n}_H
#define {n}_H
#include <hls_stream.h>
#include "my_types_{n}.h"
void {n}(hls::stream<WORD_IN_{n}> &input_0, hls::stream<WORD_OUT_{n}> &output_0);
#endif
""")
        with open(os.path.join(path, f"{n}.cpp"), "w") as f:
            f.write(f"""#include "stream_width_convert.h"
#include "{n}.h"

// one image: {self.total} values, {self.in_lanes} per input word, {self.out_lanes} per output word
void {n}(hls::stream<WORD_IN_{n}> &input_0, hls::stream<WORD_OUT_{n}> &output_0) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
    StreamWidthConverter<ELEM_{n}, {self.in_lanes}, {self.out_lanes}, {self.total}>::run(input_0, output_0);
}}
""")
