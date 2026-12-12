# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import os

from .AddWriter import AddWriter


# channel concatenation of several streams with the same height and width: for each pixel,
# the channels of input_0, then those of input_1, ... Sources, ports, CAL and types as in Add.
class ConcatWriter(AddWriter):

    def simd_body(self, s, ins, out_type, word):
        """Per pixel, the words of each input in turn, each lane cast to the output type. One flat loop
        over all the words of a pixel, so the pipeline does not drain between inputs."""
        bounds, branches = [], []
        for i, (t, port) in enumerate(ins):
            bounds.append(f"in_s_d_{self.tag}_{i} / {s}")
            cond = "if" if i == 0 else "} else if" if i < len(ins) - 1 else "} else"
            test = f" (k < {' + '.join(bounds)})" if i < len(ins) - 1 else ""
            branches.append(f"""			{cond}{test} {{
				{word(t)} w = {port}.read();
				for (int l = 0; l < {s}; l++) {{
#pragma HLS UNROLL
					set_lane<{out_type}, {s}>(wo, l, ({out_type})get_lane<{t}, {s}>(w, l));
				}}
""")
        return f"""	for (int p = 0; p < out_s_h_{self.tag} * out_s_w_{self.tag}; p++) {{
		for (int k = 0; k < {' + '.join(bounds)}; k++) {{
#pragma HLS PIPELINE II=1
			{word(out_type)} wo;
{''.join(branches)}			}}
			output_0.write(wo);
		}}
	}}
"""

    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)
        self.generate_add_h_HLS(path)
        self.generate_concat_ccp_HLS(path)
        self.generate_my_types_h(path)

    def generate_layer_sizes_h_HLS(self, path):

        defines = "".join("\n    #define in_s_d_{}_{} {}".format(self.tag, i, self.model.get_tensor_shape(self.node.input[i])[1])
                          for i in range(len(self.sources)))
        out_d, out_h, out_w = self.osizes[1:]
        defines += """
    #define out_s_d_{0} {1}
    #define out_s_h_{0} {2}
    #define out_s_w_{0} {3}
""".format(self.tag, out_d, out_h, out_w)

        content_file = "\n#ifndef LAYER_SIZES_{0}_H\n#define LAYER_SIZES_{0}_H\n{1}#endif\n".format(self.name, defines)

        with open(os.path.join(path, "layer_sizes_{}.h".format(self.name)), "w") as new_file:
            new_file.write(content_file)

        with open(os.path.join(path, self.sizes_file), "a") as new_file:
            new_file.write(defines)

    def generate_concat_ccp_HLS(self, path):

        copies = "".join("""
			for(ITER c = 0; c < in_s_d_{0}_{1}; c++){{
#pragma HLS PIPELINE II=1
				output_0.write((ACT_{0})input_{1}.read());
			}}""".format(self.tag, i) for i in range(len(self.sources)))

        content_file = """
#include <hls_stream.h>
#include <ap_fixed.h>
#include "my_types_{0}.h"
#include "layer_sizes_{0}.h"
#include "{0}.h"
using namespace hls;

void {0}({1}){{
#pragma HLS INTERFACE ap_ctrl_none port=return

	for(ITER i = 0; i < out_s_h_{2} * out_s_w_{2}; i++){{{3}
	}}
}}
""".format(self.name, self.ports(), self.tag, copies)

        with open(os.path.join(path, "{}.cpp".format(self.name)), "w") as new_file:
            new_file.write(content_file)
