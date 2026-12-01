# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import os
import re

from .HLSWriter import HLSWriter, type_tag


# elementwise sum of two streams with the same shape (residual connection)
class AddWriter(HLSWriter):

    def __init__(self, node, model, init, json_file, types_file, sizes_file):

        self.recover_data_from_reader(node, model, init, json_file)
        self.types_file = types_file
        self.sizes_file = sizes_file

        # suffix of this layer's types, e.g. ACT_a0 for Add_0
        self.tag = type_tag(self.name)

        # (type suffix, json key) of the layer feeding each input port, in the
        # same order as self.input_, which is the port order used by the XDF
        self.sources = [self.source_of(tensor) for tensor in self.input_]

    def source_of(self, tensor):
        """Type suffix and json key of the layer that produces `tensor` (a Quant in between is skipped)."""
        for node in self.model.graph.node:
            if "_" + node.output[0].replace("/", "_").replace(".", "_") == tensor:
                if node.op_type in ("Quant", "BipolarQuant"):
                    preds = self.model.find_direct_predecessors(node)
                    if not preds:
                        break
                    node = preds[0]
                return type_tag(node.name), node.name
        # no producer: the network input
        return "in", str(self.init.net_input)

    def act_type(self, json_key):
        """ap_fixed type of the data a layer writes on its output stream."""
        data = self.json_file[json_key]
        tot, integer = data.get("OUTPUT") or data.get("INPUT")
        return "ap_fixed< {}, {}, AP_RND_CONV, AP_SAT>".format(tot, integer)

# -----------------------------------------------------
# METHODS FOR GENERATING CAL FILES

    def write_CAL(self, path):

        inputs = ",".join("\n        int(size={}) input_{}".format(self.json_file[key].get("OUTPUT", self.json_file[key].get("INPUT"))[0], i)
                          for i, (_, key) in enumerate(self.sources))
        out_bits = self.json_file[self.name]["OUTPUT"][0]

        content_file = """package actors;

actor {}()
        {}

        ==>
        int(size={}) output_0 :
end""".format(self.name, inputs, out_bits)

        with open(os.path.join(path, self.name + ".cal"), "w") as new_file:
            new_file.write(content_file)

# -----------------------------------------------------
# METHODS FOR GENERATING HLS FILES

    def simd_expr(self, out_type, values):
        return " + ".join(f"(ACT_mac){v}" for v in values)

    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)
        self.generate_add_h_HLS(path)
        self.generate_add_ccp_HLS(path)
        self.generate_my_types_h(path)

    def generate_layer_sizes_h_HLS(self, path):

        out_d, out_h, out_w = self.osizes[1:]
        defines = """
    #define out_s_d_{0} {1}
    #define out_s_h_{0} {2}
    #define out_s_w_{0} {3}
""".format(self.tag, out_d, out_h, out_w)

        content_file = "\n#ifndef LAYER_SIZES_{0}_H\n#define LAYER_SIZES_{0}_H\n{1}#endif\n".format(self.name, defines)

        with open(os.path.join(path, "layer_sizes_{}.h".format(self.name)), "w") as new_file:
            new_file.write(content_file)

        with open(os.path.join(path, self.sizes_file), "a") as new_file:
            new_file.write(defines)

    def ports(self):
        """C++ argument list: one input stream per source, then the output stream."""
        args = ["stream<ACT_{}> &input_{}".format(tag, i) for i, (tag, _) in enumerate(self.sources)]
        return ", ".join(args + ["stream<ACT_{}> &output_0".format(self.tag)])

    def generate_add_h_HLS(self, path):

        content_file = """
#ifndef {0}_H
#define {0}_H
    #include <hls_stream.h>
    #include "my_types_{0}.h"
    #include "layer_sizes_{0}.h"
    using namespace hls;
    void {0}({1});
#endif
""".format(self.name, self.ports())

        with open(os.path.join(path, "{}.h".format(self.name)), "w") as new_file:
            new_file.write(content_file)

    def generate_add_ccp_HLS(self, path):

        # both inputs arrive in the same (h, w, c) order, so the sum is element by element
        terms = " + ".join("(ACT_mac)input_{}.read()".format(i) for i in range(len(self.sources)))

        content_file = """
#include <hls_stream.h>
#include <ap_fixed.h>
#include "my_types_{0}.h"
#include "layer_sizes_{0}.h"
#include "{0}.h"
using namespace hls;

void {0}({1}){{
#pragma HLS INTERFACE ap_ctrl_none port=return

	for(ITER i = 0; i < out_s_h_{2} * out_s_w_{2}; i++){{
		for(ITER c = 0; c < out_s_d_{2}; c++){{
#pragma HLS PIPELINE II=1
			output_0.write((ACT_{2})({3}));
		}}
	}}
}}
""".format(self.name, self.ports(), self.tag, terms)

        with open(os.path.join(path, "{}.cpp".format(self.name)), "w") as new_file:
            new_file.write(content_file)

    def generate_my_types_h(self, path):

        own_type = self.act_type(self.name)

        typedefs = ["    typedef {} ACT_{};".format(own_type, self.tag)]
        if "ACC" in self.json_file[self.name]:
            # exact sum type: it never rounds or overflows, so no rounding or saturation logic
            typedefs.insert(0, "    typedef ap_fixed< {}, {}> ACT_mac;".format(*self.json_file[self.name]["ACC"]))
        for tag, key in dict(self.sources).items():   # one typedef per distinct source
            typedefs.append("    typedef {} ACT_{};".format(self.act_type(key), tag))
        typedefs.append("    typedef int ITER;")

        content_file = """
#ifndef MY_TYPES_{0}_S
#define MY_TYPES_{0}_S
    #include <ap_fixed.h>
    #include "layer_sizes_{0}.h"
{1}
#endif
""".format(self.name, "\n".join(typedefs))

        with open(os.path.join(path, "my_types_{}.h".format(self.name)), "w") as new_file:
            new_file.write(content_file)

        with open(os.path.join(path, self.types_file), "a") as new_file:
            new_file.write("\n// {} types\n    typedef {} ACT_{};\n".format(self.name, own_type, self.tag))
