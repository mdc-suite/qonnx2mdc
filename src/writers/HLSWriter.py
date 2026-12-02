# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:  
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import os
import re
import shutil

STREAM_WORD_H = os.path.join(os.path.dirname(__file__), "..", "templates", "stream_width_convert.h")


def type_tag(layer_name):
    """Suffix of the types of a layer, ACT_<tag>: gap<N> for a GlobalAveragePool, cat<N> for a Concat
    (c<N> is a Conv), else first letter and number."""
    match = re.fullmatch(r'([a-zA-Z]+)_([0-9]+)', layer_name)
    if match is None:
        raise ValueError(f"layer name {layer_name!r} is not of the form <Op>_<number>, e.g. Conv_3")
    letters, number = match.groups()
    prefix = {"GlobalAveragePool": "gap", "Concat": "cat"}.get(letters, letters[0].lower())
    return prefix + number


class HLSWriter():

    # ---- S values per stream word (planned parallel design, step 3c) ----
    # An actor written for S = 1 is rewritten by apply_simd: each stream word carries S consecutive
    # channels of one pixel (lane 0 in the low bits), the S lanes are computed in parallel, and every
    # CAL port is S times wider. S divides the channels, so no padding is needed. Writers that support
    # it define simd_expr (an element-wise actor) or override simd_body.

    def simd_expr(self, out_type, values):
        """C++ expression of one output lane from the input lanes `values` (channel index `c`)."""
        raise NotImplementedError(f"{self.name}: {self.node.op_type} has no S > 1 version")

    def simd_prelude(self, s):
        """Declarations before the loops (e.g. per-channel constants), at S values per word."""
        return ""

    def simd_body(self, s, ins, out_type, word):
        """Loops of an element-wise actor: per pixel, C/S words, S lanes each."""
        c, h, w = self.model.get_tensor_shape(self.node.output[0])[1:]
        reads = "".join(f"\t\t\t{word(t)} w{i} = {p}.read();\n" for i, (t, p) in enumerate(ins))
        lanes = "".join(f"\t\t\t\t{t} v{i} = get_lane<{t}, {s}>(w{i}, l);\n" for i, (t, _) in enumerate(ins))
        expr = self.simd_expr(out_type, [f"v{i}" for i in range(len(ins))])
        return f"""	for (int p = 0; p < {h * w}; p++) {{
		for (int cw = 0; cw < {c // s}; cw++) {{
#pragma HLS PIPELINE II=1
{reads}			{word(out_type)} wo;
			for (int l = 0; l < {s}; l++) {{
#pragma HLS UNROLL
				const int c = cw * {s} + l;
{lanes}				set_lane<{out_type}, {s}>(wo, l, ({out_type})({expr}));
			}}
			output_0.write(wo);
		}}
	}}
"""

    def apply_simd(self, path_cal, path_cpp, s):
        """Rewrite the S = 1 files of this actor for S values per stream word."""
        if s == 1:
            return
        if self.node.op_type not in ("Relu", "BatchNormalization", "Add", "Concat", "GlobalAveragePool"):
            raise NotImplementedError(f"{self.name}: {self.node.op_type} has no S > 1 version yet")
        n = self.name
        h_path, cpp_path = os.path.join(path_cpp, n + ".h"), os.path.join(path_cpp, n + ".cpp")
        header = open(h_path).read()
        args = re.search(r"void\s+" + n + r"\s*\((.*?)\)\s*;", header, re.S).group(1)
        ports = re.findall(r"stream\s*<\s*(\w+)\s*>\s*&\s*(\w+)", args)
        word = lambda t: f"WORD{s}_{t}"
        new_args = ", ".join(f"stream<{word(t)}> &{p}" for t, p in ports)
        open(h_path, "w").write(header.replace(args, new_args))

        types_path = os.path.join(path_cpp, f"my_types_{n}.h")
        types = open(types_path).read()
        words = "".join(f"    typedef ap_uint<{s} * {t}::width> {word(t)};\n" for t in dict.fromkeys(t for t, _ in ports))
        i = types.rindex("#endif")
        open(types_path, "w").write(types[:i] + "    #include <ap_int.h>\n" + words + types[i:])

        shutil.copy(STREAM_WORD_H, os.path.join(path_cpp, "stream_width_convert.h"))
        includes = "".join(l + "\n" for l in open(cpp_path).read().splitlines() if l.startswith("#include"))
        ins = [(t, p) for t, p in ports if p.startswith("input_")]
        out_type = next(t for t, p in ports if p == "output_0")
        # stream_width_convert.h first: it sets AP_INT_MAX_W before any ap_int/ap_fixed include
        open(cpp_path, "w").write(f"""#include "stream_width_convert.h"
{includes}using namespace hls;

// {s} values per stream word
void {n}({new_args}) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
{self.simd_prelude(s)}{self.simd_body(s, ins, out_type, word)}}}
""")
        cal_path = os.path.join(path_cal, n + ".cal")
        cal = open(cal_path).read()
        open(cal_path, "w").write(re.sub(r"int\(size=(\d+)\)", lambda m: f"int(size={int(m.group(1)) * s})", cal))

    def __init__(self, node, model, init, json_file):

        # recover data from reader node
        self.recover_data_from_reader(node, model, init, json_file)

        



     # return the list of inputs/parameters of the ONNX node
    def nodes_input(self):

        # if node exists
        if self.node is not None:

            # list that will contain the input of the node
            nodes_input = []

            # list that will contain the parameters of the node
            nodes_parameters = []

            # if the node has not a Constant operator
            if self.node.op_type != "Constant":

                # for every input/parameter of the ONNX node
                for input_ in self.node.input:

                    # take the input/parameter name and do some reformat
                    input_ = input_.replace("/", "_").replace(".", "_")
                    input_ = "_{}".format(input_)

                    # if element in node.input is not in the list of parameters names,
                    # it is the actual input
                    if input_ not in self.init.parameters_values.keys():

                        # add the input name to the list of the input/parameters of the node
                        nodes_input.append(input_)

                    # other elements are just parameters, they are saved in another list
                    else:

                        # add the parameter name to the list of the input/parameters of the node
                        nodes_parameters.append(input_)
                        if self.node.op_type == "MatMul":
                            #initializer can be the input actually
                            for key,value in self.init.parameters_values.items():
                                if input_ in key:
                                    nodes_input.append(value)

            # if the node has a Constant operator
            else:

                # add "constant" to the list of inputs/parameters
                nodes_input.append("constant")

            # if the node has an Add operator
            if self.node.op_type == "Add":

                # reverse the order of the list of inputs/parameters
                nodes_input.reverse()

            # return the list of inputs/parameters of the node
            return nodes_input,nodes_parameters

        # if node do not exist, return None
        else:

            return [], []
        

    # return the output name of the node
    def nodes_output(self):

        # if the ONNX node exists:
        if self.node is not None:

            # list that will contain the output name of the node
            nodes_output = []

            # for every output of the ONNX node
            for output_ in self.node.output:

                # save the value and do some reformat
                line = output_
                output_ = line.replace("/", "_").replace(".", "_")
                output_ = "_{}".format(output_)

                #save the output name of the node
                nodes_output.append(output_)

            #return the output name of the node
            return nodes_output

        # if ONNX node does not exist, return None
        else:
            return None


    def node_isizes(self):
        return self.model.get_tensor_shape(self.node.input[0])
    
    def node_osizes(self):
        return self.model.get_tensor_shape(self.node.output[0])

    # recover data from reader node
    def recover_data_from_reader(self,node, model, init, json_file):

        
        # recover all these values from the reader node
        self.name = node.name
        self.node = node
        self.model = model
        self.operation = node.op_type
        self.init = init
        self.json_file = json_file
        
        self.prev_layers = self.find_prev_layers()

        self.input_, self.parameters = self.nodes_input()
        self.output_ = self.nodes_output()
        
        self.isizes = self.node_isizes()
        self.osizes = self.node_osizes()
        
        
        # dict that map inputs and parameters of a node
        # to a certain role
        self.map_of_in_elements = {}

        # dict that map the output of a node
        # to a certain role
        self.map_of_out_elements = {}

# find previous layer of the ONNX node
    def find_prev_layers(self):

        prev = []

        # save all the inputs and parameters name of the ONNX node
        inputs = ["_"+n for n in self.node.input]

        


        # for every Reader node in the net of reader nodes
        for layer in self.model.graph.node:

            # if the output of a Reader node is in the list of the
            # input and parameters of the ONNX node, then the Reader Node
            # is a previous layer of the ONNX node
            # a Quant in between is skipped: the previous layer is the one before it
            is_quant = layer.op_type in ("Quant", "BipolarQuant")
            if "_"+layer.output[0] in inputs and is_quant:
                prev_layers = self.model.find_direct_predecessors(layer)
                if prev_layers is not None:
                    for prv in prev_layers:
                        prev.append(prv)
                elif prev_layers is None and "global_in" in layer.input[0]:
                    # if the previous layer is not found, it means that the input is the global input
                    # so we add the global input to the list of previous layers
                    prev.append(self.init.net_input)
            elif "_"+layer.output[0] in inputs and not is_quant:
                # save the Reader node
                prev.append(layer)

        # return the list of previous Reader node if not empty,
        # else return None
        return prev if prev else None

    @staticmethod
    def chw(shape):
        """(channels, height, width) of a tensor shape: N,C,H,W, or N,F (or F,1), read as 1,1,F."""
        if len(shape) == 4:
            return tuple(shape[1:])
        if len(shape) == 2:
            if shape[0] in (1, -1):
                return 1, 1, shape[1]
            if shape[1] in (1, -1):
                return 1, 1, shape[0]
        raise NotImplementedError(f"tensor shape {list(shape)} is not supported")

    def get_my_size(self, spec_node = None):

        ap_fixed_COEFF_tot = ""
        ap_fixed_COEFF_int = ""
        selector_COEFF = ""

        

        # Access the fields of a particular layer, e.g., "Sigmoid_0"
        if spec_node:
            layer_data = self.json_file[spec_node]
        else:
            layer_data = self.json_file[self.name]

        # Extract the values from the "INPUT" and "OUTPUT" arrays
        
        if layer_data.get("INPUT", [None, None]):
            input_values = layer_data.get("INPUT", [None, None])
        else:
            input_values = [None, None]

        if layer_data.get("OUTPUT", [None, None]):
            output_values = layer_data.get("OUTPUT", [None, None])
        else:
            output_values = [None, None]

        if layer_data.get("COEFF", [None, None]):
            coeff_values = layer_data.get("COEFF", [None, None])
        else:
            coeff_values = [None, None]


        # Save the values into separate variables
        ap_fixed_INP_tot, ap_fixed_INP_int = input_values
        ap_fixed_OUT_tot, ap_fixed_OUT_int = output_values
        ap_fixed_COEFF_tot, ap_fixed_COEFF_int = coeff_values

        


        
        

        return ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot
    

    def get_MAC_size(self):
        return 32,16

    def prev_out_bits(self):
        """Bit width of the stream this layer reads: the output type of the layer before it."""
        key = str(self.init.net_input) if self.is_Input_prev() else self.prev_layers[0].name
        return self.json_file[key]["OUTPUT"][0]


    def is_Input_prev(self):
        for inp in self.node.input:
            
            if "_"+str(inp) == str(self.init.net_input):
                return True
            else:
                predecessors = self.model.find_direct_predecessors(self.node)
                for pred in predecessors:
                    if "Quant" in pred.op_type:
                        for inputs in pred.input:
                            if "_"+str(inputs) == str(self.init.net_input):
                                return True
                
            
        return False
    

    