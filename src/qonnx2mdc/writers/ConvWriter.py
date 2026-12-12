# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:  
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import math
import re
import os
import shutil
import numpy as np
from onnx import helper


from .HLSWriter import STREAM_WORD_H, HLSWriter, type_tag


def group_weights_hwc(weights, group):
    """Reorder ONNX Conv weights [Co, Ci/group, kh, kw] to [Ci, kh, kw, Co/group].

    Input channel ci belongs to group g = ci // (Ci/group) and only feeds the
    Co/group outputs of that group, so its weight item holds just those weights.
    With group=1 this is the plain [Ci, kh, kw, Co] order.
    """
    co, ci_per_group, kh, kw = weights.shape
    co_per_group = co // group
    out = np.zeros((ci_per_group * group, kh, kw, co_per_group))
    for g in range(group):
        group_weights = weights[g * co_per_group:(g + 1) * co_per_group]    # [Co/group, Ci/group, kh, kw]
        out[g * ci_per_group:(g + 1) * ci_per_group] = group_weights.transpose(1, 2, 3, 0)
    return out

#buffers
# weights this narrow or narrower are multiplied in LUTs (BIND_OP impl=fabric), not in DSPs
FABRIC_MAX_WEIGHT_BITS = 4


def raw_rom(name, values, coeff, types, packed=False):
    """C declaration of a ROM of `values` in the fixed-point type `coeff` (its typedef is in `types`), stored
    as the raw bits in plain integers, rounded half to even and saturated as the AP_RND_CONV, AP_SAT cast of a
    literal does; the actor reads a value with from_raw<coeff>(...) (stream_width_convert.h). An initializer
    of ap_fixed literals made g++ run out of memory on the 1.28 M coefficients of a 1000-class classifier.
    packed: each row is instead the bytes of its whole word, lanes of `bits` bits side by side, lane 0 in the
    low bits; the actor copies byte j to bits 8j..8j+7 of the word."""
    m = re.search(r"typedef\s+ap_(u?)fixed<\s*(\d+)\s*,\s*(-?\d+)\s*,\s*AP_RND_CONV\s*,\s*AP_SAT\s*>\s*" + coeff + r"\s*;",
                  types)
    assert m, f"no ap_fixed<W, I, AP_RND_CONV, AP_SAT> typedef for {coeff}"
    unsigned, bits, integer = m.group(1) == "u", int(m.group(2)), int(m.group(3))
    lo, hi = (0, 2 ** bits - 1) if unsigned else (-2 ** (bits - 1), 2 ** (bits - 1) - 1)
    raw = np.clip(np.round(np.asarray(values, dtype=np.float64) * 2.0 ** (bits - integer)), lo, hi).astype(np.int64)
    if packed:
        # each row as the bits of its word (lane 0 in the low bits), in bytes: a ROM of 4-bit weights in chars
        # kept 8 bits per weight (HLS does not trim them), 1622 BRAM18 in the 224x224 test design instead of ~1200
        nbytes = (raw.shape[1] * bits + 7) // 8
        rows = []
        for r in raw:
            word = 0
            for i, v in enumerate(r):
                word |= (int(v) & (2 ** bits - 1)) << (i * bits)
            rows.append(word.to_bytes(nbytes, "little"))
        text = ",\n".join("\t{" + ", ".join(str(b) for b in r) + "}" for r in rows)
        return (f"\tstatic const unsigned char {name}[{len(rows)}][{nbytes}] = {{\n{text}}};\n"
                f"#pragma HLS ARRAY_RESHAPE variable={name} complete dim=2\n")
    ctype = next(c for b, c in [(8, "char"), (16, "short"), (32, "int"), (64, "long long")] if bits <= b)
    ctype = ("unsigned " if unsigned else "signed ") + ctype
    text = ",\n".join("\t{" + ", ".join(str(v) for v in r) + "}" for r in raw)
    return (f"\tstatic const {ctype} {name}[{raw.shape[0]}][{raw.shape[1]}] = {{\n{text}}};\n"
            f"#pragma HLS ARRAY_RESHAPE variable={name} complete dim=2\n")


# DSP packing of two products (two output channels, one shared activation): the DSP48E2 multiplies the
# activation (B port, up to 18 bits) by w1 * 2^shift + w0, formed in its 27-bit pre-adder. The shift is
# PACK_SHIFT for weights of up to 4 bits, else 26 - weight bits (18 for 8-bit weights), so that w1 * 2^shift
# + w0 fits 27 signed bits; each field holds a signed sum below 2^(shift - 1). When the products of a window
# word do not fit one field, they are summed in chunks (one DSP cascade each), split, and added in fabric.
PACK_SHIFT = 22


def fixed_type(types, name):
    """(signed, width, fraction bits, wraps) of the ap_[u]fixed typedef `name` in a my_types header."""
    m = re.search(r"typedef\s+ap_(u?)fixed<\s*(\d+)\s*,\s*(-?\d+)\s*(,[^>]*)?>\s*" + name + r"\s*;", types)
    assert m, f"no ap_fixed typedef for {name}"
    w, i = int(m.group(2)), int(m.group(3))
    return m.group(1) != "u", w, w - i, "AP_SAT" not in (m.group(4) or "")


def can_pack(types, act, coeff, products):
    """(shift, chunk) of a pe that packs two products per DSP, or None. The packed pe gives the same ACT_mac
    sums as the fabric pe: each product is exact in ACT_mac (enough fraction bits, so the per-product cast
    drops nothing), ACT_mac wraps (the sum mod 2^width does not depend on how it is formed), and the sum of
    `chunk` products fits in a packed field. chunk is at most `products`; chunk == products is one cascade."""
    sa, wa, fa, _ = fixed_type(types, act)
    sc, wc, fc, _ = fixed_type(types, coeff)
    _, _, fm, wraps = fixed_type(types, "ACT_mac")
    if not (wraps and fm >= fa + fc and wa + (not sa) <= 18 and sc and wc <= 24):
        return None
    shift = min(PACK_SHIFT, 26 - wc)
    top = (wa - sa) + (wc - sc)                   # every product magnitude is at most 2^top
    chunk = ((1 << (shift - 1)) - 1) >> top       # chunk * 2^top < 2^(shift - 1): the low field never overflows
    return (shift, min(chunk, products)) if chunk else None


class ConvWriter(HLSWriter):

    def __init__(self, node, model, init, json_file, types_file, sizes_file):

        # recover data from reader node
        self.recover_data_from_reader(node, model, init, json_file)

        
        # ONNX defaults
        pads = [0, 0, 0, 0]
        group = 1
        stride = [1, 1]
        dilations = [1, 1]
        auto_pad = "NOTSET"
        kernel_shape = list(model.get_initializer(node.input[1]).shape[2:])

        for attr in node.attribute:
            if attr.name == "pads":
                pads = helper.get_attribute_value(attr)
            elif attr.name == "strides":
                stride = helper.get_attribute_value(attr)
            elif attr.name == "kernel_shape":
                kernel_shape = helper.get_attribute_value(attr)
            elif attr.name == "group":
                group = helper.get_attribute_value(attr)
            elif attr.name == "dilations":
                dilations = helper.get_attribute_value(attr)
            elif attr.name == "auto_pad":
                auto_pad = helper.get_attribute_value(attr).decode()

        # the line buffer pads top and bottom (left and right) by the same amount, without dilation
        if auto_pad != "NOTSET":
            raise NotImplementedError(f"{node.name}: auto_pad {auto_pad} is not supported, use explicit pads")
        if pads[0] != pads[2] or pads[1] != pads[3]:
            raise NotImplementedError(f"{node.name}: asymmetric pads {list(pads)} are not supported")
        if any(d != 1 for d in dilations):
            raise NotImplementedError(f"{node.name}: dilations {list(dilations)} are not supported")


        # recover hyperparameters
        self.stride = stride
        self.kernel = kernel_shape
        self.padding = pads
        self.group = group
        self.dilation = dilations
        self.types_file = types_file
        self.sizes_file = sizes_file

        
        

        # recover parameters
        #self.parameters = self.node.parameters
        

# -----------------------------------------------------
# METHODS FOR GENERATING CAL FILES
    
    # write CAL files for this layer
    def write_CAL(self, path):

        # lists containing inputs and output of the layer
        input_list = []
        output_list = []

        

        input_list.append("input_0")
        output_list.append("output_0")
        

        # add conv parameters
        input_list.append("weight_" + self.name)
        input_list.append("bias_" + self.name)

        self.write_id_file_CAL( input_list, output_list, path)

        # buffer creation:
        actor_name = "line_buffer_" + self.name

        input_buffer = "input_0"
        output_buffer = "output_0"

        self.write_line_buffer_file_CAL(actor_name, input_buffer, output_buffer, path )

        # weight CAL creation:
        
        actor_name = "weight_" + self.name 
        output_actor_name = "weight_" + self.name + "_r"

        self.write_parameter_file_CAL(actor_name, output_actor_name, path)

        # bias CAL creation:
        actor_name = "bias_" + self.name 
        output_actor_name = "bias_" + self.name +"_r"

        self.write_parameter_file_CAL(actor_name, output_actor_name, path)

    # write a CAL file related to the layer
    def write_id_file_CAL(self, input_list, output_list, path):
    
        sufix = "_V"

        node_name = self.name

        
        ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()


        # initializations of the variables that will contain
        # inputs and outputs templates of the layer
        inputs_actor = ""
        outputs_actor = ""

        # template to be filled
        template = \
"""package actors;

actor pe_{}()
    {}

    ==>
    {} :
end"""

        
        # input template to be filled
        template_input = \
"""
    int(size={}) {}"""
        
        # input template to be filled for weights and biases
        template_input_wb = \
"""
    int(size={}) {}_r"""

        # output template to be filled
        template_output = \
"""     
    int(size={}) {}"""

        # initialized for avoiding errors:

        

        # recover n_filters of Conv
        n_filters = self.init.parameters_values[self.parameters[0]].shape[0]

        # add all the inputs of the layer
        #   "replace" is used to delete the "_ConvX" after the name of weight and, eventually, bias
        for index,elem in enumerate(input_list):
            
            # input
            if(elem.replace("_" + node_name,"") != "weight" and elem.replace("_" + node_name,"") != "bias"):

                inputs_actor += template_input.format(ap_fixed_INP_tot, elem.replace("_" + node_name,""))

                # add comma if not last element
                if(index != len(input_list)-1):

                    inputs_actor += ","

            # parameters
            elif(elem.replace("_" + node_name,"") == "weight" or elem.replace("_" + node_name,"") == "bias"):

                
                n_bits =  ap_fixed_COEFF_tot * n_filters

                # a weight item carries only the Co/group weights of one group
                if elem.replace("_" + node_name,"") == "weight":
                    n_bits //= self.group

                inputs_actor += template_input_wb.format(n_bits, elem)


                if (index != len(input_list) - 1):
                    inputs_actor += ","


        # add the output size with mac parameters
        for elem in output_list:

            outputs_actor += template_output.format(ap_fixed_OUT_tot, elem)


        # template merging and creation of the content file
        content_file = template.format(node_name, inputs_actor, outputs_actor)

        # file name
        name_file = "pe_" +self.name + ".cal"

        # file creation
        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    # write a CAL file for the line buffer of the layer
    
    def write_line_buffer_file_CAL(self, buff_name, input_name, output_name, path):

        ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()

        template = \
"""package actors;

actor {}()

        int(size={}) {}

        ==>

        int(size={}) {} :
end"""

        
        # contenuto del file
        content_file = template.format(buff_name ,
                                    ap_fixed_INP_tot, input_name,
                                    ap_fixed_INP_tot, output_name)

        # nome del file
        name_file = buff_name + ".cal"

        # creazione del file
        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)


    # write a CAL file for every parameter found in the layer
    def write_parameter_file_CAL(self, actor_name, output_name, path):

        template = \
"""package actors;

actor {}()

        ==>

        int(size={}) {} :
end"""

        ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()

        # recover number of filters from weights shape
        n_filters = self.init.parameters_values[self.parameters[0]].shape[0]


        n_bits = ap_fixed_COEFF_tot * n_filters

        # a weight item carries only the Co/group weights of one group
        if actor_name.startswith("weight_"):
            n_bits //= self.group

        # contenuto del file
        content_file = template.format(actor_name, n_bits, output_name)

        # nome del file
        name_file = actor_name + ".cal"

        # creazione del file
        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

#-----------------------------------------------------
# METHODS FOR GENERATING HLS FILES

    # generate HLS files
    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)

        self.generate_conv_h_HLS(path)

        self.generate_conv_ccp_HLS(path)

        self.generate_parameters_h_HLS(path)

        self.generate_weight_h_HLS(path)

        self.generate_weight_ccp_HLS(path)

        self.generate_bias_h_HLS(path)

        self.generate_bias_ccp_HLS(path)

        self.generate_line_buffer_h_HLS(path)

        self.generate_line_buffer_ccp_HLS(path)

        self.generate_my_types_h(path)

        self.generate_my_hls_video_h(path)

        #self.generate_my_Input_types_h(path)


        
    # generate layer_size_X.h file
    def generate_layer_sizes_h_HLS(self, path):
        template = """
    #define in_s_d_AAA {}
    #define in_s_h_AAA {}
    #define in_s_w_AAA {}
    #define out_s_d_AAA {}
    #define out_s_h_AAA {}
    #define out_s_w_AAA {}

    #define kern_s_k_AAA {}
    #define kern_s_d_AAA {}
    #define kern_s_h_AAA {}
    #define kern_s_w_AAA {}

    #define stride_h_AAA {}
    #define stride_w_AAA {}

    #define pad_h_AAA {}
    #define pad_w_AAA {}

    #define group_c_AAA {}
    #define in_s_d_group_c_AAA {}
    #define out_s_d_group_c_AAA {}
    """

        content_file = """
    #ifndef LAYER_SIZES_AAA_H
    #define LAYER_SIZES_AAA_H

    #define in_s_d_AAA {}
    #define in_s_h_AAA {}
    #define in_s_w_AAA {}
    #define out_s_d_AAA {}
    #define out_s_h_AAA {}
    #define out_s_w_AAA {}

    #define kern_s_k_AAA {}
    #define kern_s_d_AAA {}
    #define kern_s_h_AAA {}
    #define kern_s_w_AAA {}

    #define stride_h_AAA {}
    #define stride_w_AAA {}

    #define pad_h_AAA {}
    #define pad_w_AAA {}

    #define group_c_AAA {}
    #define in_s_d_group_c_AAA {}
    #define out_s_d_group_c_AAA {}

    #endif
    """

        # Generate layer identifier
        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("AAA", "c" + number)
        template = template.replace("AAA", "c" + number)

        # Input/output dimensions
        in_d, in_h, in_w = self.isizes[1:]
        out_d, out_h, out_w = self.osizes[1:]

        # Group dimensions
        G = self.group

        assert G > 0, "Conv group must be positive"
        assert in_d % G == 0, "Input channels must be divisible by groups"
        assert out_d % G == 0, "Output channels must be divisible by groups"

        Cig = in_d // G
        Cog = out_d // G

        # Weight dimensions (kern_k stays Co: the bias item carries all Co values)
        kern_k = out_d
        kern_d = in_d
        kern_h, kern_w = self.kernel

        # Stride and padding
        stride_h, stride_w = self.stride
        pad_h, pad_w = self.padding[0:2]

        # Arguments shared by both templates
        layer_args = (
            in_d, in_h, in_w,
            out_d, out_h, out_w,
            kern_k, kern_d, kern_h, kern_w,
            stride_h, stride_w,
            pad_h, pad_w
        )

        content_file = content_file.format(
            *layer_args,
            G, Cig, Cog
        )

        template = template.format(*layer_args, G, Cig, Cog)

        name_file = "layer_sizes_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

        with open(os.path.join(path, self.sizes_file), "a") as new_file:
            new_file.write(template)

    # generate X.h file
    def generate_conv_h_HLS(self, path):

        content_file = \
"""
#ifndef AAA_H
#define AAA_H
    #include <hls_stream.h>
    #include "my_types_AAA.h"
    #include "layer_sizes_AAA.h"
    using namespace hls;
    void pe_AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0, stream <WEIGHT_ITEM_BBB> &weight_AAA_r, stream <KERN_ITEM_BBB> &bias_AAA_r);
#endif
"""

        # fill the template
        content_file = content_file.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))

        content_file = content_file.replace("BBB", "c" + number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))                
            

        # create file
        name_file = "pe_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    # generate X.ccp file
    def generate_conv_ccp_HLS(self, path):

        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "my_types_AAA.h"
#include "layer_sizes_AAA.h"
#include "pe_AAA.h"
using namespace hls;

void mac_AAA(ACT_mac* out_val, ACT_CCC* current, COEFF_BBB* kern);
void rotate_AAA(ACT_mac* out_val, ITER step);

 
void pe_AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0, stream <WEIGHT_ITEM_BBB> &weight_AAA_r, stream <KERN_ITEM_BBB> &bias_AAA_r){
	#pragma HLS INTERFACE ap_ctrl_none port=return
    #pragma HLS aggregate variable=weight_AAA_r
    #pragma HLS aggregate variable=bias_AAA_r
	
	ITER pout;
	ITER hout;
	ITER wout;
	
	ITER g;
	ITER j;
	ITER hkern;
	ITER wkern;

	ITER init_idx;
	ITER wr_idx;
	
	ACT_CCC current;
	KERN_ITEM_BBB current_bias;
	#pragma HLS ARRAY_PARTITION variable=current_bias.w complete dim=1
	WEIGHT_ITEM_BBB current_kern;
	#pragma HLS ARRAY_PARTITION variable=current_kern.w complete dim=1
	ACT_mac out_val[out_s_d_BBB];
    #pragma HLS ARRAY_PARTITION variable=out_val dim=1 complete
	

	for(hout=0; hout<out_s_h_BBB; hout++){
		for(wout=0; wout<out_s_w_BBB; wout++){
			
			bias_AAA_r.read(current_bias);
			Loop_init:for(init_idx=0; init_idx < out_s_d_BBB; init_idx++){
				#pragma HLS UNROLL
				out_val[init_idx] = (ACT_mac) current_bias.w[init_idx];
			};
			
			Loop_conv:for(hkern=0; hkern < kern_s_h_BBB ; hkern++){
				for(wkern=0; wkern < kern_s_w_BBB; wkern++){
					// input channel g*in_s_d_group_c + j feeds only the outputs of group g
					Loop_group:for(g=0; g < group_c_BBB; g++){
						Loop_read:for(j=0; j < in_s_d_group_c_BBB; j++){
							input_0.read(current);
							weight_AAA_r.read(current_kern);	//current_kern = weight[g*Cig + j][hkern][wkern][:]
							mac_AAA(out_val, &current, current_kern.w);
							// the outputs of the next group move to the front: after all groups,
							// a full turn puts every channel back in place
							if (j == in_s_d_group_c_BBB - 1) rotate_AAA(out_val, out_s_d_group_c_BBB);
						}
					}
				}
			}
			
			// write from the front and shift: no runtime index into out_val
			Loop_wr:for(wr_idx=0; wr_idx < out_s_d_BBB; wr_idx++){
				output_0.write((ACT_BBB)out_val[0]);
				rotate_AAA(out_val, 1);
			}
		}
	}
}
	
// the current group's outputs are always at the front of out_val: fixed indices, no mux
void mac_AAA(ACT_mac* out_val, ACT_CCC* current, COEFF_BBB* kern){
	#pragma HLS INLINE
	Inner_loop:for(ITER k=0; k < out_s_d_group_c_BBB; k++){
			#pragma HLS UNROLL
			// native widths: an 8x8 bit product, not a 32x32 one
			ACT_mac prod = *current * kern[k];
FABRIC			out_val[k] += prod;
	}
}

// rotate out_val left by step positions: each register takes the value of a fixed neighbour
void rotate_AAA(ACT_mac* out_val, ITER step){
	#pragma HLS INLINE
	ACT_mac head[out_s_d_BBB];
	Loop_save:for(ITER i=0; i < out_s_d_BBB; i++){
		#pragma HLS UNROLL
		head[i] = out_val[i];
	}
	Loop_shift:for(ITER i=0; i < out_s_d_BBB; i++){
		#pragma HLS UNROLL
		out_val[i] = head[(i + step) % out_s_d_BBB];
	}
}

"""

        # fill the template
        content_file = content_file.replace("AAA", self.name)

        # a product with a narrow weight costs a few LUTs: keep the DSPs for wide ones
        # shortcut: fixed threshold on the weight width, make it a backend option if a model needs another
        _, _, _, _, _, coeff_tot = self.get_my_size()
        fabric = "\t\t\t#pragma HLS BIND_OP variable=prod op=mul impl=fabric\r\n" if int(coeff_tot) <= FABRIC_MAX_WEIGHT_BITS else ""
        content_file = content_file.replace("FABRIC", fabric)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))

        content_file = content_file.replace("BBB", "c" + number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))                
            
        name_file = "pe_{}.cpp".format(self.name)

        # generate file
        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    def write_parallel_line_buffer(self, path_cal, path_cpp, s, replays):
        """Rewrite the line buffer of this Conv for the parallel design (IMPROVEMENTS.md, step 3d).

        Input: words of S channels of one pixel. Output: per output pixel, `replays` times the Ci/S window
        words, each holding the K_h x K_w x S window of S channels, value (kh, kw, l) at lane
        (kh * K_w + kw) * S + l, lane 0 in the low bits. Rows are kept as a ring of K_h + stride_h slots and columns
        in K_w banks, so that the K_h * K_w words of a window are read in one cycle. One pipelined loop can
        send a window word and read an input word in the same cycle: the stride_h extra row slots let the reads run
        up to stride_h rows ahead of the window, and the read is non-blocking, so the producer is never held up
        by a burst of window words. Cycles per image: about max(input words, window words).
        """
        n, t = self.name, type_tag(self.name)
        a = {x.name: helper.get_attribute_value(x) for x in self.node.attribute}
        kh, kw = a["kernel_shape"]
        ci = self.model.get_tensor_shape(self.node.input[0])[1]
        assert ci % s == 0, f"{n}: S = {s} does not divide {ci} input channels"
        act = "ACT_in" if self.is_Input_prev() else "ACT_" + type_tag(self.prev_layers[0].name)
        word, window = f"WORD{s}_{act}", f"WINDOW_{n}"
        lb = "line_buffer_" + n.replace("MaxPool", "mp")         # the line buffer actor of a MaxPool is line_buffer_mp_N
        # counters as narrow as their largest value: as int, every compare of two positions was a 32-bit carry
        # chain, and th -> hin compare -> cw was the critical path (14 logic levels) of the routed 224x224 test design
        ih, iw = self.model.get_tensor_shape(self.node.input[0])[2:]
        oh, ow = self.model.get_tensor_shape(self.node.output[0])[2:]
        hp, wp = ih + 2 * self.padding[0], iw + 2 * self.padding[1]
        sh, sw = self.stride
        cw_n, reps = ci // s, replays * (ci // s)
        u = lambda top: f"ap_uint<{max(1, int(top).bit_length())}>"      # holds 0 .. top
        # ring of K_h + stride_h row slots: the reads run up to stride_h rows past the window, all the rows the next
        # window row needs. With one spare slot, a stride-2 line buffer read its second new row while sending
        # nothing, and the burst of window words starved the next stage: 140 k instead of 110 k cycles per
        # 224x224 image on the board (Conv_4 and Conv_10 in the RTL simulation)
        rows = kh + sh
        # c, k_n, wout_n, cbank_n, caddr and caddr1 run one window word ahead and give ran[b], the read address of
        # each bank for the next word; this moves them one word on. The cases are chosen by the flags cl, kl, wl
        # (c, k_n, wout_n at their last value, registers set one step ahead), and ran moves by + 1, back to the
        # pixel's base pb[b], or to the next pixel's base: computed from compares, selects and two adds of k_n,
        # wout_n, caddr and c in one chain it was 4.4 to 5.0 ns at a 3.3 ns HLS target
        ahead = lambda ind: "\n".join(ind + l for l in f"""{{
	const bool c0 = cl, k0 = kl, w0 = wl;                    // k0 implies c0: the pixel's words are R x CW
	if (!c0) {{
		for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
			ran[b] = ran[b] + 1;
		}}
	}} else if (!k0) {{
		for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
			ran[b] = pb[b];
		}}
	}} else if (!w0) {{
		// the wrap is chosen from the old bank against constants, in parallel with the adds; bank b is below
		// the new first bank cbank_n + d when cbank_n > b - d
		const bool two = cbank_n >= {2 * kw} - stride_w_{t}, one = cbank_n >= {kw} - stride_w_{t};
		const {addr} na = caddr + (two ? 2 * CW : one ? CW : 0), na1 = caddr1 + (two ? 2 * CW : one ? CW : 0);
		for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
			const bool lo = two ? (int)cbank_n > b - (stride_w_{t} - {2 * kw})
			              : one ? (int)cbank_n > b - (stride_w_{t} - {kw}) : (int)cbank_n > b - stride_w_{t};
			pb[b] = lo ? na1 : na;
			ran[b] = lo ? na1 : na;
		}}
		cbank_n = cbank_n + (two ? stride_w_{t} - {2 * kw} : one ? stride_w_{t} - {kw} : stride_w_{t});
		caddr = na; caddr1 = na1;
	}} else {{
		cbank_n = 0; caddr = 0; caddr1 = CW;
		for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
			pb[b] = 0;
			ran[b] = 0;
		}}
	}}
	cl = c0 ? CW == 1 : c == CW - 2;
	if (c0) c = 0; else c++;
	kl = k0 ? {replays} * CW == 1 : k_n == {replays} * CW - 2;
	if (k0) k_n = 0; else k_n++;
	if (k0) {{
		wl = w0 ? out_s_w_{t} == 1 : wout_n == out_s_w_{t} - 2;
		if (w0) wout_n = 0; else wout_n++;
	}}
}}""".split("\n")).replace(ind + "#pragma", "#pragma")
        addr = f"ap_uint<{max(1, int((wp // kw + 2) * cw_n).bit_length())}>"

        types_path = os.path.join(path_cpp, f"my_types_{n}.h")
        types = open(types_path).read()
        i = types.rindex("#endif")
        open(types_path, "w").write(types[:i] + f"""    #include <ap_int.h>
    typedef ap_uint<{s} * {act}::width> {word};
    typedef ap_uint<{kh * kw * s} * {act}::width> {window};     // K_h x K_w x S values
""" + types[i:])
        shutil.copy(STREAM_WORD_H, os.path.join(path_cpp, "stream_width_convert.h"))
        with open(os.path.join(path_cpp, f"{lb}.h"), "w") as f:
            f.write(f"""#ifndef {lb.upper()}_H
#define {lb.upper()}_H
    #include <hls_stream.h>
    #include "my_types_{n}.h"
    #include "layer_sizes_{n}.h"
    using namespace hls;
    void {lb}(stream<{word}> &input_0, stream<{window}> &output_0);
#endif
""")
        with open(os.path.join(path_cpp, f"{lb}.cpp"), "w") as f:
            f.write(f"""#include "stream_width_convert.h"
#include "{lb}.h"

// {s} channels per input word; per output pixel {replays} x {ci // s} window words of {kh}x{kw}x{s} values.
// One pipelined loop over the image. Each cycle it sends a window word when the window of the current output
// pixel is complete, and in the same cycle it reads one input word if one is there (non-blocking; a padding
// position stores 0 and reads nothing) and the read stays within {sh} row(s) past the window (the stride):
// rows are kept in a ring of {rows} slots, so the rows being read never overwrite a window row and the
// reads for the next window row overlap the sends of this one.
// Column x of a row is kept in bank x % K_w at address x / K_w; banks and addresses are counters,
// so the loop has no division.
void {lb}(stream<{word}> &input_0, stream<{window}> &output_0) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
	const int CW = {ci // s};                                  // words per pixel
	const int HP = in_s_h_{t} + 2 * pad_h_{t};                 // padded size
	const int WP = in_s_w_{t} + 2 * pad_w_{t};
	const int READS = HP * WP * CW;                            // read positions, padding included
	const int SENDS = out_s_h_{t} * out_s_w_{t} * {replays} * CW;
	// column address and channel word in one index, address x CW + word: kept as additions, no multiply (the
	// multiply-add of the window address was the critical path once the send became conditional, 4.8 ns)
	{word} buf[{rows}][{kw}][(WP + {kw - 1}) / {kw} * CW];
#pragma HLS ARRAY_PARTITION variable=buf dim=1 complete
#pragma HLS ARRAY_PARTITION variable=buf dim=2 complete
#pragma HLS DEPENDENCE variable=buf intra false
// a window word is loaded at least 2 iterations after the store of its last value (the send decides from
// the read position of the previous iteration, hin_d and win_d): HLS may overlap a store with the next load.
// Without the pragma the non-blocking send gave II = 2; with "inter false" a window read the word stored in
// the iteration before, still unwritten (X in the RTL simulation)
#pragma HLS DEPENDENCE variable=buf inter RAW distance=2 true
	{u(hp)} hin = 0; {u(wp)} win = 0; {u(cw_n)} cw = 0; {u(rows - 1)} slot = 0; {u(hp * wp * cw_n)} reads = 0;   // next input position and word, row slot of hin
	{u(kw)} wbank = 0; {u((wp // kw + 1) * cw_n)} waddr = 0;   // bank of column win, its address x CW
	{u(kh - 1 + oh * sh)} th = {kh - 1}; {u(kw - 1 + ow * sw)} tw = {kw - 1};   // last position of the current window
	{u(kh - 1 + (oh + 1) * sh)} thr = {kh - 1} + stride_h_{t};    // th + stride_h, the last row the reads may reach: a register, not an add before the compare
	{u(kw - 1)} cbank = 0;                                     // bank of its first column
	// bank of window column j, (cbank + j) % K_w, a register each: computed from cbank (add, compare, select
	// before the bank mux) it was the next critical path, 4.1 ns at a 3.3 ns target
	{u(kw - 1)} bsel[{kw}] = {{{', '.join(str(j) for j in range(kw))}}};
#pragma HLS ARRAY_PARTITION variable=bsel complete
	// row slot of each window row, a register each: computed from one first-row slot (add, compare, select
	// before the row mux) it was the critical path of the stride-2 line buffers, 4.9 ns
	{u(rows - 1)} wrow[{kh}] = {{{', '.join(str(i) for i in range(kh))}}};
#pragma HLS ARRAY_PARTITION variable=wrow complete
	{addr} caddr = 0, caddr1 = CW;        // address x CW of its first column in banks >= cbank, and in banks < cbank
	{u(ow)} wout = 0; {u(reps)} k = 0; {u(cw_n)} c = 0; {u(oh * ow * reps)} sent = 0;   // output column, word of the pixel, its channel word
	{u(hp)} hin_d = 0; {u(wp)} win_d = 0;                      // hin and win one iteration before
	// row hin and column win are padding, registers set when hin and win move: computed from hin and win (HLS made
	// the range check a subtract and a compare before the store) it was the critical path, 3.9 ns at 3.3
	bool prow = pad_h_{t} > 0, pcol = pad_w_{t} > 0;
	// read address of each bank, a register: ra[b] for the window word being sent, ran[b] for the next one, and a
	// send moves ra to ran. When the send's success chose c and the address add of the next load, that was the
	// routed critical path of the line buffers (write handshake to BRAM address, 7 to 10 logic levels, WNS
	// -0.241 ns at 4 ns), closed only by post-route phys_opt. pb[b] is the address of the next word's pixel
	// (channel word 0) in bank b. Whether bank b is below the first window bank cbank is compared against
	// constants when the pixel moves: as a compare of a 32-bit int cbank in front of the bank address select it was
	// the routed critical path of the line buffers (15 logic levels, 4.9 ns)
	{addr} ra[{kw}] = {{{', '.join(['0'] * kw)}}}, ran[{kw}] = {{{', '.join(['0'] * kw)}}}, pb[{kw}] = {{{', '.join(['0'] * kw)}}};
#pragma HLS ARRAY_PARTITION variable=ra complete
#pragma HLS ARRAY_PARTITION variable=ran complete
#pragma HLS ARRAY_PARTITION variable=pb complete
	{u(reps)} k_n = 0; {u(ow)} wout_n = 0; {u(kw - 1)} cbank_n = 0;   // k, wout and cbank of the next word
	bool cl = CW == 1, kl = {replays} * CW == 1, wl = out_s_w_{t} == 1;   // c, k_n, wout_n at their last value
{ahead("	")}
	while (reads < READS || sent < SENDS) {{
#pragma HLS PIPELINE II=1
		const bool ready = hin_d > th || (hin_d == th && win_d > tw);   // window complete, stored >= 2 iterations ago
		hin_d = hin; win_d = win;
		if (sent < SENDS && ready) {{
			// each row slot and bank is read once, at a constant index: a bank picked by a counter would get
			// K reads per cycle and HLS would copy the memory K times; the counters only steer the registers
			{word} v[{rows}][{kw}];
#pragma HLS ARRAY_PARTITION variable=v complete dim=0
			for (int r = 0; r < {rows}; r++) {{
#pragma HLS UNROLL
				for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
					v[r][b] = buf[r][b][ra[b]];
				}}
			}}
			{window} wd;
			for (int i = 0; i < {kh}; i++) {{
#pragma HLS UNROLL
				const int row = wrow[i];
				for (int j = 0; j < {kw}; j++) {{
#pragma HLS UNROLL
					wd.range(((i * {kw} + j) + 1) * {s} * {act}::width - 1, (i * {kw} + j) * {s} * {act}::width) = v[row][bsel[j]];
				}}
			}}
			// non-blocking: while the next stage holds the window words back, the reads go on (up to stride_h rows
			// ahead); a blocking write stopped the whole loop, reads too: 140 k instead of 110 k cycles per
			// 224x224 image on the board, the stride-2 Conv_4 held back by the width converter after its pe
			if (output_0.write_nb(wd)) {{
				sent++;
				if (k < {replays} * CW - 1) k++;
				else {{
					k = 0;
					if (wout < out_s_w_{t} - 1) {{
						wout++; tw += stride_w_{t};
						// the wrap is chosen from the old bank against constants, in parallel with the add: an add
						// then two compare-subtract steps was the 4.4 ns critical path at a 3.3 ns target
						const bool two = cbank >= {2 * kw} - stride_w_{t}, one = cbank >= {kw} - stride_w_{t};
						const int nc = cbank + (two ? stride_w_{t} - {2 * kw} : one ? stride_w_{t} - {kw} : stride_w_{t});
						cbank = nc;
						for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
							const int bj = nc + b;
							bsel[b] = bj >= {kw} ? bj - {kw} : bj;
						}}
					}} else {{
						wout = 0; tw = {kw - 1}; cbank = 0; th += stride_h_{t}; thr += stride_h_{t};
						for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
							bsel[b] = b;
						}}
						for (int i = 0; i < {kh}; i++) {{
#pragma HLS UNROLL
							wrow[i] += wrow[i] >= {2 * rows} - stride_h_{t} ? stride_h_{t} - {2 * rows}
							         : wrow[i] >= {rows} - stride_h_{t} ? stride_h_{t} - {rows} : stride_h_{t};
						}}
					}}
				}}
				for (int b = 0; b < {kw}; b++) {{
#pragma HLS UNROLL
					ra[b] = ran[b];
				}}
{ahead("				")}
			}}
		}}
		if (reads < READS && hin <= thr) {{
			const bool pad = prow || pcol;
			{word} x = 0;
			if (pad || input_0.read_nb(x)) {{
				buf[slot][wbank][waddr + cw] = x;
				reads++;
				if (cw < CW - 1) cw++;
				else {{
					cw = 0;
					if (win < WP - 1) {{
						pcol = win < pad_w_{t} - 1 || win >= pad_w_{t} + in_s_w_{t} - 1;   // of win + 1, compared on win
						win++;
						if (wbank < {kw - 1}) wbank++; else {{ wbank = 0; waddr += CW; }}
					}} else {{
						prow = hin < pad_h_{t} - 1 || hin >= pad_h_{t} + in_s_h_{t} - 1;   // of hin + 1
						pcol = pad_w_{t} > 0;
						win = 0; wbank = 0; waddr = 0; hin++;
						if (slot == {rows - 1}) slot = 0; else slot++;
					}}
				}}
			}}
		}}
	}}
}}
""")
        cal_path = os.path.join(path_cal, f"{lb}.cal")
        cal = open(cal_path).read()
        bits = int(re.search(r"int\(size=(\d+)\) input_0", cal).group(1))
        cal = re.sub(r"int\(size=\d+\) input_0", f"int(size={bits * s}) input_0", cal)
        cal = re.sub(r"int\(size=\d+\) output_0", f"int(size={bits * kh * kw * s}) output_0", cal)
        open(cal_path, "w").write(cal)

    def write_parallel_pe(self, path_cal, path_cpp, s, p):
        """Rewrite the pe, weight and bias actors of this Conv for the parallel design (IMPROVEMENTS.md, step 3e).

        The pe reads the window words of write_parallel_line_buffer(S, R = Co/P): K_h x K_w x S values,
        value (kh, kw, l) at lane (kh * K_w + kw) * S + l. Per window word it does K_h * K_w * S * P products
        into P accumulators (output channels r * P + p of replay r) and, after the Ci/S words of a replay,
        writes one word of P output channels. A depthwise Conv has P = S and R = 1: lane l of the window
        only feeds output channel l of the word. The weight actor sends one word of all the coefficients of
        a window word, the bias actor one word of P biases per output word. One pipelined loop, II 1.
        With narrow weights (can_pack) a full Conv with an even P computes two output channels per DSP.
        """
        n, t = self.name, type_tag(self.name)
        a = {x.name: helper.get_attribute_value(x) for x in self.node.attribute}
        kh, kw = a["kernel_shape"]
        g = a.get("group", 1)
        ci = self.model.get_tensor_shape(self.node.input[0])[1]
        co = self.model.get_tensor_shape(self.node.output[0])[1]
        dw = g == ci == co
        if g != 1 and not dw:
            raise NotImplementedError(f"{n}: group {g} is not supported in the parallel pe (only 1 or depthwise)")
        assert ci % s == 0, f"{n}: S = {s} does not divide {ci} input channels"
        assert (p == s) if dw else (co % p == 0), f"{n}: P = {p} must be S for a depthwise Conv, else divide {co}"
        kk, cw = kh * kw, ci // s
        act = "ACT_in" if self.is_Input_prev() else "ACT_" + type_tag(self.prev_layers[0].name)
        coeff, out, window = f"COEFF_{t}", f"ACT_{t}", f"WINDOW_{n}"
        out_word, weights, biases = f"WORD{p}_{out}", f"WEIGHTS_{n}", f"BIASES_{n}"

        # weight rows in the order the pe uses them, lanes as in the window word (x p for a full Conv)
        wt = self.init.parameters_values["_" + self.node.input[1]]                  # [Co, Ci/g, kh, kw]
        bias = (self.init.parameters_values["_" + self.node.input[2]] if len(self.node.input) > 2
                else np.zeros(co))
        if dw:
            # row c: lane (i * K_w + j) * S + l = w[c * S + l][0][i][j]
            wrows = wt[:, 0].reshape(cw, s, kk).transpose(0, 2, 1).reshape(cw, kk * s)
            brows = bias.reshape(cw, s)
            nw = 1                                      # window words per output word
        else:
            # row r * CW + c: lane q * K_h * K_w * S + (i * K_w + j) * S + l = w[r * P + q][c * S + l][i][j]
            wrows = (wt.reshape(co // p, p, cw, s, kk).transpose(0, 2, 1, 4, 3)
                     .reshape(co // p * cw, p * kk * s))
            brows = bias.reshape(co // p, p)
            nw = cw
        rows, lanes = wrows.shape
        m = kk if dw else kk * s                        # products summed into one accumulator
        win_lane = "m * %d + q" % s if dw else "m"
        w_lane = "m * %d + q" % s if dw else "q * %d + m" % (kk * s)
        _, in_bits, _, _, _, coeff_bits = self.get_my_size()
        widest = max(kk * s * int(in_bits), lanes * int(coeff_bits))
        assert widest <= 4096, f"{n}: a {widest}-bit word exceeds AP_INT_MAX_W (stream_width_convert.h), lower S or P"

        types_path = os.path.join(path_cpp, f"my_types_{n}.h")
        types = open(types_path).read()
        new = f"""    #include <ap_int.h>
    typedef ap_uint<{lanes} * {coeff}::width> {weights};     // coefficients of one window word
    typedef ap_uint<{p} * {coeff}::width> {biases};
    typedef ap_uint<{p} * {out}::width> {out_word};
"""
        if window not in types:                        # 1x1 Conv without line buffer: the window is one word
            new += f"    typedef ap_uint<{kk * s} * {act}::width> {window};\n"
        i = types.rindex("#endif")
        open(types_path, "w").write(types[:i] + new + types[i:])
        shutil.copy(STREAM_WORD_H, os.path.join(path_cpp, "stream_width_convert.h"))

        coeff_bits = fixed_type(types, coeff)[1]
        nbytes = lambda l: (l * coeff_bits + 7) // 8

        def source(actor, word, values):
            r, l = values.shape
            return f"""#include "stream_width_convert.h"
#include "{actor}_{n}.h"

// one word of {l} values per output pixel and row, rows 0 to {r - 1} in turn
void {actor}_{n}(stream<{word}> &{actor}_{n}_r) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
{raw_rom("rom", values, coeff, types, packed=True)}	int k = 0;
	for (int it = 0; it < out_s_h_{t} * out_s_w_{t} * {r}; it++) {{
#pragma HLS PIPELINE II=1
		ap_uint<{nbytes(l) * 8}> w;
		for (int j = 0; j < {nbytes(l)}; j++) {{
#pragma HLS UNROLL
			w.range(8 * j + 7, 8 * j) = rom[k][j];
		}}
		{actor}_{n}_r.write(({word})w);
		k = k == {r - 1} ? 0 : k + 1;
	}}
}}
"""

        def header(actor, args):
            return f"""#ifndef {actor.upper()}_{n}_H
#define {actor.upper()}_{n}_H
    #include <hls_stream.h>
    #include "my_types_{n}.h"
    #include "layer_sizes_{n}.h"
    using namespace hls;
    void {actor}_{n}({args});
#endif
"""
        pe_args = (f"stream<{window}> &input_0, stream<{out_word}> &output_0, stream<{weights}> &weight_{n}_r, "
                   f"stream<{biases}> &bias_{n}_r")
        files = {f"weight_{n}.h": header("weight", f"stream<{weights}> &weight_{n}_r"),
                 f"weight_{n}.cpp": source("weight", weights, wrows),
                 f"bias_{n}.h": header("bias", f"stream<{biases}> &bias_{n}_r"),
                 f"bias_{n}.cpp": source("bias", biases, brows),
                 f"pe_{n}.h": header("pe", pe_args)}
        fabric = ("#pragma HLS BIND_OP variable=prod op=mul impl=fabric\n"
                  if int(coeff_bits) <= FABRIC_MAX_WEIGHT_BITS else "")
        packed = None if dw or p % 2 else can_pack(types, act, coeff, m)
        if packed and (packed[1] < m or packed[0] != PACK_SHIFT):
            sa, wa, fa, _ = fixed_type(types, act)
            _, wc, fc, _ = fixed_type(types, coeff)
            _, wm, fm, _ = fixed_type(types, "ACT_mac")
            (k, c), ia = packed, f"ap_int<{wa}>" if sa else f"ap_uint<{wa}>"
            channels = f"""		for (int q = 0; q < {p}; q += 2) {{
#pragma HLS UNROLL
			// output channels q and q + 1 share a DSP: a * (w1 * 2^{k} + w0) = a * w0 + a * w1 * 2^{k}. The {m}
			// products of the window word go in chunks of {c}, each summed in one DSP cascade (each field stays
			// below 2^{k - 1}) and split; the exact chunk sums are added in fabric
			ap_int<48> s0 = 0, s1 = 0;
			for (int ch = 0; ch < {m}; ch += {c}) {{
#pragma HLS UNROLL
				ap_int<48> pk = 0;
				for (int i = 0; i < {c}; i++) {{
#pragma HLS UNROLL
					if (ch + i < {m}) {{
						const {ia} a = get_lane<{act}, {kk * s}>(win, ch + i).range();
						const ap_int<{wc}> w0 = get_lane<{coeff}, {lanes}>(w, q * {kk * s} + ch + i).range();
						const ap_int<{wc}> w1 = get_lane<{coeff}, {lanes}>(w, (q + 1) * {kk * s} + ch + i).range();
						pk += a * ap_int<27>((ap_int<27>(w1) << {k}) + w0);   // 27 bits: the multiplier port
					}}
				}}
				// the high field rounded, then the low one: the exact integer sums of the chunk
				const ap_int<48> hi = (pk + (ap_int<48>(1) << {k - 1})) >> {k};
				s0 += pk - (hi << {k});
				s1 += hi;
			}}
			// their low ACT_mac bits (fraction {fa} + {fc} -> {fm}) are the wrapping sums of the fabric pe
			ACT_mac sum[2];
			sum[0].range() = (s0 << {fm - fa - fc}).range({wm - 1}, 0);
			sum[1].range() = (s1 << {fm - fa - fc}).range({wm - 1}, 0);
			for (int j = 0; j < 2; j++) {{
#pragma HLS UNROLL
				acc[q + j] = (u == 0 ? (ACT_mac)get_lane<{coeff}, {p}>(b, q + j) : acc[q + j]) + sum[j];
				set_lane<{out}, {p}>(o, q + j, ({out})acc[q + j]);
			}}
		}}"""
        elif packed:
            sa, wa, fa, _ = fixed_type(types, act)
            _, wc, fc, _ = fixed_type(types, coeff)
            _, wm, fm, _ = fixed_type(types, "ACT_mac")
            k, ia = packed[0], f"ap_int<{wa}>" if sa else f"ap_uint<{wa}>"
            channels = f"""		for (int q = 0; q < {p}; q += 2) {{
#pragma HLS UNROLL
			// output channels q and q + 1 share a DSP: a * (w1 * 2^{k} + w0) = a * w0 + a * w1 * 2^{k}, the {m}
			// products of the window word summed in the DSP cascade; each field stays below 2^{k - 1}
			ap_int<48> pk = 0;
			for (int m = 0; m < {m}; m++) {{
#pragma HLS UNROLL
				const {ia} a = get_lane<{act}, {kk * s}>(win, m).range();
				const ap_int<{wc}> w0 = get_lane<{coeff}, {lanes}>(w, q * {kk * s} + m).range();
				const ap_int<{wc}> w1 = get_lane<{coeff}, {lanes}>(w, (q + 1) * {kk * s} + m).range();
				pk += a * ((ap_int<27>(w1) << {k}) + ap_int<27>(w0));
			}}
			// the high field rounded, then the low one: the exact integer sums of the two channels; their
			// low ACT_mac bits (fraction {fa} + {fc} -> {fm}) are the wrapping sums of the fabric pe
			const ap_int<48> hi = (pk + (ap_int<48>(1) << {k - 1})) >> {k};
			const ap_int<48> lo = pk - (hi << {k});
			ACT_mac sum[2];
			sum[0].range() = (lo << {fm - fa - fc}).range({wm - 1}, 0);
			sum[1].range() = (hi << {fm - fa - fc}).range({wm - 1}, 0);
			for (int j = 0; j < 2; j++) {{
#pragma HLS UNROLL
				acc[q + j] = (u == 0 ? (ACT_mac)get_lane<{coeff}, {p}>(b, q + j) : acc[q + j]) + sum[j];
				set_lane<{out}, {p}>(o, q + j, ({out})acc[q + j]);
			}}
		}}"""
        else:
            channels = f"""		for (int q = 0; q < {p}; q++) {{
#pragma HLS UNROLL
			ACT_mac sum = 0;
			for (int m = 0; m < {m}; m++) {{
#pragma HLS UNROLL
				ACT_mac prod = get_lane<{act}, {kk * s}>(win, {win_lane}) * get_lane<{coeff}, {lanes}>(w, {w_lane});
{fabric}				sum += prod;
			}}
			acc[q] = (u == 0 ? (ACT_mac)get_lane<{coeff}, {p}>(b, q) : acc[q]) + sum;
			set_lane<{out}, {p}>(o, q, ({out})acc[q]);
		}}"""
        files[f"pe_{n}.cpp"] = f"""#include "stream_width_convert.h"
#include "pe_{n}.h"

// {nw} window word(s) of {kk * s} values per output word of {p} channels, {lanes} products per word.
// Each product is cast to ACT_mac as in the folded pe; ACT_mac wraps, so the sum order does not change the result.
void pe_{n}({pe_args}) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
	ACT_mac acc[{p}];
#pragma HLS ARRAY_PARTITION variable=acc complete
	int u = 0;                                                 // window word of the current output word
	for (int it = 0; it < out_s_h_{t} * out_s_w_{t} * {rows}; it++) {{
		// flushable: the last iterations of an image drain before the next call starts (the default style
		// let the next image overlap the drain and corrupted it in cosim, IMPROVEMENTS.md 3e)
#pragma HLS PIPELINE II=1 style=flp
		{biases} b = 0;
		if (u == 0) b = bias_{n}_r.read();
		const {window} win = input_0.read();
		const {weights} w = weight_{n}_r.read();
		{out_word} o;
{channels}
		if (u == {nw - 1}) output_0.write(o);
		u = u == {nw - 1} ? 0 : u + 1;
	}}
}}
"""
        for name, text in files.items():
            open(os.path.join(path_cpp, name), "w").write(text)

        # CAL: the same ports, wider
        cal_path = os.path.join(path_cal, f"pe_{n}.cal")
        cal = open(cal_path).read()
        bits = {port: int(b) for b, port in re.findall(r"int\(size=(\d+)\) (\w+)", cal)}
        cbits = int(coeff_bits)
        sizes = {"input_0": bits["input_0"] * kk * s, "output_0": bits["output_0"] * p,
                 f"weight_{n}_r": cbits * lanes, f"bias_{n}_r": cbits * p}
        for port, size in sizes.items():
            cal = re.sub(r"int\(size=\d+\) " + port + r"\b", f"int(size={size}) {port}", cal)
        open(cal_path, "w").write(cal)
        for actor in ("weight", "bias"):
            path = os.path.join(path_cal, f"{actor}_{n}.cal")
            port = f"{actor}_{n}_r"
            text = re.sub(r"int\(size=\d+\) " + port + r"\b", f"int(size={sizes[port]}) {port}", open(path).read())
            open(path, "w").write(text)

    # generate line_buffer_X.h file
    def generate_line_buffer_h_HLS(self, path):

        content_file = \
"""
#ifndef LINE_BUFFER_AAA_H
#define LINE_BUFFER_AAA_H
    #include "my_types_AAA.h"
    #include <hls_stream.h>
    #include "layer_sizes_AAA.h"
    using namespace hls;

    void line_buffer_AAA(stream<ACT_CCC> &input_0, stream <ACT_CCC> &output_0);
#endif
"""

        # fill the template
        content_file = content_file.replace("AAA", self.name)
        
        if  self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))     
        

        # create file
        name_file = "line_buffer_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

    # generate line_buffer_X.ccp file
    def generate_line_buffer_ccp_HLS(self, path):

        content_file = \
"""
#include <hls_stream.h>
//#include <hls_video.h>
#include "my_hls_video.h"
#include <ap_fixed.h>


#include "layer_sizes_AAA.h"
#include "my_types_AAA.h"
#include "line_buffer_AAA.h"
using namespace hls;



void line_buffer_AAA(stream<ACT_CCC> &input_0, stream <ACT_CCC> &output_0) {
#pragma HLS INTERFACE ap_ctrl_none port=return
	ITER pout;
	ITER hout;
	ITER wout;
	
	ITER pin;	
	ITER hin;
	ITER win;
	
	ITER pkern;
	ITER hkern;
	ITER wkern;

	ACT_CCC in_val;
	ACT_CCC out_val;
	bool out_of_bounds;
	
	LineBuffer<kern_s_h_BBB,in_s_w_BBB+2*pad_w_BBB, ACT_CCC> buffer[in_s_d_BBB];

	hin = 0;
	win = 0;
	
	for(hout = 0; hout < out_s_h_BBB; hout++) {		
		for(wout = 0; wout < out_s_w_BBB; wout++) {
Loop_while:while( (win <= (wout * stride_w_BBB + kern_s_w_BBB-1)) || (hin < (hout * stride_h_BBB + kern_s_h_BBB-1) ) ){
				out_of_bounds = ((hin<pad_h_BBB) || (hin>pad_h_BBB+in_s_h_BBB-1) || (win<pad_w_BBB) || (win>pad_w_BBB+in_s_w_BBB-1))? true : false;
Loop_lettura:for (pin = 0; pin < in_s_d_BBB; pin++) {
					if(out_of_bounds){
						in_val=0;
					} else{
						input_0.read(in_val);
					}
					buffer[pin].shift_pixels_up(win);
					buffer[pin].insert_bottom_row(in_val,win);
					}
				// Update input indexes
				if(win < in_s_w_BBB-1+2*pad_w_BBB){ 
					win++;
					}
				else {
					win = 0; 
					hin++;
					if(hin > (hout * stride_h_BBB + kern_s_h_BBB-1) ){
					break;
					}
				}
			}
	
			

		//Now it can write a submatrix
Loop_scrittura:for(hkern=0; hkern < kern_s_h_BBB ; hkern++){
				for(wkern=0; wkern < kern_s_w_BBB; wkern++){
	Loop_interno: for(pkern=0; pkern < kern_s_d_BBB; pkern++){
					#pragma HLS DEPENDENCE variable=buffer array inter false
					#pragma HLS PIPELINE rewind
						out_val = buffer[pkern].getval(hkern, wout*stride_w_BBB + wkern);
						output_0.write(out_val);
					}
				}
			}
		}
	}
	// read the input the last window does not use (rows and columns past the last stride step), so no
	// word is left on the stream for the next image
Loop_drain:while(hin < in_s_h_BBB+2*pad_h_BBB){
		if((hin>=pad_h_BBB) && (hin<=pad_h_BBB+in_s_h_BBB-1) && (win>=pad_w_BBB) && (win<=pad_w_BBB+in_s_w_BBB-1)){
			for(pin = 0; pin < in_s_d_BBB; pin++){
#pragma HLS PIPELINE
				input_0.read(in_val);
			}
		}
		if(win < in_s_w_BBB-1+2*pad_w_BBB){
			win++;
		} else {
			win = 0;
			hin++;
		}
	}
}	
			
"""

        # fill the template
        content_file = content_file.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))

        content_file = content_file.replace("BBB", "c" + number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))   

        # create file
        name_file = "line_buffer_{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

    #generate parameters_X.h file
    def generate_parameters_h_HLS(self, path):

        content_file = \
"""
#ifndef AAA_PARAMS
#define AAA_PARAMS
    {}
	{}
#endif
"""
        # fill the template
        content_file = content_file.replace("AAA", self.name)

        #enter_id = self.map_of_in_elements["weight"]

        enter_id = "_"+self.node.input[1]

        # [Co, Ci/group, kh, kw] -> [Ci, kh, kw, Co/group], the order the weight actor streams
        weight_values = group_weights_hwc(self.init.parameters_values[enter_id], self.group)
        weight_values = str(weight_values.tolist())

        weight_values = weight_values.replace("[","{")
        weight_values = weight_values.replace("]", "}")

        weight = \
"""
#define WEIGHT_AAA   """ + weight_values

        # fill the template
        weight = weight.replace("AAA", self.name)

        #enter_id = self.map_of_in_elements["bias"]
        if len(self.node.input) > 2:
            bias = self.init.parameters_values["_" + self.node.input[2]]
        else:
            # Conv without bias (e.g. followed by BatchNorm): the bias actor streams zeros
            bias = np.zeros(self.osizes[1])

        bias_values = str(bias.tolist())
        bias_values = bias_values.replace("[", "{")
        bias_values = bias_values.replace("]", "}")

        bias = \
"""
#define BIAS_AAA   """ + bias_values
        # fill the template
        bias = bias.replace("AAA", self.name)
        content_file = content_file.format(weight, bias)

        name_file = "parameters_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

    #generate weight_X.h file
    def generate_weight_h_HLS(self, path):

        content_file = \
"""
#ifndef WEIGHT_AAA_H
#define WEIGHT_AAA_H
    #include <hls_stream.h>
    #include "my_types_AAA.h"
    #include "layer_sizes_AAA.h"
    using namespace hls;
    void weight_AAA(stream <WEIGHT_ITEM_BBB> &weight_AAA_r);
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))

        number = "c"+ number



        content_file = content_file.replace("BBB", number)

        name_file = "weight_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    # generate weight_X.ccp file
    def generate_weight_ccp_HLS(self, path):

        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "my_types_AAA.h"
#include "layer_sizes_AAA.h"
#include "weight_AAA.h"
#include "parameters_AAA.h"
using namespace hls;

 
void weight_AAA(stream <WEIGHT_ITEM_BBB> &weight_AAA_r){
#pragma HLS aggregate variable=weight_AAA_r
#pragma HLS INTERFACE ap_ctrl_none port=return
	
	ITER pout;
	ITER hout;
	ITER wout;
	
	ITER pkern;
	ITER hkern;
	ITER wkern;
	
	WEIGHT_ITEM_BBB current_kern;
	#pragma HLS ARRAY_PARTITION variable=current_kern.w complete dim=1

	const WEIGHT_ITEM_BBB weight[kern_s_d_BBB][kern_s_h_BBB][kern_s_w_BBB] = WEIGHT_AAA;
	
	// Riprende l'ordine dei cicli for dell'attore che fa la convoluzione
	for(hout=0; hout<out_s_h_BBB; hout++){
		for(wout=0; wout<out_s_w_BBB; wout++){	
			for(hkern=0; hkern < kern_s_h_BBB ; hkern++){
				for(wkern=0; wkern < kern_s_w_BBB; wkern++){
					for(pkern=0; pkern < kern_s_d_BBB; pkern++){
						#pragma HLS PIPELINE
						current_kern = weight[pkern][hkern][wkern];
						weight_AAA_r.write(current_kern);
					}
				}
			}
		}
	}
}
"""

        content_file = content_file.replace("AAA",self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "c"+ number



        content_file = content_file.replace("BBB", number)

        name_file = "weight_{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    # generate bias_X.h file
    def generate_bias_h_HLS(self, path):

        content_file = \
"""
#ifndef BIAS_AAA_H
#define BIAS_AAA_H
    #include <hls_stream.h>
    #include "my_types_AAA.h"
    #include "layer_sizes_AAA.h"
    using namespace hls;
    void bias_AAA(stream <KERN_ITEM_BBB> &bias_AAA_r);
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "c"+ number

        content_file = content_file.replace("BBB", number)

        name_file = "bias_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

    # generate bias_X.ccp file
    def generate_bias_ccp_HLS(self,path):

        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "my_types_AAA.h"
#include "layer_sizes_AAA.h"
#include "bias_AAA.h"
#include "parameters_AAA.h"
using namespace hls;

 
void bias_AAA(stream <KERN_ITEM_BBB> &bias_AAA_r){
#pragma HLS aggregate variable=bias_AAA_r
#pragma HLS INTERFACE ap_ctrl_none port=return
	
	ITER pout;
	ITER hout;
	ITER wout;
	
	const KERN_ITEM_BBB current_bias = BIAS_AAA;
	#pragma HLS ARRAY_PARTITION variable=current_bias.w complete dim=1
	
	// Riprende l'ordine dei cicli for dell'attore che fa la convoluzione
	for(hout=0; hout<out_s_h_BBB; hout++){
		for(wout=0; wout<out_s_w_BBB; wout++){
			bias_AAA_r.write(current_bias);
		}
	}
}
"""

        content_file = content_file.replace("AAA",self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "c"+ number



        content_file = content_file.replace("BBB", number)

        name_file = "bias_{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

   # generate a "my tipes" file
    def generate_my_types_h(self , path ):


        template_types = \
"""
// AAA types
    typedef XXX ACT_BBB;
    typedef YYY COEFF_BBB;
    typedef struct kern_item_BBB {COEFF_BBB w[kern_s_k_BBB];} KERN_ITEM_BBB;
    typedef struct weight_item_BBB {COEFF_BBB w[out_s_d_group_c_BBB];} WEIGHT_ITEM_BBB;
"""


        template = \
"""
#ifndef MY_TYPES_AAA_S
#define MY_TYPES_AAA_S
    #include <ap_fixed.h>
    #include "layer_sizes_AAA.h"
    // types of this layer
    typedef ZZZ ACT_mac;
    typedef XXX ACT_BBB;
    typedef YYY COEFF_BBB;
    typedef struct kern_item_BBB {COEFF_BBB w[kern_s_k_BBB];} KERN_ITEM_BBB;
    typedef struct weight_item_BBB {COEFF_BBB w[out_s_d_group_c_BBB];} WEIGHT_ITEM_BBB;
"""
        template_previous= \
"""
    // types of previous layer
    typedef WWW ACT_CCC;
    typedef short ITER;
#endif
"""
        template_previous_coeff= \
"""
    // types of previous layer
    typedef WWW ACT_CCC;
    typedef JJJ COEFF_CCC;
    typedef short ITER;
#endif
"""

        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "c"+ number
         
        # fill the template
        template_types = template_types.replace("AAA", self.name)
        template_types = template_types.replace("BBB", number)
        template = template.replace("AAA", self.name)
        template = template.replace("BBB", number)
        #initialization
        ap_fixed_DATA_tot = ""
        ap_fixed_DATA_int = ""
        ap_fixed_COEFF_tot = ""
        ap_fixed_COEFF_int = ""


        template_ap_fixed = \
"""ap_fixed< BBB, CCC, AP_RND_CONV, AP_SAT> """


        #Extract Previous Layer's Types.
        #ap_fixed_DATA_int, ap_fixed_DATA_tot, selector_DATA, ap_fixed_COEFF_int, ap_fixed_COEFF_tot, selector_COEFF = self.get_my_size(bit_size_directives)
        if self.is_Input_prev():
            ap_fixed_INP_int_P , ap_fixed_INP_tot_P,ap_fixed_OUT_int_P , ap_fixed_OUT_tot_P, ap_fixed_COEFF_int_P , ap_fixed_COEFF_tot_P = self.get_my_size(spec_node=str(self.init.net_input))
        else:
            ap_fixed_INP_int_P , ap_fixed_INP_tot_P,ap_fixed_OUT_int_P , ap_fixed_OUT_tot_P, ap_fixed_COEFF_int_P , ap_fixed_COEFF_tot_P = self.get_my_size(spec_node=self.prev_layers[0].name)

        

        #ap_fixed_DATA_int_prev, ap_fixed_DATA_tot_prev, selector_DATA_prev, ap_fixed_COEFF_int_prev, ap_fixed_COEFF_tot_prev, selector_COEFF_prev = self.get_my_size(bit_size_directives, prev_layer.operation)
        ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()

        # create content file
        content_file = template.replace("AAA", self.name)

        
        # own type: what this layer writes on its output stream
        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot)).replace("CCC", str(ap_fixed_OUT_int))
        content_file = content_file.replace("XXX",tmp)
        template_types = template_types.replace("XXX", tmp)
        mac_value_tot,mac_value_int = self.get_MAC_size()
        tmp = template_ap_fixed.replace("BBB", str(mac_value_tot)).replace("CCC", str(mac_value_int))
        if [ap_fixed_OUT_tot, ap_fixed_OUT_int] != [mac_value_tot, mac_value_int]:
            # exact accumulator: it never rounds or overflows, so no rounding or saturation logic
            tmp = "ap_fixed< {}, {}> ".format(ap_fixed_OUT_tot, ap_fixed_OUT_int)
        content_file = content_file.replace("ZZZ",tmp)

        

        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_COEFF_tot)).replace("CCC", str(ap_fixed_COEFF_int))
        content_file = content_file.replace("YYY", tmp)
        template_types = template_types.replace("YYY", tmp)

        ##############--PREVIOUS LAYER--############################

        

        #check if previous layer has coeff type
        if  ap_fixed_COEFF_tot_P:

            if self.is_Input_prev() :
                template_previous_coeff = template_previous_coeff.replace("CCC", "in")
            else:
                template_previous_coeff = template_previous_coeff.replace("CCC", type_tag(self.prev_layers[0].name))

            # the stream carries what the previous layer writes: its output type
            tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot_P)).replace("CCC", str(ap_fixed_OUT_int_P))
            template_previous_coeff = template_previous_coeff.replace("WWW",tmp)
            tmp = template_ap_fixed.replace("BBB", str(ap_fixed_COEFF_tot_P)).replace("CCC", str(ap_fixed_COEFF_int_P))
            template_previous_coeff = template_previous_coeff.replace("JJJ", tmp)
            content_file = content_file + template_previous_coeff
        else:

            if self.is_Input_prev() :
                template_previous = template_previous.replace("CCC", "in")
            else:
                template_previous = template_previous.replace("CCC", type_tag(self.prev_layers[0].name))

            if self.is_Input_prev() :
                tmp = template_ap_fixed.replace("BBB", str(ap_fixed_INP_tot_P)).replace("CCC", str(ap_fixed_INP_int_P))
            else:
                tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot_P)).replace("CCC", str(ap_fixed_OUT_int_P))
            template_previous = template_previous.replace("WWW",tmp)
            content_file= content_file + template_previous

            
        # name of the file
        name_file = "my_types_" + self.name + ".h"

        # file creation
        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)
        
        with open(os.path.join(path, self.types_file), "a") as new_file:
            new_file.write(template_types)

    def generate_my_hls_video_h(self, path):
        content_file = \
"""


#include <cassert>

#ifndef MY_LB_H
#define MY_LB_H

//#define _HLSCLIB_DEBUG_

#ifdef AESL_SYN
#undef _HLSCLIB_DEBUG_
#endif

typedef  unsigned int HLS_SIZE_T;

namespace hls {


/* Template class of Line Buffer */
template<int ROWS, int COLS, typename T, int RESHAPE=0>
class LineBuffer;

template<int ROWS, int COLS, typename T>
class LineBuffer<ROWS, COLS, T, 0> {
public:
    LineBuffer() {
#pragma HLS array_partition variable=val dim=1 complete
    };
    /* LineBuffer main APIs */
    void shift_pixels_up(int col);
    void insert_bottom_row(T value, int col);

    T& getval(int row, int col);
    T& operator ()(int row, int col);

    T val[ROWS][COLS];
#ifdef _HLSCLIB_DEBUG_
    void restore_val();
    void linebuffer_print(int col);
    T val_t[ROWS][COLS];
#endif
};


/* Member functions of LineBuffer class */

/*
 * LineBuffer content shift down
 * Assumes new values will be placed in top row = 0
 */

/*
 * LineBuffer content shift up
 * Assumes new values will be placed in top row = ROWS-1
 */
template<int ROWS, int COLS, typename T> void LineBuffer<ROWS, COLS, T>::shift_pixels_up(int col) {
#pragma HLS inline
    assert(col >= 0 && col < COLS);

#ifdef _HLSCLIB_DEBUG_
    std::cout << "LineBuffer Elements in col=" << col << ":";
    linebuffer_print(col);
    restore_val();
#endif

    HLS_SIZE_T i;
    for(i = 0; i < ROWS-1; i++) {
#pragma HLS unroll
        val[i][col] = val[i+1][col];
    }

#ifdef _HLSCLIB_DEBUG_
    std::cout << "===  After " << __FUNCTION__ << ":  ===";
    std::cout << "LineBuffer Elements Update in col=" << col << ":";
    linebuffer_print(col);
    HLS_SIZE_T j;
    for(i = 0; i < ROWS; i++) {
        for(j = 0; j < COLS; j++) {
            if(j==col)
                if(i==ROWS-1)
                    assert(val_t[i][j] == val[i][j] && "*** window shift_pixels_up mismatch! ***");
                else
                    assert(val_t[i+1][j] == val[i][j] && "*** window shift_pixels_up mismatch! ***");
            else
                assert(val_t[i][j] == val[i][j] && "*** window shift_pixels_up mismatch! ***");
        }
    }
#endif

}

/* LineBuffer insert bottom row
 * Inserts a new value in bottom row= ROWS-1 of the linebuffer
 */
template<int ROWS, int COLS, typename T> void LineBuffer<ROWS, COLS, T>::insert_bottom_row(T value, int col) {
#pragma HLS inline
    assert(col >= 0 && col < COLS);

#ifdef _HLSCLIB_DEBUG_
    std::cout << "LineBuffer Elements in col=" << col << ":";
    linebuffer_print(col);
    restore_val();
#endif

    val[ROWS-1][col] = value;

#ifdef _HLSCLIB_DEBUG_
        std::cout << "===  After " << __FUNCTION__ << ":  ===";
    std::cout << "LineBuffer Elements Update in col=" << col << ":";
    linebuffer_print(col);
    HLS_SIZE_T i, j;
    for(i = 0; i < ROWS; i++) {
        for(j = 0; j < COLS; j++) {
            if(j==col && i==ROWS-1)
                assert(val[i][j] == value && "*** window insert_bottom_row mismatch! ***");
            else
                assert(val_t[i][j] == val[i][j] && "*** window insert_bottom_row mismatch! ***");
        }
    }
#endif

}

/* Line buffer getval
 * Returns the data value in the line buffer at position row, col
 */
template <int ROWS, int COLS, typename T> T& LineBuffer<ROWS, COLS, T>::getval(int row, int col) {
#pragma HLS inline
    assert(row >= 0 && row < ROWS && col >= 0 && col < COLS);
    return val[row][col];
}

/* Line buffer getval
 * Returns the data value in the line buffer at position row, col
 */
template<int ROWS, int COLS, typename T> T& LineBuffer<ROWS, COLS, T>::operator ()(int row, int col) {
#pragma HLS inline
    return getval(row, col);
}


} // namespace hls

#endif

"""
        name_file = "my_hls_video.h"
        # file creation
        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)


