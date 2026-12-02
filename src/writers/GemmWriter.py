# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:  
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import re
import os
import shutil
from onnx import helper

from .ConvWriter import FABRIC_MAX_WEIGHT_BITS
from .HLSWriter import STREAM_WORD_H, HLSWriter, type_tag

#no buffers
class GemmWriter(HLSWriter):

    def __init__(self, node, model, init, json_file, types_file, size_file):

        # recover data from reader node
        self.recover_data_from_reader(node, model, init, json_file)

        # recover hyperparameters
        self.gemm_transA = self.gemm_transA()
        self.gemm_transB = self.gemm_transB()
        # the weights are written as weight[in][out] (transB = 0, or transposed for transB = 1);
        # transA, alpha and beta are not applied by the actor
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        if self.gemm_transA or attrs.get("alpha", 1.0) != 1.0 or attrs.get("beta", 1.0) != 1.0:
            raise NotImplementedError(f"{node.name}: transA, alpha and beta other than 0, 1, 1 are not supported")
        self.pool_mode = 0
        self.types_file = types_file
        self.size_file = size_file

# -----------------------------------------------------
# METHODS FOR GENERATING CAL FILES

    # write CAL files for the actual lauer
    def write_CAL(self, path):

        # list that will contains input and outputs of the layer
        input_list = []
        output_list = []

        input_list.append("input_0")
        output_list.append("output_0")

        # write the CAL file corrisponding to this layer
        self.write_id_file_CAL( input_list, output_list, path)

    # write a CAL file related to the layer
    def write_id_file_CAL(self, input_list, output_list, path):

        node_name = self.name

        
        ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()

        
        # initializations of the variables that will contain
        # inputs and outputs templates of the layer
        inputs_actor = ""
        outputs_actor = ""

        # template to be filled
        template = \
"""package actors;

actor {}()
        {}

        ==>
        {} :
end"""

        # input template to be filled
        template_input = \
"""
        int(size={}) {}"""

        # output template to be filled
        template_output = \
"""     
        int(size={}) {}"""

        # initialized for avoiding errors
        n_bits = ""

        # add all the inputs of the layer
        for elem in input_list:

            
            inputs_actor += template_input.format(ap_fixed_INP_tot, elem)
        # add the output of the layer
        for elem in output_list:

            outputs_actor += template_output.format(ap_fixed_OUT_tot, elem)

        # template merging and creation of the content file
        content_file = template.format(node_name, inputs_actor, outputs_actor)

        # file name
        name_file = self.name + ".cal"

        # file creation
        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

#-----------------------------------------------------
# METHODS FOR GENERATING HLS FILES

    # generate HLS files
    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)

        self.generate_gemm_h_HLS(path)

        self.generate_parameters_h_HLS(path)

        self.generate_gemm_ccp_HLS(path)

        self.generate_my_types_h(path)

        #self.generate_my_Input_types_h(path)

    #generate layer_size_X.h file
    def generate_layer_sizes_h_HLS(self,path):

        template = \
"""
    #define in_s_d_BBB {}
    #define in_s_h_BBB {}
    #define in_s_w_BBB {}
    #define in_s_BBB {}
    #define out_s_BBB {}    
"""

        content_file = \
"""
#ifndef LAYER_SIZES_AAA_H
#define LAYER_SIZES_AAA_H

        #define in_s_d_BBB {}
        #define in_s_h_BBB {}
        #define in_s_w_BBB {}
        #define in_s_BBB {}
        #define out_s_BBB {}        
#endif     
"""
        content_file = content_file.replace("AAA",self.name)
        template = template.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "g"+ number
        content_file = content_file.replace("BBB", number)
        template = template.replace("BBB", number)

        
        in_d, in_h, in_w = self.chw(self.isizes)


        # recover number_of_classes
        out_s = self.osizes[1]

        content_file = content_file.format(
                                  in_d,in_h,in_w,
                                  "in_s_d_BBB*in_s_h_BBB*in_s_w_BBB",
                                  out_s
                                  )
        template = template.format(
                                  in_d,in_h,in_w,
                                  "in_s_d_BBB*in_s_h_BBB*in_s_w_BBB",
                                  out_s
                                  )   
        content_file = content_file.replace("BBB", number)
        template = template.replace("BBB",number)

        name_file = "layer_sizes_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

        with open(os.path.join(path, self.size_file), "a") as new_file:

            new_file.write(template)

    # generate X.h file
    def generate_gemm_h_HLS(self, path):

        content_file = \
"""
#ifndef AAA_H
#define AAA_H
	#include <hls_stream.h>
	#include "my_types_AAA.h"
	using namespace hls;
	void AAA (stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0);
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        content_file = content_file.replace("BBB", "g" + "".join(filter(str.isdigit, self.name)))
        
        
        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))     

        name_file = "{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    #generate parameters_X.h file
    def generate_parameters_h_HLS(self, path):

        content_file = \
"""
#ifndef GEMM_AAA_PARAMS
#define GEMM_AAA_PARAMS
    {}
	{}
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        enter_id = "_"+self.node.input[1]

        # check
        #print("Shape pesi: ", self.init.parameters_values[enter_id].shape)
        #print("Valori dei pesi: ", self.init.parameters_values[enter_id])

        #bring shape and swap shape (A is height, B is width); must be swapped in order
        # to fit inside gemm layer
        A, B= self.init.parameters_values[enter_id].shape
        #weight_values = str(self.init.parameters_values[enter_id].reshape((B,A)).tolist())
        weights = self.init.parameters_values[enter_id]
        weight_values = str((weights.T if self.gemm_transB else weights).tolist())
        weight_values = weight_values.replace("[", "{")
        weight_values = weight_values.replace("]", "}")

        weight = \
"""
#define WEIGHT_AAA   """ + weight_values
        weight = weight.replace("AAA", self.name)
        enter_id = "_"+self.node.input[2]
        bias_values = str(self.init.parameters_values[enter_id].tolist())
        bias_values = bias_values.replace("[", "{")
        bias_values = bias_values.replace("]", "}")

        bias = \
"""
#define BIAS_AAA   """ + bias_values
        bias = bias.replace("AAA", self.name)
        content_file = content_file.format(weight, bias)

        name_file = "parameters_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

    #generate X.ccp file
    def generate_gemm_ccp_HLS(self,path):

        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "my_types_AAA.h"
#include "AAA.h"
#include "parameters_AAA.h"
#include "layer_sizes_AAA.h"
using namespace hls;


void AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0){
#pragma HLS INTERFACE ap_ctrl_none port=return		

const COEFF_BBB weight[in_s_BBB][out_s_BBB]	= WEIGHT_AAA;
const COEFF_BBB bias[out_s_BBB] = BIAS_AAA;
	ITER in;
	ITER hkern;
	ITER wkern;
	
	ACT_CCC in_val;
	ACT_mac out_val[out_s_BBB];
	
	//Init out_val
	for(wkern=0; wkern<out_s_BBB; wkern++){
		out_val[wkern] = bias[wkern];
	}
	
	//for each input data
	for(in=0; in<in_s_BBB; in++){
		hkern = ((in%in_s_d_BBB)*(in_s_h_BBB*in_s_w_BBB)) + in/in_s_d_BBB;
		//NOTA: C tra interi arrotonda per difetto in quanto scarta la parte decimale
		//In generale si potrebbe pensare di riordinare weights in funzione di come arrivano i dati
		input_0.read(in_val);
		for(wkern=0; wkern<out_s_BBB; wkern++){
			// native widths: the product is exact, the accumulator holds the exact sum
			out_val[wkern] += weight[in][wkern] * in_val;
		}
	}
	
	for(wkern=0; wkern<out_s_BBB; wkern++){
		output_0.write((ACT_BBB)out_val[wkern]);
	}
}
"""

        content_file = content_file.replace("AAA", self.name)
        number = ''.join(filter(str.isdigit, self.name))
        number = "g"+ number
        content_file = content_file.replace("BBB", number)
        
        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))    

        name_file = "{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    def write_parallel(self, path_cal, path_cpp, s, p):
        """Rewrite this Gemm for the parallel design (IMPROVEMENTS.md, step 3f): a 1x1 Conv on a 1x1 image.

        Input words of S values (value u * S + l at lane l of word u), output words of P values (output channel
        r * P + q at lane q of word r). One pipelined loop over the Co/P output words times the Ci/S input
        words: S * P products into P accumulators per cycle. The input words are read during the first
        output word and kept for the others. Weights and bias are ROMs inside the actor, as today.
        """
        n, t = self.name, type_tag(self.name)
        w = self.init.parameters_values["_" + self.node.input[1]]
        w = w.T if self.gemm_transB else w                                         # [Ci, Co]
        ci, co = w.shape
        assert ci % s == 0 and co % p == 0, f"{n}: S = {s} must divide {ci} inputs, P = {p} must divide {co} outputs"
        cw, groups = ci // s, co // p
        bias = self.init.parameters_values["_" + self.node.input[2]]
        # row r * CW + u: lane q * S + l = w[u * S + l][r * P + q]
        wrows = w.reshape(cw, s, groups, p).transpose(2, 0, 3, 1).reshape(groups * cw, p * s)
        brows = bias.reshape(groups, p)
        _, in_bits, _, out_bits, _, coeff_bits = self.get_my_size()
        assert s * p * int(coeff_bits) <= 4096, f"{n}: a {s * p * int(coeff_bits)}-bit weight row exceeds AP_INT_MAX_W"

        h_path = os.path.join(path_cpp, n + ".h")
        header = open(h_path).read()
        act = re.search(r"stream\s*<\s*(\w+)\s*>\s*&\s*input_0", header).group(1)
        out, coeff = f"ACT_{t}", f"COEFF_{t}"
        in_word, out_word = f"WORD{s}_{act}", f"WORD{p}_{out}"
        args = f"stream<{in_word}> &input_0, stream<{out_word}> &output_0"
        open(h_path, "w").write(re.sub(r"void\s+" + n + r"\s*\(.*?\)\s*;", f"void {n}({args});", header, flags=re.S))
        types_path = os.path.join(path_cpp, f"my_types_{n}.h")
        types = open(types_path).read()
        i = types.rindex("#endif")
        open(types_path, "w").write(types[:i] + f"""    #include <ap_int.h>
    typedef ap_uint<{s} * {act}::width> {in_word};
    typedef ap_uint<{p} * {out}::width> {out_word};
""" + types[i:])
        shutil.copy(STREAM_WORD_H, os.path.join(path_cpp, "stream_width_convert.h"))

        def rom(name, values):
            text = ",\n".join("\t{" + ", ".join(repr(float(v)) for v in r) + "}" for r in values)
            return (f"\tstatic const {coeff} {name}[{len(values)}][{len(values[0])}] = {{\n{text}}};\n"
                    f"#pragma HLS ARRAY_RESHAPE variable={name} complete dim=2\n")

        # with one output word no input word is needed twice: no buffer
        if groups > 1:
            buffer = f"\t{in_word} buf[{cw}];\n"
            get = f"""		{in_word} x;
		if (r == 0) {{
			x = input_0.read();
			buf[u] = x;
		}} else {{
			x = buf[u];
		}}
"""
        else:
            buffer, get = "", f"\t\tconst {in_word} x = input_0.read();\n"
        fabric = ("#pragma HLS BIND_OP variable=prod op=mul impl=fabric\n"
                  if int(coeff_bits) <= FABRIC_MAX_WEIGHT_BITS else "")
        open(os.path.join(path_cpp, n + ".cpp"), "w").write(f"""#include "stream_width_convert.h"
#include "{n}.h"
using namespace hls;

// {cw} input words of {s} values, {groups} output words of {p} values, {s * p} products per cycle.
// ACT_mac is the exact accumulator, so the sum order does not change the result.
void {n}({args}) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
{rom("weight", wrows)}{rom("bias", brows)}{buffer}	ACT_mac acc[{p}];
#pragma HLS ARRAY_PARTITION variable=acc complete
	int u = 0, r = 0;                                          // input word, output word
	for (int it = 0; it < {groups * cw}; it++) {{
		// flushable: the next image must not overlap the drain of this one (issue W12)
#pragma HLS PIPELINE II=1 style=flp
{get}		{out_word} o;
		for (int q = 0; q < {p}; q++) {{
#pragma HLS UNROLL
			ACT_mac sum = 0;
			for (int l = 0; l < {s}; l++) {{
#pragma HLS UNROLL
				ACT_mac prod = get_lane<{act}, {s}>(x, l) * weight[it][q * {s} + l];
{fabric}				sum += prod;
			}}
			acc[q] = (u == 0 ? (ACT_mac)bias[r][q] : acc[q]) + sum;
			set_lane<{out}, {p}>(o, q, ({out})acc[q]);
		}}
		if (u == {cw - 1}) output_0.write(o);
		r = u == {cw - 1} ? r + 1 : r;
		u = u == {cw - 1} ? 0 : u + 1;
	}}
}}
""")
        cal_path = os.path.join(path_cal, n + ".cal")
        cal = open(cal_path).read()
        for port, k in (("input_0", s), ("output_0", p)):
            cal = re.sub(r"int\(size=(\d+)\) " + port + r"\b",
                         lambda m: f"int(size={int(m.group(1)) * k}) {port}", cal)
        open(cal_path, "w").write(cal)

    # generate a "my tipes" file
    def generate_my_types_h(self, path):
        
        template_types = \
"""
// AAA types
    typedef XXX ACT_BBB;
    typedef YYY COEFF_BBB;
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
        number = "g"+ number

        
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
        template_types = template_types.replace("AAA", self.name)
        template_types = template_types.replace("BBB", number)
        
        # own type: what this layer writes on its output stream
        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot)).replace("CCC", str(ap_fixed_OUT_int))
        content_file = content_file.replace("XXX",tmp)
        template_types = template_types.replace("XXX",tmp)
        mac_value_tot,mac_value_int = self.get_MAC_size()
        tmp = template_ap_fixed.replace("BBB", str(mac_value_tot)).replace("CCC", str(mac_value_int))
        if [ap_fixed_OUT_tot, ap_fixed_OUT_int] != [mac_value_tot, mac_value_int]:
            # exact accumulator: it never rounds or overflows, so no rounding or saturation logic
            tmp = "ap_fixed< {}, {}> ".format(ap_fixed_OUT_tot, ap_fixed_OUT_int)
        content_file = content_file.replace("ZZZ",tmp)

        

        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_COEFF_tot)).replace("CCC", str(ap_fixed_COEFF_int))
        content_file = content_file.replace("YYY", tmp)
        template_types = template_types.replace("YYY",tmp)
        content_file = content_file.replace("BBB", number)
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

    def generate_my_Input_types_h(self,path):


            template = \
    """
    #ifndef MY_TYPES_Input0
    #define MY_TYPES_Input0
        #include <ap_fixed.h>
        
        typedef ap_fixed< 16, 6, AP_RND_CONV, AP_SAT>  ACT_in;
        typedef short ITER;
    #endif
    """
            
            # name of the file
            name_file = "my_types_Input0.h"

            # file creation
            with open(os.path.join(path, name_file), "w") as new_file:
                new_file.write(template)
    

    # return hyperparameter "transA" of the "Gemm"
    def gemm_transA(self):

        # default value of "transA" as None
        transA = None

        # if the node has a "Gemm" operator
        if self.node.op_type == "Gemm":

            # for every attribute of the node
            for attr in self.node.attribute:

                # if attribute "transA" is found:
                if attr.name == "transA":

                    # save it
                    transA = attr.i

        # return "transA" node
        return transA

    # return hyperparameter "transB" of the "Gemm"
    def gemm_transB(self):

        # default value of "transA" as None
        transB = None

        # if the node has a "Gemm" operator
        if self.node.op_type == "Gemm":

            # for every attribute of the node
            for attr in self.node.attribute:

                # if attribute "transB" is found:
                if attr.name == "transB":
                    # save it
                    transB = attr.i

        # return "transB" node
        return transB