# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:  
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import os
import re
from onnx import helper


from .HLSWriter import HLSWriter, type_tag

#buffers
class GlobalAveragePoolWriter(HLSWriter):

    def __init__(self, node, model, init, json_file, types_file, sizes_file):

        # recover data from reader node
        self.recover_data_from_reader(node, model, init, json_file)

        self.types_file = types_file
        self.sizes_file = sizes_file

# -----------------------------------------------------
# METHODS FOR GENERATING CAL FILES

    # write CAL files for this layer
    def write_CAL(self,path):

        # lists containing inputs and output of the layer
        input_list = []
        output_list = []

        input_list.append("input_0")
        output_list.append("output_0")

        self.write_id_file_CAL( input_list, output_list, path)

    # write a CAL file related to the layer
    def write_id_file_CAL(self, input_list, output_list, path):

        ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()

        node_name = self.name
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

        # initialization
        n_bits = ""

        # add all the inputs of the layer
        for elem in input_list:

            

            inputs_actor += template_input.format(ap_fixed_INP_tot, elem)
        
        # add the output size from the input one
        for elem in output_list:

            outputs_actor += template_output.format(ap_fixed_OUT_tot, elem)

        # template merging and creation of the content file
        content_file = template.format(node_name, inputs_actor, outputs_actor)

        # file name
        name_file = self.name + ".cal"

        # file creation
        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    # write a CAL file for the line buffer of the layer
    def simd_body(self, s, ins, out_type, word):
        """Sums of S channels per word, then C/S output words; the same arithmetic as at S = 1."""
        t, port = ins[0]
        g = type_tag(self.name)
        c = self.chw(self.isizes)[0]
        # sum stays in memory (one bank per lane): fully partitioned, 1280 sums took 15 k LUT. The same sum is
        # read and written again C/S iterations later, which HLS is told; the first pixel stores, no clear loop.
        part = f"#pragma HLS ARRAY_PARTITION dim=1 type=cyclic factor={s} variable=sum\n" if s > 1 else ""
        return f"""	ACT_mac sum[out_s_d_{g}];
{part}	// 23 fractional bits: the error of the rounded 1/(H*W) stays far below one output step
	const ap_ufixed<24, 1, AP_RND> recip = 1.0 / (in_s_h_{g} * in_s_w_{g});
	for (int p = 0; p < in_s_h_{g} * in_s_w_{g}; p++) {{
		for (int cw = 0; cw < in_s_d_{g} / {s}; cw++) {{
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=sum inter true distance={c // s}
			{word(t)} w = {port}.read();
			for (int l = 0; l < {s}; l++) {{
#pragma HLS UNROLL
				sum[cw * {s} + l] = (p == 0 ? ACT_mac(0) : sum[cw * {s} + l]) + get_lane<{t}, {s}>(w, l);
			}}
		}}
	}}
	for (int cw = 0; cw < out_s_d_{g} / {s}; cw++) {{
#pragma HLS PIPELINE II=1
		{word(out_type)} wo;
		for (int l = 0; l < {s}; l++) {{
#pragma HLS UNROLL
			set_lane<{out_type}, {s}>(wo, l, ({out_type})(sum[cw * {s} + l] * recip));
		}}
		output_0.write(wo);
	}}
"""

    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)

        self.generate_globalavgpool_h_HLS(path)

        self.generate_globalavgpool_ccp_HLS(path)



        self.generate_my_types_h(path)


        #self.generate_my_Input_types_h(path)

    #generate layer_size_X.h file
    def generate_layer_sizes_h_HLS(self,path):

        template = \
"""
    #define in_s_d_BBB {}
	#define in_s_h_BBB {}
	#define in_s_w_BBB {}
	#define out_s_d_BBB {}
	#define out_s_h_BBB {}
	#define out_s_w_BBB {}
"""

        content_file = \
"""
#ifndef LAYER_SIZES_AAA_H
#define LAYER_SIZES_AAA_H

	#define in_s_d_BBB {}
	#define in_s_h_BBB {}
	#define in_s_w_BBB {}
	#define out_s_d_BBB {}
	#define out_s_h_BBB {}
	#define out_s_w_BBB {}
	

#endif     
"""
        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "gap"+number)
        template = template.replace("BBB", "gap"+number)


        in_d, in_h, in_w = self.chw(self.isizes)

        
        if (len(self.osizes)) == 2 :
            if self.osizes[1] == 1 or self.osizes[1] == -1:
                out_d = 1
                out_w = self.osizes[2]
                out_h = 1
            elif self.osizes[0] == 1 or self.osizes[0] == -1:
                out_d = 1
                out_w = self.osizes[1]
                out_h = 1
            else:
                out_d, out_h, out_w, = self.osizes[1:]
        elif len(self.osizes) == 3:
                out_d = self.osizes[1]
                out_w = self.osizes[0]
                out_h = self.osizes[2]
        else:
            out_d, out_h, out_w, = self.osizes[1:]
      

        content_file = content_file.format(
                                  in_d,in_h,in_w,
                                  out_d, out_h, out_w,
                                  )
        template = template.format(
                                  in_d,in_h,in_w,
                                  out_d, out_h, out_w,
                                  ) 
        content_file = content_file.replace("AAA", self.name)

        name_file = "layer_sizes_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

        with open(os.path.join(path, self.sizes_file), "a") as new_file:
            new_file.write(template)    
            
    #generate X.h file
    def generate_globalavgpool_h_HLS(self,path):

        content_file = \
"""
#ifndef AAA_H
#define AAA_H
	#include <hls_stream.h>
	#include "my_types_AAA.h"
	using namespace hls;
	void AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0);
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "gap"+number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))   

        name_file = "{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    #generate X.ccp file
    def generate_globalavgpool_ccp_HLS(self,path):

 
        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "layer_sizes_AAA.h"	
#include "my_types_AAA.h"
using namespace hls;

void AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0) {
#pragma HLS INTERFACE ap_ctrl_none port=return
	ITER pout;
	ITER hout;
	ITER wout;
    ITER count;
	
	ITER pin;	
	ITER hin;
	ITER win;
	
	ITER hkern;
	ITER wkern;

	ACT_CCC in_val;
	ACT_BBB out_val;
	
	// sum stays in memory: fully partitioned, 1280 sums took 15 k LUT. The same sum is read and written again
	// in_s_d iterations later, which HLS is told; the first pixel stores, so there is no clear loop.
	ACT_mac sum[out_s_d_BBB];
	// 23 fractional bits: the error of the rounded 1/(H*W) stays far below one output step
	const ap_ufixed<24, 1, AP_RND> recip = 1.0 / (in_s_h_BBB * in_s_w_BBB);

	for(hout = 0; hout < in_s_h_BBB; hout++) {
		for(wout = 0; wout < in_s_w_BBB; wout++) {
			for (pin = 0; pin < in_s_d_BBB; pin++) {
#pragma HLS PIPELINE II=1
#pragma HLS DEPENDENCE variable=sum inter true distance=DISTANCE
					input_0.read(in_val);

					sum[pin] = (hout == 0 && wout == 0 ? ACT_mac(0) : sum[pin]) + in_val;
					}
				}
			}
	
			

		//Now it can write a submatrix
Loop_scrittura:for(pout=0; pout < out_s_d_BBB ; pout++){
#pragma HLS PIPELINE II=1
						// multiply by the constant 1/(H*W) instead of dividing (no divider)
						out_val = (ACT_BBB)(sum[pout] * recip);
						output_0.write(out_val);
					}
    }
"""
     

        content_file = content_file.replace("AAA", self.name).replace("DISTANCE", str(self.chw(self.isizes)[0]))

        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "gap"+number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name)) 

        name_file = "{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    #generate my_types_X.h file
    def generate_my_types_h(self,  path):

        template_types = \
"""
// AAA types
    typedef XXX ACT_BBB;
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
        content_file = template.replace("AAA", self.name)
        template_types = template_types.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "gap"+ number

        content_file = content_file.replace("BBB", number)
        template_types = template_types.replace("BBB", number)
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
        content_file = content_file.replace("AAA", self.name)

        
        # own type: what this layer writes on its output stream
        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot)).replace("CCC", str(ap_fixed_OUT_int))
        content_file = content_file.replace("XXX",tmp)
        template_types = template_types.replace("XXX",tmp)
        # exact sum of H*W inputs: ceil(log2(H*W)) more integer bits than the input, same fraction
        n_sum = int(self.isizes[2] * self.isizes[3])
        sum_int = int(ap_fixed_OUT_int_P) + (n_sum - 1).bit_length()
        sum_tot = sum_int + int(ap_fixed_OUT_tot_P) - int(ap_fixed_OUT_int_P)
        tmp = "ap_fixed< {}, {}> ".format(sum_tot, sum_int)
        content_file = content_file.replace("ZZZ",tmp)

        

        

        ##############--PREVIOUS LAYER--############################

        

        #check if previous layer has coeff type
        if  ap_fixed_COEFF_tot_P:

            if self.is_Input_prev() :
                template_previous_coeff = template_previous_coeff.replace("CCC", "in")
            else:
                template_previous_coeff = template_previous_coeff.replace("CCC", type_tag(self.prev_layers[0].name))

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
   