# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:  
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import os
import numpy as np

from .HLSWriter import HLSWriter, type_tag



def float_to_fixed(value, total_bits=32, frac_bits=16):
    """Round to the 2^-frac_bits grid and saturate to a signed total_bits range, like
    ap_fixed<total_bits, total_bits - frac_bits, AP_RND_CONV, AP_SAT> (no int32 wrap-around)."""
    scale = 2.0 ** frac_bits
    limit = 2.0 ** (total_bits - 1)
    return np.clip(np.round(np.asarray(value, dtype=np.float64) * scale), -limit, limit - 1) / scale


class BatchNormalizationWriter(HLSWriter):

    def __init__(self, node, model, init, json_file, types_file, sizes_file):

        # recover data from reader node
        self.recover_data_from_reader(node, model, init, json_file)

        
        # recover hyperparameters
        self.Batchnormalization_params = self.batchnorm_params()
        self.batch_eps = self.Batchnormalization_params[0]
        self.batch_spatial = self.Batchnormalization_params[1]
        self.batch_momentum = self.Batchnormalization_params[2]

        self.types_file = types_file
        self.sizes_file = sizes_file


        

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

        
            #ap_fixed_INP_int , ap_fixed_INP_tot,ap_fixed_OUT_int , ap_fixed_OUT_tot, ap_fixed_COEFF_int , ap_fixed_COEFF_tot = self.get_my_size()
            ap_fixed_INP_tot = self.prev_out_bits()
            _, _, _, ap_fixed_OUT_tot, _, _ = self.get_my_size()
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

#-----------------------------------------------------
# METHODS FOR GENERATING HLS FILES

    # write HLS files
    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)

        self.generate_batch_h_HLS(path)

        self.generate_parameters_h_HLS(path)

        self.generate_batch_ccp_HLS(path)

        self.generate_my_types_h(path)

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
        #CHW
        #CHW
        if (len(self.isizes)) == 2 :
            if self.isizes[1] == 1 or self.isizes[1] == -1:
                in_d = 1
                in_w = self.isizes[2]
                in_h = 1
            else:
                in_d,in_h,in_w = self.isizes[1:]
        else:
            in_d,in_h,in_w = self.isizes[1:]

        if (len(self.osizes)) == 2 :
            if self.osizes[1] == 1 or self.osizes[1] == -1:
                out_d = 1
                out_w = self.osizes[2]
                out_h = 1
            else:
                out_d, out_h, out_w, = self.osizes[1:]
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
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "b"+ number



        content_file = content_file.replace("BBB", number)
        template = template.replace("BBB", number)

        name_file = "layer_sizes_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)
        
        with open(os.path.join(path, self.sizes_file), "a") as new_file:
            new_file.write(template)

    #generate X.h file
    def generate_batch_h_HLS(self,path):

        import re

        content_file = \
"""
#ifndef BATCH_AAA_H
#define BATCH_AAA_H
	#include <hls_stream.h>
	#include "my_types_AAA.h"
	using namespace hls;
void AAA(stream< ACT_CCC > &input_0, stream <ACT_BBB> &output_0);
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        
        number = "b"+ number
        content_file = content_file.replace("BBB", number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            
            match = re.match(r'([a-zA-Z]+)_([0-9]+)', self.prev_layers[0].name)        
            first_letters, last_number = match.groups()
            content_file = content_file.replace("CCC", type_tag(f"{first_letters}_{last_number}"))
            

        name_file = "{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    #generate parameters_X.h file
    def generate_parameters_h_HLS(self, path):

        import numpy as np

        def to_define(macro, values):
            values = str(float_to_fixed(values).tolist()).replace("[", "{").replace("]", "}")
            return "#define {}_{}   {}".format(macro, self.name, values)

        params = [np.array(self.init.parameters_values["_" + i]) for i in self.node.input[1:5]]
        gamma, beta, mean, var = params

        # fold BN into one multiply-add per value: y = x * scale + shift
        scale = gamma / np.sqrt(var + self.batch_eps)
        shift = beta - mean * scale

        content_file = """
#ifndef BATCH_{0}_PARAMS
#define BATCH_{0}_PARAMS
{1}
{2}
#endif
""".format(self.name, to_define("SCALE", scale), to_define("SHIFT", shift))

        name_file = "parameters_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

    #generate X.ccp file
    def generate_batch_ccp_HLS(self,path):

        import re

        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "my_types_AAA.h"
#include "AAA.h"
#include "layer_sizes_AAA.h"
#include "parameters_AAA.h"
using namespace hls;

void AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0){
	#pragma HLS INTERFACE ap_ctrl_none port=return

	const COEFF_BBB scale[in_s_d_BBB] = SCALE_AAA;
	const COEFF_BBB shift[in_s_d_BBB] = SHIFT_AAA;

    COEFF_BBB current;
    ACT_BBB out;
	ITER hin, win, pin;

	for (hin = 0; hin < in_s_h_BBB; hin++){
		for (win = 0; win < in_s_w_BBB; win++){
Loop_interno:for (pin = 0; pin < in_s_d_BBB; pin++){
                #pragma HLS PIPELINE II=1
				current = (COEFF_BBB)input_0.read(); //in[pin][hin][win];
				out = (ACT_BBB)(current * scale[pin] + shift[pin]);
				output_0.write(out);
			}
		}
	}
}
"""

        content_file = content_file.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "b"+ number

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            
            match = re.match(r'([a-zA-Z]+)_([0-9]+)', self.prev_layers[0].name)        
            first_letters, last_number = match.groups()
            content_file = content_file.replace("CCC", type_tag(f"{first_letters}_{last_number}"))



        content_file = content_file.replace("BBB", number)

        name_file = "{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    # generate a "my tipes" file
    def generate_my_types_h(self, path):

        import re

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
        # initialization
        ap_fixed_DATA_tot = ""
        ap_fixed_DATA_int = ""
        ap_fixed_COEFF_tot = ""
        ap_fixed_COEFF_int = ""

        # fill the template
        template_types = template_types.replace("AAA", self.name)
        content_file = template.replace("AAA", self.name)
        # fill the template
        number = ''.join(filter(str.isdigit, self.name))
        number = "b"+ number

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            
            match = re.match(r'([a-zA-Z]+)_([0-9]+)', self.prev_layers[0].name)        
            first_letters, last_number = match.groups()
            content_file = content_file.replace("CCC", type_tag(f"{first_letters}_{last_number}"))

        content_file = content_file.replace("BBB", number)
        template_types = template_types.replace("BBB", number)

        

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

        #output
        #tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot_P)).replace("CCC", str(ap_fixed_OUT_int_P))
        # output type from the json: the precision of a following Quant, if any
        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot)).replace("CCC", str(ap_fixed_OUT_int))
        content_file = content_file.replace("XXX",tmp)
        template_types = template_types.replace("XXX",tmp)

        value1, value2 = self.get_MAC_size()
        tmp = template_ap_fixed.replace("BBB", str(value1)).replace("CCC", str(value2))
        content_file = content_file.replace("YYY", tmp)
        template_types = template_types.replace("YYY", tmp)

        ##############--PREVIOUS LAYER--############################

        

        #check if previous layer has coeff type
        if  ap_fixed_COEFF_tot_P:

            if self.is_Input_prev() :
                template_previous_coeff = template_previous_coeff.replace("CCC", "in")
            else:
                match = re.match(r'([a-zA-Z]+)_([0-9]+)', self.prev_layers[0].name)        
                first_letters, last_number = match.groups()
                template_previous_coeff = template_previous_coeff.replace("CCC", type_tag(f"{first_letters}_{last_number}"))

            tmp = template_ap_fixed.replace("BBB", str(ap_fixed_OUT_tot_P)).replace("CCC", str(ap_fixed_OUT_int_P))
            template_previous_coeff = template_previous_coeff.replace("WWW",tmp)
            tmp = template_ap_fixed.replace("BBB", str(ap_fixed_COEFF_tot_P)).replace("CCC", str(ap_fixed_COEFF_int_P))
            template_previous_coeff = template_previous_coeff.replace("JJJ", tmp)
            content_file = content_file + template_previous_coeff
        else:

            if self.is_Input_prev() :
                template_previous = template_previous.replace("CCC", "in")
            else:
                match = re.match(r'([a-zA-Z]+)_([0-9]+)', self.prev_layers[0].name)        
                first_letters, last_number = match.groups()
                template_previous = template_previous.replace("CCC", type_tag(f"{first_letters}_{last_number}"))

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

# return hyperparameters: eps, spatial, momentum / of the BatchNormalization layer

    def batchnorm_params(self):

        # if ONNX node exists
        if self.node is not None:

            # ONNX defaults, overridden by the node attributes
            attrs = {a.name: a for a in self.node.attribute}
            epsilon = attrs["epsilon"].f if "epsilon" in attrs else 1e-05
            spatial = attrs["spatial"].i if "spatial" in attrs else 1
            momentum = attrs["momentum"].f if "momentum" in attrs else 0.9

            # if the node is not a BatchNorm type
            if self.node.op_type == "BatchNormalization":

                #restituisci i valori dei tre iperparametri
                return epsilon, spatial, momentum

            # if ONNX node do not exists, return None for all the attributes
            else:

                return None, None, None
