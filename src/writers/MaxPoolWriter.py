# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors:  
# Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)
# Stefano Esposito

import os
import re
from onnx import helper


from .ConvWriter import ConvWriter
from .HLSWriter import HLSWriter, type_tag

#buffers
class MaxPoolWriter(HLSWriter):

    # the parallel line buffer of a Conv (step 3d) only uses what every layer writer has
    write_parallel_line_buffer = ConvWriter.write_parallel_line_buffer

    def write_parallel(self, path_cal, path_cpp, s):
        """Rewrite the line buffer and this MaxPool for S channels per stream word (IMPROVEMENTS.md, step 3f).

        The line buffer sends one window word of K_h x K_w x S values of the previous layer's type per output
        pixel and channel word. The MaxPool takes the max of each lane over the window and casts it to its own
        type, one output word of S channels per window word. The cast is monotonic, so this equals today's
        cast-then-max. One pipelined loop, II 1.
        """
        n, t = self.name, type_tag(self.name)
        kh, kw = self.kernel
        ci = self.model.get_tensor_shape(self.node.input[0])[1]
        self.write_parallel_line_buffer(path_cal, path_cpp, s, 1)
        act = "ACT_in" if self.is_Input_prev() else "ACT_" + type_tag(self.prev_layers[0].name)
        out, window, out_word = f"ACT_{t}", f"WINDOW_{n}", f"WORD{s}_ACT_{t}"
        types_path = os.path.join(path_cpp, f"my_types_{n}.h")
        types = open(types_path).read()
        i = types.rindex("#endif")
        open(types_path, "w").write(types[:i] + f"    typedef ap_uint<{s} * {out}::width> {out_word};\n" + types[i:])
        args = f"stream<{window}> &input_0, stream<{out_word}> &output_0"
        with open(os.path.join(path_cpp, n + ".h"), "w") as f:
            f.write(f"""#ifndef {n.upper()}_H
#define {n.upper()}_H
    #include <hls_stream.h>
    #include "my_types_{n}.h"
    #include "layer_sizes_{n}.h"
    using namespace hls;
    void {n}({args});
#endif
""")
        with open(os.path.join(path_cpp, n + ".cpp"), "w") as f:
            f.write(f"""#include "stream_width_convert.h"
#include "{n}.h"

// per output pixel {ci // s} window words of {kh}x{kw}x{s} values, value (kh, kw, l) at lane (kh * {kw} + kw) * {s} + l
void {n}({args}) {{
#pragma HLS INTERFACE ap_ctrl_none port=return
	for (int it = 0; it < out_s_h_{t} * out_s_w_{t} * {ci // s}; it++) {{
		// flushable: the next image must not overlap the drain of this one (issue W12)
#pragma HLS PIPELINE II=1 style=flp
		const {window} win = input_0.read();
		{out_word} o;
		for (int l = 0; l < {s}; l++) {{
#pragma HLS UNROLL
			{act} m = get_lane<{act}, {kh * kw * s}>(win, l);
			for (int k = 1; k < {kh * kw}; k++) {{
#pragma HLS UNROLL
				const {act} v = get_lane<{act}, {kh * kw * s}>(win, k * {s} + l);
				m = v > m ? v : m;
			}}
			set_lane<{out}, {s}>(o, l, ({out})m);
		}}
		output_0.write(o);
	}}
}}
""")
        cal_path = os.path.join(path_cal, n + ".cal")
        lb_cal = open(os.path.join(path_cal, "line_buffer_" + n.replace("MaxPool", "mp") + ".cal")).read()
        window_bits = int(re.search(r"int\(size=(\d+)\) output_0", lb_cal).group(1))
        cal = open(cal_path).read()
        cal = re.sub(r"int\(size=\d+\) input_0", f"int(size={window_bits}) input_0", cal)
        cal = re.sub(r"int\(size=(\d+)\) output_0", lambda m: f"int(size={int(m.group(1)) * s}) output_0", cal)
        open(cal_path, "w").write(cal)

    def __init__(self, node, model, init, json_file, types_file, sizes_file):

        # recover data from reader node
        self.recover_data_from_reader(node, model, init, json_file)

        # ONNX defaults (kernel_shape is required)
        stride = [1, 1]
        pads = [0, 0, 0, 0]
        attrs = {attr.name: helper.get_attribute_value(attr) for attr in node.attribute}
        kernel_shape = attrs["kernel_shape"]
        stride = attrs.get("strides", stride)
        pads = attrs.get("pads", pads)

        # the window loop has no padding (a zero pad would also be wrong for a max of negative
        # values), no dilation and floor rounding of the output size
        if any(pads) or attrs.get("ceil_mode", 0) or any(d != 1 for d in attrs.get("dilations", [1, 1])) \
                or attrs.get("auto_pad", b"NOTSET") not in (b"NOTSET", b"VALID"):
            raise NotImplementedError(f"{node.name}: pads, ceil_mode, dilations and auto_pad are not supported")
            
            



        # recover hyperparameters

        self.pool_mode = self.getPoolMode()
        self.stride = stride
        self.kernel = kernel_shape
        self.padding = pads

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


        # buffer CAL file creation
        actor_name = "line_buffer_" + self.name
        actor_name = actor_name.replace("MaxPool","mp")

        input_buffer = "input_0"
        output_buffer = "output_0"

        self.write_line_buffer_file_CAL(actor_name, input_buffer, output_buffer, path, )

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
        name_file = buff_name + ".cal"

        with open(os.path.join(path, name_file), "w") as new_file:
            new_file.write(content_file)

#-----------------------------------------------------
# METHODS FOR GENERATING HLS FILES

    # generate HLS files
    def write_HLS(self, path):

        self.generate_layer_sizes_h_HLS(path)

        self.generate_maxpool_h_HLS(path)

        self.generate_maxpool_ccp_HLS(path)

        self.generate_line_buffer_h_HLS(path)

        self.generate_line_buffer_ccp_HLS(path)

        self.generate_my_types_h(path)

        self.generate_my_hls_video_h(path)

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
	
	#define kern_s_k_BBB {}
	#define kern_s_d_BBB {}
	#define kern_s_h_BBB {}
	#define kern_s_w_BBB {}
	
	#define stride_h_BBB {}
	#define stride_w_BBB {}
	
	#define pad_h_BBB {}
	#define pad_w_BBB {}  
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
	
	#define kern_s_k_BBB {}
	#define kern_s_d_BBB {}
	#define kern_s_h_BBB {}
	#define kern_s_w_BBB {}
	
	#define stride_h_BBB {}
	#define stride_w_BBB {}
	
	#define pad_h_BBB {}
	#define pad_w_BBB {}      
#endif     
"""
        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "m"+number)
        template = template.replace("BBB", "m"+number)
        in_d, in_h, in_w = self.isizes[1:]
        out_d, out_h, out_w, = self.osizes[1:]
        kern_k, kern_d= out_d, in_d
        kern_h, kern_w =self.kernel
        stride_h,stride_w = self.stride
        pad_h,pad_w = self.padding[0:2]        

        content_file = content_file.format(
                                  in_d,in_h,in_w,
                                  out_d, out_h, out_w,
                                  kern_k, kern_d, kern_h, kern_w,
                                  stride_h, stride_w, 
                                  pad_h, pad_w
                                  )
        template = template.format(
                                  in_d,in_h,in_w,
                                  out_d, out_h, out_w,
                                  kern_k, kern_d, kern_h, kern_w,
                                  stride_h, stride_w, 
                                  pad_h, pad_w  
                                    )
        content_file = content_file.replace("AAA", self.name)
        name_file = "layer_sizes_{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

        with open(os.path.join(path, self.sizes_file), "a") as new_file:

            new_file.write(template)
            
    #generate X.h file
    def generate_maxpool_h_HLS(self,path):

        content_file = \
"""
#ifndef AAA_H
#define AAA_H
	#include <hls_stream.h>
	#include "my_types_AAA.h"
	using namespace hls;
	void AAA(stream<ACT_BBB> &input_0, stream <ACT_BBB> &output_0);
#endif
"""

        content_file = content_file.replace("AAA", self.name)
        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "m"+number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name))   

        name_file = "{}.h".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    #generate X.ccp file
    def generate_maxpool_ccp_HLS(self,path):

        content_file = \
"""
#include <hls_stream.h>
#include <ap_fixed.h>

#include "my_types_AAA.h"
#include "layer_sizes_AAA.h"	
#include "AAA.h"
using namespace hls;

 
void AAA(stream<ACT_BBB> &input_0, stream <ACT_BBB> &output_0){
#pragma HLS INTERFACE ap_ctrl_none port=return
	
	ITER pout;
	ITER hout;
	ITER wout;
	
	ITER hkern;
	ITER wkern;
	
	ACT_BBB current;
	ACT_BBB max;
	
	bool first_element;
	
	for(hout=0; hout<out_s_h_BBB; hout++){
		for(wout=0; wout<out_s_w_BBB; wout++){
			for(pout=0; pout<out_s_d_BBB; pout++){
				first_element = true;
				for(hkern=0; hkern < kern_s_h_BBB ; hkern++){
					for(wkern=0; wkern < kern_s_w_BBB; wkern++){
						input_0.read(current);
						if(first_element){
							max = (ACT_BBB)current;
							first_element = false;
						} else{
							max = (max > (ACT_BBB)current) ? max : (ACT_BBB)current;
						}
					}
				}
				output_0.write(max);
			}
		}
	}
}
	
"""

        content_file = content_file.replace("AAA", self.name)

        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "m"+number)

        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name)) 

        name_file = "{}.cpp".format(self.name)

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

    #generate line_buffer_X.h file
    def generate_line_buffer_h_HLS(self,path):

        content_file = \
"""
#ifndef LINE_BUFFER_AAA_H
#define LINE_BUFFER_AAA_H
	#include "my_types_AAA.h"
	#include <hls_stream.h>
	using namespace hls;
	
	void line_buffer_AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0);
#endif
"""
        
        content_file = content_file.replace("AAA",self.name)
        content_file = content_file.replace("line_buffer_MaxPool","line_buffer_mp")
        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name)) 


        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "m"+number)

        name_file = "line_buffer_{}.h".format(self.name)
        name_file = name_file.replace("MaxPool","mp")

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)

        pass

    #generate line_buffer_X.ccp file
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

void line_buffer_AAA(stream<ACT_CCC> &input_0, stream <ACT_BBB> &output_0) {
#pragma HLS INTERFACE ap_ctrl_none port=return
	ITER pout;
	ITER hout;
	ITER wout;
	
	ITER pin;	
	ITER hin;
	ITER win;
	
	ITER hkern;
	ITER wkern;

	ACT_CCC in_val;
	ACT_BBB out_val;
	bool out_of_bounds;
	
	LineBuffer<kern_s_h_BBB,in_s_w_BBB+2*pad_w_BBB, ACT_CCC> buffer[in_s_d_BBB];

	hin = 0;
	win = 0;
	
	for(hout = 0; hout < out_s_h_BBB; hout++) {		
		for(wout = 0; wout < out_s_w_BBB; wout++) {
Loop_while:while( (win <= (wout * stride_w_BBB + kern_s_w_BBB-1)) || (hin < (hout * stride_h_BBB + kern_s_h_BBB-1) ) ){
				out_of_bounds = ((hin<pad_h_BBB) || (hin>pad_h_BBB+in_s_h_BBB-1) || (win<pad_w_BBB) || (win>pad_w_BBB+in_s_w_BBB-1))? true : false;
Loop_lettura:for (pin = 0; pin < in_s_d_BBB; pin++) {
#pragma HLS PIPELINE rewind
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
Loop_scrittura:for(pout=0; pout < out_s_d_BBB ; pout++){
				for(hkern=0; hkern < kern_s_h_BBB; hkern++){
	Loop_interno: for(wkern=0; wkern < kern_s_w_BBB; wkern++){
#pragma HLS DEPENDENCE variable=buffer array inter false
#pragma HLS PIPELINE rewind
						out_val = (ACT_BBB)buffer[pout].getval(hkern, wout*stride_w_BBB + wkern);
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

        content_file = content_file.replace("AAA",self.name)
        number = ''.join(filter(str.isdigit, self.name))
        content_file = content_file.replace("BBB", "m"+number)
        content_file = content_file.replace("line_buffer_MaxPool","line_buffer_mp")
        if self.is_Input_prev():
            content_file = content_file.replace("CCC", "in")
        else:
            content_file = content_file.replace("CCC", type_tag(self.prev_layers[0].name)) 


        name_file = "line_buffer_{}.cpp".format(self.name)
        name_file = name_file.replace("MaxPool","mp")

        with open(os.path.join(path, name_file), "w") as new_file:

            new_file.write(content_file)
        pass

    # generate a "my tipes" file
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
        number = "m"+ number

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

        
        tmp = template_ap_fixed.replace("BBB", str(ap_fixed_INP_tot)).replace("CCC", str(ap_fixed_INP_int))
        content_file = content_file.replace("XXX",tmp)
        template_types = template_types.replace("XXX",tmp)
        mac_value_tot,mac_value_int = self.get_MAC_size()
        tmp = template_ap_fixed.replace("BBB", str(mac_value_tot)).replace("CCC", str(mac_value_int))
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

    # return pool mode of the node
    def getPoolMode(self):

      # if the node has a "MaxPool" operator
      if self.operation == 'MaxPool':

        # return value
        return 0