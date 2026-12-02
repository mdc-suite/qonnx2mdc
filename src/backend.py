# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Francesco Ratto, Federico Manca (federico.manca@unica.it)

import json
import math
import re
import numpy as np
import os
from datetime import datetime
from onnx import helper
from writers.Initializer import Initializer

from writers import mapping        # ONNX op type -> layer writer class
from writers.XDFWriter import XDFWriter
from writers.TCLWriter import TCLWriter
from writers.TestBenchCppWriter import TestBenchCppWriter
from perf_model import (CLOCK_MHZ, actor_cycles, choose_lanes, choose_parallel, parallel_cycles, report,
                        skip_fifo_depths, skip_fifo_words)



def backend(path_output = "None", model_qonnx = "None", target_fps = None, clock_mhz = CLOCK_MHZ, simd = None,
            parallel = None):
    """`parallel`: None writes today's actors (one value per stream word); True writes the parallel design
    (IMPROVEMENTS.md, step 3) with the (S, P) of choose_parallel for the period; a dict {node name: (S, P)}
    writes it with those widths ((1, 1) for a node not in it)."""

    if path_output:
        # Specify the output path
        outputs_folder = "/example_output"
        output_path = path_output + outputs_folder
    else:
        # Specify the output path
        outputs_folder = "/example_output"
        output_path = os.path.expanduser('~/qonnx2mdc_outputs') + outputs_folder

    # Check if the folder exists
    if not os.path.exists(output_path):
        os.makedirs(output_path)
        print(f"Folder '{output_path}' created successfully.")
    else:
        # Create a folder with the current date and time
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = output_path + f"_{timestamp}"
        os.makedirs(output_path)
        print(f"Folder '{output_path}' created successfully.")
    #--------------LOAD MODEL------------------#
    qonnx_model = model_qonnx

    cal_fold = "/CAL"
    cpp_fold = "/Cpp"
    hls_fold = "/HLS"

    path_cal = output_path + cal_fold
    path_cpp = output_path + cpp_fold
    path_hls = output_path + hls_fold

    if not os.path.exists(path_cal):
        os.makedirs(path_cal)
        print(f"Folder '{cal_fold}' created successfully.")
    else:
        print(f"Folder '{cal_fold}' already exists.")

    if not os.path.exists(path_cpp):
        os.makedirs(path_cpp)
        print(f"Folder '{cpp_fold}' created successfully.")
    else:
        print(f"Folder '{cpp_fold}' already exists.")

    if not os.path.exists(path_hls):
        os.makedirs(path_hls)
        print(f"Folder '{hls_fold}' created successfully.")
    else:
        print(f"Folder '{hls_fold}' already exists.")


    #---------------------------Optimization for QONNX Model----------------------------------------#

    # node names become folder names and C++ function names: they must be C identifiers
    # (this also keeps "/" and ".." out of the output paths)
    bad_names = [n.name for n in qonnx_model.graph.node if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n.name)]
    if bad_names:
        raise ValueError("Node names must be C identifiers: " + ", ".join(repr(n) for n in bad_names))

    # fail before writing anything: an op with no writer would be left out of the hardware
    unsupported = [f"{n.name} ({n.op_type})" for n in qonnx_model.graph.node
                   if n.op_type not in mapping and n.op_type not in ("Quant", "BipolarQuant")]
    if unsupported:
        raise NotImplementedError("No hardware writer for: " + ", ".join(unsupported))
    # the pe writes its exact accumulator type, with no separate output type to round to
    quant_after_mac = [n.name for n in qonnx_model.graph.node if n.op_type in ("Conv", "Gemm")
                       and any(s.op_type in ("Quant", "BipolarQuant")
                               for s in qonnx_model.find_direct_successors(n) or [])]
    if quant_after_mac:
        raise NotImplementedError("A Quant right after a Conv or Gemm is not supported yet: "
                                  + ", ".join(quant_after_mac))

    init = Initializer(qonnx_model)

    # cycles per image of every actor; the slowest one sets the throughput. The period is the target
    # (target_fps), else today's slowest actor.
    unrolled_rows = actor_cycles(qonnx_model)
    period = int(clock_mhz * 1e6 / target_fps) if target_fps else max(r["cycles"] for r in unrolled_rows)
    writeJson(qonnx_model,output_path + "/json.json", init)
    with open(output_path + "/json.json") as f:
        types = json.load(f)
    bits = {n: (t["INPUT"][0], t.get("COEFF", [0])[0]) for n, t in types.items() if "INPUT" in t}
    widths = choose_parallel(qonnx_model, period, bits)
    if parallel is True:
        parallel = widths
    elif parallel is not None:
        widths = {n.name: parallel.get(n.name, (1, 1)) for n in qonnx_model.graph.node if n.name in widths}
    if parallel is not None:
        # the (S, P) each layer is generated with
        with open(output_path + "/json.json") as f:
            data = json.load(f)
        for name, (s, p) in widths.items():
            data[name]["PARALLEL"] = [s, p]
        with open(output_path + "/json.json", "w") as f:
            json.dump(data, f, indent=4)
    with open(output_path + "/json.json", "r") as json_file:
        json_data = json.load(json_file)


    write_cpp_equivalent(qonnx_model, init, json_data, path_cal, path_cpp, output_path, clock_mhz, simd, parallel)

    # The lanes chosen for the period are a report only: the folded pes are not generated.
    unrolled = report(unrolled_rows, clock_mhz)
    folded = report(actor_cycles(qonnx_model, choose_lanes(qonnx_model, period)), clock_mhz)
    par_report = report(parallel_cycles(qonnx_model, widths), clock_mhz)
    with open(os.path.join(output_path, "perf_report.txt"), "w") as f:
        f.write("fully unrolled pes (" + ("not generated" if parallel is not None else "generated code") + "):\n"
                + unrolled
                + "\n\nfolded pes (lanes chosen for the period, not generated yet):\n" + folded
                + "\n\nparallel design (S values per word, P lanes, parallel window; "
                + ("generated" if parallel is not None else "planned, not generated yet") + "):\n"
                + par_report + "\n")
    print("unrolled: " + unrolled.splitlines()[-1])
    print("folded:   " + folded.splitlines()[-1])
    print("parallel: " + par_report.splitlines()[-1])

    generate_SYNTH_files(path_hls)


def write_cpp_equivalent(onnx_model, init, json_file, path_cal, path_cpp, output_path, clock_mhz=CLOCK_MHZ,
                         simd=None, parallel=None):
    """`simd`: {node name: S values per stream word} for the element-wise actors written with S > 1 (default 1).
    `parallel`: {node name: (S, P)}, every layer written for the parallel design (see `backend`)."""
    # Load the ONNX model
    
    

    # global type and size headers: each writer appends its own definitions, the #endif is added at the end
    types_file = path_cpp + "/my_types.h"
    size_file = path_cpp + "/my_sizes.h"
    with open(types_file, "w") as new_file:
        new_file.write("""
#ifndef MY_TYPES_H
#define MY_TYPES_H
#include <ap_fixed.h>
#include "my_sizes.h" 

    typedef ap_fixed< 32, 16, AP_RND_CONV, AP_SAT>  ACT_mac;
    typedef ap_fixed< {}, {}, AP_RND_CONV, AP_SAT>  ACT_in;

                """.format(*json_file[str(init.net_input)]["INPUT"]))
    with open(size_file, "w") as new_file:
        new_file.write("""
#ifndef MY_SIZES_H
#define MY_SIZES_H
                """)
    tmp_end = """
#endif
                """

    writer_list = []
    bypass = set()
    produced, consumed = {}, {}         # stream words of the parallel design, see XDFWriter
    for node in onnx_model.graph.node:
        writer_function = mapping.get(node.op_type)
        if writer_function is None:
            continue        # a Quant has no actor: its type is already the output type of the layer before it

        path_writers_cpp = path_cpp + "/" + node.name
        os.makedirs(path_writers_cpp, exist_ok=True)
        Writer = writer_function(node, onnx_model, init, json_file, types_file, size_file)
        Writer.write_CAL(path_cal)
        Writer.write_HLS(path_writers_cpp)
        if parallel is None:
            Writer.apply_simd(path_cal, path_writers_cpp, (simd or {}).get(node.name, 1))
        else:
            s, p = parallel.get(node.name, (1, 1))
            first, last = write_parallel(Writer, onnx_model, s, p, path_cal, path_writers_cpp)
            if first == "pe_" + node.name:
                bypass.add(node.name)
            lanes = p if node.op_type in ("Conv", "Gemm") else s
            cal = open(os.path.join(path_cal, last + ".cal")).read()
            bits = int(re.search(r"int\(size=(\d+)\) output_0", cal).group(1)) // lanes
            produced[last] = (lanes, bits, math.prod(onnx_model.get_tensor_shape(node.output[0])))
            consumed[first] = s
        writer_list.append(Writer)

    depths = skip_fifo_depths(onnx_model)
    words = None
    if parallel is not None:
        # network input and output: one value per word
        produced[""] = (1, json_file[str(init.net_input)]["INPUT"][0],
                        math.prod(onnx_model.get_tensor_shape(onnx_model.graph.input[0].name)))
        consumed[""] = 1
        words = (produced, consumed)
        # the skip FIFO of a residual Add holds words of S values of that Add
        depths = skip_fifo_words(depths, {n: sp[0] for n, sp in parallel.items()})

    XDFWriter_ = XDFWriter(writer_list, path_cal, depths, bypass, words)
    for converter in XDFWriter_.converters:
        os.makedirs(os.path.join(path_cpp, converter.name), exist_ok=True)
        converter.write_CAL(path_cal)
        converter.write_HLS(os.path.join(path_cpp, converter.name))

    TCLWriter_ = TCLWriter(writer_list + XDFWriter_.converters, output_path, clock_mhz)

    # shortcut: the testbench still writes one value per word (and does not compile, issue X3);
    # fix it with X3
    TestBenchCppWriter_ = TestBenchCppWriter(writer_list, path_cpp)

    with open(types_file, "a") as new_file:
                new_file.write(tmp_end)
        
    # file creation
    with open(size_file, "a") as new_file:
        new_file.write(tmp_end)   

        
def write_parallel(writer, model, s, p, path_cal, path_cpp):
    """Rewrite the actors of one layer for the parallel design with S values per input word and P output
    channels per word (Conv, Gemm). Returns the actor that reads the layer input and the one that writes
    its output."""
    node, name = writer.node, writer.name
    if node.op_type == "Conv":
        attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
        ci = model.get_tensor_shape(node.input[0])[1]
        co = model.get_tensor_shape(node.output[0])[1]
        dw = attrs.get("group", 1) == ci == co and ci > 1
        # a 1x1 stride 1 Conv without padding and without replay reads the producer's words directly
        writer.bypass = (attrs["kernel_shape"] == [1, 1] and attrs.get("strides", [1, 1]) == [1, 1]
                         and not any(attrs.get("pads", [0])) and (dw or p == co))
        if not writer.bypass:
            writer.write_parallel_line_buffer(path_cal, path_cpp, s, 1 if dw else co // p)
        writer.write_parallel_pe(path_cal, path_cpp, s, p)
        return ("pe_" if writer.bypass else "line_buffer_") + name, "pe_" + name
    if node.op_type == "Gemm":
        writer.write_parallel(path_cal, path_cpp, s, p)
        return name, name
    if node.op_type == "MaxPool":
        writer.write_parallel(path_cal, path_cpp, s)
        return "line_buffer_" + name.replace("MaxPool", "mp"), name
    writer.apply_simd(path_cal, path_cpp, s)
    return name, name


def parse_value(value_str):
    import re
    if value_str == "BINARY":
        return 1
    elif value_str == "FLOAT32":
        return 32
    else:
        # Extract the integer value after the "INT" string using regular expression
        match = re.search(r'INT(\d+)', str(value_str))
        if match:
            return int(match.group(1))
        else:
            # Handle case if pattern not found
            raise ValueError("Invalid input format")

def get_tensor_sizes(predecessor, output_info):
    
    if predecessor:
        predecessor_info = output_info.get(predecessor.name, {})
        return predecessor_info.get("OUTPUT", None)
    return None

#initial json prototype: some layers cannot be quantized so the directives will include them directly
def writeJson(onnx_model,path, init, default_precision = [32,16]):
        import json
        mac_size = [32,16]
    
        model = onnx_model
        output_file_path = path

        input_name = model.graph.input[0].name
        output_name = model.graph.output[0].name

        initializer_names = {init.name for init in model.graph.initializer}

        # Initialize variables to store the extracted information
        output_info = {}

        def quant_after(node, fallback):
            # [bits, integer bits] of a fixed-point Quant right after `node`, else `fallback`
            successors = onnx_model.find_direct_successors(node)
            if successors and successors[0].op_type == "Quant":
                dtype = model.get_tensor_datatype(successors[0].output[0])
                if dtype != "FLOAT32":
                    return [dtype.bitwidth(), dtype.bitwidth() - dtype.frac_bits()]
            return fallback

        def source_types(node):
            # [bits, integer bits] of what each input of `node` carries (a Quant in between is skipped,
            # its type is already the output type of the layer before it)
            types = []
            for tensor in node.input:
                producer = onnx_model.find_producer(tensor)
                if producer is not None and producer.op_type in ("Quant", "BipolarQuant"):
                    producer = onnx_model.find_producer(producer.input[0])
                types.append(output_info[producer.name]["OUTPUT"] if producer is not None else input_precision)
            return types

        def exact_sum(types):
            # fixed type that holds the sum of values of these types without rounding or overflow
            frac = max(t - i for t, i in types)
            integer = max(i for _, i in types) + int(np.ceil(np.log2(len(types))))
            return [integer + frac, integer]
        

        # network input: fixed-point type of a folded input Quant, else the default
        input_type = model.get_tensor_datatype(input_name)
        if input_type != "FLOAT32":
            input_precision = [input_type.bitwidth(), input_type.bitwidth() - input_type.frac_bits()]
        else:
            input_precision = default_precision

        output_info[init.net_input]={
                "OP_TYPE": "Input",
                "DATATYPE": "ap_fixed",
                "INPUT": input_precision,
                # what the first layers read from the network input
                "OUTPUT": input_precision
                }
        output_info[init.net_output]={
                "OP_TYPE": "Output",
                "DATATYPE": "ap_fixed",
                "OUTPUT": mac_size
                }

    


        # Iterate through the keys and values in the quantizer_config dictionary
        for node in model.graph.node:
            if node.op_type != "Quant" and node.op_type != "BipolarQuant":
                predecessors = onnx_model.find_direct_predecessors(node)

                if not predecessors:
                    predecessor = init.net_input
                    prev_layer_size = input_precision
                else:
                    predecessor = predecessors[0]
                    if predecessor.op_type == "Quant" or predecessor.op_type == "BipolarQuant":
                        quant_pred = onnx_model.find_direct_predecessors(predecessor)
                        if quant_pred:
                            predecessor = quant_pred[0]
                            prev_layer_size = get_tensor_sizes(predecessor, output_info)
                        else:
                            predecessor = init.net_input
                            prev_layer_size = input_precision
                    else:
                        # a plain layer feeds this one: take its output size, not the value left from the previous node
                        prev_layer_size = get_tensor_sizes(predecessor, output_info)
                        if prev_layer_size is None:
                            raise ValueError(f"No output size recorded for {predecessor.name}, the input of {node.name}")

            else:
                prev_layer_size = default_precision


            if node.op_type == "Quant" or node.op_type == "BipolarQuant":
                pass        # a Quant has no actor: its type is the output type of the layer before it
            elif node.op_type == "BatchNormalization":
                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": prev_layer_size,
                "COEFF": default_precision,
                "OUTPUT": quant_after(node, default_precision)
                }
            elif node.op_type == "Sigmoid":
                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": prev_layer_size,
                "OUTPUT": mac_size
                }

            elif node.op_type == "Gemm" or node.op_type == "Conv":

                # input: an activation Quant right before the layer, else the previous layer
                predecessors = onnx_model.find_direct_predecessors(node)
                if predecessors and predecessors[0].op_type == "Quant":
                    in_type = model.get_tensor_datatype(predecessors[0].output[0])
                    input_size = [in_type.bitwidth(), in_type.bitwidth() - in_type.frac_bits()]
                else:
                    input_size = prev_layer_size

                # coefficients: one type holds the weights and the bias (types from FoldQuantWeights)
                # (a float bias is cast to the weight type)
                coeff_types = [t for t in (model.get_tensor_datatype(i) for i in node.input[1:3]) if t.is_fixed_point()]
                if model.get_tensor_datatype(node.input[1]).is_fixed_point():
                    int_width = max(t.bitwidth() - t.frac_bits() for t in coeff_types)
                    bit_width = int_width + max(t.frac_bits() for t in coeff_types)
                else:
                    bit_width, int_width = default_precision

                # Conv/Gemm output = its accumulator: the exact width of the sum, so nothing is
                # rounded or lost (float weights keep the default MAC size)
                output_size = mac_size
                weights = model.get_initializer(node.input[1])
                if model.get_tensor_datatype(node.input[1]).is_fixed_point() and weights is not None:
                    bias = model.get_initializer(node.input[2]) if len(node.input) > 2 else None
                    # one row of weights per output: Conv (Co, Ci, kh, kw), Gemm (in, out) unless transB
                    trans_b = any(a.name == "transB" and a.i for a in node.attribute)
                    rows = weights if node.op_type == "Conv" or trans_b else weights.T
                    largest = 2.0 ** (input_size[1] - 1) * np.abs(rows).reshape(len(rows), -1).sum(1)
                    if bias is not None:
                        largest = largest + np.abs(bias)
                    acc_int = int(np.floor(np.log2(largest.max()))) + 2 if largest.max() > 0 else 1
                    acc_frac = (input_size[0] - input_size[1]) + (bit_width - int_width)
                    output_size = [acc_int + acc_frac, acc_int]

                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": input_size,
                "COEFF": [bit_width, int_width],
                "OUTPUT": output_size     
                }

                

            elif node.op_type == "MaxPool" or node.op_type == "GlobalAveragePool":
                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": prev_layer_size,
                "OUTPUT": quant_after(node, prev_layer_size) if node.op_type == "GlobalAveragePool" else prev_layer_size
                }

            elif node.op_type == "Add":
                # ACC: the exact sum (one more integer bit for two inputs), OUTPUT: what is written
                acc = exact_sum(source_types(node))
                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": prev_layer_size,
                "ACC": acc,
                "OUTPUT": quant_after(node, acc)
                }
            elif node.op_type == "Concat":
                # one type that holds every input: largest integer and fractional parts
                types = source_types(node)
                frac = max(t - i for t, i in types)
                integer = max(i for _, i in types)
                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": prev_layer_size,
                "OUTPUT": quant_after(node, [integer + frac, integer])
                }
            elif node.op_type == "Relu":
                # the Quant after the Relu sets its output type; none (or Relu as last node): the default
                output_size = quant_after(node, [default_precision[0], default_precision[0] // 2])

                output_info[node.name]={
                "OP_TYPE": node.op_type,
                "DATATYPE": "ap_fixed",
                "INPUT": mac_size,
                "OUTPUT": output_size
                }

        
        with open(output_file_path, "w") as json_file:
            json.dump(output_info, json_file, indent=4)

        print(f"Information has been written to '{output_file_path}'")


    








    # generate the .v FIFO file:
def generate_SYNTH_files(path):
    

    # create a folder in the path (if not existing)
    if os.path.exists(path) is not True:
        os.makedirs(path)

    generate_FIFO_file(path)

# generate a default FIFO file for
    # net generation
def generate_FIFO_file(path):

    # name of the file
    name_file = "fifo_gen.v"

    # content of the file
    content_file = \
        """
        `timescale 1ns / 1ps

//-------------------------------------------------
// NB: fifio must have 2^n locations 
//-------------------------------------------------

module fifo_gen #(
width = 16,
depth = 4096
) (
output  full_n,
input  [width-1:0] din,
input write,

output  empty_n,
output  reg [width-1:0] dout,
input read,

input ap_clk,
input ap_rst 
);
wire wr_clk, rd_clk;

assign wr_clk = ap_clk;
assign rd_clk = ap_clk;

wire empty, full;

assign full_n = !full;
assign empty_n = !empty;


//--------------------------------------------------
// the write and read pointers over-dimensioned
// by 1 bit with respect to the number of addresses tp generate full and empty
// [Cummings SNUG 2002]
//--------------------------------------------------


    reg read_c, write_c;
    reg empty_c;
    reg [$clog2(depth):0] read_addr, write_addr;
    reg [width-1:0] inputD, outputD, inputR;
    wire [width-1:0] outputR;

    ram #(
        .depth(depth),
        .size(width)
    ) mem (
        .clock(wr_clk),
        .data(inputR),
        .write_address(write_addr[$clog2(depth)-1:0]),
        .read_address(read_addr[$clog2(depth)-1:0]),
        .we(write && !full),   // a write to a full FIFO is dropped, never overwrites unread data
        .q(outputR)
    );

    always@(posedge wr_clk)
        begin
            write_c <= write;
            read_c <= read;
            empty_c <= empty;
            outputD <= inputD;
        end

    always@(*)
        if( (empty_c) && (read_c==1'b1) && (write_c==1'b1) )
            begin
                inputD = din;
                inputR = {width{1'bx}};
                dout = outputD;
            end
        else
            begin
                inputD = {width{1'bx}};
                inputR = din;
                dout = outputR;
            end  

//------------------------------------------
// reading address handling

always@(posedge rd_clk)
        if (ap_rst)
            read_addr <= 0;
        else if(read && !empty)
                read_addr <= read_addr+1; 

//---------------------------------------------                     
// writing address handling
    always@(posedge wr_clk)
    if (ap_rst)
        write_addr <= 0;
    else if(write && !full)
        write_addr <= write_addr+1; 

//---------------------------------------------
// empty generation


assign empty = (read_addr == write_addr) ? 1 : 0;

//----------------------------------------------
// full generation


assign full = ((read_addr[$clog2(depth)-1:0] == write_addr[$clog2(depth)-1:0])
            && (read_addr[$clog2(depth)] != write_addr[$clog2(depth)]))    ? 1 : 0;


//----------------------------------------------

endmodule



module ram #(
depth = 16,
size = 16
) (
input clock,
input [size-1:0] data,
input [$clog2(depth)-1:0] write_address,
input [$clog2(depth)-1:0] read_address,
input we,
output [size-1:0] q
);
reg [size-1:0] ram_block [0:depth-1];
always@(posedge clock)
    if(we)
        ram_block[write_address] <= data;

assign q = ram_block[read_address];

endmodule
        """

    # file creation
    with open(os.path.join(path, name_file), "w") as new_file:
        new_file.write(content_file)
