# Copyright (C) 2024 Università degli Studi di Cagliari
# Licensed under BSD 3-Clause License (see LICENSE)
# Authors: Francesco Ratto, Federico Manca (<name>.<surname>@unica.it)

from qonnx2mdc.frontend import frontend 
from qonnx2mdc.backend import backend
from qonnx2mdc.writers.TCLWriter import PART


def main():
    print("------------- QONNX TO MDC ---------")
    
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('path1', type=str, help='Path for onnxmodel')
    parser.add_argument('path2', type=str, help='Path for results')
    parser.add_argument('--target-fps', type=float, default=None,
                        help='images per second the folded pes must reach (default: the slowest actor)')
    parser.add_argument('--clock-mhz', type=float, default=100,
                        help='clock of the HLS synthesis and of the performance report (default: 100)')
    parser.add_argument('--parallel', action='store_true',
                        help='generate the parallel design (S values per stream word, P output channels per word), '
                             'with the widths chosen for the target fps (default: one value per word)')
    parser.add_argument('--part', type=str, default=PART,
                        help=f'FPGA part of the HLS synthesis scripts (default: {PART})')
    args = parser.parse_args()

    path1 = args.path1
    path2 = args.path2
    
    
    print("------------- Frontend ----------")
    model = frontend(path1, path2)

    print("------------ Backend -----------")
    backend(path2, model, args.target_fps, args.clock_mhz, parallel=True if args.parallel else None,
            part=args.part)

if __name__ == "__main__":
    main()




