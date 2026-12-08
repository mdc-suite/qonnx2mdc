"""Parallel line buffer of a Conv (ConvWriter.write_parallel_line_buffer, step 3d).

A Python reference gives the window of every output pixel from the padded input (HWC order). It is
first checked against today's line buffer (one value per cycle, order kh, kw, channel). The parallel
line buffer must then send, per output pixel, R replays of Ci/S window words, value (kh, kw, l) at lane
(kh * K_w + kw) * S + l, for several S and R, on two images in a row, and read the whole input of each
image (also the rows no window needs, as in a 1x1 stride 2 Conv on an even size).

Run: python tests/test_parallel_line_buffer.py
Needs: g++ and the Vitis HLS include folder (VITIS_INCLUDE).
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
from onnx import helper

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))
from test_exact_add_concat_gemm import quant, save

VITIS_INCLUDE = os.environ.get("VITIS_INCLUDE", "/home/fede/PhD/Vitis_HLS/2022.2/include")


def build(path, c, h, k, pad, stride, group):
    rng = np.random.default_rng(0)
    co = c
    ho = (h + 2 * pad - k) // stride + 1
    nodes = [quant("x", "xq", "s_in", "Quant_0"), quant("w0", "Quant_1_out0", "s_w", "Quant_1"),
             helper.make_node("Conv", ["xq", "Quant_1_out0", "b0"], ["o"], kernel_shape=[k, k], pads=[pad] * 4,
                              strides=[stride] * 2, group=group, dilations=[1, 1], name="Conv_0")]
    save(nodes, [("w0", rng.uniform(-1, 1, (co, c // group, k, k))), ("b0", np.zeros(co))], ("x", [1, c, h, h]),
         ("o", [1, co, ho, ho]), {"xq": [1, c, h, h], "Quant_1_out0": [co, c // group, k, k]}, path)


def generate(tmp, case):
    """Network with S = 1; returns the ConvWriter of Conv_0 and the output folder."""
    from writers import ConvWriter
    from backend import backend
    from frontend import frontend
    made = []
    original = ConvWriter.write_HLS

    def keep(self, path):
        made.append(self)
        return original(self, path)

    ConvWriter.write_HLS = keep
    try:
        model_path = os.path.join(tmp, "m.onnx")
        build(model_path, *case)
        out = os.path.join(tmp, "out")
        backend(out, frontend(model_path, out))
    finally:
        ConvWriter.write_HLS = original
    return made[0], os.path.join(out, "example_output")


def reference(x, k, pad, stride, s=None, replays=1):
    """Window values in the order the line buffer sends them; x is (H, W, C)."""
    h, w, c = x.shape
    xp = np.pad(x, ((pad, pad), (pad, pad), (0, 0)))
    ho, wo = (h + 2 * pad - k) // stride + 1, (w + 2 * pad - k) // stride + 1
    out = []
    for i in range(ho):
        for j in range(wo):
            win = xp[i * stride:i * stride + k, j * stride:j * stride + k, :]      # (k, k, c)
            if s is None:
                out += list(win.reshape(-1))                                        # kh, kw, channel
            else:
                for _ in range(replays):
                    for cw in range(c // s):
                        out += list(win[:, :, cw * s:(cw + 1) * s].reshape(-1))      # kh, kw, lane
    return out


HARNESS = r"""
#include <cstdio>
#include "stream_width_convert.h"
#include "line_buffer_Conv_0.h"
int main(int argc, char** argv) {
    FILE* f = fopen(argv[1], "r"); double d; int n = NVALUES;
    static double v[NVALUES];
    for (int i = 0; i < n; i++) fscanf(f, "%lf", &v[i]);
    for (int image = 0; image < 2; image++) {
        hls::stream<IN_T> in; hls::stream<OUT_T> out;
        for (int i = 0; i < n / S; i++) { IN_T w = 0; @PACK@ in.write(w); }
        line_buffer_Conv_0(in, out);
        while (!out.empty()) { OUT_T w = out.read(); @UNPACK@ }
        printf("left %d\n", (int)in.size());
    }
    return 0;
}
"""


def run(d, values, act, s, lanes, in_t, out_t):
    if s is None:     # today's line buffer: one value per word
        pack, unpack, s = f"w = ({act})v[i];", 'printf("%.12g\\n", w.to_double());', 1
    else:
        pack = f"for (int l = 0; l < {s}; l++) set_lane<{act}, {s}>(w, l, ({act})v[i * {s} + l]);"
        unpack = f'for (int l = 0; l < {lanes}; l++) printf("%.12g\\n", get_lane<{act}, {lanes}>(w, l).to_double());'
    src = (HARNESS.replace("NVALUES", str(len(values))).replace("IN_T", in_t).replace("OUT_T", out_t)
           .replace("@PACK@", pack).replace("@UNPACK@", unpack).replace("S;", f"{s};"))
    if not os.path.exists(os.path.join(d, "stream_width_convert.h")):
        src = src.replace('#include "stream_width_convert.h"\n', "#include <hls_stream.h>\n")
    open(os.path.join(d, "main.cpp"), "w").write(src)
    np.savetxt(os.path.join(d, "x.txt"), values)
    r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o", os.path.join(d, "sim"),
                        os.path.join(d, "main.cpp"), os.path.join(d, "line_buffer_Conv_0.cpp")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-1500:]
    lines = subprocess.run([os.path.join(d, "sim"), os.path.join(d, "x.txt")], capture_output=True,
                           text=True).stdout.splitlines()
    lines = [l for l in lines if not l.startswith("INFO")]
    images, cur = [], []
    for l in lines:
        if l.startswith("left"):
            images.append((cur, int(l.split()[1])))
            cur = []
        else:
            cur.append(float(l))
    return images


# (channels, size, kernel, pad, stride, group), [(S, replays), ...]
CASES = [((6, 8, 3, 1, 1, 1), [(1, 1), (2, 2), (3, 1), (6, 3)]),
         ((6, 9, 3, 1, 2, 6), [(2, 1), (3, 1), (6, 1)]),        # depthwise, stride 2, odd size
         ((4, 6, 1, 0, 1, 1), [(2, 3), (4, 2)]),
         ((4, 6, 1, 0, 2, 1), [(2, 1), (4, 2)])]                # rows and columns no window needs


def test_parallel_line_buffer():
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    rng = np.random.default_rng(1)
    for case, widths in CASES:
        c, h, k, pad, stride, _ = case
        with tempfile.TemporaryDirectory() as tmp:
            writer, out = generate(tmp, case)
            d1 = os.path.join(out, "Cpp", "Conv_0")
            header = open(os.path.join(d1, "line_buffer_Conv_0.h")).read()
            act = re.search(r"stream\s*<\s*(\w+)\s*>\s*&\s*input_0", header).group(1)
            x = np.round(rng.uniform(-8, 7.9, (h, h, c)) * 16) / 16          # 8-bit input, 2^-4 steps
            values = x.reshape(-1)
            if stride == 1 or k > 1:     # today's line buffer leaves unread rows in the 1x1 stride 2 case
                for got, left in run(d1, values, act, None, 1, act, act):
                    assert got == reference(x, k, pad, stride) and left == 0, (case, "today's line buffer", left)
            for s, replays in widths:
                d = os.path.join(tmp, f"s{s}_r{replays}")
                cal = os.path.join(tmp, f"cal_s{s}_r{replays}")
                shutil.copytree(d1, d)
                shutil.copytree(os.path.join(out, "CAL"), cal)
                writer.write_parallel_line_buffer(cal, d, s, replays)
                lanes = k * k * s
                for got, left in run(d, values, act, s, lanes, f"WORD{s}_{act}", "WINDOW_Conv_0"):
                    assert got == reference(x, k, pad, stride, s, replays), (case, s, replays)
                    assert left == 0, (case, s, replays, "input not fully read", left)
                text = open(os.path.join(cal, "line_buffer_Conv_0.cal")).read()
                sizes = dict((p, int(n)) for n, p in re.findall(r"int\(size=(\d+)\) (\w+)", text))
                assert sizes["output_0"] == sizes["input_0"] * k * k, (case, sizes)


def test_one_read_per_memory():
    """The window reads every row slot and bank of the buffer at the unrolled loop indexes, so each memory has
    one read per cycle. A row or bank picked by a counter gives each memory K_h or K_w reads per cycle, and HLS
    then keeps K copies of it (RAM_1WNR): 54 BRAM18 instead of 18 for an ImageNet 3x3 line buffer."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 1, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 2, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        reads = re.findall(r"=\s*buf\[([^\]]+)\]\[([^\]]+)\]", src)
        assert reads == [("r", "b")], reads


def count_iterations(c, h, k, pad, stride, s, replays):
    """Loop iterations (cycles at II = 1) of one image of the line buffer, all input there and the output
    never full; returns (iterations, window words sent, input words left)."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (c, h, k, pad, stride, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, s, replays)
        header = open(os.path.join(d, "line_buffer_Conv_0.h")).read()
        word = re.search(r"stream\s*<\s*(\w+)\s*>\s*&\s*input_0", header).group(1)
        cpp = os.path.join(d, "line_buffer_Conv_0.cpp")
        src = open(cpp).read()
        assert src.count("#pragma HLS PIPELINE II=1") == 1
        open(cpp, "w").write("long ITERS = 0;\n" + src.replace("#pragma HLS PIPELINE II=1",
                                                              "#pragma HLS PIPELINE II=1\n\t\tITERS++;"))
        open(os.path.join(d, "main.cpp"), "w").write(f"""
#include <cstdio>
#include "line_buffer_Conv_0.h"
extern long ITERS;
int main() {{
    hls::stream<{word}> in; hls::stream<WINDOW_Conv_0> out;
    for (int i = 0; i < {h * h * c // s}; i++) in.write({word}(0));
    line_buffer_Conv_0(in, out);
    printf("%ld %d %d\\n", ITERS, (int)out.size(), (int)in.size());
}}""")
        r = subprocess.run(["g++", "-std=c++14", "-w", "-O1", "-I" + VITIS_INCLUDE, "-I" + d, "-o",
                            os.path.join(d, "sim"), os.path.join(d, "main.cpp"), cpp], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-1500:]
        lines = subprocess.run([os.path.join(d, "sim")], capture_output=True, text=True).stdout.splitlines()
        line = [l for l in lines if l[:1].isdigit()][-1]          # skip the INFO and WARNING lines of hls::stream
    return tuple(map(int, line.split()))


def test_reads_while_sending():
    """The loop reads an input word and sends a window word in the same cycle, so one image takes about
    max(input words, window words) iterations (cycles at II = 1), not their sum. When each cycle did one or
    the other, the producer behind a 32-deep FIFO stalled during every burst of window words (MNIST RTL
    simulation: 102507 cycles per image instead of 60447)."""
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    c, h, k, pad, s = 6, 8, 3, 1, 2
    iters, sent, left = count_iterations(c, h, k, pad, 1, s, 1)
    reads, sends = (h + 2 * pad) ** 2 * c // s, h * h * c // s        # 300 positions, 192 window words
    assert sent == sends and left == 0, (iters, sent, left)
    # the sends after the last read: the last row of windows, at most W + 2 * pad positions of CW words
    assert reads <= iters <= reads + (h + 2 * pad) * c // s, (iters, reads, sends)


def test_stride_two_reads_ahead():
    """Stride 2: the ring holds K_h + 2 rows, so both new rows of the next window row are read while this one
    is sent, and one image takes about max(input words, window words) iterations. With K_h + 1 rows the
    second row was read while nothing was sent: on the board, 140 k cycles per ImageNet image instead of
    110 k (the stride-2 depthwise Conv_4 and Conv_10 starved the stages after them).
    Case: 6x8x8, 3x3, pad 1, stride 2, S = 2, each window word sent 6 times: 300 reads, 288 window words."""
    if not os.path.isdir(VITIS_INCLUDE):
        print("SKIP: Vitis HLS include folder not found:", VITIS_INCLUDE)
        return
    c, h, k, pad, s, replays = 6, 8, 3, 1, 2, 6
    iters, sent, left = count_iterations(c, h, k, pad, 2, s, replays)
    reads, sends = (h + 2 * pad) ** 2 * c // s, (h // 2) ** 2 * c // s * replays
    assert sent == sends and left == 0, (iters, sent, left)
    # the sends after the last read: the last row of windows, W_out positions of replays x CW words
    assert iters <= max(reads, sends) + (h // 2) * replays * c // s, (iters, reads, sends)


def test_wrap_in_one_step():
    """The window's first bank and row slot wrap with one select chosen from the old value, not with an add
    followed by two compare-subtract steps: that chain was the critical path of every ImageNet line buffer
    (4.36 ns at a 3.3 ns HLS target; 3.50 ns after the change)."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 2, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 2, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        assert "if (cbank >=" not in src and "if (base >=" not in src, src
        assert "const bool two = cbank >=" in src


def test_narrow_counters():
    """Position counters are ap_uint as wide as their largest value, not int: as 32-bit int the compare of
    the window row th with the input row hin was a 6-CARRY8 chain, the critical path of the routed ImageNet
    design (4.3 ns at a 4 ns target). Case: 6x8x8, 3x3, pad 1, stride 2: padded 10x10, 2 channel words."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 2, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 3, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        for v in ["hin", "win", "th", "tw", "cw", "reads", "sent", "k", "c"]:
            assert not re.search(r"\bint\b[^;]*\b%s = " % v, src), v
        assert "ap_uint<4> hin = 0" in src and "ap_uint<8> reads = 0" in src, src    # 10 rows; 10x10x2 = 200 reads


def test_bank_flags_are_registers():
    """cbank is an ap_uint and the bank address select reads one flag register per bank (lo[b] = b < cbank,
    set when cbank moves), and the window bank mux one bank register per column (bsel[j] = (cbank + j) % K_w),
    not a compare of cbank: as a 32-bit int compare in front of the LUTRAM address it
    was the routed critical path of the ImageNet design (line_buffer_Conv_43, 15 logic levels, WNS -0.910 ns
    at 4 ns). The C simulation in test_parallel_line_buffer checks the values; this checks the source."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 2, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 3, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        assert "ap_uint<2> cbank = 0" in src and "int cbank = " not in src, src    # banks 0..2
        # since the read address is a register (test_read_address_is_a_register), the bank flag is compared against
        # constants when the pixel moves, and selects the next pixel's base
        assert "pb[b] = lo ? na1 : na;" in src and "(b < cbank" not in src and "b < nc" not in src, src
        # the bank of window column j is a register too (cbank + j before the bank mux was the next path, 4.1 ns)
        assert "v[row][bsel[j]]" in src and "const int cj = cbank + j" not in src, src


def test_read_checks_are_registers():
    """The read side decides from registers: padding flags prow and pcol (set when hin and win move) and
    thr = th + stride_h (moved with th). Computed from hin, win and th, the range check (a subtract and a compare,
    as HLS builds hin < 1 || hin >= 113) was the HLS critical path of the ImageNet line buffers, 3.9 ns at a
    3.3 ns target. test_parallel_line_buffer checks the values in C simulation, padded and unpadded."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 2, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 3, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        assert "const bool pad = prow || pcol;" in src and "hin < pad_h_" not in src.split("prow =")[0], src
        assert "hin <= thr)" in src and "hin <= th + " not in src, src


def test_send_does_not_block_reads():
    """The window word is sent with write_nb: while the next stage holds it back, the loop keeps reading input
    (up to stride_h rows ahead). With a blocking write the whole loop stopped, reads too, and the ImageNet
    design ran at 140 k cycles per image instead of 110 k (RTL simulation and board: the stride-2 Conv_4 held
    back by the width converter after its pe). C simulation streams are never full, so this checks the source;
    the RTL simulation of the network is the behaviour check."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 2, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 2, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        assert "if (output_0.write_nb(wd)) {" in src and "output_0.write(wd)" not in src, src
        # the counters of the sent word only move when the write went through
        assert src.index("output_0.write_nb(wd)") < src.index("sent++")
        # the window decides from the read position one iteration before, so its last value was stored >= 2
        # iterations earlier; "inter false" let a load overtake the store of the iteration before (X in RTL)
        assert "#pragma HLS DEPENDENCE variable=buf inter RAW distance=2 true" in src and "variable=buf inter false" not in src
        assert "const bool ready = hin_d > th || (hin_d == th && win_d > tw);" in src


def test_read_address_is_a_register():
    """Each bank is read at a register, ra[b]. The address of the next word, ran[b], comes from counters that run
    one word ahead, and a send only moves ra to ran. When the send's success chose the channel word c and the
    address add of the next load, the write handshake to the BRAM address took 7 to 10 logic levels: the 32
    failing endpoints of the routed ImageNet design (WNS -0.241 ns at 4 ns), closed only by post-route phys_opt.
    test_parallel_line_buffer checks the window values in C simulation; this checks the source."""
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 2, 1))
        d = os.path.join(out, "Cpp", "Conv_0")
        writer.write_parallel_line_buffer(os.path.join(out, "CAL"), d, 2, 1)
        src = open(os.path.join(d, "line_buffer_Conv_0.cpp")).read()
        assert "v[r][b] = buf[r][b][ra[b]];" in src and "+ c];" not in src, src
        send = src[src.index("output_0.write_nb(wd)"):src.index("if (reads < READS")]
        assert "ra[b] = ran[b];" in send and "ran[b] = ran[b] + 1;" in send and "ran[b] = pb[b];" in send, send
        # the lookahead starts one word ahead: its first advance is before the loop
        assert src.index("ran[b] = ran[b] + 1;") < src.index("while (reads < READS"), src
        # the next address moves by + 1, to the pixel base or to the next pixel's base, chosen by flag registers
        # (an add of the channel word c after two compares and the base adds was 4.4 to 5.0 ns at a 3.3 ns target)
        assert "const bool c0 = cl, k0 = kl, w0 = wl;" in src and "+ c;" not in src, src


def test_s_must_divide():
    with tempfile.TemporaryDirectory() as tmp:
        writer, out = generate(tmp, (6, 8, 3, 1, 1, 1))
        try:
            writer.write_parallel_line_buffer(os.path.join(out, "CAL"), os.path.join(out, "Cpp", "Conv_0"), 4, 1)
        except AssertionError as e:
            assert "does not divide" in str(e)
        else:
            raise AssertionError("S = 4 accepted for 6 channels")


if __name__ == "__main__":
    test_parallel_line_buffer()
    test_one_read_per_memory()
    test_reads_while_sending()
    test_wrap_in_one_step()
    test_narrow_counters()
    test_stride_two_reads_ahead()
    test_send_does_not_block_reads()
    test_read_address_is_a_register()
    test_bank_flags_are_registers()
    test_read_checks_are_registers()
    test_s_must_divide()
    print("PASS")
