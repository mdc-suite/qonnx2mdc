"""fifo_gen.v (simulated with iverilog): a write to a full FIFO must not overwrite unread data, and a random
stream of writes and reads comes out in order.

The FIFO reads its RAM on the clock edge into dout (first word fall through), so it holds depth words in
the RAM plus one in dout, and deep FIFOs can be block RAM."""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from qonnx2mdc.backend import generate_FIFO_file

TB = """
`timescale 1ns / 1ps
module tb;
reg clk = 0, rst = 1, write = 0, read = 0;
reg [7:0] din = 0;
wire [7:0] dout;
wire full_n, empty_n;
integer i;
fifo_gen #(.width(8), .depth(4)) dut(.full_n(full_n), .din(din), .write(write), .empty_n(empty_n),
                                      .dout(dout), .read(read), .ap_clk(clk), .ap_rst(rst));
always #5 clk = !clk;
initial begin
    @(negedge clk) rst = 0;
    // six writes into a 4-deep FIFO (4 words in the RAM, 1 in dout), ignoring full_n as a broken producer would
    for (i = 1; i <= 6; i = i + 1) begin
        @(negedge clk) write = 1; din = i;
    end
    @(negedge clk) write = 0;
    $display("full_n=%0d", full_n);
    for (i = 0; i < 5; i = i + 1) begin
        @(negedge clk) $display("dout=%0d", dout); read = 1;
        @(negedge clk) read = 0;
    end
    $display("empty_n=%0d", empty_n);
    $finish;
end
endmodule
"""


def test_full_fifo_keeps_its_data():
    if shutil.which("iverilog") is None:
        print("SKIP: iverilog not installed")
        return
    with tempfile.TemporaryDirectory() as d:
        generate_FIFO_file(d)
        with open(os.path.join(d, "tb.v"), "w") as f:
            f.write(TB)
        subprocess.run(["iverilog", "-g2012", "-o", "sim", "fifo_gen.v", "tb.v"], cwd=d, check=True)
        out = subprocess.run(["vvp", "sim"], cwd=d, check=True, capture_output=True, text=True).stdout
    lines = [l for l in out.splitlines() if "=" in l]
    assert lines[0] == "full_n=0"
    # the first five values come out in order; the sixth write was dropped
    assert [l for l in lines if l.startswith("dout")] == [f"dout={v}" for v in (1, 2, 3, 4, 5)], out
    assert lines[-1] == "empty_n=0"


# Driven as the HLS actors do (write only when full_n, read only when empty_n)
TB_RANDOM = """
`timescale 1ns / 1ps
// Random test of fifo_gen, driven as the HLS actors do (write only when full_n, read only when empty_n):
// every word read equals the oldest unread word written, nothing is lost, the FIFO takes at least depth words,
// and with write and read always on it moves one word per cycle.
module tb_random;
    parameter W = 12, D = 32;
    reg clk = 0, rst = 1, write = 0, read = 0;
    reg [W-1:0] din = 0;
    wire full_n, empty_n;
    wire [W-1:0] dout;
    fifo_gen #(.width(W), .depth(D)) dut(.full_n(full_n), .din(din), .write(write), .empty_n(empty_n),
                                          .dout(dout), .read(read), .ap_clk(clk), .ap_rst(rst));
    always #5 clk = ~clk;
    reg [W-1:0] q [0:65535];
    integer head = 0, tail = 0, errors = 0, i, pw, pr, moved, filled;
    task cycle; begin
        @(posedge clk); #0;
        if (read && empty_n) begin
            if (head == tail) begin errors = errors + 1; $display("ERROR read with nothing written"); end
            else if (dout !== q[head % 65536]) begin
                errors = errors + 1;
                if (errors < 5) $display("ERROR word %0d: got %h expected %h", head, dout, q[head % 65536]);
            end
            head = head + 1;
        end
        if (write && full_n) begin q[tail % 65536] = din; tail = tail + 1; end
        #1;
    end endtask
    task drive(input integer pwr, input integer prd); begin
        write = ($urandom % 100) < pwr && full_n;
        din = $urandom;
        read = ($urandom % 100) < prd && empty_n;
    end endtask
    initial begin
        repeat (3) @(posedge clk); #1 rst = 0;
        // random traffic at several write/read rates
        for (pw = 10; pw <= 100; pw = pw + 30)
            for (pr = 10; pr <= 100; pr = pr + 30)
                for (i = 0; i < 2000; i = i + 1) begin drive(pw, pr); cycle; end
        // drain
        write = 0;
        for (i = 0; i < 4 * D + 10; i = i + 1) begin read = empty_n; cycle; end
        if (head != tail) begin errors = errors + 1; $display("ERROR %0d words left after draining", tail - head); end
        // capacity: writes only
        read = 0; filled = 0;
        for (i = 0; i < 2 * D + 10; i = i + 1) begin write = full_n; din = $urandom; if (full_n) filled = filled + 1; cycle; end
        write = 0;
        if (filled < D) begin errors = errors + 1; $display("ERROR capacity %0d < depth %0d", filled, D); end
        for (i = 0; i < 4 * D + 10; i = i + 1) begin read = empty_n; cycle; end
        // throughput: write and read always on
        moved = 0;
        for (i = 0; i < 1000; i = i + 1) begin
            write = full_n; din = $urandom; read = empty_n; if (empty_n) moved = moved + 1; cycle;
        end
        if (moved < 990) begin errors = errors + 1; $display("ERROR %0d words in 1000 cycles", moved); end
        $display("RESULT depth %0d: %0d words checked, capacity %0d, %0d words in 1000 cycles, errors %0d", D, head, filled, moved, errors);
        $finish;
    end
endmodule
"""


def test_random_traffic():
    if shutil.which("iverilog") is None:
        print("SKIP: iverilog not installed")
        return
    with tempfile.TemporaryDirectory() as d:
        generate_FIFO_file(d)
        with open(os.path.join(d, "tb.v"), "w") as f:
            f.write(TB_RANDOM)
        for depth in (4, 32, 128):        # 128: the block RAM branch
            subprocess.run(["iverilog", "-g2012", f"-Ptb_random.D={depth}", "-o", "sim", "fifo_gen.v", "tb.v"],
                           cwd=d, check=True)
            out = subprocess.run(["vvp", "sim"], cwd=d, check=True, capture_output=True, text=True).stdout
            result = [l for l in out.splitlines() if l.startswith("RESULT")]
            assert result and result[0].endswith("errors 0") and "ERROR" not in out, out
            assert f"capacity {depth + 1}," in result[0], result


def test_full_n_is_a_register():
    """full_n is a flip-flop, not a compare of the read and write addresses: that compare was the first two
    logic levels of 238 of the 488 failing paths of the routed 224x224 test design at 250 MHz (address -> full_n
    -> the producer's write_nb logic -> its BRAM enable). test_random_traffic checks that the register holds
    the right value: a late full drops words, an early one lowers the capacity below depth + 1."""
    with tempfile.TemporaryDirectory() as d:
        generate_FIFO_file(d)
        src = open(os.path.join(d, "fifo_gen.v")).read()
    assert "reg full;" in src and "assign full_n = !full;" in src, src
    assert "wire full" not in src and "write_addr[A] != read_addr[A]" not in src and "read_addr[A] != write_addr[A]" not in src, src


if __name__ == "__main__":
    test_full_fifo_keeps_its_data()
    test_random_traffic()
    test_full_n_is_a_register()
    print("PASS")
