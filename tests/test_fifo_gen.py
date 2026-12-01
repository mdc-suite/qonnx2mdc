"""fifo_gen.v: a write to a full FIFO must not overwrite unread data (simulated with iverilog)."""
import os
import shutil
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from backend import generate_FIFO_file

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
    // six writes into a 4-deep FIFO, ignoring full_n as a broken producer would
    for (i = 1; i <= 6; i = i + 1) begin
        @(negedge clk) write = 1; din = i;
    end
    @(negedge clk) write = 0;
    $display("full_n=%0d", full_n);
    for (i = 0; i < 4; i = i + 1) begin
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
    # the first four values come out in order; the fifth and sixth writes were dropped
    assert [l for l in lines if l.startswith("dout")] == [f"dout={v}" for v in (1, 2, 3, 4)], out
    assert lines[-1] == "empty_n=0"


if __name__ == "__main__":
    test_full_fifo_keeps_its_data()
    print("PASS")
