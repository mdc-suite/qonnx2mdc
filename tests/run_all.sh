#!/bin/bash
# Runs every tests/test_*.py as a script and prints pass, FAIL or SKIP for each.
# usage: bash tests/run_all.sh
# Needs: python with requirements.txt installed. The C simulation tests also need g++, make and the
# Vitis HLS headers: set VITIS_INCLUDE to the include folder, or source Vitis' settings64.sh (XILINX_HLS);
# without them those tests print SKIP. Models in Mnist_Training/ (not in the repository) are used when present.
# Exit status: the number of failed test files.
cd "$(dirname "$0")/.." || exit 1
log=$(mktemp)
fail=0
for t in tests/test_*.py; do
    if python "$t" > "$log" 2>&1; then
        if grep -q "^SKIP" "$log"; then echo "pass $t ($(grep -c '^SKIP' "$log") skipped)"; else echo "pass $t"; fi
    else
        echo "FAIL $t: $(tail -1 "$log")"
        fail=$((fail + 1))
    fi
done
rm -f "$log"
echo "failed: $fail"
exit $fail
