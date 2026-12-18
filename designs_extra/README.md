# Extra real designs for the CNN's training windows

ISCAS-85 (`iscas85_*`, combinational) and ISCAS-89 (`iscas89_*`, sequential; flip-flops are cut into
pseudo inputs/outputs when loaded) benchmark circuits, taken as structural Verilog from
https://github.com/santoshsmalagi/Benchmarks and re-synthesized with yosys to the same gate set as the
shared designs (`abc -g AND,NAND,OR,NOR,XOR,XNOR`). Circuits under 150 gates were left out.

Used by `ghostgate_cnn.hardset` together with the shared `ghostgate/designs` folder. They roughly double
the number of distinct real designs the CNN trains on, which is what brings its false alarms on real
hardware down. The held-out designs (`csaw_c1_*`, `epfl_i2c`, `epfl_max`) stay held out.
