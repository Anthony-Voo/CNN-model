# Real designs that are never trained on

`epfl_div`, `epfl_sqrt`, `epfl_square`: the three EPFL arithmetic benchmarks the shared designs folder
leaves out, from https://github.com/jpsety/verilog_benchmark_circuits (EPFL suite, MIT license),
re-synthesized with yosys to the shared gate set. Together with the shared hold-outs (`csaw_c1_*`,
`epfl_i2c`, `epfl_max`) they are used only by `ghostgate_cnn.hardset --split holdout`, to test the CNN on
hardware it has never seen.

## Held-out designs from GitHub (`hold_*`)

Never trained on, and from repositories no training or calibration design comes from. License texts: `DESIGN_LICENSES.md`.
Made with yosys 0.33 (`abc -g AND,NAND,OR,NOR,XOR,XNOR`).

| Repository | Commit | License | Designs |
|---|---|---|---|
| https://github.com/YosysHQ/picorv32 | ef203c2b0a | ISC | 8 |
| https://github.com/alexforencich/verilog-i2c | a65be4045e | MIT | 8 |
| https://github.com/alexforencich/verilog-uart | 1b867e53af | MIT | 1 |
| https://github.com/darklife/darkriscv | 09cd936333 | BSD | 8 |
| https://github.com/nandland/spi-master | 1ab581969f | MIT | 2 |
| https://github.com/secworks/prince | 1c6aa524ad | BSD | 2 |
| https://github.com/secworks/sha3 | cd7a088e72 | BSD | 2 |
| https://github.com/secworks/siphash | 5e83b2914a | BSD | 2 |
| https://github.com/ultraembedded/core_enet | 05ecb69278 | Apache-2.0 | 4 |
| https://github.com/ultraembedded/core_jpeg | bb03cce45d | Apache-2.0 | 8 |
