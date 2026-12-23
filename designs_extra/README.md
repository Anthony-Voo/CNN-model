# Extra real designs for the CNN's training windows

ISCAS-85 (`iscas85_*`, combinational) and ISCAS-89 (`iscas89_*`, sequential; flip-flops are cut into
pseudo inputs/outputs when loaded) benchmark circuits, taken as structural Verilog from
https://github.com/santoshsmalagi/Benchmarks and re-synthesized with yosys to the same gate set as the
shared designs (`abc -g AND,NAND,OR,NOR,XOR,XNOR`). Circuits under 150 gates were left out.

Used by `ghostgate_cnn.hardset` together with the shared `ghostgate/designs` folder. They roughly double
the number of distinct real designs the CNN trains on, which is what brings its false alarms on real
hardware down. The held-out designs (`csaw_c1_*`, `epfl_i2c`, `epfl_max`) stay held out.

## Designs from GitHub (`gh_*`)

Whole modules of open-source CPUs, bus, network, display and crypto cores. License texts: `DESIGN_LICENSES.md`.
Made with yosys 0.33 (`abc -g AND,NAND,OR,NOR,XOR,XNOR`).

| Repository | Commit | License | Designs |
|---|---|---|---|
| https://github.com/BrunoLevy/learn-fpga | f5ada24ae6 | BSD | 15 |
| https://github.com/alexforencich/verilog-axi | 516bd5dadc | MIT | 16 |
| https://github.com/alexforencich/verilog-axis | 48ff7a7e2e | MIT | 16 |
| https://github.com/alexforencich/verilog-ethernet | 77320a9471 | MIT | 16 |
| https://github.com/ben-marshall/croyde-riscv | af518660da | MIT | 16 |
| https://github.com/olofk/serv | f200eb2ed7 | ISC | 15 |
| https://github.com/projf/projf-explore | dd212c2e5e | MIT | 16 |
| https://github.com/secworks/aes | 953247a75a | BSD | 2 |
| https://github.com/secworks/blake2s | 743f6b209b | BSD | 4 |
| https://github.com/secworks/chacha | c853bb3893 | BSD | 3 |
| https://github.com/secworks/poly1305 | b783219ec6 | BSD | 3 |
| https://github.com/secworks/sha1 | f6221d41cb | BSD | 3 |
| https://github.com/secworks/sha256 | ccb3c08a2e | BSD | 9 |
| https://github.com/secworks/sha512 | 24b0489152 | BSD | 4 |
| https://github.com/ultraembedded/biriscv | 6af9c4be5a | Apache-2.0 | 16 |
| https://github.com/ultraembedded/riscv | 7ae6f803e3 | BSD | 16 |

`ben-marshall/uart` is left out on purpose: the UART in the GHOST benchmark, which is used only for testing, comes from it.
