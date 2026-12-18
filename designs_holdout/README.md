# Real designs that are never trained on

`epfl_div`, `epfl_sqrt`, `epfl_square`: the three EPFL arithmetic benchmarks the shared designs folder
leaves out, from https://github.com/jpsety/verilog_benchmark_circuits (EPFL suite, MIT license),
re-synthesized with yosys to the shared gate set. Together with the shared hold-outs (`csaw_c1_*`,
`epfl_i2c`, `epfl_max`) they are used only by `ghostgate_cnn.hardset --split holdout`, to test the CNN on
hardware it has never seen.
