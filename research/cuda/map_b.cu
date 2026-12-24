// map_b.cu times mapping B: several keys per thread. Each thread holds 2, 4, 8 or 16
// keys in registers of fixed length. The compares inside one thread need no shuffle,
// and a compare across two threads uses one shuffle. The network is the matrix
// construction of design decision D1: one column per thread, and one merge of the
// columns across threads.
//
// build.ps1 compiles map_b.cu once per config, with -DNET_CASE naming the network.
#include "case.h"
#include "common.cuh"
#include "kernels.cuh"
#include "networks.gen.cuh"

int main(int argc, char **argv) {
  return run_widths(parse_options(argc, argv), [](auto key) {
    return warp_trial<decltype(key), NET_TYPE>("B several keys per thread", NET_NAME);
  });
}
