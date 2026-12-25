#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")/.."
test ! -L build || { echo "refusing external build" >&2; exit 2; }
source /etc/profile
module load maca/3.10.0
mkdir -p build
mxcc -O3 -std=c++17 -x maca -offload-arch native --maca-path=/opt/maca -fPIC -shared ops/csrc/compress.cpp ops/csrc/decode_commit.cpp ops/csrc/decode_draft.cpp ops/csrc/decode_hp.cpp ops/csrc/decode_main.cpp ops/csrc/decode_q6.cpp ops/csrc/decode_select.cpp ops/csrc/engram.cpp ops/csrc/grouped.cpp ops/csrc/official.cpp ops/csrc/p2p_twin.cpp ops/csrc/residual.cpp ops/csrc/route.cpp ops/csrc/sparse.cpp ops/csrc/w8.cpp -lmcblasLt -lmcFlashAttn -lmccl -o build/libljqinfer_c588_ops.so
g++ -O3 -std=c++17 -fPIC -shared ops/csrc/c588_host.cpp -o build/libc588_host.so
g++ -O3 -std=c++17 -fPIC -shared ops/csrc/c588_engram_prepare.cpp -o build/libc588_engram_prepare.so
mxcc -O3 -ffp-contract=off -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/draft13.cpp -o build/libdraft13.so
mxcc -O3 -ffp-contract=off -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/decode_sample.cpp -o build/libdecode_sample.so
mxcc -O3 -DGRP=4 -DSPL=4 -DDUAL=1 -DDEDUP=1 -DPREACT=0 -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/r23_ordinal.cpp -o build/libr23_ordinal.so
mxcc -O3 -std=c++17 -offload-arch native -x maca -fPIC -shared ops/csrc/r16_ptr.cpp -lmcblas -o build/libr16_ptr.so
mxcc -O3 -std=c++17 -offload-arch native -x maca -fPIC -shared ops/csrc/r24_route.cpp -o build/libr24_route.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/ep16_compact.cpp -o build/libep16_compact.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/ep16_fp4_prefill.cpp -o build/libep16_fp4_prefill.so
mxcc -O3 -DEP16_ORDINAL -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/ep16_compact.cpp -o build/libep16_ordinal_prefill.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/m13_fixed_project.cpp -o build/libfixed_project.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/decode_hc_project.cpp -o build/libhc_project.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/prefill/m13_hc.cpp -o build/libhc4.so
mxcc -O3 -std=c++17 -fPIC -shared -x maca ops/prefill/direct_flash4.cpp -o build/libdirect_flash4.so
mxcc -O3 -ffp-contract=off -std=c++17 -x maca -offload-arch native --maca-path=/opt/maca -fPIC -shared ops/csrc/decode_{q6,main,commit,select,draft}.cpp ops/csrc/decode_csa_split.cpp -o build/libdecode_c588.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/prefill/index_score.cpp -o build/libidx7.so
mxcc -O3 -std=c++17 -fPIC -shared -x maca ops/prefill/long32_select.cpp -o build/liblong32select.so
for k in dense packed; do
 libs=(); [[ $k != dense ]] || libs=(-lmcblas)
 mxcc -O3 -std=c++17 -shared -fPIC -x maca -Iops/csrc ops/csrc/q6_$k.cpp "${libs[@]}" -o build/libq6_$k.so
done
mxcc -O3 -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/decode_plugins/mma.cpp -o build/libmma.so
mxcc -O3 -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/decode_plugins/dot.cpp -o build/libdot.so
mxcc -O3 -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/decode_plugins/fork.cpp -o build/libfork.so
mxcc -O3 -std=c++17 -Iops/csrc -offload-arch native -x maca -fPIC -shared ops/csrc/decode_plugins/mla.cpp -o build/libmla.so
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/ep16_routed.cpp -o build/libep16_routed.so
c++ -O3 -march=native -fPIC -shared ops/prefill/host_engram_half.cpp -o build/libengram_half14.so
"${PYTHON:-$HOME/py310_maca/bin/python3}" -m pip install --disable-pip-version-check --no-index --no-deps --target build/pydeps config/wheels/*.whl
mxcc -O3 -std=c++17 -ffp-contract=off -fPIC -shared -x maca ops/csrc/fp8_dense.cpp -o build/libfp8_dense.so
sha256sum build/*.so > build/native.sha256
