set -e
source /data/apps/ascend-cann9/env.sh
T=$ASCEND_HOME_PATH/aarch64-linux/tikcpp/tikcfw
bisheng -std=c++17 -xcce -O2 --cce-aicore-arch=dav-c220-vec -fPIC -shared -I$T -I$T/impl -I$T/interface bucket.cpp -L$ASCEND_HOME_PATH/lib64 -lruntime -lascendcl -o libbucket.so
