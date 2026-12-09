#!/bin/sh
export LD_LIBRARY_PATH=/home/user/Ascend/ascend-toolkit/cann-8.5.0/aarch64-linux/lib64:/home/user/Ascend/ascend-toolkit/cann-8.5.0/aarch64-linux/lib64/plugin/opskernel:/home/user/Ascend/ascend-toolkit/cann-8.5.0/aarch64-linux/lib64/plugin/nnengine:/usr/local/Ascend/driver/lib64:/usr/local/Ascend/driver/lib64/common:/usr/local/Ascend/driver/lib64/driver
exec "$@"
