apt update && apt install -y build-essential cmake git  libcurl4-openssl-dev curl libgomp1 libdw1 vim lcov rocm-llvm-dev

rm -rf build
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)"     cmake -S . -B build -DGGML_HIP=ON -DAMDGPU_TARGETS=gfx942 -DCMAKE_BUILD_TYPE=Debug -DLLAMA_CURL=ON     && cmake --build build --config Debug -- -j$(nproc)

export LLVM_PROFILE_FILE=code_cov_%9999m.profraw

./build/bin/test-backend-ops perf -o MUL_MAT -p n=512
./build/bin/test-backend-ops perf -o MUL_MAT -p q4_K

export LLAM_MODEL_PATH=/scratch/users/pzhang12/llama/Meta-Llama-3.1-8B-Instruct-gguf/Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf
./build/bin/llama-bench -m ${LLAM_MODEL_PATH} -p 32,64,128,256,512,1024,2048,4096 -ngl 999


LLVM_REPORT_DIR=llamacpp_report_llvmcov
rm -rf ${LLVM_REPORT_DIR}
mkdir -p ${LLVM_REPORT_DIR}

find . -type f -name "*.profraw" > rawprofiles.list
/opt/rocm/llvm/bin/llvm-profdata merge --sparse --input-files=rawprofiles.list --output=merged.profdata
/opt/rocm/llvm/bin/llvm-cov show --instr-profile=merged.profdata --ignore-filename-regex="third_party*" --ignore-filename-regex="tests*" --format=html --output-dir=${LLVM_REPORT_DIR} -object=build/bin/libllama.so -object=build/bin/libggml.so -object=build/bin/libggml-base.so -object=build/bin/libggml-hip.so

GCOV_REPORT_DIR=llamacpp_report_gcov
rm -rf ${GCOV_REPORT_DIR}
mkdir -p ${GCOV_REPORT_DIR}
lcov --capture --directory . --output-file gcoverage.info --exclude "*tests/**" --exclude "*third_party/*" --exclude "/usr/*" --exclude "*tools/*"
genhtml gcoverage.info --output-directory ${GCOV_REPORT_DIR}