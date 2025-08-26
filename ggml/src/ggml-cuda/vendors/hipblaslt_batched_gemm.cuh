#pragma once

#ifdef HIP_ENABLE_WARP_SYNC_BUILTINS
#undef HIP_ENABLE_WARP_SYNC_BUILTINS
// HIP_ENABLE_WARP_SYNC_BUILTINS conflicts with hipblaslt_ext.hpp
#include <hipblaslt/hipblaslt-ext.hpp>
#define HIP_ENABLE_WARP_SYNC_BUILTINS 1
#else
#include <hipblaslt/hipblaslt-ext.hpp>
#endif

#include "ggml-cuda.h"

#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <sstream>
#include <array>

namespace ggml::vendors
{

static std::unordered_map<std::string, int> MAP = {
    {"112|111|2|2|0|2|1024|512|128|1024|128|1024|32",137},
    {"112|111|2|2|0|2|1536|512|128|1024|128|1536|32",228},
    {"112|111|2|2|0|2|2048|512|128|1024|128|2048|32",193},
    {"112|111|2|2|0|2|2560|512|128|1024|128|2560|32",128},
    {"112|111|2|2|0|2|3072|512|128|1024|128|3072|32",228},
    {"112|111|2|2|0|2|3584|512|128|1024|128|3584|32",142},
    {"112|111|2|2|0|2|4096|512|128|1024|128|4096|32",140},
    {"112|111|2|2|0|2|512|512|128|1024|128|512|32",385},
    {"112|111|2|2|2|2|128|512|1024|4096|1024|128|32",828},
    {"112|111|2|2|2|2|128|512|1536|4096|1536|128|32",828},
    {"112|111|2|2|2|2|128|512|2048|4096|2048|128|32",828},
    {"112|111|2|2|2|2|128|512|2560|4096|2560|128|32",828},
    {"112|111|2|2|2|2|128|512|3072|4096|3072|128|32",828},
    {"112|111|2|2|2|2|128|512|3584|4096|3584|128|32",1049},
    {"112|111|2|2|2|2|128|512|4096|4096|4096|128|32",1049},
    {"112|111|2|2|2|2|128|512|512|4096|512|128|32",1254},
    {"112|111|2|2|0|2|64|64|128|1024|128|64|32", 389},
    {"112|111|2|2|2|2|128|64|64|64|64|128|32", 1088},
    {"112|111|2|2|2|2|128|512|512|512|512|128|32", 1249},
};

static int get_hipblaslt_env_val(){
    static int hipblaslt_env_var = -1;
    if(hipblaslt_env_var >= 0){
        return hipblaslt_env_var;
    }
    const char* hipblasltEnvVal = std::getenv("ROCBLAS_USE_HIPBLASLT");
    if(hipblasltEnvVal == nullptr){
        hipblaslt_env_var = 0; // default to 0 if not set
        return hipblaslt_env_var;
    }
    if(strncmp(hipblasltEnvVal, "1", 1) == 0)
    {
        hipblaslt_env_var = 1;
    }
    else
    {
        hipblaslt_env_var = 0;
    }
    return hipblaslt_env_var;
}

static constexpr int hipblaslt_max_workspace_size_bytes = 134217728; // 1MB
static constexpr int BLOCK_SIZE = 64;

inline int DIVUP(int a, int b) {
    return (a + b - 1) / b;
}

inline hipDataType get_hipblaslt_datatype(hipblasDatatype_t dt){
    switch (dt)
    {
    case CUDA_R_16F:
        return HIP_R_16F;
    case CUDA_R_16BF:
        return HIP_R_16BF;
    case CUDA_R_32F:
        return HIP_R_32F;
    default:
        break;
    }
    printf("Unsupported hipblas datatype %d, defaulting to HIP_R_16F\n", dt);
    return HIP_R_16F; // default to 16F
}

inline hipblasComputeType_t get_hipblaslt_compute_type(cublasComputeType_t ct){
    switch (ct)
    {
    case CUBLAS_COMPUTE_16F:
        return HIPBLAS_COMPUTE_16F;
    case CUBLAS_COMPUTE_32F:
        return HIPBLAS_COMPUTE_32F;
    default:
        break;
    }
    printf("Unsupported hipblas compute type %d, defaulting to HIPBLAS_COMPUTE_16F\n", ct);
    return HIPBLAS_COMPUTE_16F; // default to 16F
}

static __global__ void k_hipblaslt_args(hipblaslt_ext::UserArguments *d_userArgs,
        const void **a, const void **b, void **c,
        const uint32_t m, const uint32_t n, const uint32_t k,
        const uint32_t stride_a, const uint32_t stride_b, const uint32_t stride_c,
        const uint32_t stride_a2, const uint32_t stride_b2, const uint32_t stride_c2,
        const uint32_t total_batch
        //int8_t alpha, int8_t beta,
        ) {
    int target_inx = blockIdx.x * blockDim.x + threadIdx.x;
    if (target_inx >= total_batch) {
        return;
    }

    d_userArgs[target_inx].m = m;
    d_userArgs[target_inx].n = n;
    d_userArgs[target_inx].k = k;
    d_userArgs[target_inx].strideA1 = stride_a;
    d_userArgs[target_inx].strideB1 = stride_b;
    d_userArgs[target_inx].strideC1 = stride_c;
    d_userArgs[target_inx].strideD1 = stride_c;
    d_userArgs[target_inx].strideA2 = stride_a2;
    d_userArgs[target_inx].strideB2 = stride_b2;
    d_userArgs[target_inx].strideC2 = stride_c2;
    d_userArgs[target_inx].strideD2 = stride_c2;
    d_userArgs[target_inx].batch = 1;
    d_userArgs[target_inx].a = (void*) (((const char **)a)[target_inx]);
    d_userArgs[target_inx].b = (void*) (((const char **)b)[target_inx]);
    d_userArgs[target_inx].c = (void*) (((      char **)c)[target_inx]);
    d_userArgs[target_inx].d = (void*) (((      char **)c)[target_inx]);
    float* cur_alpha = reinterpret_cast<float*>(d_userArgs[target_inx].alpha);
    float* cur_beta  = reinterpret_cast<float*>(d_userArgs[target_inx].beta);
    *cur_alpha = 1.0f;
    *cur_beta  = 0.0f;
}

struct hipblaslt_batched_gemm_ctx_data{
    hipblasLtHandle_t handle{nullptr};
    void* workspace{nullptr};
    size_t workspace_size{0};
    cudaStream_t stream{nullptr};
};

struct hipblaslt_batched_gemm_problem_desc {
    hipblasOperation_t op_a;
    hipblasOperation_t op_b;
    hipDataType type_a;
    hipDataType type_b;
    hipDataType type_c;
    hipblasComputeType_t type_compute;
    uint32_t m = 0;
    uint32_t n = 0;
    uint32_t k = 0;
    uint32_t lda = 0;
    uint32_t ldb = 0;
    uint32_t ldc = 0;
    uint32_t stride_a = 0;
    uint32_t stride_b = 0;
    uint32_t stride_c = 0;
    uint32_t batch_count = 0;
    std::string hash;
    void* alpha = nullptr;
    void* beta = nullptr;

    inline void process_hash(){
        std::stringstream ss;
        ss << op_a << "|" << op_b << "|" << type_a << "|" << type_b << "|" << type_c << "|" << type_compute
           << "|" << m << "|" << n << "|" << k << "|" << lda << "|" << ldb << "|" << ldc
           << "|" << batch_count;
        hash = ss.str();
    }
};

class hipblaslt_batched_gemm{
public:
    hipblaslt_batched_gemm() = default;

    ~hipblaslt_batched_gemm(){}

    hipblasStatus_t init(const hipblaslt_batched_gemm_problem_desc& prob, const hipblaslt_batched_gemm_ctx_data& ctx) {
        if (initialized_) {
            return HIPBLAS_STATUS_SUCCESS;
        }

        size_t user_arg_size_in_bytes = prob.batch_count * sizeof(hipblaslt_ext::UserArguments);
        if (ctx.handle == nullptr || ctx.workspace == nullptr || ctx.stream == nullptr || ctx.workspace_size < user_arg_size_in_bytes) {
            printf("hipblaslt_batched_gemm: Invalid context data\n");
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
                
        d_userArgs_ = (hipblaslt_ext::UserArguments*) ctx.workspace;
        void* workspace_left = (void*) ((char*) ctx.workspace + user_arg_size_in_bytes);
        gemm_pref_ = std::make_unique<hipblaslt_ext::GemmPreference>();
        gemm_pref_->setMaxWorkspaceBytes(ctx.workspace_size - user_arg_size_in_bytes);
        problem_type_ = std::make_unique<hipblaslt_ext::GemmProblemType>();
        problem_type_->op_a = prob.op_a;
        problem_type_->op_b = prob.op_b;
        problem_type_->type_a = prob.type_a;
        problem_type_->type_b = prob.type_b;
        problem_type_->type_c = prob.type_c;
        problem_type_->type_d = prob.type_c;
        problem_type_->type_compute = prob.type_compute;

        grouped_gemm_ = std::make_unique<hipblaslt_ext::GroupedGemm>(ctx.handle, prob.op_a, prob.op_b, 
            prob.type_a, prob.type_b, prob.type_c, prob.type_c, prob.type_compute);

        hipblasStatus_t status = init_problem(prob, ctx, workspace_left, ctx.workspace_size - user_arg_size_in_bytes);
        if(status != HIPBLAS_STATUS_SUCCESS) {
            printf("Failed to initialize batched matrix multiplication problem\n");
            return status;
        }

        initialized_ = true;
        return HIPBLAS_STATUS_SUCCESS;
    }

    hipblasStatus_t run_gemm(hipblaslt_batched_gemm_problem_desc& prob, const void** a, const void** b, void** c, cudaStream_t stream){
        if(!initialized_) {
            printf("hipblaslt_batched_gemm not initialized\n");
            return HIPBLAS_STATUS_NOT_INITIALIZED;
        }
        dim3 blockSize(BLOCK_SIZE);
        dim3 gridSize(DIVUP(prob.batch_count, BLOCK_SIZE));

        k_hipblaslt_args<<<gridSize, blockSize, 0, stream>>>(d_userArgs_,
                a, b, c,
                prob.m, prob.n, prob.k,
                prob.lda, prob.ldb, prob.ldc,
                prob.stride_a, prob.stride_b, prob.stride_c,
                prob.batch_count);
        if (cudaGetLastError() != cudaSuccess) {
            printf("hipblaslt_batched_gemm: Failed to launch kernel k_hipblaslt_args: %s\n", cudaGetErrorString(cudaGetLastError()));
            return HIPBLAS_STATUS_INTERNAL_ERROR;
        }
        /*
            float      eventMs;
            hipEvent_t start, stop;
            static_cast<void>(hipEventCreate(&start));
            static_cast<void>(hipEventCreate(&stop));
            static_cast<void>(hipEventRecord(start, stream));

            status = grouped_gemm_->run(d_userArgs_, stream);
            if(status != HIPBLAS_STATUS_SUCCESS) {
                printf("Failed to run batched matrix multiplication with cublasGemmBatchedEx\n");
                return status;
            }
            static_cast<void>(hipEventRecord(stop, stream));
            static_cast<void>(hipEventSynchronize(stop));
            static_cast<void>(hipEventElapsedTime(&eventMs, start, stop));
            static_cast<void>(hipEventDestroy(start));
            static_cast<void>(hipEventDestroy(stop));
        */
        hipblasStatus_t status = grouped_gemm_->run(d_userArgs_, stream);
        if(status != HIPBLAS_STATUS_SUCCESS) {
            printf("Failed to run batched matrix multiplication with cublasGemmBatchedEx\n");
            return status;
        }

        return HIPBLAS_STATUS_SUCCESS;
    }

private:
    hipblasStatus_t init_problem(const hipblaslt_batched_gemm_problem_desc& prob, const hipblaslt_batched_gemm_ctx_data& ctx, void* workspace_left, size_t max_workspace_size) {
        workspace_ = workspace_left;
        std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResults;
        hipblaslt_ext::GemmType gemmType = hipblaslt_ext::GemmType::HIPBLASLT_GROUPED_GEMM;
        hipblasStatus_t status = hipblaslt_ext::getAllAlgos(ctx.handle,
                                                     gemmType,
                                                     prob.op_a,
                                                     prob.op_b,
                                                     prob.type_a,
                                                     prob.type_b,
                                                     prob.type_c,
                                                     prob.type_c,
                                                     prob.type_compute,
                                                     heuristicResults);
        if(status != HIPBLAS_STATUS_SUCCESS) {
            printf("Failed to get all algorithms for batched matrix multiplication\n");
        }
        std::vector<int> validIdx;
        int              returnedAlgoCount = heuristicResults.size();

        std::vector<int64_t>                     Ms(prob.batch_count, prob.m);
        std::vector<int64_t>                     Ns(prob.batch_count, prob.n);
        std::vector<int64_t>                     Ks(prob.batch_count, prob.k);
        std::vector<int64_t>                     ldas(prob.batch_count, prob.lda);
        std::vector<int64_t>                     ldbs(prob.batch_count, prob.ldb);
        std::vector<int64_t>                     ldcs(prob.batch_count, prob.ldc);
        std::vector<int64_t>                     ldds(prob.batch_count, prob.ldc);
        std::vector<int64_t>                     strideas(prob.batch_count, prob.stride_a);
        std::vector<int64_t>                     stridebs(prob.batch_count, prob.stride_b);
        std::vector<int64_t>                     stridecs(prob.batch_count, prob.stride_c);
        std::vector<int64_t>                     strideds(prob.batch_count, prob.stride_c);
        std::vector<int64_t>                     batch_counts(prob.batch_count, 1);
        std::vector<hipblaslt_ext::GemmEpilogue> epilogues(prob.batch_count);
        std::vector<hipblaslt_ext::GemmInputs> inputs(prob.batch_count);
        for(int batch =0; batch < prob.batch_count; ++batch) {
            inputs[batch].a = workspace_left;
            inputs[batch].b = workspace_left;
            inputs[batch].c = workspace_left;
            inputs[batch].d = workspace_left;
            inputs[batch].alpha = prob.alpha;
            inputs[batch].beta = prob.beta;
        }
        grouped_gemm_->setProblem(Ms,
                Ns,
                Ks,
                batch_counts,
                ldas,
                ldbs,
                ldcs,
                ldds,
                strideas,
                stridebs,
                stridecs,
                strideds,
                epilogues,
                inputs,
                *problem_type_);

        //const int request_solutions = 1;


        for(int i = 0; i < returnedAlgoCount; i++)
        {
            size_t workspace_size = 0;
            if(grouped_gemm_->isAlgoSupported(heuristicResults[i].algo, workspace_size)
                == HIPBLAS_STATUS_SUCCESS)
            {
                if(workspace_size <= max_workspace_size)
                    validIdx.push_back(i);
            }
        }

        int targetIdx = MAP[prob.hash];
        if(targetIdx >= heuristicResults.size()) {
            printf("hipblaslt_batched_gemm: No valid algorithm found for the batched matrix multiplication problem with hash %s\n", prob.hash.c_str());
            return HIPBLAS_STATUS_NOT_SUPPORTED;
        }

        status = grouped_gemm_->initialize(heuristicResults[MAP[prob.hash]].algo, workspace_);
        if(status != HIPBLAS_STATUS_SUCCESS) {
            printf("Failed to initialize %d: \n", MAP[prob.hash]);
            return status;
        }

        /**
        printf("hipblaslt_batched_gemm: Found %d valid algorithms for the batched matrix multiplication problem\n", (int)validIdx.size());
        heuristicResult_ = std::move(heuristicResults);
        validIdx_ = std::move(validIdx);
         */
        return HIPBLAS_STATUS_SUCCESS;
    }

    bool initialized_ = false;
    hipblaslt_ext::UserArguments* d_userArgs_{nullptr};
    std::unique_ptr<hipblaslt_ext::GemmPreference> gemm_pref_;
    std::unique_ptr<hipblaslt_ext::GemmProblemType> problem_type_;
    std::unique_ptr<hipblaslt_ext::GroupedGemm> grouped_gemm_;
    // std::vector<hipblasLtMatmulHeuristicResult_t> heuristicResult_;
    // std::vector<int> validIdx_;
    void* workspace_{nullptr};
};

class hipblaslt_batched_gemm_singleton
{
public:
    static hipblaslt_batched_gemm_singleton& getInstance() {
        static hipblaslt_batched_gemm_singleton instance;
        return instance;
    }

    hipblasStatus_t set_stream(int device_id, cudaStream_t stream) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) {
            printf("Invalid device ID: %d\n", device_id);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
        if(hipblas_lt_handles_[device_id] == nullptr) {
            hipblasLtHandle_t handle;
            if (hipblasLtCreate(&handle) != HIPBLAS_STATUS_SUCCESS) {
                printf("Failed to create hipblasLt handle for device %d\n", device_id);
                return HIPBLAS_STATUS_ALLOC_FAILED;
            }
            hipblas_lt_handles_[device_id] = handle;
        }
        // make sure only 1 thread is running for 1 device
        streams_[device_id] = stream;
        if(workspace_ptrs_[device_id].count(stream) == 0) {
            void *workspace_ptr{nullptr};
            if(hipMalloc(&workspace_ptr, hipblaslt_max_workspace_size_bytes) != hipSuccess) {
                printf("Failed to allocate workspace for stream %p\n", stream);
                return HIPBLAS_STATUS_ALLOC_FAILED;
            }
            workspace_ptrs_[device_id][stream] = workspace_ptr;
        }
        return HIPBLAS_STATUS_SUCCESS;
    }

    hipblasStatus_t get_ctx_data(int device_id, hipblaslt_batched_gemm_ctx_data& ctx_data){
        std::lock_guard<std::mutex> lock(mutex_);
        if(device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) {
            printf("Invalid device ID: %d\n", device_id);
            return HIPBLAS_STATUS_INVALID_VALUE;
        }
        if(hipblas_lt_handles_[device_id] == nullptr) {
            printf("hipblasLt handle for device %d is not initialized\n", device_id);
            return HIPBLAS_STATUS_NOT_INITIALIZED;
        }
        ctx_data.handle = hipblas_lt_handles_[device_id];
        if (streams_[device_id] == nullptr) {
            printf("Stream for device %d is not set\n", device_id);
            return HIPBLAS_STATUS_NOT_INITIALIZED;
        }
        ctx_data.stream = streams_[device_id];
        if(workspace_ptrs_[device_id].count(ctx_data.stream) == 0 || workspace_ptrs_[device_id][ctx_data.stream] == nullptr) {
            printf("Workspace pointer for stream %p is not set\n", ctx_data.stream);
            return HIPBLAS_STATUS_NOT_INITIALIZED;
        }
        ctx_data.workspace = workspace_ptrs_[device_id][ctx_data.stream];
        ctx_data.workspace_size = hipblaslt_max_workspace_size_bytes;
        return HIPBLAS_STATUS_SUCCESS;
    }

    void hipblaslt_destroy(int device_id) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) {
            printf("Invalid device ID: %d\n", device_id);
            return;
        }
        for(auto& pair : workspace_ptrs_[device_id]) {
            if(pair.second != nullptr) {
                (void) hipFree(pair.second);
                pair.second = nullptr;
            }
        }
        workspace_ptrs_[device_id].clear();
        if(streams_[device_id] != nullptr) {
            streams_[device_id] = nullptr;
        }
        if(hipblas_lt_handles_[device_id] != nullptr) {
            hipblasLtDestroy(hipblas_lt_handles_[device_id]);
            hipblas_lt_handles_[device_id] = nullptr;
        }
    }

    std::shared_ptr<hipblaslt_batched_gemm> get_gem(int device_id, cudaStream_t stream, const std::string& problem_hash){
        if (device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES) {
            printf("Invalid device ID: %d\n", device_id);
            return nullptr;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto& cur_stream_batched_gemm_map = batched_gemm_map_[device_id];
        if(cur_stream_batched_gemm_map.count(stream) == 0) {
            return nullptr;
        }
        auto& gemms = cur_stream_batched_gemm_map[stream];
        if(gemms.count(problem_hash) == 0) {
            return nullptr;
        }
        return gemms[problem_hash];
    }

    void set_gem(int device_id, const std::string& problem_hash, cudaStream_t stream, std::shared_ptr<hipblaslt_batched_gemm> gemm) {
        if (device_id < 0 || device_id >= GGML_CUDA_MAX_DEVICES || gemm == nullptr) {
            printf("Invalid device ID: %d\n", device_id);
            return;
        }
        std::lock_guard<std::mutex> lock(mutex_);
        auto& cur_stream_batched_gemm_map = batched_gemm_map_[device_id];
        if(cur_stream_batched_gemm_map.count(stream) == 0) {
            cur_stream_batched_gemm_map[stream] = std::unordered_map<std::string, std::shared_ptr<hipblaslt_batched_gemm>>();
        }
        cur_stream_batched_gemm_map[stream][problem_hash] = std::move(gemm);
    }

private:
    using stream_batched_gemm_map = std::unordered_map<cudaStream_t, std::unordered_map<std::string, std::shared_ptr<hipblaslt_batched_gemm>>>;
    hipblaslt_batched_gemm_singleton() = default;
    ~hipblaslt_batched_gemm_singleton(){}
    std::mutex mutex_;
    std::array<hipblasLtHandle_t, GGML_CUDA_MAX_DEVICES> hipblas_lt_handles_ = {nullptr};
    std::array<cudaStream_t, GGML_CUDA_MAX_DEVICES> streams_ = {nullptr};
    std::array<std::unordered_map<cudaStream_t, void*>, GGML_CUDA_MAX_DEVICES> workspace_ptrs_ = {{}};
    std::array<stream_batched_gemm_map, GGML_CUDA_MAX_DEVICES> batched_gemm_map_ = {{}};
};

hipblasStatus_t hipblasGemmBatchedEx(hipblasHandle_t handle,
                                    hipblasOperation_t transA,
                                    hipblasOperation_t transB,
                                    int                m,
                                    int                n,
                                    int                k,
                                    const void*        alpha,
                                    const void*        A[],
                                    hipblasDatatype_t  aType,
                                    int                lda,
                                    const void*        B[],
                                    hipblasDatatype_t  bType,
                                    int                ldb,
                                    const void*        beta,
                                    void*              C[],
                                    hipblasDatatype_t  cType,
                                    int                ldc,
                                    int                batchCount,
                                    hipblasDatatype_t  computeType,
                                    hipblasGemmAlgo_t  algo){
    (void) handle;
    hipblaslt_batched_gemm_problem_desc prob{
        .op_a = transA,
        .op_b = transB,
        .type_a = get_hipblaslt_datatype(aType),
        .type_b = get_hipblaslt_datatype(bType),
        .type_c = get_hipblaslt_datatype(cType),
        .type_compute = get_hipblaslt_compute_type(computeType),
        .m = static_cast<uint32_t>(m),
        .n = static_cast<uint32_t>(n),
        .k = static_cast<uint32_t>(k),
        .lda = static_cast<uint32_t>(lda),
        .ldb = static_cast<uint32_t>(ldb),
        .ldc = static_cast<uint32_t>(ldc),
        .stride_a = static_cast<uint32_t>(lda * m),
        .stride_b = static_cast<uint32_t>(ldb * n),
        .stride_c = static_cast<uint32_t>(ldc * n),
        .batch_count = static_cast<uint32_t>(batchCount),
        .alpha = (void*) alpha,
        .beta = (void*) beta
    };
    prob.process_hash();
    auto& gemm_singleton = hipblaslt_batched_gemm_singleton::getInstance();    

    int device_id = -1;
    (void)hipGetDevice(&device_id);

    hipblaslt_batched_gemm_ctx_data prob_ctx_data;
    hipblasStatus_t status = gemm_singleton.get_ctx_data(device_id, prob_ctx_data);
    if(status != HIPBLAS_STATUS_SUCCESS) {
        printf("hipblaslt_batched_gemm_singleton: Failed to get context data for device %d: %d\n", device_id, status);
        return status;
    }
    auto gemm_ptr = gemm_singleton.get_gem(device_id, prob_ctx_data.stream, prob.hash);
    if(gemm_ptr == nullptr) { 
        auto new_gemm = std::make_shared<hipblaslt_batched_gemm>();
        status = new_gemm->init(prob, prob_ctx_data);
        if(status != HIPBLAS_STATUS_SUCCESS) {
            printf("hipblaslt_batched_gemm: Failed to initialize batched gemm for device %d: %d\n", device_id, status);
            return status;
        }
        gemm_singleton.set_gem(device_id, prob.hash, prob_ctx_data.stream, new_gemm);
        gemm_ptr = new_gemm;
    }

    status = gemm_ptr->run_gemm(prob, A, B, C, prob_ctx_data.stream);
    if(status != HIPBLAS_STATUS_SUCCESS) {
        printf("hipblaslt_batched_gemm: Failed to run batched gemm for device %d: %d\n", device_id, status);
        return status;
    }
    return HIPBLAS_STATUS_SUCCESS;
}

}
