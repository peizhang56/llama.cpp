#pragma once


#include <chrono>
#include <string>
#include <unordered_map>
#include <iostream>
#include <queue>
#include <mutex>
#include <memory>
#include <thread>
#include <condition_variable>
#include "ggml-cuda/common.cuh"
#include <string>

class cudaEventTracker{
public:
    cudaEventTracker() {
        CUDA_CHECK(cudaEventCreate(&start_));
        CUDA_CHECK(cudaEventCreate(&stop_));
    }

    ~cudaEventTracker() {
        CUDA_CHECK(cudaEventDestroy(start_));
        CUDA_CHECK(cudaEventDestroy(stop_));
    }

    cudaEvent_t& getStartEvent() {
        return start_;
    }

    cudaEvent_t& getStopEvent() {
        return stop_;
    }

    float getElapsedTime() {
        CUDA_CHECK(cudaEventSynchronize(stop_));
        float milliseconds = 0;
        CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_, stop_));
        return milliseconds;
    }

    void setLabel(const std::string& label) {
        label_ = label;
    }

    const std::string& getLabel() const {
        return label_;
    }

    void reset_lable(){
        label_ = ""; 
    }

private:
    cudaEvent_t start_;
    cudaEvent_t stop_;
    std::string label_;
};



class GPUTimer {
private:
    std::unordered_map<std::string, std::shared_ptr<cudaEventTracker>> gpu_timers;
    std::unordered_map<std::string, float> accumulated_gpu_times;
    std::unordered_map<std::string, int> gpu_call_counts;

    bool started = false;
    bool stop_thread = false;
    std::queue<std::shared_ptr<cudaEventTracker>> cuda_event_trackers;
    std::queue<std::shared_ptr<cudaEventTracker>> event_pool;
    std::mutex event_tracker_mutex;
    std::mutex event_pool_mutex;
    std::condition_variable cv;
    std::thread worker_thread;

public:

    static GPUTimer& getInstance() {
        static GPUTimer instance;
        return instance;
    }

    GPUTimer() {
    }

    void run(){
        while (true) {
            std::unique_lock<std::mutex> lock(event_tracker_mutex);
            cv.wait(lock, [this]{ return !cuda_event_trackers.empty() || stop_thread; });
            if (stop_thread && cuda_event_trackers.empty()) {
                break;
            }

            std::queue<std::shared_ptr<cudaEventTracker>> cur_payload;
            std::swap(cur_payload, cuda_event_trackers);
            lock.unlock();

            while(!cur_payload.empty()) {
                auto event_tracker = std::move(cur_payload.front());
                cur_payload.pop();

                float elapsed_time = event_tracker->getElapsedTime();
                accumulated_gpu_times[event_tracker->getLabel()] += elapsed_time;
                gpu_call_counts[event_tracker->getLabel()] += 1;
                {
                    event_tracker->reset_lable();
                    std::lock_guard<std::mutex> pool_lock(event_pool_mutex);
                    event_pool.push(event_tracker);
                }
            }
        }
    }

    void start_gpu(int num_event_trackers = 32) {
        {
            std::lock_guard<std::mutex> lock(event_pool_mutex);
            // Preallocate some cuda event trackers
            for (int i = 0; i < num_event_trackers; ++i) {
                event_pool.push(std::make_shared<cudaEventTracker>());
            }
        }
        worker_thread = std::thread(&GPUTimer::run, this);
    }

    void stop_gpu() {
        {
            std::lock_guard<std::mutex> lock(event_tracker_mutex);
            stop_thread = true;
        }
        cv.notify_all();
        if(worker_thread.joinable()) {
            worker_thread.join();
        }
    }

    void start_collection() {
        started = true;
    }

    ~GPUTimer(){
        print_all_accumulated_times();
    }

    inline void tik_gpu(const std::string& label, hipStream_t stream) {
        if(!started) return;
        std::shared_ptr<cudaEventTracker> event_tracker;
        {
            std::lock_guard<std::mutex> lock(event_pool_mutex);
            if (event_pool.empty()) {
                std::cout << "Warning: Event pool exhausted, creating a new cudaEventTracker." << std::endl;
                event_tracker = std::make_shared<cudaEventTracker>();
            } else {
                event_tracker = std::move(event_pool.front());
                event_pool.pop();
            }
        }

        event_tracker->setLabel(label);
        cudaEventRecord(event_tracker->getStartEvent(), stream);
    }

    inline void tok_gpu(const std::string& label, hipStream_t stream) {
        if(!started) return;
        if(gpu_timers.count(label) == 0) {
            std::cerr << "Warning: GPU Timer label '" << label << "' not found!" << std::endl;
            return;
        }
        auto cur_tracker = std::move(gpu_timers[label]);
        if(cur_tracker == nullptr) {
            std::cerr << "Warning: GPU Timer label '" << label << "' is null!" << std::endl;
            return;
        }
        gpu_timers[label] = nullptr;
        cudaEventRecord(cur_tracker->getStopEvent(), stream);
        {
            std::lock_guard<std::mutex> lock(event_tracker_mutex);
            cuda_event_trackers.push(cur_tracker);
        }
        cv.notify_one();
    }

    // Print all accumulated times
    inline void print_all_accumulated_times() const {
        std::cout << "\n=== Accumulated Times ===" << std::endl;
        for(const auto& pair : accumulated_gpu_times) {
            std::cout << pair.first << ": " 
                      << std::fixed << std::setprecision(3) 
                      << pair.second << " ms" 
                      << " (calls: " << gpu_call_counts.at(pair.first) << ") "
                      << "avg: " << (pair.second / gpu_call_counts.at(pair.first)) << " ms"
                      << std::endl;
        }
        std::cout << "========================" << std::endl;
    }
};