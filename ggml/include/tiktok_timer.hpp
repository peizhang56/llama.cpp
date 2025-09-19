#ifndef TIKTOK_TIMER_H
#define TIKTOK_TIMER_H

#include <chrono>
#include <string>
#include <unordered_map>
#include <iostream>
#include <iomanip>

class TikTokTimer {
private:
    std::unordered_map<std::string, std::chrono::high_resolution_clock::time_point> timers;
    std::unordered_map<std::string, double> accumulated_times;
    std::unordered_map<std::string, int> call_counts;
    bool started = false;

public:

    static TikTokTimer& getInstance() {
        static TikTokTimer instance;
        return instance;
    }

    void start() {
        started = true;
    }

    bool is_started(){
        return started;
    }

    ~TikTokTimer(){
        print_all_accumulated_times();
    }

    // Start timing with a specific label
    inline void tik(const std::string& label) {
        if(!started) return;
        timers[label] = std::chrono::high_resolution_clock::now();
    }

    // Stop timing and return duration in milliseconds
    inline double tok(const std::string& label) {
        if(!started) return 0.0;
        auto end = std::chrono::high_resolution_clock::now();
        auto it = timers.find(label);
        
        if (it == timers.end()) {
            std::cerr << "Warning: Timer label '" << label << "' not found!" << std::endl;
            return 0.0;
        }
        
        auto start = it->second;
        double duration = std::chrono::duration<double, std::milli>(end - start).count();
        
        // Accumulate time for this label
        accumulated_times[label] += duration;
        call_counts[label] += 1;
        
        return duration;
    }

    // Stop timing and print the result
    inline double tok_print(const std::string& label, const std::string& message = "") {
        double duration = tok(label);
        
        std::cout << "[TikTok] " << label;
        if (!message.empty()) {
            std::cout << " - " << message;
        }
        std::cout << ": " << std::fixed << std::setprecision(3) << duration << " ms" << std::endl;
        
        return duration;
    }

    // Get accumulated time for a label
    inline double get_accumulated_time(const std::string& label) const {
        auto it = accumulated_times.find(label);
        return (it != accumulated_times.end()) ? it->second : 0.0;
    }

    // Reset accumulated time for a specific label
    inline void reset_accumulated_time(const std::string& label) {
        accumulated_times.erase(label);
        call_counts.erase(label);
    }

    // Reset all accumulated times
    inline void reset_all_accumulated_times() {
        accumulated_times.clear();
        call_counts.clear();
    }

    // Print all accumulated times
    inline void print_all_accumulated_times() const {
        std::cout << "\n=== Accumulated Times ===" << std::endl;
        for (const auto& pair : accumulated_times) {
            std::cout << pair.first << ": " 
                      << std::fixed << std::setprecision(3) 
                      << pair.second << " ms" 
                      << " (calls: " << call_counts.at(pair.first) << ") "
                      << "avg: " << (pair.second / call_counts.at(pair.first)) << " ms"
                      << std::endl;
        }
        std::cout << "========================" << std::endl;
    }
};

#endif // TIKTOK_TIMER_H