// core/thread_team.h — threads that stay ready for many short jobs one after the other.
//
// For loops like a transducer's search, with jobs of 0.1 to 1 ms and a few instructions between them: starting threads
// for each job costs as much as it saves, and with a fixed share for each thread (OpenMP, ggml) a job waits for the
// slowest, milliseconds if another program has its core. Here every thread, the caller included, takes the next piece
// when it is done with one, so a thread that is not running delays nothing but a piece it has already taken.
//
// Between jobs the threads wait actively for a moment, then sleep. One caller at a time.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <system_error>
#include <thread>
#include <type_traits>
#include <vector>

namespace core_parallel {

class ThreadTeam {
public:
    // n_threads counts the caller. The threads are started by the first job with more than one piece.
    explicit ThreadTeam(int n_threads = 1) : wanted_(std::max(1, std::min(n_threads, 256))) {}
    ThreadTeam(const ThreadTeam&) = delete;
    ThreadTeam& operator=(const ThreadTeam&) = delete;
    ~ThreadTeam() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_.store(true);
        }
        wake_.notify_all();
        for (std::thread& t : threads_)
            t.join();
    }

    // piece(i) for every i in [0, n), n < 65536; returns when all are done. `piece` must not throw.
    template <class F> void run(int n, F&& piece) {
        if (n <= 1 || wanted_ == 1) {
            for (int i = 0; i < n; i++)
                piece(i);
            return;
        }
        start();
        context_ = &piece;
        call_ = [](void* context, int i) { (*static_cast<std::remove_reference_t<F>*>(context))(i); };
        done_.store(0, std::memory_order_relaxed);
        const uint64_t job = ((ticket_.load(std::memory_order_relaxed) >> 32) + 1) << 32 | (uint64_t)n << 16;
        ticket_.store(job); // publishes the two members above
        if (sleeping_.load() > 0) {
            {
                std::lock_guard<std::mutex> lock(mutex_);
            } // a thread about to sleep has seen the job or will hear this
            wake_.notify_all();
        }
        work();
        for (int spins = 0; done_.load(std::memory_order_acquire) < n;)
            pause(spins);
    }

private:
    // Number of the job (32 bits), its pieces (16), the next one (16). A piece is taken by raising the last part, which
    // fails once another job has been published; and no other job is published before all pieces taken are done.
    std::atomic<uint64_t> ticket_{0};
    std::atomic<int> done_{0}, sleeping_{0};
    std::atomic<bool> stop_{false};
    void* context_ = nullptr;
    void (*call_)(void*, int) = nullptr;
    const int wanted_;
    std::vector<std::thread> threads_;
    std::mutex mutex_;
    std::condition_variable wake_;

    static bool open(uint64_t ticket) { return (ticket & 0xffff) < ((ticket >> 16) & 0xffff); }

    static void pause(int& spins) {
        if (++spins < 200) {
#if (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
            __builtin_ia32_pause();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
            __asm__ __volatile__("yield");
#endif
        } else {
            std::this_thread::yield(); // lets another program have the core
        }
    }

    void work() {
        uint64_t ticket = ticket_.load(std::memory_order_acquire);
        while (open(ticket)) {
            if (!ticket_.compare_exchange_weak(ticket, ticket + 1, std::memory_order_acq_rel,
                                               std::memory_order_acquire))
                continue;
            call_(context_, (int)(ticket & 0xffff));
            done_.fetch_add(1, std::memory_order_release);
            ticket = ticket_.load(std::memory_order_acquire);
        }
    }

    void start() {
        if (!threads_.empty())
            return;
        threads_.reserve((std::size_t)wanted_ - 1);
        try {
            while ((int)threads_.size() < wanted_ - 1)
                threads_.emplace_back([this] { loop(); });
        } catch (const std::system_error&) {
            // no more threads to be had: the caller and those that did start do the work
        }
    }

    void loop() {
        using clock = std::chrono::steady_clock;
        clock::time_point since = clock::now();
        for (int spins = 0; !stop_.load(std::memory_order_acquire);) {
            if (open(ticket_.load(std::memory_order_acquire))) {
                work();
                spins = 0;
                since = clock::now();
                continue;
            }
            pause(spins);
            if (spins % 64 || clock::now() - since < std::chrono::microseconds(300))
                continue;
            std::unique_lock<std::mutex> lock(mutex_);
            sleeping_.fetch_add(1);
            wake_.wait(lock, [this] { return stop_.load() || open(ticket_.load()); });
            sleeping_.fetch_sub(1);
            spins = 0;
            since = clock::now();
        }
    }
};

} // namespace core_parallel
