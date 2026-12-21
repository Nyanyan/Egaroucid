#pragma once
#if EGAROUCID_PV_MO_ACC95
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
// One sleeping watchdog is created before main, never in the search path.
// Caller-owned tickets use a private cancellation flag; the caller's flag
// and every ancestor cancellation context remain unchanged.
struct Pv_acc95_deadline_ticket {
    Pv_acc95_deadline_ticket *next=nullptr;
    std::chrono::steady_clock::time_point deadline;
    alignas(std::atomic_ref<bool>::required_alignment) bool searching=true;
};
class Pv_acc95_deadline_monitor {
    std::mutex mutex;
    std::condition_variable condition;
    Pv_acc95_deadline_ticket *head=nullptr;
    bool stopping=false;
    std::thread watcher;
    void run() noexcept {
        std::unique_lock lock(mutex);
        while(!stopping){
            const auto now=std::chrono::steady_clock::now();
            auto next=std::chrono::steady_clock::time_point::max();
            for(auto *p=head;p;p=p->next)if(search_cancellation_load(&p->searching)){
                if(p->deadline<=now)search_cancellation_store(&p->searching,false);
                else next=std::min(next,p->deadline);
            }
            if(next==std::chrono::steady_clock::time_point::max())condition.wait(lock);
            else condition.wait_until(lock,next);
        }
    }
public:
    Pv_acc95_deadline_monitor(){watcher=std::thread([this]{run();});}
    ~Pv_acc95_deadline_monitor(){
        {std::lock_guard lock(mutex);stopping=true;}
        condition.notify_one();watcher.join();
    }
    void add(Pv_acc95_deadline_ticket *p){
        {std::lock_guard lock(mutex);p->next=head;head=p;}
        condition.notify_one();
    }
    void remove(Pv_acc95_deadline_ticket *p) noexcept {
        // Removal synchronizes with the watcher's final access to the stack
        // ticket. No search or task join executes while this mutex is held.
        {std::lock_guard lock(mutex);auto **link=&head;while(*link&&*link!=p)link=&(*link)->next;if(*link)*link=p->next;}
        condition.notify_one();
    }
};
inline Pv_acc95_deadline_monitor pv_acc95_deadline_monitor;
struct Pv_acc95_deadline_scope {
    Pv_acc95_deadline_ticket ticket;bool active;
    explicit Pv_acc95_deadline_scope(int ms):active(ms>0){
        if(active){ticket.deadline=std::chrono::steady_clock::now()+std::chrono::milliseconds(ms);pv_acc95_deadline_monitor.add(&ticket);}
    }
    ~Pv_acc95_deadline_scope(){if(active)pv_acc95_deadline_monitor.remove(&ticket);}
    Pv_acc95_deadline_scope(const Pv_acc95_deadline_scope &)=delete;
};
#endif
