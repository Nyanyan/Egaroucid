#pragma once
#include "pv_mo_acc95_native_iid.hpp"
// Full-window parent IID with parallel YBWC younger siblings. Private probes
// keep their cache separate; native probes use the engine's normal TT contract.
struct Pv_acc95_iid_batch {
    const Search &parent;Flip_value *list;int count,depth;
    const Pv_acc95_policy &policy;const Search_cancellation_context &cancel;
    std::atomic<int> next{1};std::atomic<uint64_t> best;
    std::atomic<uint64_t> nodes{0};std::atomic<bool> failed{false};
    static uint64_t pack(int score,int move){return (uint64_t(score+SEARCH_SCORE_MAX)<<8)|uint8_t(move);}
    static int score(uint64_t p){return int(p>>8)-SEARCH_SCORE_MAX;}
    void consume() noexcept {
#if EGAROUCID_PV_MO_ACC95_ALLOC_AUDIT
        Pv_par_allocation_scope allocation_scope;
#endif
        Search local=parent;pv_acc95_new_cache();
        for(;;){
            int i=next.fetch_add(1,std::memory_order_relaxed);if(i>=count)break;
            int a=score(best.load(std::memory_order_relaxed));if(a>=SEARCH_SCORE_MAX)break;
            local.n_nodes=0;local.move(&list[i].flip);
            int v=policy.eval==3?pv_acc95_native_engine(&local,depth-1,-a-1,-a,SEARCH_NODE_NONPV,cancel):pv_acc95_probe(&local,depth-1,-a-1,-a,false,policy,cancel);
            if(v!=SEARCH_SCORE_UNDEFINED&&-v>a)v=policy.eval==3?pv_acc95_native_pvs(&local,depth-1,-SEARCH_SCORE_MAX,-a,cancel):pv_acc95_probe(&local,depth-1,-SEARCH_SCORE_MAX,-a,false,policy,cancel);
            local.undo(&list[i].flip);nodes.fetch_add(local.n_nodes,std::memory_order_relaxed);
            if(v==SEARCH_SCORE_UNDEFINED){failed.store(true,std::memory_order_relaxed);continue;}
            v=-v;auto old=best.load(std::memory_order_relaxed);
            while(v>score(old)&&!best.compare_exchange_weak(old,pack(v,list[i].flip.pos),std::memory_order_relaxed)){}
        }
    }
    static void run(void *p)noexcept{static_cast<Pv_acc95_iid_batch*>(p)->consume();}
};
inline bool pv_acc95_parent_iid(Search *s,Flip_value *list,int n,uint_fast8_t *moves,int depth,bool end,const Pv_acc95_policy &p,const Search_cancellation_context &cancel){
    Flip_value original[MAX_N_BRANCHES];std::copy_n(list,n,original);
    Search local=*s;local.pv_extension_empties=PV_EXTENSION_DISABLED;
    local.mpc_level=p.mpc>=3?s->mpc_level:p.mpc==1?MPC_88_LEVEL:p.mpc==2?MPC_100_LEVEL:MPC_74_LEVEL;
    local.use_multi_thread=false;
    constexpr int native_budget_ms[5]={5,20,80,250,1000};
    Pv_acc95_deadline_scope deadline(p.eval==3?native_budget_ms[pv_acc95_band(depth)]*p.native_deadline_scale:0);
    const Search_cancellation_context bounded_cancel{&deadline.ticket.searching,&cancel};
    const auto &probe_cancel=p.eval==3?bounded_cancel:cancel;
    for(int i=0;i<n;++i){local.move(&list[i].flip);list[i].n_legal=local.board.get_legal();list[i].value=-pv_acc95_leaf(&local,p.eval)*1024/SEARCH_SCORE_SCALE-get_weighted_n_moves(list[i].n_legal);local.undo(&list[i].flip);if(list[i].flip.pos==moves[0])list[i].value+=2;}
    const int target=pv_acc95_depth(depth,p);bool applied=false;
#if EGAROUCID_PV_MO_ACC95_METRICS
    const auto started=std::chrono::steady_clock::now();auto &work=pv_acc95_work[end][pv_acc95_band(depth)];
#else
    (void)end;
#endif
    for(int d=std::min(3,target);;d=std::min(target,d+3)){
        move_list_sort(list,n);
        if(p.eval==3&&moves[0]<HW2)for(int i=0;i<n;++i)if(list[i].flip.pos==moves[0]){std::swap(list[0],list[i]);break;}
        pv_acc95_new_cache();local.n_nodes=0;local.move(&list[0].flip);
        int v=p.eval==3?pv_acc95_native_pvs(&local,d-1,-SEARCH_SCORE_MAX,SEARCH_SCORE_MAX,probe_cancel):pv_acc95_probe(&local,d-1,-SEARCH_SCORE_MAX,SEARCH_SCORE_MAX,false,p,probe_cancel);local.undo(&list[0].flip);
        if(v==SEARCH_SCORE_UNDEFINED){s->n_nodes+=local.n_nodes;break;}v=-v;
        Pv_acc95_iid_batch batch{local,list,n,d,p,probe_cancel,{},Pv_acc95_iid_batch::pack(v,list[0].flip.pos)};batch.next.store(1,std::memory_order_relaxed);
        Pv_mo_par_task tasks[MAX_N_BRANCHES];int submitted=0;Pv_par_ticket_scope retire{tasks,submitted,&batch};
        for(int i=0,wanted=std::min(n-2,thread_pool.get_n_idle());i<wanted;++i){auto &t=tasks[submitted];t.run=&Pv_acc95_iid_batch::run;t.context=&batch;t.id=s->thread_id;if(!thread_pool.push_pv_task(&t))break;++submitted;}
        batch.consume();retire.join();const auto total=local.n_nodes+batch.nodes.load(std::memory_order_relaxed);s->n_nodes+=total;
        const bool complete=!batch.failed.load(std::memory_order_relaxed);const int best=int(batch.best.load(std::memory_order_relaxed)&255);
        if(complete){for(int i=0;i<n;++i)if(list[i].flip.pos==best)list[i].value=100000000+int(d)*1000000;applied=true;
            if(p.eval==3&&pv_par_searching(probe_cancel)&&!local.use_dim0_mpc_eval)transposition_table.reg(&local,local.board.hash(),d,-SEARCH_SCORE_MAX,SEARCH_SCORE_MAX,Pv_acc95_iid_batch::score(batch.best.load(std::memory_order_relaxed)),best,total);
        }
#if EGAROUCID_PV_MO_ACC95_METRICS
        work.batches.fetch_add(1,std::memory_order_relaxed);work.candidates.fetch_add(n,std::memory_order_relaxed);work.nodes.fetch_add(total,std::memory_order_relaxed);work.tickets.fetch_add(submitted,std::memory_order_relaxed);if(!complete)work.aborted.fetch_add(1,std::memory_order_relaxed);
        work.requested[d].fetch_add(1,std::memory_order_relaxed);if(complete)work.completed[d].fetch_add(1,std::memory_order_relaxed);
#endif
        if(!complete||d==target)break;
    }
#if EGAROUCID_PV_MO_ACC95_METRICS
    work.wall_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count(),std::memory_order_relaxed);
#endif
    if(!applied)std::copy_n(original,n,list);
    return applied;
}
