#pragma once
#include "pv_mo_acc95_config.hpp"
#if EGAROUCID_PV_MO_ACC95
#include <chrono>
#include <array>
#include "pv_mo_acc95_deadline.hpp"
#include "pv_mo_acc95_weights.hpp"
int nega_scout_node(Search *,int,int,int,bool,uint64_t,bool,Search_node_type,const Search_cancellation_context &);

inline bool pv_par_searching(const Search_cancellation_context &c){return global_searching && is_searching(c);}
inline int pv_acc95_leaf(Search *s,int evaluator){
    if(s->n_discs==HW2)return search_score_from_disc(end_evaluate(&s->board));
#ifdef EGAROUCID_NNUE_HAS_LARGE
    if(evaluator==2)return mid_evaluate_nnue_large<SEARCH_SCORE_SCALE>(s,mid_evaluate_raw(s));
#endif
#ifdef EGAROUCID_NNUE
    if(evaluator==1)return mid_evaluate_nnue<SEARCH_SCORE_SCALE>(s,INT_MIN,Nnue_lazy_site::diagnostic);
#endif
    return mid_evaluate_diff<SEARCH_SCORE_SCALE>(s);
}
// A private fixed-size cache never publishes probe bounds to the live NNUE TT.
struct Pv_acc95_cache_entry {
    uint64_t player=0,opponent=0;
    uint32_t generation=0;
    int16_t lower=0,upper=0;
    uint8_t depth=0,move=MOVE_UNDEFINED;
};
inline thread_local Pv_acc95_cache_entry pv_acc95_cache[32768];
inline thread_local uint32_t pv_acc95_generation=0;
inline void pv_acc95_new_cache(){
    if(++pv_acc95_generation==0){for(auto &e:pv_acc95_cache)e.generation=0;++pv_acc95_generation;}
}
struct Pv_par_ticket_scope {
    Pv_mo_par_task *tickets;const int &submitted;void *context;bool joined=false;
    void join() noexcept {
        if(joined)return;
        for(int i=0;i<submitted;++i)while(!tickets[i].done.load(std::memory_order_acquire))
            if(!thread_pool.help_pv_task(context))std::this_thread::yield();
        joined=true;
    }
    ~Pv_par_ticket_scope(){join();}
};
#if EGAROUCID_PV_MO_ACC95_METRICS
struct Pv_acc95_work {
    std::atomic<uint64_t> batches{0},candidates{0},nodes{0},tickets{0},workers{0},busy_ns{0},wall_ns{0},aborted{0},nested{0};
    std::atomic<uint64_t> requested[29]{},completed[29]{};
};
inline Pv_acc95_work pv_acc95_work[2][5];
#endif
inline int pv_acc95_probe(Search *,int,int,int,bool,const Pv_acc95_policy &,const Search_cancellation_context &,bool=true,bool=true);
inline int pv_acc95_nested(Search *,Flip_value *,int,int,int,int,const Pv_acc95_policy &,const Search_cancellation_context &);
inline int pv_acc95_probe(Search *s,int depth,int alpha,int beta,bool passed,const Pv_acc95_policy &p,const Search_cancellation_context &cancel,bool allow_mpc,bool allow_split){
    if(!pv_par_searching(cancel)||s->n_nodes>=uint64_t(p.node_budget))return SEARCH_SCORE_UNDEFINED;
    ++s->n_nodes;
    uint64_t legal=s->board.get_legal();
    if(!legal){
        if(passed||s->n_discs==HW2)return search_score_from_disc(end_evaluate(&s->board));
        s->pass();int v=pv_acc95_probe(s,depth,-beta,-alpha,true,p,cancel,allow_mpc,allow_split);s->pass();
        return v==SEARCH_SCORE_UNDEFINED?v:-v;
    }
    if(depth==0)return pv_acc95_leaf(s,p.eval);
    int initial_alpha=alpha,initial_beta=beta;
    auto &entry=pv_acc95_cache[s->board.hash()&32767];
    const bool hit=entry.generation==pv_acc95_generation&&entry.player==s->board.player&&entry.opponent==s->board.opponent;
    int hint=hit?entry.move:MOVE_UNDEFINED;
    if(hit&&entry.depth==depth){
        if(entry.lower==entry.upper)return entry.lower;
        if(entry.lower>=beta)return entry.lower;
        if(entry.upper<=alpha)return entry.upper;
        alpha=std::max(alpha,int(entry.lower));beta=std::min(beta,int(entry.upper));
    }
    if(p.shared_tt&&p.eval==1){
        const auto record=transposition_table.get_feature_record(s,s->board.hash());
        if(record.valid&&record.depth>=depth&&record.mpc>=s->mpc_level){
            if(record.lower==record.upper)return record.lower;
            if(record.lower>=initial_beta)return record.lower;
            if(record.upper<=initial_alpha)return record.upper;
            alpha=std::max(alpha,record.lower);beta=std::min(beta,record.upper);
            if(alpha>=beta){alpha=std::max(initial_alpha,record.lower);beta=std::min(initial_beta,record.upper);}
        }
        if(hint>=HW2){Tt_move_tuple tuple;transposition_table.get_move_tuple(&s->board,s->board.hash(),&tuple);hint=tuple.moves[0];}
        initial_alpha=alpha;initial_beta=beta;
    }
    if(allow_mpc&&depth>=3&&p.mpc!=2&&s->mpc_level<MPC_100_LEVEL){
        const int margin=int(std::ceil(mpc_selectivity_z(s->mpc_level,false)*probcut_sigma(s->n_discs,depth/2,depth)*SEARCH_SCORE_SCALE));
        const int stat=pv_acc95_leaf(s,p.eval);
        if(beta+margin<SEARCH_SCORE_MAX&&stat>=beta+margin){
            const int v=pv_acc95_probe(s,depth/2,beta+margin-1,beta+margin,false,p,cancel,false,false);
            if(v==SEARCH_SCORE_UNDEFINED)return v;if(v>=beta+margin)return v-margin;
        }
        if(alpha-margin>-SEARCH_SCORE_MAX&&stat<=alpha-margin){
            const int v=pv_acc95_probe(s,depth/2,alpha-margin,alpha-margin+1,false,p,cancel,false,false);
            if(v==SEARCH_SCORE_UNDEFINED)return v;if(v<=alpha-margin)return v+margin;
        }
    }
    Flip_value list[MAX_N_BRANCHES];int n=0;
    while(legal){
        int pos=first_bit(&legal);legal&=legal-1;auto &m=list[n++];calc_flip_value(&m,&s->board,pos);
        s->move(&m.flip);m.n_legal=s->board.get_legal();
        m.value=-get_weighted_n_moves(m.n_legal)*16;
        if(depth>=3)m.value-=pv_acc95_leaf(s,0);
        s->undo(&m.flip);if(pos==hint)m.value+=1000000;
    }
    int best=-SEARCH_SCORE_INF,best_move=MOVE_UNDEFINED;
    if(allow_split&&p.nested&&depth>=7&&n>2&&thread_pool.get_n_idle()>0){
        best=pv_acc95_nested(s,list,n,depth,alpha,beta,p,cancel);
        if(best==SEARCH_SCORE_UNDEFINED)return best;
    }else for(int i=0;i<n;++i){
        swap_next_best_move(list,i,n);s->move(&list[i].flip);
        int v;
        if(i==0)v=pv_acc95_probe(s,depth-1,-beta,-alpha,false,p,cancel,allow_mpc,allow_split);
        else{
            v=pv_acc95_probe(s,depth-1,-alpha-1,-alpha,false,p,cancel,allow_mpc,allow_split);
            if(v!=SEARCH_SCORE_UNDEFINED&&-v>alpha&&-v<beta)v=pv_acc95_probe(s,depth-1,-beta,-alpha,false,p,cancel,allow_mpc,allow_split);
        }
        s->undo(&list[i].flip);if(v==SEARCH_SCORE_UNDEFINED)return v;v=-v;
        if(v>best){best=v;best_move=list[i].flip.pos;}
        alpha=std::max(alpha,v);if(alpha>=beta)break;
    }
    entry={s->board.player,s->board.opponent,pv_acc95_generation,
        int16_t(best>initial_alpha?best:-SEARCH_SCORE_MAX),int16_t(best<initial_beta?best:SEARCH_SCORE_MAX),uint8_t(depth),uint8_t(best_move)};
    return best;
}
// Probe YBWC: eldest first, then shared-alpha younger siblings. Intrusive
// descendant tickets and own-context helping avoid waits on ancestor work.
struct Pv_acc95_nested_batch {
    const Search &parent;Flip_value *list;int count,depth,beta;
    const Pv_acc95_policy &policy;const Search_cancellation_context &cancel;
    std::atomic<int> next{1},alpha;std::atomic<uint64_t> nodes{0};std::atomic<bool> failed{false};
    void consume() noexcept {
#if EGAROUCID_PV_MO_ACC95_ALLOC_AUDIT
        Pv_par_allocation_scope allocation_scope;
#endif
        Search local=parent;pv_acc95_new_cache();
        for(;;){
            const int i=next.fetch_add(1,std::memory_order_relaxed);if(i>=count)break;
            const int a=alpha.load(std::memory_order_relaxed);if(a>=beta)break;
            local.n_nodes=0;local.move(&list[i].flip);
            int v=pv_acc95_probe(&local,depth-1,-beta,-a,false,policy,cancel,true,false);
            local.undo(&list[i].flip);nodes.fetch_add(local.n_nodes,std::memory_order_relaxed);
            if(v==SEARCH_SCORE_UNDEFINED){failed.store(true,std::memory_order_relaxed);continue;}
            v=-v;int old=alpha.load(std::memory_order_relaxed);
            while(v>old&&!alpha.compare_exchange_weak(old,v,std::memory_order_relaxed)){}
        }
    }
    static void run(void *p)noexcept{static_cast<Pv_acc95_nested_batch*>(p)->consume();}
};
inline int pv_acc95_nested(Search *s,Flip_value *list,int n,int depth,int alpha,int beta,const Pv_acc95_policy &p,const Search_cancellation_context &cancel){
    move_list_sort(list,n);s->move(&list[0].flip);
    int v=pv_acc95_probe(s,depth-1,-beta,-alpha,false,p,cancel,true,false);s->undo(&list[0].flip);
    if(v==SEARCH_SCORE_UNDEFINED)return v;v=-v;if(v>=beta)return v;
    Pv_acc95_nested_batch batch{*s,list,n,depth,beta,p,cancel,{},std::max(alpha,v)};
    // next has a default of 1; aggregate initialization above is explicit.
    batch.next.store(1,std::memory_order_relaxed);
    Pv_mo_par_task tasks[MAX_N_BRANCHES];int submitted=0;Pv_par_ticket_scope retire{tasks,submitted,&batch};
    const int wanted=std::min(n-2,thread_pool.get_n_idle());
    for(int i=0;i<wanted;++i){auto &t=tasks[submitted];t.run=&Pv_acc95_nested_batch::run;t.context=&batch;t.id=s->thread_id;if(!thread_pool.push_pv_task(&t))break;++submitted;}
    batch.consume();retire.join();s->n_nodes+=batch.nodes.load(std::memory_order_relaxed);
    if(batch.failed.load(std::memory_order_relaxed))return SEARCH_SCORE_UNDEFINED;
    return std::max(v,batch.alpha.load(std::memory_order_relaxed));
}
struct Pv_acc95_batch {
    const Search &parent;Flip_value *list;const Search_cancellation_context &cancel;const Pv_acc95_policy &policy;int depth;
    int count=0,indexes[MAX_N_BRANCHES],values[MAX_N_BRANCHES];uint64_t nodes[MAX_N_BRANCHES]{};
    std::atomic<int> next{0};
#if EGAROUCID_PV_MO_ACC95_METRICS
    std::atomic<int> workers{0};std::atomic<uint64_t> busy_ns{0};const std::thread::id owner=std::this_thread::get_id();
#endif
    void consume() noexcept {
#if EGAROUCID_PV_MO_ACC95_ALLOC_AUDIT
        Pv_par_allocation_scope allocation_scope;
#endif
#if EGAROUCID_PV_MO_ACC95_METRICS
        const auto start=std::chrono::steady_clock::now();
#endif
        Search local=parent;local.use_multi_thread=false;local.pv_extension_empties=PV_EXTENSION_DISABLED;
        local.mpc_level=policy.mpc>=3?parent.mpc_level:policy.mpc==1?MPC_88_LEVEL:policy.mpc==2?MPC_100_LEVEL:MPC_74_LEVEL;
        pv_acc95_new_cache();
        for(;;){int k=next.fetch_add(1,std::memory_order_relaxed);if(k>=count)break;
            local.n_nodes=0;local.move(&list[indexes[k]].flip);
            int v;
            if(policy.eval==3){
                Search engine=local;engine.pv_acc95_probe_search=true;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                try {
#endif
                    v=nega_scout_node(&engine,-SEARCH_SCORE_MAX,SEARCH_SCORE_MAX,depth,false,LEGAL_UNDEFINED,engine.n_discs+depth==HW2,SEARCH_NODE_PV,cancel);
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
                }catch(const Search_node_budget_exhausted &){v=SEARCH_SCORE_UNDEFINED;}
#endif
                local.n_nodes=engine.n_nodes;
            }else v=pv_acc95_probe(&local,depth,-SEARCH_SCORE_MAX,SEARCH_SCORE_MAX,false,policy,cancel);
            local.undo(&list[indexes[k]].flip);values[k]=v==SEARCH_SCORE_UNDEFINED?v:-v;nodes[k]=local.n_nodes;
#if EGAROUCID_PV_MO_ACC95_METRICS
            if(std::this_thread::get_id()!=owner)workers.fetch_add(1,std::memory_order_relaxed);
#endif
        }
#if EGAROUCID_PV_MO_ACC95_METRICS
        busy_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-start).count(),std::memory_order_relaxed);
#endif
    }
    static void run(void *p)noexcept{static_cast<Pv_acc95_batch*>(p)->consume();}
};
inline int pv_acc95_depth(int depth,const Pv_acc95_policy &p){
    int d=p.schedule==8?depth:p.schedule==1?depth/3:p.schedule==2?depth/2:p.schedule==3?depth-6:p.schedule==4?depth-4:p.schedule==5?depth-1:p.depths[pv_acc95_band(depth)];
    return std::clamp(d,0,std::min(p.max_probe_depth,p.schedule==8?depth:depth-1));
}
#include "pv_mo_acc95_iid.hpp"
inline bool pv_acc95_learned(Search *s,Flip_value *list,int n,uint_fast8_t *moves,int depth,bool end,const Tt_move_tuple &tt){
    const auto &model=pv_acc95_models[0][end?3:depth<8?0:depth<12?1:2];Search copy=*s;
    for(int i=0;i<n;++i){
        if(!list[i].flip.flip)continue;int f[40]{};const int pos=list[i].flip.pos;
        f[0]=pos==moves[0];f[1]=pos==moves[1];f[2]=f[0]&&tt.kind==Tt_move_kind::BEST;f[3]=f[0]&&!f[2];
        f[4]=f[0]*std::clamp(tt.move_depth<0?32:depth-tt.move_depth,-8,32);
        f[5]=f[0]*std::clamp(tt.move_mpc<0?MPC_100_LEVEL:int(s->mpc_level)-tt.move_mpc,-MPC_100_LEVEL,MPC_100_LEVEL);
        f[6]=f[2]&&tt.move_depth>=depth-2&&tt.move_mpc>=s->mpc_level;f[23]=list[i].flip.flip==s->board.opponent;
        f[35]=f[0]&&tt.move_depth>=depth-2;
        f[36]=bool((1ULL<<pos)&0x8100000000000081ULL);f[37]=bool((1ULL<<pos)&0x0042000000004200ULL);
        f[38]=bool((1ULL<<pos)&0x4281000000008142ULL);f[39]=bool((1ULL<<pos)&0xff818181818181ffULL);
        copy.move(&list[i].flip);list[i].n_legal=copy.board.get_legal();f[19]=pop_count_ull(list[i].n_legal);f[20]=get_corner_n_moves(list[i].n_legal);f[24]=list[i].n_legal==0;
        f[21]=get_potential_mobility(copy.board.opponent,~(copy.board.player|copy.board.opponent));
        const auto r=transposition_table.get_feature_record(&copy,copy.board.hash());f[7]=r.valid;
        if(r.valid){f[8]=r.depth;f[9]=depth-1-r.depth;f[10]=r.mpc;f[11]=r.upper<SEARCH_SCORE_MAX;f[12]=r.lower>-SEARCH_SCORE_MAX;f[13]=r.lower==r.upper;
            f[14]=f[11]?-r.upper:0;f[15]=f[12]?-r.lower:0;f[16]=std::max(0,r.cost-1);f[33]=f[14]*std::min(r.depth,20);f[34]=f[15]*std::min(r.depth,20);}
        f[17]=-mid_evaluate_for_ordering(&copy);if(model.nnue_static)f[18]=-pv_acc95_leaf(&copy,1);copy.undo(&list[i].flip);
        int64_t value=0;for(int j=0;j<40;++j)value+=int64_t(f[j])*model.w[j];list[i].value=int(std::clamp<int64_t>(value,-1500000000,1500000000));
    }
    return true;
}
inline bool pv_mo_acc95_order(Search *s,Flip_value *list,int n,uint_fast8_t *moves,int depth,bool end,const Search_cancellation_context &cancel,const Tt_move_tuple *snapshot=nullptr){
#if EGAROUCID_PV_MO_ACC95_ALLOC_AUDIT
    Pv_par_allocation_scope allocation_scope;
#endif
    const auto &p=pv_mo_acc95_policy;
    if(s->pv_acc95_probe_search||depth<p.min_depth||n<2||(end&&!p.end)||!s->use_multi_thread||!pv_par_searching(cancel))return false;
    if(p.tt_policy==3&&moves[0]<HW2)return false;
    Tt_move_tuple tt;if(snapshot)tt=*snapshot;else transposition_table.get_move_tuple(&s->board,s->board.hash(),&tt);
    if(p.schedule==6||(p.schedule==7&&depth<18))return pv_acc95_learned(s,list,n,moves,depth,end,tt);
    const bool trusted=tt.kind==Tt_move_kind::BEST&&tt.move_depth>=depth-p.trust_deficit&&tt.move_mpc>=s->mpc_level&&tt.moves[0]==moves[0]&&moves[0]<HW2;
    if(p.tt_policy==1&&trusted)return false;
    if(!thread_pool.can_claim_idle_worker(s->thread_id,THREAD_SIZE_INF))return false;
    if(p.iid==2)return pv_acc95_parent_iid(s,list,n,moves,depth,end,p,cancel);
#if EGAROUCID_PV_MO_ACC95_METRICS
    const auto started=std::chrono::steady_clock::now();auto &work=pv_acc95_work[end][pv_acc95_band(depth)];
#endif
    const bool keep_tt=p.tt_policy==0||(trusted&&p.tt_policy!=2);
    const int target=pv_acc95_depth(depth,p),weight=1024;
    const int tt_bonus=p.tt_bonus<0?weight/2:p.tt_bonus*weight+2;
    constexpr int native_budget_ms[5]={5,20,80,250,1000};
    Pv_acc95_deadline_scope deadline(p.eval==3?native_budget_ms[pv_acc95_band(depth)]*p.native_deadline_scale:0);
    const Search_cancellation_context bounded_cancel{&deadline.ticket.searching,&cancel};
    const auto &probe_cancel=p.eval==3?bounded_cancel:cancel;
    Search shadow=*s;
    for(int i=0;i<n;++i){if(!list[i].flip.flip)continue;
        shadow.move(&list[i].flip);list[i].n_legal=shadow.board.get_legal();
        list[i].value=-pv_acc95_leaf(&shadow,p.eval)*weight/SEARCH_SCORE_SCALE-get_weighted_n_moves(list[i].n_legal);
        shadow.undo(&list[i].flip);
        if(list[i].flip.pos==moves[0])list[i].value+=tt_bonus;
        if(list[i].flip.pos==moves[1])++list[i].value;
    }
    int stages[3]={p.first_depth?std::min(p.first_depth,target):target,target,depth>=24&&p.third_depth?std::max(target+2,p.third_depth):0};
    if(stages[0]==target)stages[1]=0;
    bool applied=false;
    for(int stage=0;stage<3;++stage){
        if(stage&&stages[stage]==0)continue;
        const int d=std::clamp(stages[stage],0,std::min(p.max_probe_depth,depth-1));
        if(stage==2&&d<=std::min(p.max_probe_depth,stages[1]))continue;
        Pv_acc95_batch batch{*s,list,probe_cancel,p,d};
        for(int i=0;i<n;++i)if(list[i].flip.flip)batch.indexes[batch.count++]=i;
        for(int i=0;i<batch.count;++i)for(int j=i+1;j<batch.count;++j)
            if(list[batch.indexes[j]].value>list[batch.indexes[i]].value)std::swap(batch.indexes[i],batch.indexes[j]);
        const int k=stage==0?batch.count:stage==1?p.topk:2;batch.count=std::min(batch.count,k);
        // A shallow/unverified TT candidate always survives a funnel.
        if(stage&&moves[0]<HW2){int ti=-1;bool found=false;
            for(int i=0;i<n;++i)if(list[i].flip.pos==moves[0])ti=i;
            for(int i=0;i<batch.count;++i)found|=batch.indexes[i]==ti;
            if(!found&&ti>=0&&batch.count<MAX_N_BRANCHES)batch.indexes[batch.count++]=ti;
        }
        Pv_mo_par_task tasks[MAX_N_BRANCHES];int submitted=0;Pv_par_ticket_scope retire{tasks,submitted,&batch};
        const int wanted=std::min(batch.count-1,thread_pool.get_n_idle());
        for(int i=0;i<wanted;++i){auto &t=tasks[submitted];t.run=&Pv_acc95_batch::run;t.context=&batch;t.id=s->thread_id;if(!thread_pool.push_pv_task(&t))break;++submitted;}
        if(stage==0&&submitted==0)return false;
        batch.consume();retire.join();bool complete=true;uint64_t total=0;
        for(int i=0;i<batch.count;++i){total+=batch.nodes[i];complete&=batch.values[i]!=SEARCH_SCORE_UNDEFINED;}
        s->n_nodes+=total;
        if(complete){
            // Survivors precede rejected candidates; scores of different probe
            // depths are never compared as if they were the same horizon.
            for(int i=0;i<n;++i)list[i].value-=1000000;
            for(int i=0;i<batch.count;++i){auto &m=list[batch.indexes[i]];
                m.value=batch.values[i]*weight/SEARCH_SCORE_SCALE-get_weighted_n_moves(m.n_legal);
                if(m.flip.pos==moves[0])m.value+=tt_bonus;
                if(m.flip.pos==moves[1])++m.value;
            }
            applied=true;
        }
#if EGAROUCID_PV_MO_ACC95_METRICS
        work.batches.fetch_add(1,std::memory_order_relaxed);work.candidates.fetch_add(batch.count,std::memory_order_relaxed);work.nodes.fetch_add(total,std::memory_order_relaxed);
        work.tickets.fetch_add(submitted,std::memory_order_relaxed);work.workers.fetch_add(batch.workers.load(std::memory_order_relaxed),std::memory_order_relaxed);
        work.busy_ns.fetch_add(batch.busy_ns.load(std::memory_order_relaxed),std::memory_order_relaxed);if(!complete)work.aborted.fetch_add(1,std::memory_order_relaxed);
        work.requested[d].fetch_add(1,std::memory_order_relaxed);if(complete)work.completed[d].fetch_add(1,std::memory_order_relaxed);
#endif
        if(!complete){if(p.require_final)applied=false;break;}
    }
    if(keep_tt)for(int i=0;i<n;++i)if(list[i].flip.pos==moves[0])list[i].value=W_1ST_MOVE;
#if EGAROUCID_PV_MO_ACC95_METRICS
    work.wall_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count(),std::memory_order_relaxed);
#endif
    return applied;
}
#include "pv_mo_acc95_metrics.hpp"
#endif
