#pragma once
#if EGAROUCID_PV_MO_ACC95
#include <limits>
// Native NNUE searches publish only the engine's usual compatible TT bounds.
// Stack tickets provide nested YBWC without the stock future allocations.
inline int pv_acc95_native_call(Search *s,int depth,int alpha,int beta,Search_node_type type,const Search_cancellation_context &cancel){
    if(pv_mo_acc95_policy.native_nws&&type==SEARCH_NODE_NONPV&&beta==alpha+1)
        return nega_alpha_ordering_nws(s,alpha,depth,Nws_node_hint::no_static_eval().with_expected(Nws_expected_node::cut),LEGAL_UNDEFINED,s->n_discs+depth==HW2,cancel);
    return nega_scout_node(s,alpha,beta,depth,false,LEGAL_UNDEFINED,s->n_discs+depth==HW2,type,cancel);
}
inline int pv_acc95_native_engine(Search *s,int depth,int alpha,int beta,Search_node_type type,const Search_cancellation_context &cancel){
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
    // An exceptional node-budget exit may bypass the engine's move undo.
    // Preserve a disposable board for that path; ordinary parallel searches
    // have no node limit and can use the caller's already private Search.
    if(s->screen_node_limit!=std::numeric_limits<uint64_t>::max()){
        Search engine=*s;engine.use_multi_thread=false;engine.pv_acc95_probe_search=true;engine.pv_extension_empties=PV_EXTENSION_DISABLED;
        int v;
        try {v=pv_acc95_native_call(&engine,depth,alpha,beta,type,cancel);}
        catch(const Search_node_budget_exhausted &){v=SEARCH_SCORE_UNDEFINED;}
        s->n_nodes=engine.n_nodes;return v;
    }
#endif
    struct Restore {
        Search *search;bool multi=search->use_multi_thread,probe=search->pv_acc95_probe_search;int extension=search->pv_extension_empties;
        ~Restore(){search->use_multi_thread=multi;search->pv_acc95_probe_search=probe;search->pv_extension_empties=extension;}
    } restore{s};
    s->use_multi_thread=false;s->pv_acc95_probe_search=true;s->pv_extension_empties=PV_EXTENSION_DISABLED;
    return pv_acc95_native_call(s,depth,alpha,beta,type,cancel);
}
inline int pv_acc95_native_pvs(Search *,int,int,int,const Search_cancellation_context &);
struct Pv_acc95_native_batch {
    const Search &parent;Flip_value *list;int count,depth,initial_alpha,beta;
    const Search_cancellation_context &cancel;
    std::atomic<int> next{1};std::atomic<uint64_t> best;
    std::atomic<uint64_t> nodes{0};std::atomic<bool> failed{false};
    static uint64_t pack(int value,int move){return (uint64_t(value+SEARCH_SCORE_MAX)<<8)|uint8_t(move);}
    static int score(uint64_t p){return int(p>>8)-SEARCH_SCORE_MAX;}
    void consume() noexcept {
#if EGAROUCID_PV_MO_ACC95_ALLOC_AUDIT
        Pv_par_allocation_scope allocation_scope;
#endif
        Search local=parent;local.use_multi_thread=false;local.pv_acc95_probe_search=true;
        for(;;){
            const int i=next.fetch_add(1,std::memory_order_relaxed);if(i>=count)break;
            const int a=std::max(initial_alpha,score(best.load(std::memory_order_relaxed)));if(a>=beta)break;
            local.n_nodes=0;local.move(&list[i].flip);
            int v=pv_acc95_native_engine(&local,depth-1,-a-1,-a,SEARCH_NODE_NONPV,cancel);
            if(v!=SEARCH_SCORE_UNDEFINED&&-v>a&&-v<beta)v=pv_acc95_native_pvs(&local,depth-1,-beta,-a,cancel);
            local.undo(&list[i].flip);nodes.fetch_add(local.n_nodes,std::memory_order_relaxed);
            if(v==SEARCH_SCORE_UNDEFINED){failed.store(true,std::memory_order_relaxed);continue;}
            v=-v;auto old=best.load(std::memory_order_relaxed);
            while(v>score(old)&&!best.compare_exchange_weak(old,pack(v,list[i].flip.pos),std::memory_order_relaxed)){}
        }
    }
    static void run(void *p)noexcept{static_cast<Pv_acc95_native_batch*>(p)->consume();}
};
inline int pv_acc95_native_pvs(Search *s,int depth,int alpha,int beta,const Search_cancellation_context &cancel){
    if(!pv_par_searching(cancel))return SEARCH_SCORE_UNDEFINED;
#if EGAROUCID_GGS3_SCREEN_NODE_BUDGET_ENABLED
    if(s->screen_node_limit!=std::numeric_limits<uint64_t>::max())return pv_acc95_native_engine(s,depth,alpha,beta,SEARCH_NODE_PV,cancel);
#endif
    const auto start_nodes=s->n_nodes;
    const uint32_t hash=s->board.hash();int lower=-SEARCH_SCORE_MAX,upper=SEARCH_SCORE_MAX;
    if(transposition_table.get_bounds(s,hash,depth,&lower,&upper)){
        if(lower==upper||lower>=beta||upper<=alpha){++s->n_nodes;return lower==upper||lower>=beta?lower:upper;}
    }
    uint64_t legal=s->board.get_legal();
    if(depth<10||!legal||thread_pool.get_n_idle()==0)return pv_acc95_native_engine(s,depth,alpha,beta,SEARCH_NODE_PV,cancel);
    ++s->n_nodes;Flip_value list[MAX_N_BRANCHES];int n=0;uint_fast8_t hints[2]={MOVE_UNDEFINED,MOVE_UNDEFINED};
    transposition_table.get_moves_any_level(&s->board,hash,hints);
    Search local=*s;local.use_multi_thread=false;local.pv_acc95_probe_search=true;
    while(legal){
        const int pos=first_bit(&legal);legal&=legal-1;auto &m=list[n++];calc_flip_value(&m,&s->board,pos);
        local.move(&m.flip);m.n_legal=local.board.get_legal();m.value=-pv_acc95_leaf(&local,0)*1024/SEARCH_SCORE_SCALE-get_weighted_n_moves(m.n_legal);local.undo(&m.flip);
        if(pos==hints[0])m.value=W_1ST_MOVE;else if(pos==hints[1])m.value+=2;
    }
    move_list_sort(list,n);local.n_nodes=0;local.move(&list[0].flip);
    int v=pv_acc95_native_pvs(&local,depth-1,-beta,-alpha,cancel);local.undo(&list[0].flip);s->n_nodes+=local.n_nodes;
    if(v==SEARCH_SCORE_UNDEFINED)return v;v=-v;
    int best_move=list[0].flip.pos;
    if(v<beta&&n>1){
        Pv_acc95_native_batch batch{*s,list,n,depth,alpha,beta,cancel,{},Pv_acc95_native_batch::pack(v,best_move)};batch.next.store(1,std::memory_order_relaxed);
        Pv_mo_par_task tasks[MAX_N_BRANCHES];int submitted=0;Pv_par_ticket_scope retire{tasks,submitted,&batch};
        for(int i=0,wanted=std::min(n-2,thread_pool.get_n_idle());i<wanted;++i){auto &t=tasks[submitted];t.run=&Pv_acc95_native_batch::run;t.context=&batch;t.id=s->thread_id;if(!thread_pool.push_pv_task(&t))break;++submitted;}
        batch.consume();retire.join();s->n_nodes+=batch.nodes.load(std::memory_order_relaxed);
        if(batch.failed.load(std::memory_order_relaxed)||!pv_par_searching(cancel))return SEARCH_SCORE_UNDEFINED;
        const auto result=batch.best.load(std::memory_order_relaxed);v=Pv_acc95_native_batch::score(result);best_move=int(result&255);
    }
    if(pv_par_searching(cancel)&&!s->use_dim0_mpc_eval)transposition_table.reg(s,hash,depth,alpha,beta,v,best_move,s->n_nodes-start_nodes);
    return v;
}
#endif
