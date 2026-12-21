#pragma once
#if EGAROUCID_PV_MO_ACC95_METRICS
struct Pv_acc95_counts {std::atomic<uint64_t> n{0},top1{0},top2{0},rank{0};};
inline Pv_acc95_counts pv_acc95_counts[2][5][4];
struct Pv_acc95_record {
    uint64_t player=0,opponent=0;
    int depth=0,mpc=0,end=0,category=0,best=0,score=0,n=0,turn=0,first_score=SEARCH_SCORE_UNDEFINED,first_bound=0;
    Tt_move_tuple tt;
    uint8_t order[MAX_N_BRANCHES]{};
};
inline Pv_acc95_record pv_acc95_records[131072];
inline std::atomic<uint32_t> pv_acc95_record_count{0};
inline int pv_acc95_turn=0;
inline bool pv_acc95_collect=false;
inline int pv_acc95_category(const Search *s,int depth,const Tt_move_tuple &tt,const Tt_feature_record &r){
    if(tt.moves[0]>=HW2)return 0;
    if(r.valid&&r.lower==r.upper&&r.depth>=depth&&r.mpc>=s->mpc_level)return 1;
    return tt.kind==Tt_move_kind::BEST?2:3;
}
struct Pv_acc95_observation {
    bool active=false,ordered=false;Pv_acc95_record record;
    Pv_acc95_observation(Search *s,int depth,bool end,bool enabled,int n){
        active=enabled&&!s->pv_acc95_probe_search&&n>1&&depth>=(end?5:4);
        if(!active)return;
        record.player=s->board.player;record.opponent=s->board.opponent;record.depth=depth;record.end=end;record.mpc=s->mpc_level;record.turn=pv_acc95_turn;
        transposition_table.get_move_tuple(&s->board,s->board.hash(),&record.tt);
        record.category=pv_acc95_category(s,depth,record.tt,transposition_table.get_feature_record(s,s->board.hash()));
    }
    void order(Flip_value *list,int n,int serial=MOVE_UNDEFINED){
        if(!active)return;record.n=0;ordered=true;
        if(serial<HW2)record.order[record.n++]=uint8_t(serial);
        int indices[MAX_N_BRANCHES],count=0;
        for(int i=0;i<n;++i)if(list[i].flip.flip)indices[count++]=i;
        for(int i=1;i<count;++i){int j=i,k=indices[i];while(j&&list[k].value>list[indices[j-1]].value){indices[j]=indices[j-1];--j;}indices[j]=k;}
        for(int i=0;i<count;++i)record.order[record.n++]=uint8_t(list[indices[i]].flip.pos);
    }
    void child(int pos,int score,int alpha,int beta){
        if(!active||record.first_score!=SEARCH_SCORE_UNDEFINED)return;
        (void)pos;record.first_score=score;record.first_bound=score<=alpha?-1:score>=beta?1:0;
    }
    void finish(int best,int value,int alpha,int beta,bool searching){
        if(!active||!ordered||!searching||value<=alpha||value>=beta||best>=HW2)return;
        int rank=1;while(rank<=record.n&&record.order[rank-1]!=best)++rank;
        if(rank>record.n)return;
        auto &c=pv_acc95_counts[record.end][pv_acc95_band(record.depth)][record.category];
        c.n.fetch_add(1,std::memory_order_relaxed);c.top1.fetch_add(rank==1,std::memory_order_relaxed);c.top2.fetch_add(rank<=2,std::memory_order_relaxed);c.rank.fetch_add(rank,std::memory_order_relaxed);
        if(pv_acc95_collect){const auto i=pv_acc95_record_count.fetch_add(1,std::memory_order_relaxed);if(i<131072){record.best=best;record.score=value;pv_acc95_records[i]=record;}}
    }
};
inline void pv_acc95_dump(std::ostream &out){
    for(int e=0;e<2;++e)for(int b=0;b<5;++b){
        auto &w=pv_acc95_work[e][b];
        out<<"WORK\t"<<e<<'\t'<<b<<'\t'<<w.batches<<'\t'<<w.candidates<<'\t'<<w.nodes<<'\t'<<w.tickets<<'\t'<<w.workers<<'\t'<<w.busy_ns<<'\t'<<w.wall_ns<<'\t'<<w.aborted<<'\n';
        for(int d=0;d<29;++d)if(w.requested[d].load())out<<"EFFORT\t"<<e<<'\t'<<b<<'\t'<<d<<'\t'<<w.requested[d]<<'\t'<<w.completed[d]<<'\n';
        for(int t=0;t<4;++t){auto &c=pv_acc95_counts[e][b][t];out<<"ACCURACY\t"<<e<<'\t'<<b<<'\t'<<t<<'\t'<<c.n<<'\t'<<c.top1<<'\t'<<c.top2<<'\t'<<c.rank<<'\n';}
    }
    if(const char *file=std::getenv("PV_ACC95_COLLECT")){
        std::ofstream f(file);const auto n=std::min(uint32_t(131072),pv_acc95_record_count.load());
        for(uint32_t i=0;i<n;++i){auto &r=pv_acc95_records[i];
            f<<r.player<<'\t'<<r.opponent<<'\t'<<r.depth<<'\t'<<r.mpc<<'\t'<<r.end<<'\t'<<r.category<<'\t'<<r.best<<'\t'<<r.score<<'\t'<<r.turn<<'\t'<<int(r.tt.moves[0])<<'\t'<<int(r.tt.moves[1])<<'\t'<<int(r.tt.kind==Tt_move_kind::BEST)<<'\t'<<r.tt.move_depth<<'\t'<<r.tt.move_mpc<<'\t'<<r.first_score<<'\t'<<r.first_bound<<'\t';
            for(int j=0;j<r.n;++j){if(j)f<<',';f<<int(r.order[j]);}f<<'\n';
        }
        out<<"COLLECTED\t"<<n<<'\t'<<pv_acc95_record_count<<'\n';
    }
}
#endif
