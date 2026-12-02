/* SCSF; GPL-3.0-or-later. Sparse, exclusive full-wavefunction prefix leaves.
 * Included within scsf::structured::pt2 after PrefixContext. */
#pragma once

// Separate from the operator mutex: observers may read these atomic counters
// while the numerical call holds that mutex. No partial energy is exposed.
struct PrefixProgress {
    std::mutex mutex;
    std::atomic<bool> enabled{false},running{false};
    std::atomic<size_t> total{0},completed{0},external_csfs{0};
    size_t generation=0;
    void begin(size_t n) {
        std::lock_guard<std::mutex> lock(mutex);
        ++generation;total=n;completed=0;external_csfs=0;running=enabled.load();
    }
    Stats snapshot() {
        std::lock_guard<std::mutex> lock(mutex);
        return {{"generation",generation},{"running",running.load()},{"total_leaves",total.load()},
            {"completed_leaves",completed.load()},{"external_csfs",external_csfs.load()}};
    }
};

#ifndef SCSF_COUNT_LEVELS
#define SCSF_COUNT_LEVELS 9
#endif
class PrefixEngine {
    struct Leaf {std::string path;size_t cost=0,records=0;};
    std::shared_ptr<PrefixContext> core_;
    HCITransferBounds *bounds_;
    std::unique_ptr<PrefixSources> index_,census_;
    std::vector<double> expansion_;
    size_t budget_,reservation_,leaf_limit_;
    std::vector<Leaf> leaves_;
    std::vector<Root> deterministic_;
    // Deterministic pass at every level of an optional screening grid:
    // leaf-major, then root, then level (descending thresholds).
    std::vector<double> levels_,level_energies_;
    std::vector<size_t> deterministic_csfs_,fine_csfs_;
    PrefixProgress *progress_;
    // These bound metadata and planning work, not occupation depth. A digit
    // string avoids integer overflow and also distinguishes leading zeros.
    static constexpr size_t census_limit=1024;
    bool feasible(const std::string &path) const {
        int electrons=core_->primary_.n,singles=0;
        for(char d:path){electrons-=d-'0';singles+=d=='1';}
        const long long twice=2LL*(core_->primary_.k-int(path.size()));
        return electrons>=0 && electrons<=twice &&
            singles+std::min<long long>(electrons,twice-electrons)>=core_->primary_.s;
    }
    Leaf predict(const std::string &path,const PrefixSources &census,const std::vector<double> &expansion) {
        Leaf result{path};
        auto &ctx=*core_->ctx_;
        std::vector<unsigned char> digits(path.size());
        for(size_t i=0;i<path.size();++i)digits[i]=path[i]-'0';
        long double work=0.,records=0.;
        const auto choose=[](long double n,int r) {return r==0 ? 1.L : r==1 ? n : n*(n-1)/2;};
        // Count projected compatibility in a spin-stratified parent census;
        // estimate remaining connections combinatorially. No transfer list or
        // fine amplitude is evaluated. Missing census work never removes a leaf.
        census.compatible(digits.data(),digits.size(),[&](size_t id) {
            ++stats["census_source_checks"];
            const auto &group=ctx.primary.groups[id];
            int holes=0,particles=0,electrons=ctx.primary.n;
            for(size_t i=0;i<path.size();++i) {
                const int n=(*group.cfg)[ctx.sites[i]],d=digits[i];
                holes+=std::max(n-d,0);particles+=std::max(d-n,0);electrons-=n;
                if(holes>2 || particles>2)return;
            }
            const long double vacancies=2*(ctx.primary.k-path.size())-electrons;
            for(int order=std::max(holes,particles);order<=2;++order) {
                if(!order && group.block->complete())continue;
                const long double count=expansion[id]*choose(electrons,order-holes)*choose(vacancies,order-particles);
                if(count<=0)continue;
                const int open=std::min(int(ctx.spin.size())-1,group.block->open+2*order);
                const auto &spin=ctx.spin[open];
                const size_t a=std::min(group.size(),size_t(64));
                const size_t b=spin ? std::min(spin->size(),size_t(128)) : 1;
                const bool bank=ctx.bank && open<=ctx.maximum_block_open && group.block->open<=ctx.maximum_factor_input;
                records+=count;
                work+=count*(bank ? 8+3*a+(2+std::min(a,size_t(8)))*b : a*b);
            }
        });
        const auto bounded=[](long double value) {return size_t(std::min(value,static_cast<long double>(no_row/4)));};
        result.cost=bounded(work);result.records=bounded(records);return result;
    }
    void frontier(const std::vector<std::string> *fixed=nullptr) {
        const auto started=Clock::now();
        const auto &ctx=*core_->ctx_;
        std::vector<CensusStratum> classes(ctx.spin.size());
        for(size_t id=0;id<ctx.weights.size();++id)if(ctx.weights[id])
            ++classes[ctx.primary.groups[id].block->open].sources;
        size_t count=0;
        for(auto &s:classes)if(s.sources) {
            s.samples=std::min(s.sources,std::max(size_t(8),census_limit*s.sources/core_->sources_));
            count+=s.samples;
        }
        expansion_.resize(ctx.weights.size());
        for(size_t id=0;id<ctx.weights.size();++id)if(ctx.weights[id]) {
            auto &s=classes[ctx.primary.groups[id].block->open];
            if(s.selected<s.samples) {
                const size_t first=s.boundary(s.selected),last=s.boundary(s.selected+1);
                if(s.visited==first+(last-first)/2) {
                    expansion_[id]=static_cast<double>(s.sources)/s.samples;++s.selected;
                }
            }
            ++s.visited;
        }
        census_=std::make_unique<PrefixSources>(std::min(ctx.primary.k,8),ctx.primary,expansion_,ctx.sites,count);
        stats["census_sources"]=count;
        if(fixed)for(const auto &path:*fixed)leaves_.push_back(predict(path,*census_,expansion_));
        else leaves_.push_back(predict("",*census_,expansion_));
        const size_t total=leaves_[0].cost,target=std::max(size_t(1),total/512);
        const auto priority=[&](const Leaf &leaf) {
            return std::make_pair(leaf.records>core_->slots_-core_->slots_/4,leaf.cost);
        };
        const auto lower=[&](size_t a,size_t b) {
            const auto x=priority(leaves_[a]),y=priority(leaves_[b]);
            return x==y ? a>b : x<y;
        };
        std::vector<size_t> storage;storage.reserve(leaf_limit_);
        std::priority_queue<size_t,std::vector<size_t>,decltype(lower)> pending(lower,std::move(storage));
        if(!fixed && leaves_[0].cost)pending.push(0);
        while(!fixed && total>=4096 && !pending.empty() && leaves_.size()+2<=leaf_limit_) {
            const size_t best=pending.top();
            if(leaves_.size()>=64 && leaves_[best].cost<=target &&
                leaves_[best].records<=core_->slots_-core_->slots_/4)break;
            pending.pop();
            const std::string parent=leaves_[best].path;
            bool first=true;
            for(char d='0';d<='2';++d)if(feasible(parent+d)) {
                auto child=predict(parent+d,*census_,expansion_);
                const size_t id=first ? best : leaves_.size();
                if(first){leaves_[best]=std::move(child);first=false;}else leaves_.push_back(std::move(child));
                if(leaves_[id].cost && leaves_[id].path.size()<size_t(core_->primary_.k))pending.push(id);
            }
            if(first)throw std::logic_error("feasible prefix has no feasible child");
        }
        std::sort(leaves_.begin(),leaves_.end(),[](const Leaf &a,const Leaf &b){return a.path<b.path;});
        for(const auto &leaf:leaves_)paths.push_back(leaf.path);
        stats["frontier_leaf_limit"]=leaf_limit_;
        stats["frontier_stopped_at_limit"]=!fixed && total>=4096 && leaves_.size()+2>leaf_limit_;
        stats["frontier_target_predicted_cost"]=target;
        for(const auto &leaf:leaves_) {
            stats["frontier_maximum_predicted_cost"]=std::max(stats["frontier_maximum_predicted_cost"],leaf.cost);
            stats["frontier_maximum_predicted_records"]=std::max(stats["frontier_maximum_predicted_records"],leaf.records);
        }
        stats["frontier_planning_ns"]=ns(started);stats["census_transfer_visits"]=0;
    }

public:
    std::vector<std::string> paths;
    Stats stats;
    static constexpr size_t default_leaf_limit=2048,maximum_leaf_limit=32768;
    static void validate_leaf_limit(size_t limit) {
        if(!limit || limit>maximum_leaf_limit)throw std::invalid_argument("invalid ENPT2 leaf limit");
    }
    static size_t task_capacity(size_t leaves,size_t workers) {
        // More statistical observations do not require sixteen execution tasks
        // each. Keep the existing refinement allowance for ordinary batches,
        // then bound optional subdivision; exact overflow streaming remains.
        return std::min(16*std::max(leaves,workers),
                        std::max(leaves,16*std::max(default_leaf_limit,workers)));
    }
    static size_t reservation(const Primary &primary,size_t roots,size_t workers,size_t leaf_limit=default_leaf_limit) {
        validate_leaf_limit(leaf_limit);
        const size_t lane=checked_add(sizeof(Counts)+2*sizeof(size_t)+sizeof(Leaf)+2*size_t(primary.k)+1,
            bytes_for(roots,sizeof(Root)+max_screen_levels*sizeof(Sum)));
        const size_t tasks=task_capacity(leaf_limit,workers);
        const size_t index=PrefixSources::reservation(std::min(primary.k,8),primary.groups.size());
        const size_t census=checked_add(bytes_for(primary.groups.size(),sizeof(double)),
            checked_add(index,bytes_for(size_t(primary.k)+1,sizeof(CensusStratum)+sizeof(unsigned char))));
        const size_t covariance=bytes_for(roots,bytes_for(roots,4*sizeof(double)));
        // Per worker: count histogram, its prefix sums, and the descendants one
        // cut can emit (each a digit string plus stack metadata).
        size_t bins=1;
        for(int l=0;l<std::min(SCSF_COUNT_LEVELS,primary.k);++l)bins*=3;
        const size_t counting=bytes_for(workers,checked_add(bytes_for(2*bins+2,sizeof(size_t)),
            bytes_for(bins,checked_add(2*size_t(primary.k),4*sizeof(void*)+2*sizeof(double)))));
        return checked_add(checked_add(covariance,counting),checked_add(sizeof(PrefixEngine),checked_add(bytes_for(tasks,lane),
            checked_add(bytes_for(leaf_limit,checked_add(2*size_t(primary.k)+256,
                bytes_for(roots,128+max_screen_levels*(sizeof(Sum)+sizeof(double))))),
                        checked_add(index,census)))));
    }
    static void validate_levels(const std::vector<double> &levels,double eps) {
        if(levels.empty())return;
        bool valid=levels.size()>=2 && levels.size()<=max_screen_levels && levels.back()==eps && eps>0.;
        for(size_t j=0;j<levels.size();++j)
            valid=valid && std::isfinite(levels[j]) && (!j || levels[j]<levels[j-1]);
        if(!valid)throw std::invalid_argument("ENPT2 screening levels must be 2-16 decreasing thresholds ending at eps2");
    }
    PrefixEngine(std::shared_ptr<PrefixContext> core,HCITransferBounds *bounds,double eps2_deterministic,
                 size_t budget,size_t reserved,PrefixProgress *progress,const std::vector<std::string> &saved={},
                 size_t leaf_limit=default_leaf_limit,const std::vector<double> &levels={})
        :core_(std::move(core)),bounds_(bounds),budget_(budget),reservation_(reserved),leaf_limit_(leaf_limit),
         levels_(levels),progress_(progress),stats(core_->stats) {
        validate_levels(levels_,eps2_deterministic);
        memory_left(budget_,checked_add(core_->stats.at("workspace_bytes"),reservation_),"ENPT2 prefix context");
        index_=std::make_unique<PrefixSources>(std::min(core_->primary_.k,8),core_->primary_,
            core_->weights_,core_->sites_,core_->sources_);
        core_->ctx_->prefix_sources=index_.get();
        if(saved.empty())frontier();
        else {
            // Checkpoints supply the frozen population, independent of hardware.
            // Prefix-free coverage is verified by recursively closing siblings.
            if(saved.size()>leaf_limit_)throw std::invalid_argument("too many saved prefix leaves");
            std::set<std::string> cover;
            for(const auto &p:saved) {
                if(p.size()>size_t(core_->primary_.k) || p.find_first_not_of("012")!=std::string::npos || !feasible(p) ||
                   !cover.insert(p).second)throw std::invalid_argument("invalid saved prefix frontier");
            }
            for(const auto &p:cover)for(size_t n=0;n<p.size();++n)
                if(cover.count(p.substr(0,n)))throw std::invalid_argument("overlapping saved prefix leaves");
            std::vector<std::string> ordered(cover.begin(),cover.end());
            std::sort(ordered.begin(),ordered.end(),[](const auto &a,const auto &b){return a.size()>b.size();});
            for(const auto &p:ordered) {
                std::string parent=p;
                while(!parent.empty()) {
                    parent.pop_back();bool complete=true;
                    for(char d='0';d<='2';++d)if(feasible(parent+d) && !cover.count(parent+d))complete=false;
                    if(!complete)break;
                    for(char d='0';d<='2';++d)cover.erase(parent+d);
                    cover.insert(parent);
                }
            }
            if(cover.size()!=1 || !cover.count(""))throw std::invalid_argument("incomplete saved prefix frontier");
            if(!std::is_sorted(saved.begin(),saved.end()))throw std::invalid_argument("saved prefix leaves must be sorted");
            // Rebuild execution costs, never the frozen statistical population.
            frontier(&saved);
        }
        stats["workspace_bytes"]=checked_add(core_->stats.at("workspace_bytes"),reservation_);
        stats["minimum_workspace_bytes"]=checked_add(core_->stats.at("minimum_workspace_bytes"),reservation_);
        stats["prefix_population"]=paths.size();
        size_t shallow=core_->primary_.k,deep=0;
        for(const auto &p:paths){shallow=std::min(shallow,p.size());deep=std::max(deep,p.size());}
        stats["minimum_prefix_depth"]=shallow;stats["maximum_prefix_depth"]=deep;
        std::vector<size_t> ids(paths.size());std::iota(ids.begin(),ids.end(),0);
        fine_csfs_.resize(paths.size());
        deterministic_=run(ids,eps2_deterministic,&deterministic_csfs_,levels_,&level_energies_);
        if(!eps2_deterministic)fine_csfs_=deterministic_csfs_;
    }
    std::vector<double> profile() const {
        std::vector<double> values;values.reserve(deterministic_.size());
        for(const auto &r:deterministic_)values.push_back(r.energy.total());
        return values;
    }
    const std::vector<size_t> &deterministic_csfs() const {return deterministic_csfs_;}
    const std::vector<double> &levels() const {return levels_;}
    const std::vector<double> &level_energies() const {return level_energies_;}
    const std::vector<size_t> &fine_csfs() const {return fine_csfs_;}
    std::vector<Root> deterministic_roots() const {return reduce(deterministic_);}
    std::pair<std::vector<double>,std::vector<Root>> evaluate(const std::vector<size_t> &ids) {
        for(size_t i=0;i<ids.size();++i)if(ids[i]>=paths.size() || (i && ids[i]<=ids[i-1]))
            throw std::invalid_argument("prefix IDs must be distinct, sorted population indices");
        std::vector<size_t> csfs;
        const auto values=run(ids,0.,&csfs);
        for(size_t i=0;i<ids.size();++i)fine_csfs_[ids[i]]=csfs[i];
        std::vector<double> energies;energies.reserve(values.size());
        for(const auto &r:values)energies.push_back(r.energy.total());
        return {std::move(energies),reduce(values)};
    }
    // Calibration-only deterministic sweeps reuse the physical context and frozen
    // frontier. They neither change the stored baseline nor any fine energy.
    std::pair<std::vector<double>,std::vector<Root>> deterministic_profile(double eps) {
        if(!std::isfinite(eps) || eps<0.)throw std::invalid_argument("invalid deterministic profile cutoff");
        if(eps && core_->ctx_->roots>1 && core_->root_weights_.empty())
            throw std::invalid_argument("positive deterministic profiles require a screened context");
        std::vector<size_t> ids(paths.size());std::iota(ids.begin(),ids.end(),0);
        const auto values=run(ids,eps);std::vector<double> energies;energies.reserve(values.size());
        for(const auto &r:values)energies.push_back(r.energy.total());
        return {std::move(energies),reduce(values)};
    }
private:
    std::vector<Root> reduce(const std::vector<Root> &values) const {
        const size_t roots=core_->ctx_->roots;std::vector<Root> result(roots);
        for(size_t i=0;i<values.size();++i)result[i%roots].merge(values[i]);
        return result;
    }
    std::vector<Root> run(const std::vector<size_t> &ids,double eps,std::vector<size_t> *csfs=nullptr,
                          const std::vector<double> &levels={},std::vector<double> *level_energies=nullptr) {
        const auto started=Clock::now();
        progress_->begin(ids.size());
        struct Finish {PrefixProgress *p;~Finish(){p->running=false;}} finish{progress_};
        const bool observing=progress_->enabled.load();
        const size_t roots=core_->ctx_->roots,active=core_->active_,k=core_->primary_.k;
        core_->ctx_->eps=eps;
        validate_levels(levels,eps);
        core_->ctx_->levels=levels;
        struct ClearLevels {Context *c;~ClearLevels(){c->levels.clear();}} clear_levels{core_->ctx_.get()};
        const size_t level_count=levels.size();
        core_->ctx_->ordered={bounds_,eps && bounds_ && bounds_->ordered_double_count()!=0,
            eps && bounds_ && bounds_->ordered_single_count()!=0};
        const auto planning=Clock::now();
        struct Task {std::string path;size_t owner,cost,records;};
        std::vector<Task> plan;
        for(size_t i=0;i<ids.size();++i)plan.push_back({paths[ids[i]],i,leaves_[ids[i]].cost,leaves_[ids[i]].records});
        const size_t target=std::max(ids.size(),4*active),capacity=task_capacity(ids.size(),active);
        // Execution subdivision is separate from the frozen statistical leaves.
        // Every task carries its owner through all further subdivisions. Enough
        // tasks alone does not balance a heavy leaf or make its records fit.
        long double work=0.;for(const auto &task:plan)work+=task.cost;
        const long double work_target=work/(8*active);
        const size_t record_target=core_->slots_-core_->slots_/4;
        const auto priority=[&](const Task &task){return std::make_pair(task.records>record_target,task.cost);};
        const auto lower=[&](size_t a,size_t b) {
            const auto x=priority(plan[a]),y=priority(plan[b]);
            return x==y ? a>b : x<y;
        };
        std::vector<size_t> storage;storage.reserve(capacity);
        std::priority_queue<size_t,std::vector<size_t>,decltype(lower)> pending(lower,std::move(storage));
        for(size_t i=0;i<plan.size();++i)if(plan[i].path.size()<k)pending.push(i);
        while(!pending.empty() && plan.size()+2<=capacity) {
            const size_t best=pending.top();
            if(plan.size()>=target && plan[best].records<=record_target &&
                                plan[best].cost<=work_target)break;
            pending.pop();
            const auto parent=plan[best];bool first=true;
            for(char d='0';d<='2';++d)if(feasible(parent.path+d)) {
                const auto predicted=predict(parent.path+d,*census_,expansion_);
                Task child{parent.path+d,parent.owner,predicted.cost,predicted.records};
                const size_t id=first ? best : plan.size();
                if(first){plan[best]=std::move(child);first=false;}else plan.push_back(std::move(child));
                if(plan[id].path.size()<k)pending.push(id);
            }
            if(first)throw std::logic_error("invalid execution prefix");
        }
        std::vector<Root> partial(plan.size()*roots),result(ids.size()*roots);
        std::vector<Sum> partial_levels(plan.size()*roots*level_count);
        std::vector<Counts> counts(plan.size());
        std::stable_sort(plan.begin(),plan.end(),[](const Task &a,const Task &b){return a.cost>b.cost;});
        std::vector<std::atomic<size_t>> remaining(observing ? ids.size() : 0);
        if(observing) {
            for(auto &n:remaining)n=0;
            for(const auto &task:plan)++remaining[task.owner];
        }
        if(csfs)csfs->assign(ids.size(),0);
        const size_t planning_ns=ns(planning);
        core_->workers_.run(plan.size(),[&](size_t task,size_t worker) {
            const auto &prefix=plan[task];auto &scratch=*core_->scratch_[worker];
            scratch.set_level_output(level_count ? partial_levels.data()+task*roots*level_count : nullptr);
            auto &count=counts[task];
            const size_t fit=scratch.capacity()-scratch.capacity()/4;
            // Work stack of (digits, count-first). A prefix that overflows its
            // arena is counted once over the next levels; the histogram is cut
            // into the fewest descendants that fit, and empty descendants are
            // skipped. Each record is then generated once more at most.
            // (Counting before a predicted overflow cost more than it saved.)
            struct Item {std::vector<unsigned char> digits;bool count_first;};
            std::vector<Item> stack;
            {
                Item root{std::vector<unsigned char>(prefix.path.size()),false};
                for(size_t p=0;p<prefix.path.size();++p)root.digits[p]=prefix.path[p]-'0';
                stack.push_back(std::move(root));
            }
            std::vector<size_t> bins,sums;
            while(!stack.empty()) {
                Item item=std::move(stack.back());stack.pop_back();
                const int depth=item.digits.size();
                if(!item.count_first) {
                    item.digits.resize(k);
                    const bool done=scratch.process(item.digits.data(),depth,partial.data()+task*roots,count);
                    item.digits.resize(depth);
                    if(done)continue;
                    ++count.splits;
                }
                // One count resolves nine levels (3^9 bins); the cut below still
                // emits the shallowest fitting descendants, so extra levels add
                // no tasks, only a few histogram digits per counted transfer.
                const int levels=std::min(SCSF_COUNT_LEVELS,int(k)-depth);
                item.digits.resize(k);
                scratch.count(item.digits.data(),depth,levels,bins,count);
                item.digits.resize(depth);
                // Base-3 prefix sums let any histogram subtree be summed directly.
                sums.assign(bins.size()+1,0);
                for(size_t i=0;i<bins.size();++i)sums[i+1]=sums[i]+bins[i];
                std::vector<Item> children;
                const auto cut=[&](auto &&self,std::vector<unsigned char> &path,size_t code,int level)->void {
                    size_t width=1;
                    for(int l=level;l<levels;++l)width*=3;
                    const size_t first=code*width,records=sums[first+width]-sums[first];
                    if(!records)return;
                    if(records<=fit || level==levels) {
                        // Still too large at the deepest counted level: count it
                        // again further down (a complete occupation streams).
                        const bool again=records>fit && path.size()<size_t(k);
                        children.push_back({path,again});
                        return;
                    }
                    for(unsigned char d=0;d<3;++d) {
                        path.push_back(d);
                        self(self,path,3*code+d,level+1);
                        path.pop_back();
                    }
                };
                cut(cut,item.digits,0,0);
                // Reverse so the stack processes descendants in digit order.
                for(auto it=children.rbegin();it!=children.rend();++it)stack.push_back(std::move(*it));
            }
            if(observing) {
                progress_->external_csfs.fetch_add(counts[task].external_ranks,std::memory_order_relaxed);
                if(remaining[prefix.owner].fetch_sub(1)==1)++progress_->completed;
            }
        },1,active);
        Counts total;
        for(size_t task=0;task<plan.size();++task) {
            for(size_t r=0;r<roots;++r)result[plan[task].owner*roots+r].merge(partial[task*roots+r]);
            total.merge(counts[task]);
            if(csfs)(*csfs)[plan[task].owner]=checked_add((*csfs)[plan[task].owner],counts[task].external_ranks);
        }
        for(const auto &r:result)if(!std::isfinite(r.energy.total()))throw std::runtime_error("nonfinite ENPT2 prefix contribution");
        if(level_energies) {
            std::vector<Sum> merged(ids.size()*roots*level_count);
            for(size_t task=0;task<plan.size();++task)for(size_t i=0;i<roots*level_count;++i)
                merged[plan[task].owner*roots*level_count+i].add(partial_levels[task*roots*level_count+i].total());
            level_energies->resize(merged.size());
            for(size_t i=0;i<merged.size();++i) {
                (*level_energies)[i]=merged[i].total();
                if(!std::isfinite((*level_energies)[i]))throw std::runtime_error("nonfinite ENPT2 level contribution");
            }
        }
        stats["execution_planning_ns"]+=planning_ns;
        stats["prefix_evaluation_ns"]+=ns(started);stats["prefix_evaluations"]+=ids.size();stats["execution_tasks"]+=plan.size();
        stats["transfer_visits"]+=total.visits;stats["connection_records"]+=total.connections;
        stats["prefix_source_checks"]+=total.prefix_source_checks;
        stats["external_ranks"]+=total.external_ranks;stats["block_contractions"]+=total.block_contractions;
        stats["batch_splits"]+=total.splits;stats["count_passes"]+=total.count_passes;stats["count_visits"]+=total.count_visits;stats["count_worker_ns"]+=total.count_ns;stats["generation_worker_ns"]+=total.generate_ns;
        stats["sort_worker_ns"]+=total.sort_ns;
        stats["diagonal_prepare_worker_ns"]+=total.diagonal_prepare_ns;
        stats["diagonal_apply_worker_ns"]+=total.diagonal_apply_ns;
        stats["external_occupations"]+=total.external_occupations;
        stats["diagonals"]+=total.diagonals;
        stats["hash_collision_groups"]+=total.hash_collisions;
        stats["largest_execution_records"]=std::max(stats["largest_execution_records"],total.largest_leaf);
        stats["contraction_worker_ns"]+=total.contract_ns;return result;
    }
};
