/* SCSF; GPL-3.0-or-later. Strict HCI over native occupation blocks. */
#pragma once
#include "configuration_connectivity.h"
#include "structured_internal.h"
#include "structured_eri.h"

namespace scsf {

inline bool screened(double bound,double weight,double eps,int k) {
    if (bound==0.) return true;
    const long double product=static_cast<long double>(bound)*weight;
    const long double margin=512.L*std::numeric_limits<double>::epsilon()*(k+1)*(product+eps);
    return product+margin<eps;
}

// screened(bound,weight,eps,k) for a fixed weight, eps and k, decided by one
// double comparison away from the threshold. screened() is monotone in the
// bound: (1+c) bound weight + c eps < eps with c=512 u (k+1). Bounds within a
// relative 1e-9 band of the threshold, far wider than any rounding of the
// long-double test, fall back to screened() itself, so decisions are identical.
struct ScreenThreshold {
    double weight,eps,low,high;
    int k;
    ScreenThreshold(double w,double e,int orbitals) : weight(w),eps(e),k(orbitals) {
        const double c=512.*std::numeric_limits<double>::epsilon()*(k+1);
        const double threshold=w>0. ? e*(1.-c)/((1.+c)*w) : std::numeric_limits<double>::infinity();
        low=threshold*(1.-1e-9);
        high=threshold*(1.+1e-9);
    }
    bool operator()(double bound) const {
        if(bound>high)return false;
        if(bound<low && bound!=0.)return true;
        return screened(bound,weight,eps,k);
    }
};

inline std::pair<Basis::Additions,Stats> hci(const structured::Primary &p,structured::Workers &workers,
        const double *h,const structured::SpatialERI &eri,const double *weights,double eps,bool complete,
        HCITransferBounds *bounds,size_t table_budget) {
    const auto &basis=*p.native;
    const auto start=structured::Clock::now();
    // A replacement generation can share these caches with its predecessor.
    // Keep table creation and reads in one lifetime across both generations.
    const auto table_lock=bounds ? bounds->lock_tables() : std::unique_lock<std::recursive_mutex>();
    bool ordered=false,ordered_singles=false;
    if(bounds) {
        auto prepare=[&](auto build) {
            try {return build();}
            catch(const BudgetError &) {
                if(!bounds->optional_tables())throw;
                return false;
            }
        };
        prepare([&] {bounds->prepare_transfer_bounds(p.k,table_budget);return true;});
        ordered=prepare([&] {return bounds->prepare_ordered_transfers(p.k,table_budget,workers);});
        if(ordered)ordered_singles=prepare([&] {return bounds->prepare_ordered_singles(p.k,p.n,table_budget);});
    }
    const auto bounds_ns=structured::ns(start);
    struct Shard {
        std::mutex mutex;
        std::atomic<bool> ready{false};
        struct Hash { size_t operator()(const Occupation &key) const { return key.hash(); } };
        // As in Basis::Additions, an empty rank vector selects the whole configuration.
        std::unordered_map<Occupation,std::vector<size_t>,Hash> targets;
    };
    std::array<Shard,64> shards;

    std::vector<std::unique_ptr<SpinRanks>> ranks(basis.maximum_open()+1);
    std::vector<std::pair<double,size_t>> sources;
    sources.reserve(p.groups.size());
    for (size_t id=0;id<p.groups.size();++id) {
        const auto &block=basis.blocks()[id];
        double maximum=0.;
        for (size_t i=0;i<block.size();++i) maximum=std::max(maximum,weights[block.offset+i]);
        if (maximum==0.) continue;
        sources.emplace_back(maximum,id);
        for (int m=std::max(p.s,block.open-4);m<=std::min(basis.maximum_open(),block.open+4);m+=2)
            if (!ranks[m]) ranks[m]=std::make_unique<SpinRanks>(m,p.s);
    }
    std::sort(sources.begin(),sources.end(),[](const auto &a,const auto &b) {
        return a.first>b.first || (a.first==b.first && a.second<b.second);
    });

    struct alignas(64) SearchWorker {
        size_t visits=0, screened=0, elements=0, candidates=0, single_suffix=0;
        std::array<size_t,3> rank_visits{};
        Occupation key;
        std::vector<int> occupied_sites;
    };
    std::vector<SearchWorker> counts(workers.count());
    const auto search_start=structured::Clock::now();
    workers.run(sources.size(),[&](size_t source,size_t worker) {
        auto [maximum,id]=sources[source];
        auto &stats=counts[worker];
        const auto &ket=*p.groups[id].cfg;
        const auto &block=basis.blocks()[id];
        std::vector<std::pair<double,Path>> parents;
        Connection terms;
        auto visit=[&](const std::array<int,2> &holes,const std::array<int,2> &particles,int order) {
            ++stats.visits;
            ++stats.rank_visits[order];
            if(order==0 && block.complete())return;
            if (bounds && !(ordered && order==2)) {
                const double bound=order==1
                    ? bounds->single_bound(ket,particles[0],holes[0],p.k,block.key)
                    : bounds->selection_bound(ket,holes,particles,order,p.k);
                if (screened(bound,maximum,eps,p.k)) {++stats.screened;return;}
            }
            auto &key=stats.key;
            key=block.key;
            key.transfer(holes,particles,order);
            const auto &spin=ranks[key.singles()];
            if (!spin || !spin->size()) return;
            const size_t hash=key.hash();
            const size_t other=basis.find(key,hash);
            const auto *internal=other==no_row ? nullptr : &basis.blocks()[other];
            if (internal && internal->complete()) return;

            auto &shard=shards[hash%shards.size()];
            std::vector<size_t> already;
            const size_t missing=spin->size()-(internal ? internal->size() : 0);
            if(shard.ready.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> lock(shard.mutex);
                auto it=shard.targets.find(key);
                if(it!=shard.targets.end()) {
                    if(complete || it->second.size()==missing)return;
                    already=it->second;
                }
            }
            stats.candidates+=missing-already.size();
            if (complete && internal)
                throw std::logic_error("configuration HCI requires a complete source space");

            const auto bra=endpoint(ket,holes,particles,order);
            PairDescriptor pair(bra,ket,0,0,holes,particles,order);
            ranked_connection(pair,h,eri,true,terms);
            if(terms.generators.empty())return;
            if(screened(terms.term_bound,maximum,eps,p.k)) {++stats.screened;return;}
            if(parents.empty()) {
                parents.reserve(block.size());
                for(size_t i=0;i<block.size();++i) {
                    const double weight=weights[block.offset+i];
                    if(weight==0.)continue;
                    parents.emplace_back(weight,Path(basis.spin(block.open).label(ket,block.rank(i)),p.k,p.s,2));
                }
                std::stable_sort(parents.begin(),parents.end(),[](const auto &a,const auto &b){return a.first>b.first;});
            }
            // The prepared bound covers the *sum* of all generator paths.
            // Sort the source ranks once so one suffix rejection covers every
            // weaker parent, before any candidate path is unranked.
            auto last=parents.end();
            while(last!=parents.begin() && screened(terms.term_bound,(last-1)->first,eps,p.k))--last;
            if(last==parents.begin()) {++stats.screened;return;}
            std::vector<size_t> additions;
            for (size_t rank=0;rank<spin->size();++rank) {
                if ((internal && internal->contains(rank)) || std::binary_search(already.begin(),already.end(),rank))
                    continue;
                const Path path(spin->label(bra,rank),p.k,p.s,2);
                for(auto candidate_parent=parents.begin();candidate_parent!=last;++candidate_parent) {
                    const auto &[weight,parent]=*candidate_parent;
                    ++stats.elements;
                    if (!(std::abs(guga_element(path,parent,terms)*weight)>eps)) continue;
                    additions.push_back(rank);
                    break;
                }
                if (complete && !additions.empty()) break;
            }
            if (additions.empty()) return;
            std::lock_guard<std::mutex> lock(shard.mutex);
            auto &target=shard.targets.try_emplace(key).first->second;
            shard.ready.store(true,std::memory_order_release);
            if (complete) return;
            std::vector<size_t> combined;
            std::set_union(target.begin(),target.end(),additions.begin(),additions.end(),
                           std::back_inserter(combined));
            target=std::move(combined);
        };

        if (!ordered) {
            transfers(ket,basis.symmetry(),visit);
            return;
        }
        visit({}, {},0);
        auto &occupied=stats.occupied_sites;
        occupied.clear();
        for(int q=0;q<p.k;++q)if(ket[q])occupied.push_back(q);
        for(auto hole=occupied.begin();hole!=occupied.end();++hole) {
            const int q=*hole;
            if (ordered_singles) {
                auto [item,last]=bounds->ordered_singles(q,p.k);
                for (;item!=last;++item) {
                    if (screened(item->bound,maximum,eps,p.k)) {
                        stats.single_suffix+=last-item;
                        break;
                    }
                    if (ket[item->p]<2) visit({q,0},{item->p,0},1);
                }
            } else {
                same_irrep_orbitals(basis.symmetry(),p.k,q,[&](int a) {
                    if(a!=q && ket[a]<2)visit({q,0},{a,0},1);
                });
            }
            for(auto second=hole;second!=occupied.end();++second) {
                const int s=*second;
                if (ket[s]<(q==s ? 2 : 1)) continue;
                auto [item,last]=bounds->ordered_transfers(q,s,p.k);
                for (;item!=last;++item) {
                    if (screened(item->bound,maximum,eps,p.k)) break;
                    if (ket[item->p]==2 || ket[item->r]>=(item->p==item->r ? 1 : 2)) continue;
                    visit({q,s},{item->p,item->r},2);
                }
            }
        }
    },4);
    const auto search_ns=structured::ns(search_start);
    Basis::Additions result;
    size_t proposed=0;
    for (auto &shard:shards) for (auto &[cfg,selected]:shard.targets) {
        proposed=checked_add(proposed,complete ? ranks[cfg.singles()]->size() : selected.size());
        result.emplace(cfg.decode(p.k),std::move(selected));
    }
    Stats stats{{"ordered_search",ordered},
                {"ordered_singles",ordered_singles},
                {"ordered_double_entries",ordered ? bounds->ordered_double_count() : 0},
                {"ordered_single_entries",ordered_singles ? bounds->ordered_single_count() : 0},
                {"selection_bounds_ns",bounds_ns},{"selection_search_ns",search_ns},
                {"proposed_csfs",proposed},
                {"source_configurations",sources.size()},{"selection_ns",structured::ns(start)}};
    for (const auto &c:counts) {
        stats["candidate_rank_visits"]+=c.candidates;
        stats["transfer_visits"]+=c.visits;
        stats["screened_pairs"]+=c.screened;
        stats["matrix_elements"]+=c.elements;
        stats["zero_transfer_visits"]+=c.rank_visits[0];
        stats["single_transfer_visits"]+=c.rank_visits[1];
        stats["double_transfer_visits"]+=c.rank_visits[2];
        stats["ordered_single_suffix_entries"]+=c.single_suffix;
    }
    return {std::move(result),std::move(stats)};
}

} // namespace scsf
