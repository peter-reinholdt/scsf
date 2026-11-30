/* SCSF; GPL-3.0-or-later. Persistent full-wavefunction numerical context.
 * Included within scsf::structured::pt2 after Scratch. */
#pragma once

class PrefixEngine;
class PrefixContext {
    friend class PrefixEngine;
    const Primary &primary_;
    Workers &workers_;
    std::vector<double> coefficients_,energies_,weights_,root_weights_,tables_,occupation_terms_,occupation_fields_;
    std::vector<std::unique_ptr<SpinRanks>> spin_;
    std::vector<int> sites_;
    std::vector<std::vector<double>> diagonal_factors_;
    std::unique_ptr<OneBank> bank_;
    std::unique_ptr<Context> ctx_;
    size_t active_,depth_,tasks_,budget_,slots_;
    std::vector<std::unique_ptr<Scratch>> scratch_;
    size_t sources_;
public:
    Stats stats;
    static size_t reservation(size_t,size_t,size_t) {return sizeof(PrefixContext);}
    PrefixContext(const Context &ctx,Workers &workers,size_t active,int depth,size_t tasks,size_t slots,
        size_t limbs,size_t tile,size_t cached_paths,size_t block_rows,size_t electrons,size_t diagonal_terms,
        size_t workspace,size_t budget,
        std::vector<double> &&weights,std::vector<double> &&root_weights,std::vector<double> &&tables,
        std::vector<double> &&occupation_terms,std::vector<double> &&occupation_fields,std::vector<std::unique_ptr<SpinRanks>> &&spin,
        std::vector<int> &&sites,std::vector<std::vector<double>> &&diagonal_factors,std::unique_ptr<OneBank> &&bank)
        :primary_(ctx.primary),workers_(workers),coefficients_(ctx.coefficients,ctx.coefficients+primary_.size()*ctx.roots),
         energies_(ctx.energies,ctx.energies+ctx.roots),weights_(std::move(weights)),root_weights_(std::move(root_weights)),
         tables_(std::move(tables)),occupation_terms_(std::move(occupation_terms)),
         occupation_fields_(std::move(occupation_fields)),spin_(std::move(spin)),
         sites_(std::move(sites)),diagonal_factors_(std::move(diagonal_factors)),bank_(std::move(bank)),
         active_(active),depth_(depth),tasks_(tasks),budget_(budget),slots_(slots),
         sources_(0) {
        memory_left(budget,workspace,"ENPT2 prefix session workspace");
        ctx_=std::make_unique<Context>(Context{primary_,ctx.one,ctx.eri,coefficients_.data(),energies_.data(),
            ctx.roots,0.,ctx.tolerance,ctx.diagonal_guard,{nullptr},weights_,root_weights_,tables_,occupation_terms_,
            spin_,sites_,diagonal_factors_,bank_.get(),nullptr,ctx.maximum_block_open,ctx.maximum_factor_input,true,
            occupation_fields_.empty() ? nullptr : &occupation_fields_});
        for(double weight:weights_)sources_+=weight!=0.;
        for(size_t worker=0;worker<active_;++worker)
            scratch_.push_back(std::make_unique<Scratch>(*ctx_,slots,limbs,tile,cached_paths,block_rows,electrons,diagonal_terms));
        stats={{"workspace_bytes",workspace},{"active_workers",active_},{"initial_tasks",tasks_},
            {"rank_tile_rows",tile},{"active_configurations",sources_},
            {"block_factor_bytes",bank_ ? sizeof(OneBank)+bank_->bytes() : 0},
            {"occupation_field_bytes",occupation_fields_.size()*sizeof(double)}};
    }
};
