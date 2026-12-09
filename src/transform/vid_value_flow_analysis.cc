// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_value_flow_analysis.cc
 * \brief Layer-2 value-flow solver (see vid_value_flow_analysis.h).
 *
 * Round-9 region coverage model:
 *  - CopyCoversWholeBuffer checks the actual transfer size (the dst
 *    access_ptr's extent or the copy's trailing size), not just the
 *    buffer total elements (P0-1).
 *  - StoreCoversVidHalf rejects diagonal accesses (ub[i,i]) by
 *    requiring different loop vars for different dims (P0-2).
 *  - Loop cumulative coverage: a tile op writing a sub-region inside
 *    a loop records the per-iteration write; at the loop exit, if
 *    per_iteration_extent * loop_extent >= buffer_total and the loop
 *    provably starts at 0, the buffer is fully covered (P0-5). This
 *    restores the row-by-row tile kernel pattern:
 *      for i: T.tile.add(dst[i,:], src[i,:], b[i,:])
 *    where each iteration writes one row but the loop covers all rows.
 *
 * Round-7 correctness model (preserved):
 *  - State lattice: Uninitialized is the BOTTOM (reads are undefined);
 *    Unknown is the TOP. JoinStates operates over the UNION of keys,
 *    treating a key absent from one side as Uninitialized there (P0-1).
 *  - Uninitialized data never flows into computation: elementwise
 *    soundness and load uniformity reject it (P0-2).
 *  - Unified write-coverage analysis: fills, tile ops, UB->UB copies
 *    and direct BufferStores only establish a fresh state when they
 *    provably cover the whole (per-vid) buffer; partial coverage
 *    degrades to Unknown (P0-3).
 *  - Unrecognized tl.ascend_* writing calls degrade every UB operand
 *    to Unknown — stale state never survives an unknown write (P0-4).
 *  - ALL GM writeback kinds (split, replicated, merge) require
 *    provably Uniform control flow (P0-5).
 *  - Per-site writeback decisions are JOINED across solver visits
 *    (loop iterations): conflicting kinds reject the site; a
 *    provably-zero-extent loop contributes nothing (P0-6).
 *
 * The solver is a structured abstract interpreter over the TIR
 * statement tree:
 *
 *  - SeqStmt: statements propagate the state in order.
 *  - IfThenElse: the condition's cross-VID uniformity is evaluated;
 *    the two arms are solved from a snapshot of the entry state and
 *    their exit states are JOINED per the lattice. A uniform condition
 *    means both vids take the same arm; a divergent or unknown
 *    condition means the vids may take different arms, so any merge
 *    site inside the arms (or reached with a state derived from both)
 *    is rejected.
 *  - ForNode: loop-carried states are iterated to a fixed point (with
 *    a small iteration budget, then widening). The exit state joins
 *    the ENTRY state (the loop may execute zero times) with the
 *    body fixpoint. The min/extent uniformity is evaluated: merges
 *    inside a loop whose execution is not provably identical on both
 *    vids are rejected.
 *  - LetStmt: the binding's uniformity is recorded for condition
 *    evaluation.
 *  - Evaluate/BufferStore: the memory-effecting ops (tile intrinsics,
 *    copies, broadcasts, reduces, fills, direct stores).
 *
 * State lattice (Join):
 *   Uninitialized ⊔ x            = x
 *   Replicated  ⊔ Replicated     = Replicated
 *   Partial(S)  ⊔ Partial(S)     = Partial(S)
 *   Partial(S)  ⊔ Partial(T≠S)   = Unknown
 *   Partitioned ⊔ Partitioned    = Partitioned
 *   anything else                = Unknown
 * Unreachable (a state that no path reaches) is modelled separately
 * from Uninitialized: an arm that does not exist contributes nothing
 * to the join, while an arm that leaves the buffer untouched
 * contributes Uninitialized.
 *
 * Op transfer functions follow the reduction algebra documented in
 * CheckPartialTileOpSafety-equivalent rules of the retired phase-2:
 * Partial(Sum) propagates through add/sub (all operands partial of the
 * same reduction), mul/div with a replicated operand, exact casts,
 * copies and broadcasts; everything unprovable degrades to Unknown and
 * the affected GM write site is rejected.
 */

#include "vid_value_flow_analysis.h"

#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>

#include <algorithm>
#include <deque>
#include <set>
#include <sstream>

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "./common/collector.h"

namespace tvm {
namespace tl {

namespace {

using namespace tir;

bool IsUbBuffer(const Buffer &buffer) {
  if (buffer->data->type_annotation.defined()) {
    if (const auto *ptr_type =
            buffer->data->type_annotation.as<PointerTypeNode>()) {
      return ptr_type->storage_scope == "shared.ub";
    }
  }
  return false;
}

VidReductionKind ParseReduceKind(const std::string &tmpl) {
  if (tmpl.rfind("reduce_max", 0) == 0) {
    return VidReductionKind::kMax;
  }
  if (tmpl.rfind("reduce_min", 0) == 0) {
    return VidReductionKind::kMin;
  }
  return VidReductionKind::kSum; // "reduce_sum" / legacy "Reduce"
}

bool IsTileOpName(const std::string &name) {
  static const std::set<std::string> tile_ops = {
      "tl.ascend_add",    "tl.ascend_adds",      "tl.ascend_mul",
      "tl.ascend_muls",   "tl.ascend_sub",       "tl.ascend_subs",
      "tl.ascend_div",    "tl.ascend_divs",      "tl.ascend_max",
      "tl.ascend_maxs",   "tl.ascend_min",       "tl.ascend_mins",
      "tl.ascend_exp",    "tl.ascend_ln",        "tl.ascend_abs",
      "tl.ascend_reciprocal", "tl.ascend_sqrt",  "tl.ascend_rsqrt",
      "tl.ascend_relu",   "tl.ascend_bitwise_not",
      "tl.ascend_leaky_relu", "tl.ascend_axpy",
      "tl.ascend_bitwise_lshifts", "tl.ascend_bitwise_rshift",
      "tl.ascend_compare", "tl.ascend_compare_scalar",
      "tl.ascend_sin",    "tl.ascend_cos",       "tl.ascend_fill",
      "tl.ascend_cast",   "tl.ascend_mul_add_dst",
      "tl.ascend_silu",
      "tl.ascend_bitwise_and", "tl.ascend_bitwise_or",
      "tl.ascend_select",
  };
  return tile_ops.count(name) > 0;
}

// Every tl.ascend_* op that can WRITE to a UB buffer through its first
// access_ptr argument. Unknown tl.ascend_* calls that are NOT in this
// list and not otherwise handled are treated as potential writes.
bool IsPotentialUbWriteCall(const std::string &name) {
  // Handled with dedicated transfer functions:
  static const std::set<std::string> handled = {
      "tl.ascend_copy", "tl.ascend_reduce", "tl.ascend_broadcast"};
  if (handled.count(name) > 0 || IsTileOpName(name)) {
    return true; // recognized (handled or tile-op)
  }
  // Anything else under the tl.ascend_ namespace that is NOT purely
  // infrastructure (flags, atomics are post-lowering) is a potential
  // write.
  return name.rfind("tl.ascend_", 0) == 0 &&
         name.find("cross_flag") == std::string::npos &&
         name != "tl.ascend_atomic_add";
}

// ---------------------------------------------------------------------------
// Control-flow facts: conditions, loop bounds, let bindings, launch
// threads, PrimFunc scalar params.
// ---------------------------------------------------------------------------

struct ControlFlowFacts {
  std::map<const void *, PrimExpr> if_conditions;
  std::map<const void *, PrimExpr> loop_extents;
  std::map<const void *, PrimExpr> loop_mins;
  std::map<const void *, PrimExpr> let_bindings;
  std::map<const void *, std::string> thread_tag_vars;
  std::unordered_set<const void *> param_vars;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> ub_buffers;

  // IfThenElse arms that are provably dead (constant conditions) are
  // not recorded; provably-zero-extent loops are dropped entirely.
};

class FactsCollector : public StmtExprVisitor {
public:
  explicit FactsCollector(ControlFlowFacts *facts) : facts_(facts) {}

private:
  void VisitStmt_(const BlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      if (IsUbBuffer(buffer)) {
        facts_->ub_buffers.insert(buffer);
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    if (const IntImmNode *extent = op->extent.as<IntImmNode>()) {
      if (extent->value == 0) {
        return; // provably-dead loop
      }
    }
    loop_stack_.push_back(op->loop_var.get());
    facts_->loop_extents[op->loop_var.get()] = op->extent;
    facts_->loop_mins[op->loop_var.get()] = op->min;
    StmtExprVisitor::VisitStmt_(op);
    loop_stack_.pop_back();
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    PrimExpr cond = arith::Analyzer().Simplify(op->condition);
    if (const IntImmNode *c = cond.as<IntImmNode>()) {
      if (c->value != 0) {
        this->VisitStmt(op->then_case);
        return;
      }
      if (op->else_case.defined()) {
        this->VisitStmt(op->else_case.value());
      }
      return;
    }
    facts_->if_conditions[static_cast<const void *>(op)] = op->condition;
    this->VisitStmt(op->then_case);
    if (op->else_case.defined()) {
      this->VisitStmt(op->else_case.value());
    }
  }

  void VisitStmt_(const LetStmtNode *op) final {
    facts_->let_bindings[op->var.get()] = op->value;
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    if (op->attr_key == tvm::tir::attr::thread_extent) {
      if (const IterVarNode *iv = op->node.as<IterVarNode>()) {
        facts_->thread_tag_vars[iv->var.get()] = iv->thread_tag;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  ControlFlowFacts *facts_;
  std::vector<const void *> loop_stack_;
};

// ---------------------------------------------------------------------------
// The solver.
// ---------------------------------------------------------------------------

class ValueFlowSolver {
public:
  ValueFlowSolver(const ControlFlowFacts &facts,
                  const VidStorageLayoutPlan &layout, int threads_cnt)
      : facts_(facts), layout_(layout), threads_cnt_(threads_cnt) {
    (void)threads_cnt_; // rejections are enforced by the layer-3 pass
  }

  VidValueFlowResult Solve(const PrimFunc &f) {
    SolveStmt(f->body);
    VidValueFlowResult out;
    out.writebacks = writebacks_;
    out.needs_merge_flag = needs_merge_flag_;
    out.rejections = rejections_;
    out.final_states = state_;
    return out;
  }

private:
  // -------------------------------------------------------------------
  // State helpers.
  // -------------------------------------------------------------------

  static VidValueState Make(VidValueKind kind,
                            VidReductionKind red = VidReductionKind::kSum) {
    VidValueState s;
    s.kind = kind;
    s.reduction_kind = red;
    return s;
  }

  VidValueState GetState(const std::string &name) const {
    auto it = state_.find(name);
    return it == state_.end() ? Make(VidValueKind::kUninitialized)
                              : it->second;
  }

  void SetState(const std::string &name, const VidValueState &s) {
    state_[name] = s;
  }

  // Lattice join used at control-flow merges. A buffer that is
  // Uninitialized on ONE path and written on the other is only
  // partially initialized across paths: reading or merging it is
  // unsafe, so the join degrades to Unknown (Unreachable arms never
  // reach the join: constant conditions are folded before solving).
  static VidValueState Join(const VidValueState &a, const VidValueState &b) {
    if (a.kind == VidValueKind::kUninitialized &&
        b.kind == VidValueKind::kUninitialized) {
      return a;
    }
    if (a.kind == VidValueKind::kUninitialized ||
        b.kind == VidValueKind::kUninitialized) {
      return Make(VidValueKind::kUnknown);
    }
    if (a.kind == VidValueKind::kUnknown || b.kind == VidValueKind::kUnknown) {
      return Make(VidValueKind::kUnknown);
    }
    if (a.kind == b.kind) {
      if (a.kind == VidValueKind::kPartial) {
        if (a.reduction_kind == b.reduction_kind) {
          return a;
        }
        return Make(VidValueKind::kUnknown);
      }
      return a; // Replicated ⊔ Replicated, Partitioned ⊔ Partitioned
    }
    // Replicated ⊔ Partial, Replicated ⊔ Partitioned,
    // Partitioned ⊔ Partial: the data relationship cannot be proven.
    return Make(VidValueKind::kUnknown);
  }

  // Join two state tables over the UNION of their keys. A key that is
  // absent from one table means the buffer was never written on that
  // path (Uninitialized there): the join must NOT silently adopt the
  // other side's value. Unreachable paths (constant conditions folded
  // by the collector) never reach the join, so absence here always
  // means a real Uninitialized path.
  static std::map<std::string, VidValueState>
  JoinStates(const std::map<std::string, VidValueState> &a,
             const std::map<std::string, VidValueState> &b) {
    std::map<std::string, VidValueState> out;
    std::set<std::string> keys;
    for (const auto &kv : a) {
      keys.insert(kv.first);
    }
    for (const auto &kv : b) {
      keys.insert(kv.first);
    }
    for (const auto &k : keys) {
      auto ia = a.find(k);
      auto ib = b.find(k);
      VidValueState sa = ia == a.end()
                             ? Make(VidValueKind::kUninitialized)
                             : ia->second;
      VidValueState sb = ib == b.end()
                             ? Make(VidValueKind::kUninitialized)
                             : ib->second;
      out[k] = Join(sa, sb);
    }
    return out;
  }

  // -------------------------------------------------------------------
  // Uniformity.
  // -------------------------------------------------------------------

  VidUniformity UniformityOf(const PrimExpr &expr) {
    // Trivial constants.
    if (expr.as<IntImmNode>() || expr.as<FloatImmNode>() ||
        expr.as<StringImmNode>()) {
      return VidUniformity::kUniform;
    }
    bool any_divergent = false;
    bool any_unknown = false;
    PostOrderVisit(expr, [this, &any_divergent,
                          &any_unknown](const ObjectRef &obj) {
      if (const BufferLoadNode *load = obj.as<BufferLoadNode>()) {
        VidUniformity u = LoadUniformity(load);
        if (u == VidUniformity::kDivergent) {
          any_divergent = true;
        } else if (u == VidUniformity::kUnknown) {
          any_unknown = true;
        }
      } else if (const VarNode *var = obj.as<VarNode>()) {
        VidUniformity u = VarUniformity(var);
        if (u == VidUniformity::kDivergent) {
          any_divergent = true;
        } else if (u == VidUniformity::kUnknown) {
          any_unknown = true;
        }
      }
    });
    if (any_divergent) {
      return VidUniformity::kDivergent;
    }
    if (any_unknown) {
      return VidUniformity::kUnknown;
    }
    return VidUniformity::kUniform;
  }

  VidUniformity LoadUniformity(const BufferLoadNode *load) {
    if (facts_.ub_buffers.count(load->buffer) == 0) {
      return VidUniformity::kUniform; // GM: same address, same value.
    }
    switch (GetState(load->buffer->name).kind) {
    case VidValueKind::kUninitialized:
      // Uninitialized memory has undefined contents: no uniformity
      // claim can be made, and the physical layout proves nothing
      // about the DATA.
      return VidUniformity::kUnknown;
    case VidValueKind::kReplicated:
      break; // both vids hold identical data
    case VidValueKind::kPartial:
      return VidUniformity::kDivergent; // per-vid contributions differ
    case VidValueKind::kUnknown:
      return VidUniformity::kUnknown;
    case VidValueKind::kPartitioned:
      // Row-split slice: vid v reads its own half. A load of the full
      // logical range reads different elements per vid.
      return VidUniformity::kDivergent;
    }
    // Replicated: the layout determines whether both vids can even
    // address the same data.
    VidStorageLayout layout = layout_.Get(load->buffer->name);
    if (layout == VidStorageLayout::kFullLocal ||
        layout == VidStorageLayout::kFullWidth ||
        layout == VidStorageLayout::kIndexDriven) {
      return VidUniformity::kUniform;
    }
    return VidUniformity::kUnknown;
  }

  VidUniformity VarUniformity(const VarNode *var) {
    const void *key = var;
    auto let_it = facts_.let_bindings.find(key);
    if (let_it != facts_.let_bindings.end()) {
      return UniformityOf(let_it->second);
    }
    if (facts_.loop_mins.count(key) > 0) {
      VidUniformity min_u = UniformityOf(facts_.loop_mins.at(key));
      VidUniformity ext_u = UniformityOf(facts_.loop_extents.at(key));
      if (min_u == VidUniformity::kDivergent ||
          ext_u == VidUniformity::kDivergent) {
        return VidUniformity::kDivergent;
      }
      if (min_u == VidUniformity::kUnknown ||
          ext_u == VidUniformity::kUnknown) {
        return VidUniformity::kUnknown;
      }
      return VidUniformity::kUniform;
    }
    auto tag_it = facts_.thread_tag_vars.find(key);
    if (tag_it != facts_.thread_tag_vars.end()) {
      return tag_it->second == "threadIdx.x" ? VidUniformity::kDivergent
                                             : VidUniformity::kUniform;
    }
    if (facts_.param_vars.count(key) > 0) {
      return VidUniformity::kUniform;
    }
    return VidUniformity::kUnknown; // unknown origin
  }

  // -------------------------------------------------------------------
  // Structured statement walk.
  // -------------------------------------------------------------------

  struct Ctx {
    // Uniformity of the control flow reaching the current point:
    // kUniform means both vids provably execute this point the same
    // number of times; kDivergent/kUnknown forbid merge sites.
    VidUniformity flow = VidUniformity::kUniform;
  };

  void SolveStmt(const Stmt &stmt) { SolveStmt(stmt, Ctx{}); }

  void SolveStmt(const Stmt &stmt, const Ctx &ctx) {
    if (const SeqStmtNode *seq = stmt.as<SeqStmtNode>()) {
      for (const Stmt &child : seq->seq) {
        SolveStmt(child, ctx);
      }
      return;
    }
    if (const IfThenElseNode *ite = stmt.as<IfThenElseNode>()) {
      SolveIf(ite, ctx);
      return;
    }
    if (const ForNode *loop = stmt.as<ForNode>()) {
      SolveLoop(loop, ctx);
      return;
    }
    if (const LetStmtNode *let = stmt.as<LetStmtNode>()) {
      // The binding is already recorded by the facts collector.
      SolveStmt(let->body, ctx);
      return;
    }
    if (const BlockRealizeNode *realize = stmt.as<BlockRealizeNode>()) {
      // Script-block realization wrapper (the root of T.block
      // bodies): transparent for the data flow.
      SolveStmt(realize->block->body, ctx);
      return;
    }
    if (const BlockNode *block = stmt.as<BlockNode>()) {
      SolveStmt(block->body, ctx);
      return;
    }
    if (const AttrStmtNode *attr = stmt.as<AttrStmtNode>()) {
      SolveStmt(attr->body, ctx);
      return;
    }
    if (const AllocateNode *alloc = stmt.as<AllocateNode>()) {
      // Buffer allocation: transparent for the data flow; the body
      // (and any condition) carries the ops.
      SolveStmt(alloc->body, ctx);
      return;
    }
    if (const DeclBufferNode *decl = stmt.as<DeclBufferNode>()) {
      // Script block buffer declaration wrapper: transparent.
      SolveStmt(decl->body, ctx);
      return;
    }
    if (const AssertStmtNode *assert_stmt = stmt.as<AssertStmtNode>()) {
      SolveStmt(assert_stmt->body, ctx);
      return;
    }
    if (const BufferStoreNode *store = stmt.as<BufferStoreNode>()) {
      SolveBufferStore(store, ctx);
      return;
    }
    if (const EvaluateNode *eval = stmt.as<EvaluateNode>()) {
      if (const CallNode *call = eval->value.as<CallNode>()) {
        SolveCall(call, ctx);
      }
      return;
    }
    // Other statements have no memory effect on UB data states.
  }

  void SolveIf(const IfThenElseNode *op, const Ctx &ctx) {
    VidUniformity cond_u = UniformityOf(op->condition);
    Ctx arm_ctx = ctx;
    if (cond_u != VidUniformity::kUniform) {
      arm_ctx.flow = cond_u;
    }
    std::map<std::string, VidValueState> entry = state_;
    SolveStmt(op->then_case, arm_ctx);
    std::map<std::string, VidValueState> then_exit = state_;
    state_ = entry;
    if (op->else_case.defined()) {
      SolveStmt(op->else_case.value(), arm_ctx);
    }
    // A missing else arm leaves the entry state (the buffer is simply
    // untouched on that path).
    std::map<std::string, VidValueState> joined =
        JoinStates(then_exit, state_);
    if (cond_u == VidUniformity::kUniform) {
      // Both vids take the same arm: the joined state's per-vid
      // relationship is the per-arm relationship.
      state_ = joined;
      return;
    }
    // Divergent or unknown condition: the two vids may take DIFFERENT
    // arms, so per-arm states describe per-VID-different data. Only
    // Partitioned (per-vid slices by design: each vid's own slice is
    // written by the arm it takes) and Uninitialized survive; partial
    // and replicated states from different arms describe different
    // values on the two vids.
    for (auto &kv : joined) {
      if (kv.second.kind != VidValueKind::kPartitioned &&
          kv.second.kind != VidValueKind::kUninitialized) {
        kv.second = Make(VidValueKind::kUnknown);
      }
    }
    state_ = joined;
  }

  void SolveLoop(const ForNode *op, const Ctx &ctx) {
    // A provably-zero-extent loop never executes: skip its body
    // entirely (matching the collector's behavior) so it contributes
    // no state transitions and no writeback decisions.
    if (const IntImmNode *imm = op->extent.as<IntImmNode>()) {
      if (imm->value == 0) {
        return;
      }
    }
    const void *loop_var = op->loop_var.get();
    VidUniformity min_u = UniformityOf(facts_.loop_mins.at(loop_var));
    VidUniformity ext_u = UniformityOf(facts_.loop_extents.at(loop_var));
    VidUniformity loop_flow = VidUniformity::kUniform;
    if (min_u != VidUniformity::kUniform || ext_u != VidUniformity::kUniform) {
      loop_flow = (min_u == VidUniformity::kDivergent ||
                   ext_u == VidUniformity::kDivergent)
                      ? VidUniformity::kDivergent
                      : VidUniformity::kUnknown;
    }
    // A zero-trip possibility: the exit must be valid with the entry
    // state (handled by the final join). A symbolic extent that cannot
    // be proven positive ALSO cannot be proven zero — both join in.
    Ctx body_ctx = ctx;
    if (loop_flow != VidUniformity::kUniform) {
      body_ctx.flow = loop_flow;
    }
    std::map<std::string, VidValueState> entry = state_;
    std::map<std::string, VidValueState> current = entry;
    // Fixed-point iteration with a budget; on instability, widen by
    // joining into `current`, which converges to Unknown for any
    // unstable buffer.
    constexpr int kMaxIterations = 8;
    LoopScope scope{op->loop_var, op->min, op->extent};
    for (int i = 0; i < kMaxIterations; ++i) {
      state_ = current;
      loop_scopes_.push_back(scope);
      SolveStmt(op->body, body_ctx);
      loop_scopes_.pop_back();
      std::map<std::string, VidValueState> next =
          JoinStates(current, state_);
      if (next == current) {
        break;
      }
      current = next;
      if (i == kMaxIterations - 1) {
        // Widening: anything still unstable becomes Unknown.
        for (auto &kv : current) {
          if (kv.second.kind != VidValueKind::kUninitialized) {
            kv.second = Join(kv.second, Make(VidValueKind::kUnknown));
          }
        }
      }
    }
    // Exit: a provably-positive extent cannot skip the body, so the
    // exit state is the state AFTER the final iteration — the body run
    // once more from the loop-head fixpoint (NOT the fixpoint itself:
    // the loop-head join over-approximates the states the body READS
    // across iterations, but the final iteration's WRITES determine the
    // exit). An unprovable extent (symbolic or data-dependent) may
    // execute zero times: the exit must then also be valid with the
    // entry state, which degrades mixed states to Unknown.
    if (LoopGuaranteedAtLeastOnce(op->extent)) {
      state_ = current;
      loop_scopes_.push_back(scope);
      loop_body_writes_.clear();
      SolveStmt(op->body, body_ctx);
      loop_scopes_.pop_back();
      ApplyLoopCumulativeCoverage(op);
    } else {
      state_ = JoinStates(entry, current);
      loop_body_writes_.clear();
    }
  }

  bool LoopGuaranteedAtLeastOnce(const PrimExpr &extent) {
    if (const IntImmNode *imm = extent.as<IntImmNode>()) {
      return imm->value >= 1;
    }
    return analyzer_.CanProve(extent >= 1);
  }

  // -------------------------------------------------------------------
  // Memory-effecting ops.
  // -------------------------------------------------------------------

  // Track the enclosing loop variable and its extent for the
  // loop-coverage rule of direct stores.
  struct LoopScope {
    Var loop_var;
    PrimExpr min;
    PrimExpr extent;
  };
  std::vector<LoopScope> loop_scopes_;

  void SolveBufferStore(const BufferStoreNode *store, const Ctx &ctx) {
    const Buffer &buffer = store->buffer;
    if (facts_.ub_buffers.count(buffer) == 0) {
      return;
    }
    // A direct store can only establish a state when it provably
    // covers the whole (per-vid) region:
    //  - Row-split + the store's first index is an enclosing loop var
    //    whose loop min=0 and extent >= the buffer's first dim: after
    //    the Substitute's loop halving, each vid writes its whole own
    //    half.
    //  - Full-width + static all-zero indices covering the shape.
    // Anything else (partial regions, dynamic indices) degrades to
    // Unknown: the uncovered region keeps its prior semantics.
    if (ValueReadsUnsoundData(store->value)) {
      SetState(buffer->name, Make(VidValueKind::kUnknown));
      return;
    }
    if (layout_.Get(buffer->name) == VidStorageLayout::kRowSplit) {
      if (StoreCoversVidHalf(store, buffer)) {
        SetState(buffer->name, Make(VidValueKind::kPartitioned));
      } else {
        SetState(buffer->name, Make(VidValueKind::kUnknown));
      }
      return;
    }
    VidUniformity value_u = UniformityOf(store->value);
    if (CoversWholeBuffer(store->indices, buffer) &&
        value_u == VidUniformity::kUniform) {
      SetState(buffer->name, Make(VidValueKind::kReplicated));
    } else {
      SetState(buffer->name, Make(VidValueKind::kUnknown));
    }
    (void)ctx;
  }

  // A direct store into a row-split buffer covers the vid's own half
  // when the first-dim index is an enclosing loop variable whose loop
  // starts at 0 and whose extent covers the buffer's first dimension
  // (the Substitute halves such loops; each vid then writes exactly
  // its own half).
  // P0-3: multi-dimensional coverage. EVERY dimension must be covered
  // by a loop variable with a provably covering loop, or be size 1.
  bool StoreCoversVidHalf(const BufferStoreNode *store,
                          const Buffer &buffer) {
    if (store->indices.empty() || buffer->shape.empty()) {
      return false;
    }
    if (store->indices.size() != buffer->shape.size()) {
      return false;
    }
    // Track which loop var covers each dim: different dims with size > 1
    // must use DIFFERENT loop vars (ub[i,i] writes only the diagonal).
    std::set<const void*> used_vars;
    for (size_t d = 0; d < store->indices.size(); ++d) {
      const IntImmNode *dim_imm = buffer->shape[d].as<IntImmNode>();
      if (dim_imm == nullptr) {
        return false;
      }
      if (dim_imm->value == 1) {
        continue;
      }
      const VarNode *idx_var = store->indices[d].as<VarNode>();
      if (idx_var == nullptr) {
        return false;
      }
      if (used_vars.count(idx_var) > 0) {
        return false; // same var covers multiple dims: diagonal access
      }
      used_vars.insert(idx_var);
      bool covered = false;
      for (const LoopScope &scope : loop_scopes_) {
        if (scope.loop_var.get() == idx_var) {
          if (const IntImmNode *min_imm = scope.min.as<IntImmNode>()) {
            if (min_imm->value != 0) {
              continue;
            }
          } else if (!analyzer_.CanProve(scope.min == 0)) {
            continue;
          }
          if (const IntImmNode *ext = scope.extent.as<IntImmNode>()) {
            if (ext->value >= dim_imm->value) {
              covered = true;
              break;
            }
          } else if (analyzer_.CanProve(scope.extent >= buffer->shape[d])) {
            covered = true;
            break;
          }
        }
      }
      if (!covered) {
        return false;
      }
    }
    return true;
  }

  // True when the expression reads a buffer whose per-vid values are
  // partial contributions or unprovable: per-vid slices of such data
  // must not be written back through a split store.
  bool ValueReadsUnsoundData(const PrimExpr &value) {
    bool unsound = false;
    PostOrderVisit(value, [this, &unsound](const ObjectRef &obj) {
      if (unsound) {
        return;
      }
      if (const BufferLoadNode *load = obj.as<BufferLoadNode>()) {
        if (facts_.ub_buffers.count(load->buffer) > 0) {
          VidValueKind k = GetState(load->buffer->name).kind;
          if (k == VidValueKind::kPartial || k == VidValueKind::kUnknown ||
              k == VidValueKind::kUninitialized) {
            unsound = true;
          }
        }
      }
    });
    return unsound;
  }

  bool CoversWholeBuffer(const Array<PrimExpr> &indices,
                         const Buffer &buffer) {
    // Conservative: only the trivial full-store pattern (all indices
    // are the canonical variables / zero constants covering the shape)
    // is recognized; partial regions become Unknown.
    if (indices.size() != buffer->shape.size()) {
      return false;
    }
    for (size_t i = 0; i < indices.size(); ++i) {
      if (const IntImmNode *imm = indices[i].as<IntImmNode>()) {
        if (imm->value == 0) {
          continue;
        }
        return false;
      }
      return false; // symbolic index: coverage unprovable
    }
    return true;
  }

  void SolveCall(const CallNode *call, const Ctx &ctx) {
    const OpNode *call_op = call->op.as<OpNode>();
    if (call_op == nullptr) {
      return;
    }
    const std::string &name = call_op->name;
    if (name == "tl.ascend_copy") {
      SolveCopy(call, ctx);
    } else if (name == "tl.ascend_reduce") {
      SolveReduce(call, ctx);
    } else if (name == "tl.ascend_broadcast") {
      SolveBroadcast(call, ctx);
    } else if (name == "tl.ascend_fill") {
      SolveFill(call, ctx);
    } else if (IsTileOpName(name)) {
      SolveTileOp(call, ctx, name);
    } else if (IsPotentialUbWriteCall(name)) {
      // P0-4: a tl.ascend_* call that can write UB data but has no
      // dedicated transfer function. Degrade every UB access_ptr
      // argument to Unknown: stale state must never survive an
      // unrecognized write.
      for (const PrimExpr &arg : call->args) {
        std::string ub_name = UbNameFromAccessPtr(arg);
        if (!ub_name.empty()) {
          SetState(ub_name, Make(VidValueKind::kUnknown));
        }
      }
    }
    // Calls that are not tl.ascend_* and not recognized: TIR builtins
    // (access_ptr, etc.) have no side effects on UB data states. Any
    // user-defined intrinsic writing UB would go through a tile op.
  }

  std::string UbNameFromAccessPtr(const PrimExpr &arg) const {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr()) &&
          call->args.size() >= 2) {
        if (const VarNode *var = call->args[1].as<VarNode>()) {
          for (const Buffer &b : facts_.ub_buffers) {
            if (b->data.get() == var) {
              return b->name;
            }
          }
        }
      }
    }
    return "";
  }

  BufferLoad ExtractLoadFromRegion(const PrimExpr &region_arg) const {
    if (const CallNode *region = region_arg.as<CallNode>()) {
      if (region->args.size() >= 1) {
        if (const BufferLoadNode *load =
                region->args[0].as<BufferLoadNode>()) {
          return GetRef<BufferLoad>(load);
        }
      }
    }
    return BufferLoad();
  }

  std::string UbNameFromRegionArg(const PrimExpr &region_arg) const {
    BufferLoad load = ExtractLoadFromRegion(region_arg);
    if (load.defined() && facts_.ub_buffers.count(load->buffer) > 0) {
      return load->buffer->name;
    }
    return "";
  }

  // -------------------------------------------------------------------
  // Unified write-coverage analysis (P0-3). A write op can only
  // perform a STRONG UPDATE (establishing a fresh state) when it
  // provably covers the WHOLE buffer. Partial coverage degrades to
  // Unknown: the un-covered region keeps its prior (possibly
  // Uninitialized or Partial) semantics, and a single per-buffer state
  // cannot express that mix.
  // -------------------------------------------------------------------

  int64_t BufferElementCount(const std::string &name) const {
    for (const Buffer &b : facts_.ub_buffers) {
      if (b->name == name) {
        int64_t total = 1;
        for (const PrimExpr &dim : b->shape) {
          if (const IntImmNode *imm = dim.as<IntImmNode>()) {
            total *= imm->value;
          } else {
            return -1; // symbolic shape: coverage unprovable
          }
        }
        return total;
      }
    }
    return -1;
  }

  // Check whether the access_ptr's offset is zero and its extent
  // covers the buffer's full element count.
  // tvm_access_ptr signature: (dtype, data, offset, extent, mask).
  // args[2] = offset, args[3] = extent.
  bool AccessPtrCoversWholeBuffer(const PrimExpr &arg,
                                   const std::string &buffer_name) {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr()) &&
          call->args.size() >= 5) {
        // Offset must be zero (or provably zero).
        PrimExpr offset = call->args[2];
        if (const IntImmNode *off = offset.as<IntImmNode>()) {
          if (off->value != 0) {
            return false;
          }
        } else if (!analyzer_.CanProve(offset == 0)) {
          return false;
        }
        // The extent must cover the whole buffer.
        int64_t total = BufferElementCount(buffer_name);
        if (total < 0) {
          return false; // symbolic shape
        }
        int64_t extent_val = -1;
        if (const IntImmNode *ext = call->args[3].as<IntImmNode>()) {
          extent_val = ext->value;
        }
        if (extent_val < 0) {
          return false;
        }
        return extent_val >= total;
      }
    }
    return false;
  }

  // For tile ops / fill: the trailing size arg.
  bool TrailingSizeCoversWholeBuffer(const CallNode *call,
                                      size_t dst_arg_idx) {
    std::string name = UbNameFromAccessPtr(call->args[dst_arg_idx]);
    if (name.empty()) {
      return false;
    }
    int64_t total = BufferElementCount(name);
    if (total < 0) {
      return false;
    }
    if (call->args.empty()) {
      return false;
    }
    const PrimExpr &size = call->args[call->args.size() - 1];
    if (const IntImmNode *sz = size.as<IntImmNode>()) {
      return sz->value >= total;
    }
    return analyzer_.CanProve(size >= IntImm(DataType::Int(64), total));
  }

  // Fill args: [template, dst_ptr, value, size].
  void SolveFill(const CallNode *call, const Ctx &ctx) {
    std::string dst = UbNameFromAccessPtr(call->args[1]);
    if (dst.empty()) {
      return;
    }
    VidUniformity value_u = UniformityOf(call->args[2]);
    // Only a provably whole-buffer fill can strongly establish a new
    // state; a partial fill (BufferRegion) leaves the uncovered region
    // at its prior semantics, which a single per-buffer state cannot
    // express -> Unknown.
    bool full = TrailingSizeCoversWholeBuffer(call, 1) &&
                AccessPtrCoversWholeBuffer(call->args[1], dst);
    if (full && value_u == VidUniformity::kUniform) {
      if (layout_.Get(dst) == VidStorageLayout::kRowSplit) {
        SetState(dst, Make(VidValueKind::kPartitioned));
      } else {
        SetState(dst, Make(VidValueKind::kReplicated));
      }
    } else if (!full && value_u == VidUniformity::kUniform) {
      // Partial fill: the covered region becomes valid but the rest
      // keeps its prior state; conservatively Unknown.
      SetState(dst, Make(VidValueKind::kUnknown));
    } else {
      SetState(dst, Make(VidValueKind::kUnknown));
    }
    (void)ctx;
  }

  // Copy args: [src_region, dst_region, size...].
  void SolveCopy(const CallNode *call, const Ctx &ctx) {
    const CallNode *src_region = call->args[0].as<CallNode>();
    const CallNode *dst_region = call->args[1].as<CallNode>();
    if (src_region == nullptr || dst_region == nullptr) {
      return;
    }
    BufferLoad src_load = ExtractLoadFromRegion(GetRef<Call>(src_region));
    BufferLoad dst_load = ExtractLoadFromRegion(GetRef<Call>(dst_region));
    if (!src_load.defined() || !dst_load.defined()) {
      return;
    }
    bool src_is_ub = facts_.ub_buffers.count(src_load->buffer) > 0;
    bool dst_is_ub = facts_.ub_buffers.count(dst_load->buffer) > 0;

    if (src_is_ub && dst_is_ub) {
      // P0-1: strong update only when the copy provably covers the
      // whole destination buffer.
      if (CopyCoversWholeBuffer(call, src_load, dst_load)) {
        SetState(dst_load->buffer->name, GetState(src_load->buffer->name));
      } else {
        SetState(dst_load->buffer->name, Make(VidValueKind::kUnknown));
      }
      return;
    }
    if (dst_is_ub && !src_is_ub) {
      // P0-2: GM -> UB load. Only a provably full copy can establish
      // the layout-based state; a partial load leaves the rest
      // Uninitialized.
      if (!CopyCoversWholeBuffer(call, src_load, dst_load)) {
        SetState(dst_load->buffer->name, Make(VidValueKind::kUnknown));
        return;
      }
      VidStorageLayout layout = layout_.Get(dst_load->buffer->name);
      if (layout == VidStorageLayout::kRowSplit) {
        SetState(dst_load->buffer->name, Make(VidValueKind::kPartitioned));
      } else {
        SetState(dst_load->buffer->name, Make(VidValueKind::kReplicated));
      }
      return;
    }
    if (src_is_ub && !dst_is_ub) {
      // UB -> GM write: the writeback decision site.
      DecideWriteback(call, src_load->buffer->name, ctx);
      return;
    }
    // GM -> GM: not a UB state transition.
  }

  // P0-1: the copy must provably transfer enough elements to cover
  // the WHOLE destination buffer. Checks BOTH the region access (the
  // dst must start at 0) and the actual transfer size (the source
  // must be at least as large as the destination). A sub-region copy
  // (same buffer sizes but only partial transfer) is caught by
  // checking the copy's access_ptr extent or trailing size.
  bool CopyCoversWholeBuffer(const CallNode *call,
                             const BufferLoad &src_load,
                             const BufferLoad &dst_load) {
    for (const PrimExpr &idx : dst_load->indices) {
      if (const IntImmNode *imm = idx.as<IntImmNode>()) {
        if (imm->value != 0) {
          return false;
        }
      } else {
        return false;
      }
    }
    int64_t dst_total = BufferElementCount(dst_load->buffer->name);
    if (dst_total < 0) {
      return false;
    }
    // Check the actual copy transfer size: the access_ptr's extent
    // (args[3]) or the copy's trailing size arg. If either is
    // available and smaller than the dst total, the copy is partial.
    int64_t transfer_size = -1;
    // Try the dst region's access_ptr extent.
    if (call->args.size() > 1) {
      if (const CallNode *dst_call = call->args[1].as<CallNode>()) {
        if (dst_call->op.same_as(builtin::tvm_access_ptr()) &&
            dst_call->args.size() >= 4) {
          if (const IntImmNode *ext = dst_call->args[3].as<IntImmNode>()) {
            transfer_size = ext->value;
          }
        }
      }
    }
    // Fall back to the copy's trailing size arg.
    if (transfer_size < 0 && call->args.size() > 2) {
      if (const IntImmNode *sz =
              call->args[call->args.size() - 1].as<IntImmNode>()) {
        transfer_size = sz->value;
      }
    }
    if (transfer_size >= 0 && transfer_size < dst_total) {
      return false; // the transfer provably does not cover the dst
    }
    int64_t src_total = -1;
    if (facts_.ub_buffers.count(src_load->buffer) > 0) {
      src_total = BufferElementCount(src_load->buffer->name);
    } else {
      src_total = 1;
      for (const PrimExpr &dim : src_load->buffer->shape) {
        if (const IntImmNode *imm = dim.as<IntImmNode>()) {
          src_total *= imm->value;
        } else {
          src_total = -1;
          break;
        }
      }
    }
    return src_total >= 0 && src_total >= dst_total;
  }

  void DecideWriteback(const CallNode *call, const std::string &src,
                       const Ctx &ctx) {
    VidWritebackInfo info;
    VidValueState st = GetState(src);

    // P0-5: EVERY writeback kind requires provably Uniform control
    // flow. A split store under divergent flow leaves the other vid's
    // half unwritten; a replicated store under divergent flow races
    // with whatever the other vid writes from its arm; a merge under
    // divergent flow breaks the store/barrier/atomic_add pairing.
    if (ctx.flow != VidUniformity::kUniform) {
      info.kind = VidWritebackKind::kReject;
      std::ostringstream os;
      os << "[vid_value_flow] GM write site (buffer '" << src
         << "') is inside control flow that the two vids are not "
            "provable to execute identically (a branch condition, "
            "loop bound or index that may diverge across vids): a "
            "split store would leave the other vid's half unwritten, "
            "a replicated store races with the other vid's arm, and a "
            "cross-vid merge would not pair its barrier. Make the "
            "control flow uniform or use threads=1.";
      info.reason = os.str();
      RecordWriteback(call, info);
      return;
    }

    switch (st.kind) {
    case VidValueKind::kPartitioned:
      info.kind = VidWritebackKind::kSplitStore;
      break;
    case VidValueKind::kReplicated:
      info.kind = VidWritebackKind::kReplicatedStore;
      break;
    case VidValueKind::kPartial: {
      if (st.reduction_kind != VidReductionKind::kSum) {
        info.kind = VidWritebackKind::kReject;
        std::ostringstream os;
        os << "[vid_value_flow] buffer '" << src
           << "' holds a partial " << (st.reduction_kind ==
                                              VidReductionKind::kMax
                                          ? "Max"
                                          : "Min")
           << " reduction at this GM write site, and no cross-vid "
              "Max/Min merge primitive is available: the merge would "
              "require a comparison, not an atomic add. Drain the "
              "reduction to GM per vid and merge on the host, or use "
              "threads=1.";
        info.reason = os.str();
        break;
      }
      info.kind = VidWritebackKind::kMergeAdd;
      needs_merge_flag_ = true;
      break;
    }
    case VidValueKind::kUninitialized:
    case VidValueKind::kUnknown:
    default:
      info.kind = VidWritebackKind::kReject;
      info.reason =
          "[vid_value_flow] buffer '" + src +
          "' holds data whose cross-vid relationship cannot be proven "
          "at this GM write site (uninitialized, or a value state "
          "degraded to Unknown by an operation that cannot preserve "
          "reduction semantics: a mixed partial/replicated operand, a "
          "non-distributive op, a lossy cast, a partial accumulator "
          "with clear=False over a replicated base, a partial-region "
          "write that cannot be proven to cover the whole buffer, a "
          "loop-carried state that changes across iterations, or "
          "control flow that joins incompatible states). Writing it "
          "back under threads=2 could double-count or lose data; "
          "drain to GM before the operation or use threads=1.";
      break;
    }
    RecordWriteback(call, info);
  }

  // P0-6: per-site writeback JOIN. The same static copy call is
  // analyzed multiple times (loop fixpoint iterations, multiple
  // abstract passes). If different visits conclude DIFFERENT writeback
  // kinds, the runtime may need different behaviors at one site — the
  // lowering cannot express this, so the site is rejected.
  void RecordWriteback(const CallNode *call, const VidWritebackInfo &info) {
    auto existing = writebacks_.find(call);
    if (existing == writebacks_.end()) {
      writebacks_[call] = info;
      return;
    }
    if (existing->second.kind == info.kind) {
      return; // same decision: stable
    }
    if (existing->second.kind == VidWritebackKind::kReject ||
        info.kind == VidWritebackKind::kReject) {
      // Any rejection dominates: keep the reject.
      if (existing->second.kind != VidWritebackKind::kReject) {
        existing->second = info;
      }
      return;
    }
    // Two DIFFERENT non-reject kinds (e.g. kReplicatedStore vs
    // kMergeAdd across loop iterations): reject.
    existing->second.kind = VidWritebackKind::kReject;
    existing->second.reason =
        "[vid_value_flow] this GM write site was analyzed with "
        "different writeback requirements in different control-flow "
        "iterations (e.g. a plain store in one iteration and a "
        "cross-vid merge in another). A single static site cannot "
        "serve both; restructure the dataflow so every iteration "
        "writes the same kind of data, or use threads=1.";
  }

  // Reduce args: [template, out_ptr, in_ptr, (tmp), clear(bool), ...].
  void SolveReduce(const CallNode *call, const Ctx &ctx) {
    const auto *tmpl = call->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return;
    }
    const std::string &param = tmpl->value;
    size_t start = param.find('<');
    size_t end = param.rfind('>');
    std::string head = start == std::string::npos
                           ? param
                           : param.substr(0, start);
    VidReductionKind red_kind = ParseReduceKind(head);
    // dim is the 4th template parameter.
    int dim = -1;
    if (start != std::string::npos && end != std::string::npos) {
      std::string content = param.substr(start + 1, end - start - 1);
      std::stringstream ss(content);
      std::string part;
      std::vector<std::string> parts;
      while (std::getline(ss, part, ',')) {
        parts.push_back(part);
      }
      if (parts.size() >= 4) {
        try {
          dim = std::stoi(parts[3]);
        } catch (...) {
        }
      }
    }
    std::string out = UbNameFromAccessPtr(call->args[1]);
    std::string in = UbNameFromAccessPtr(call->args[2]);
    if (out.empty()) {
      return;
    }
    VidValueState in_state =
        in.empty() ? Make(VidValueKind::kUnknown) : GetState(in);

    // clear flag: right after the optional workspace access_ptr.
    const size_t clear_index =
        (call->args.size() > 3 && call->args[3].as<CallNode>() != nullptr)
            ? 4
            : 3;
    bool clear_flag = true;
    if (call->args.size() > clear_index) {
      if (const IntImmNode *flag = call->args[clear_index].as<IntImmNode>()) {
        clear_flag = flag->value != 0;
      }
    }

    if (dim == 0) {
      // Row reduction: each vid contributes its own row segment.
      VidValueState out_old = GetState(out);
      VidValueState result = ReduceDim0State(in_state, red_kind);
      if (!clear_flag) {
        // clear=False reads the accumulator: G + p_v per vid merges to
        // 2G + P. Only a partial accumulator of the SAME reduction
        // stays a sound partial.
        if (out_old.kind == VidValueKind::kPartial &&
            out_old.reduction_kind == red_kind &&
            in_state.kind == VidValueKind::kPartitioned) {
          result = out_old; // accumulate partial contributions
        } else {
          result = Make(VidValueKind::kUnknown);
        }
      }
      SetState(out, result);
    } else {
      // Row-local reduction (dim=1/-1): the output rows are split per
      // vid exactly like a row-split load.
      SetState(out, Make(VidValueKind::kPartitioned));
    }
    (void)ctx;
  }

  VidValueState ReduceDim0State(const VidValueState &in,
                                VidReductionKind red) {
    switch (in.kind) {
    case VidValueKind::kPartitioned:
      // Each vid reduces its own row segment: a partial contribution.
      return Make(VidValueKind::kPartial, red);
    case VidValueKind::kReplicated:
      // Every vid reduces the SAME full data: identical results.
      return Make(VidValueKind::kReplicated);
    case VidValueKind::kPartial:
      // reduce over per-vid partial contributions: only the matching
      // algebra composes (sum-of-sums); max/min of partials is not the
      // same as the merged reduction.
      if (red == VidReductionKind::kSum &&
          in.reduction_kind == VidReductionKind::kSum) {
        return Make(VidValueKind::kPartial, red);
      }
      return Make(VidValueKind::kUnknown);
    default:
      return Make(VidValueKind::kUnknown);
    }
  }

  // Broadcast args: [template, dst_ptr, src_ptr, (tmp), dims...].
  void SolveBroadcast(const CallNode *call, const Ctx &ctx) {
    std::string dst = UbNameFromAccessPtr(call->args[1]);
    std::string src = UbNameFromAccessPtr(call->args[2]);
    if (dst.empty() || src.empty()) {
      return;
    }
    VidValueState src_state = GetState(src);
    switch (src_state.kind) {
    case VidValueKind::kPartial:
    case VidValueKind::kReplicated:
    case VidValueKind::kPartitioned:
      // The broadcast maps the source's data relationship onto the
      // destination: each vid broadcasts its own copy of the source
      // (partial contributions broadcast to partial contributions;
      // replicated data broadcasts to replicated data; row-split
      // sources broadcast row-wise into row-split destinations).
      SetState(dst, src_state);
      break;
    default:
      SetState(dst, Make(VidValueKind::kUnknown));
      break;
    }
    (void)ctx;
  }

  // Tile ops: args[0] is the dst (except fill, handled above); the
  // trailing arg is the size.
  void SolveTileOp(const CallNode *call, const Ctx &ctx,
                   const std::string &name) {
    // tl.ascend_fill passes the template string first.
    const OpNode *call_op = call->op.as<OpNode>();
    const bool is_fill = call_op && call_op->name == "tl.ascend_fill";
    size_t dst_idx = is_fill ? 1 : 0;
    std::string dst = UbNameFromAccessPtr(call->args[dst_idx]);
    if (dst.empty()) {
      return;
    }
    // P0-3/P0-5: partial-region writes cannot immediately establish a
    // fresh state. Inside a loop whose cumulative coverage provably
    // covers the whole buffer, the state is established at the loop
    // EXIT (not during the body — the current iteration's write is
    // partial). Outside any loop, partial coverage is simply Unknown.
    if (!TrailingSizeCoversWholeBuffer(call, dst_idx) ||
        !AccessPtrCoversWholeBuffer(call->args[dst_idx], dst)) {
      if (loop_scopes_.empty()) {
        SetState(dst, Make(VidValueKind::kUnknown));
        return;
      }
      // Record the per-iteration write for the loop-exit check.
      int64_t write_size = -1;
      if (const IntImmNode *sz =
              call->args[call->args.size() - 1].as<IntImmNode>()) {
        write_size = sz->value;
      }
      RecordLoopBodyWrite(dst, write_size);
      // Do NOT change the state: the loop exit decides. If the buffer
      // is read during the loop, it sees the entry state (sound: the
      // current iteration's write is only partial).
      return;
    }
    std::vector<std::string> operands;
    for (size_t i = 1; i + 1 < call->args.size(); ++i) {
      std::string in = UbNameFromAccessPtr(call->args[i]);
      if (!in.empty()) {
        operands.push_back(in);
      } else if (const BufferLoadNode *load =
                     call->args[i].as<BufferLoadNode>()) {
        // A scalar element load (the *s BufferLoad form): its value's
        // uniformity decides whether it behaves like a replicated
        // constant.
        VidUniformity u = LoadUniformity(load);
        if (u == VidUniformity::kUniform) {
          operands.push_back(""); // a uniform scalar: replicated-like
        } else {
          operands.push_back("@divergent");
        }
      } else {
        operands.push_back(""); // a true scalar constant
      }
    }

    auto state_of = [&](const std::string &op) {
      if (op.empty()) {
        return Make(VidValueKind::kReplicated); // uniform scalar
      }
      if (op == "@divergent") {
        return Make(VidValueKind::kUnknown);
      }
      return GetState(op);
    };

    // AXPY: dst = a * src + dst — the dst's PRE-op value participates.
    if (name == "tl.ascend_axpy") {
      VidValueState dst_old = GetState(dst);
      VidValueState src_st =
          operands.empty() ? Make(VidValueKind::kUnknown) : state_of(operands[0]);
      if (dst_old.kind == VidValueKind::kPartial &&
          src_st.kind == VidValueKind::kPartial &&
          dst_old.reduction_kind == src_st.reduction_kind) {
        SetState(dst, dst_old);
      } else if (IsElementwiseSound(dst_old) && IsElementwiseSound(src_st)) {
        SetState(dst, MixPartitioned(dst_old, src_st));
      } else {
        SetState(dst, Make(VidValueKind::kUnknown));
      }
      return;
    }

    // Cast: exact conversions preserve partial semantics; rounding or
    // narrowing does not (cast(p0) + cast(p1) != cast(p0 + p1)).
    if (name == "tl.ascend_cast") {
      VidValueState src_st =
          operands.empty() ? Make(VidValueKind::kUnknown) : state_of(operands[0]);
      if (src_st.kind == VidValueKind::kPartial && IsExactCast(call)) {
        SetState(dst, src_st);
      } else if (src_st.kind == VidValueKind::kReplicated ||
                 src_st.kind == VidValueKind::kPartitioned) {
        SetState(dst, src_st);
      } else {
        SetState(dst, Make(VidValueKind::kUnknown));
      }
      return;
    }

    // muls/divs: the scalar operand is either a true constant or a UB
    // element (the BufferLoad form). The scalar distributes over the
    // merge only when it is provably the same on both vids (a constant
    // or a Replicated element); a Partitioned or divergent element
    // makes the per-vid scalars differ and the result unprovable.
    if (name == "tl.ascend_muls" || name == "tl.ascend_divs") {
      VidValueState src_st =
          operands.empty() ? Make(VidValueKind::kUnknown) : state_of(operands[0]);
      VidValueState scalar_st = operands.size() < 2
                                    ? Make(VidValueKind::kReplicated)
                                    : state_of(operands[1]);
      if ((src_st.kind == VidValueKind::kPartial ||
           src_st.kind == VidValueKind::kReplicated ||
           src_st.kind == VidValueKind::kPartitioned) &&
          scalar_st.kind == VidValueKind::kReplicated) {
        SetState(dst, src_st);
      } else if (IsElementwiseSound(src_st) &&
                 IsElementwiseSound(scalar_st)) {
        SetState(dst, MixPartitioned(src_st, scalar_st));
      } else {
        SetState(dst, Make(VidValueKind::kUnknown));
      }
      return;
    }

    // add/sub: every UB operand must be a compatible partial.
    if (name == "tl.ascend_add" || name == "tl.ascend_sub") {
      bool all_partial = !operands.empty();
      VidReductionKind red = VidReductionKind::kSum;
      for (const std::string &op : operands) {
        VidValueState s = state_of(op);
        if (s.kind != VidValueKind::kPartial) {
          all_partial = false;
          break;
        }
        if (red == VidReductionKind::kSum) {
          red = s.reduction_kind;
        } else if (red != s.reduction_kind) {
          all_partial = false;
          break;
        }
      }
      if (all_partial) {
        SetState(dst, Make(VidValueKind::kPartial, red));
      } else {
        // Elementwise flow: replicated/partitioned operands produce
        // the elementwise result (any partitioned operand makes the
        // per-vid halves differ).
        bool sound = !operands.empty();
        bool any_partitioned = false;
        for (const std::string &op : operands) {
          VidValueState st = state_of(op);
          if (!IsElementwiseSound(st)) {
            sound = false;
            break;
          }
          if (st.kind == VidValueKind::kPartitioned) {
            any_partitioned = true;
          }
        }
        SetState(dst, sound ? (any_partitioned
                                  ? Make(VidValueKind::kPartitioned)
                                  : Make(VidValueKind::kReplicated))
                            : Make(VidValueKind::kUnknown));
      }
      return;
    }

    // mul: commutative — one partial operand requires the other to be
    // replicated (or a uniform scalar).
    if (name == "tl.ascend_mul") {
      VidValueState a =
          operands.empty() ? Make(VidValueKind::kUnknown) : state_of(operands[0]);
      VidValueState b = operands.size() < 2
                            ? Make(VidValueKind::kUnknown)
                            : state_of(operands[1]);
      if (a.kind == VidValueKind::kPartial &&
          b.kind == VidValueKind::kReplicated) {
        SetState(dst, a);
      } else if (b.kind == VidValueKind::kPartial &&
                 a.kind == VidValueKind::kReplicated) {
        SetState(dst, b);
      } else if (IsElementwiseSound(a) && IsElementwiseSound(b)) {
        SetState(dst, MixPartitioned(a, b));
      } else {
        SetState(dst, Make(VidValueKind::kUnknown));
      }
      return;
    }

    // div: NOT commutative — dst = src0 / src1. Only the NUMERATOR may
    // be partial ((p0/C)+(p1/C) == (p0+p1)/C); a partial DENOMINATOR
    // never distributes ((C/p0)+(C/p1) != C/(p0+p1)).
    if (name == "tl.ascend_div") {
      VidValueState num =
          operands.empty() ? Make(VidValueKind::kUnknown) : state_of(operands[0]);
      VidValueState den = operands.size() < 2
                              ? Make(VidValueKind::kUnknown)
                              : state_of(operands[1]);
      if (num.kind == VidValueKind::kPartial &&
          den.kind == VidValueKind::kReplicated) {
        SetState(dst, num);
      } else if (IsElementwiseSound(num) && IsElementwiseSound(den)) {
        SetState(dst, MixPartitioned(num, den));
      } else {
        SetState(dst, Make(VidValueKind::kUnknown));
      }
      return;
    }

    // Everything else (nonlinear, order-dependent, fused): a partial
    // input cannot be proven to distribute over the merge, but
    // replicated/partitioned inputs flow ELEMENTWISE — each vid
    // computes its own halves of the elementwise result.
    bool any_partial = false, sound = !operands.empty(),
         any_partitioned = false;
    for (const std::string &op : operands) {
      VidValueState st = state_of(op);
      if (st.kind == VidValueKind::kPartial) {
        any_partial = true;
      }
      if (!IsElementwiseSound(st)) {
        sound = false;
      }
      if (st.kind == VidValueKind::kPartitioned) {
        any_partitioned = true;
      }
    }
    if (any_partial) {
      SetState(dst, Make(VidValueKind::kUnknown));
    } else if (sound) {
      SetState(dst, any_partitioned ? Make(VidValueKind::kPartitioned)
                                    : Make(VidValueKind::kReplicated));
    } else {
      SetState(dst, Make(VidValueKind::kUnknown));
    }
    (void)ctx;
  }

  // States that flow soundly through ELEMENTWISE operations: each vid
  // computes its own copy (Replicated) or its own halves (Partitioned).
  static bool IsElementwiseSound(const VidValueState &s) {
    // Uninitialized data is NOT a valid elementwise input: reading it
    // is undefined behavior regardless of the op's algebra.
    return s.kind == VidValueKind::kReplicated ||
           s.kind == VidValueKind::kPartitioned;
  }

  static VidValueState MixPartitioned(const VidValueState &a,
                                       const VidValueState &b) {
    bool part = a.kind == VidValueKind::kPartitioned ||
                b.kind == VidValueKind::kPartitioned;
    return part ? Make(VidValueKind::kPartitioned)
                : Make(VidValueKind::kReplicated);
  }

  // Cast exactness: identity, float widening, same-signedness integer
  // widening, and only CAST_NONE (see the retired phase-2 rules).
  DataType BufferDTypeOf(const std::string &name) const {
    for (const Buffer &b : facts_.ub_buffers) {
      if (b->name == name) {
        return b->dtype;
      }
    }
    return DataType::Void();
  }

  bool IsExactCast(const CallNode *call) {
    std::string mode = "CAST_NONE";
    if (call->args.size() > 2) {
      if (const auto *mode_imm = call->args[2].as<StringImmNode>()) {
        mode = mode_imm->value;
      }
    }
    if (mode != "CAST_NONE") {
      return false;
    }
    DataType src = BufferDTypeOf(UbNameFromAccessPtr(call->args[1]));
    DataType dst = BufferDTypeOf(UbNameFromAccessPtr(call->args[0]));
    if (src.is_void() || dst.is_void()) {
      return false;
    }
    if (src == dst) {
      return true;
    }
    bool src_float = src.is_float() || src.is_bfloat16();
    bool dst_float = dst.is_float() || dst.is_bfloat16();
    if (src_float && dst_float) {
      return src.bits() < dst.bits();
    }
    bool same_int_kind =
        (src.is_int() && dst.is_int()) || (src.is_uint() && dst.is_uint());
    if (same_int_kind) {
      return src.bits() <= dst.bits();
    }
    return false;
  }

  // -------------------------------------------------------------------

  const ControlFlowFacts &facts_;
  const VidStorageLayoutPlan &layout_;
  int threads_cnt_;
  arith::Analyzer analyzer_;

  std::map<std::string, VidValueState> state_;
  VidWritebackPlan writebacks_;
  bool needs_merge_flag_ = false;
  std::vector<std::string> rejections_;

  // Loop-exit cumulative coverage tracking (P0-5).
  struct LoopWriteRecord {
    std::string buffer;
    int64_t per_iteration_extent; // -1 if symbolic
  };
  std::vector<LoopWriteRecord> loop_body_writes_;

  void RecordLoopBodyWrite(const std::string &dst, int64_t write_size) {
    for (const auto &rec : loop_body_writes_) {
      if (rec.buffer == dst) {
        return;
      }
    }
    loop_body_writes_.push_back({dst, write_size});
  }

  // At the loop exit, check whether the cumulative write coverage
  // (per-iteration extent * loop count) covers the whole buffer.
  // Only applies when the loop provably starts at 0 and the per-
  // iteration write size is static.
  void ApplyLoopCumulativeCoverage(const ForNode *op) {
    if (loop_body_writes_.empty()) {
      return;
    }
    int64_t loop_count = -1;
    if (const IntImmNode *ext = op->extent.as<IntImmNode>()) {
      loop_count = ext->value;
    }
    if (loop_count <= 0) {
      loop_body_writes_.clear();
      return;
    }
    bool min_is_zero = false;
    if (const IntImmNode *min_imm = op->min.as<IntImmNode>()) {
      min_is_zero = (min_imm->value == 0);
    } else {
      min_is_zero = analyzer_.CanProve(op->min == 0);
    }
    if (!min_is_zero) {
      loop_body_writes_.clear();
      return;
    }
    for (const LoopWriteRecord &rec : loop_body_writes_) {
      if (rec.per_iteration_extent <= 0) {
        continue; // symbolic write size: cannot prove
      }
      int64_t total = BufferElementCount(rec.buffer);
      if (total > 0 &&
          rec.per_iteration_extent * loop_count >= total) {
        // The loop provably covers the whole buffer.
        if (layout_.Get(rec.buffer) == VidStorageLayout::kRowSplit) {
          SetState(rec.buffer, Make(VidValueKind::kPartitioned));
        } else {
          SetState(rec.buffer, Make(VidValueKind::kReplicated));
        }
      }
      // else: partial cumulative coverage — the state stays at whatever
      // the fixpoint produced (Unknown if never fully written).
    }
    loop_body_writes_.clear();
  }
};

} // namespace

VidValueFlowResult SolveVidValueFlow(const PrimFunc &f,
                                     const VidStorageLayoutPlan &layout,
                                     int threads_cnt) {
  ControlFlowFacts facts;
  for (const Var &v : f->params) {
    facts.param_vars.insert(v.get());
  }
  FactsCollector collector(&facts);
  collector(f->body);

  ValueFlowSolver solver(facts, layout, threads_cnt);
  VidValueFlowResult result = solver.Solve(f);
  return result;
}

} // namespace tl
} // namespace tvm
