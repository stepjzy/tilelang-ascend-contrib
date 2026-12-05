// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_distribution_analysis.cc
 * \brief Dependency-graph constraint solver producing the VidDistributionPlan.
 *
 * The analysis reads the original TIR (after scope inference, before tmp
 * injection) and assigns every UB buffer one of the VidDistribution
 * semantics. The solver runs in two phases.
 *
 * Phase 1 (op-level worklist over width classes):
 *  1. Collects UB buffers and the ops that produce/consume them
 *     (tile elementwise, broadcast, copy, reduce).
 *  2. Builds equivalence classes over a union-find: a same-shape
 *     broadcast (copy semantics), a UB->UB copy and a tile op couple
 *     their buffers into one class (a halved destination fed by a
 *     full-width source corrupts the halved size, and vice versa).
 *  3. Worklist: all ops are seeded; when a buffer's class state changes
 *     (promotion or merge), every op referencing ANY member of that
 *     class is re-enqueued; only actual state changes re-enqueue.
 *  4. Class-level state: width_full (data-flow property, propagates
 *     through Union). Per-buffer state: dim_one (shape property, NOT
 *     propagated through Union: a [1,K] buffer coupled with a [64,K]
 *     buffer must not suppress the latter's row split).
 *  5. reduce(dim=0) over a value-identical input (replicated /
 *     full-local) promotes its output full: every vid computes the
 *     full result, and the output must stay idempotent full-width
 *     (partial would double-count at the merge; split would corrupt
 *     the halved store).
 *
 * Phase 2 (forward partial propagation, statement order):
 *  Partial-reduction is a per-buffer property: a dim=0 reduce output
 *  holds per-vid partial sums, and only ops that distribute over the
 *  cross-vid merge may propagate it. Phase 2 walks the ops in statement
 *  (= data-flow) order AFTER phase 1 converged, so every decision uses
 *  the FINAL distributions: an operand that is split when first visited
 *  may legitimately have been promoted replicated by a later consumer
 *  (e.g. a broadcast source), which changes mul/div safety.
 *
 *    - reduce(dim=0): the output is partial iff the input is a genuine
 *      per-vid decomposition (split rows, or itself partial). A
 *      value-identical input keeps the output idempotent (phase 1).
 *    - tile op: safety is checked BEFORE the output is marked (see
 *      ClassifyPartialSafety); partial then propagates only through
 *      distributive ops.
 *    - copy / broadcast: UB->UB copy and same-shape broadcast propagate
 *      partial to the destination (dst_v = src_v is the same
 *      decomposition). Overwriting a partial destination with a
 *      non-partial value (copy, broadcast, fill, or any tile op with
 *      non-partial operands) corrupts the merge and is rejected.
 *    - muls/divs: the scalar may be a true constant (safe) or a
 *      BufferLoad element of a UB buffer; the latter is validated with
 *      the full mul/div operand rules (value-identical element,
 *      divs denominator never partial).
 *    - reduce(clear=False): accumulating onto a non-partial initial
 *      value double-counts it at the merge (2*G + T); only
 *      partial-onto-partial accumulation is allowed.
 *    - fill: args = [template, dst, value, size] — the destination is
 *      at args[1]; the fill overwrite guard applies to partial dsts.
 *
 *  Path-dependent partial (loops + branches): phase 2 is a single
 *  statement-order pass over the control-flow tree flattened into ops.
 *  Every op records its enclosing loop chain and its then/else arm
 *  chain, and the collector records every conditional's condition and
 *  every loop's extent. A buffer carries a LIST of marking sites
 *  (PromotePartial records each distinct site), and every read is
 *  classified through one shared PartialStateAt:
 *
 *    kPartial  — some marking is definitely executed before the read
 *                (textual order, same arm chain, provably-executing
 *                loops, uniform branch conditions on the read path),
 *                or the maybe-markings cover BOTH arms of every
 *                separating uniform conditional (join coverage);
 *    kClean    — every marking is provably never visible (opposite
 *                arms of a uniform conditional, or textually after
 *                the read without a shared loop);
 *    kAmbiguous— anything else (loop-carried, zero/unprovable loop
 *                extents, sibling conditionals, join with partial
 *                coverage, or branch conditions reading split data
 *                that may diverge across vids and break the store+add
 *                merge pairing) — rejected at threads>1.
 *
 *  Constant conditions are folded and zero-extent loops dropped at
 *  collection, so dead sites never mark. Uniformity of conditions is
 *  decided per variable origin: let bindings recurse into their bound
 *  expression (a let of split data is not a launch scalar), loop
 *  variables require a uniform min AND extent (equal trip counts with
 *  different starts still diverge), threadIdx.x is the vid itself,
 *  other launch axes and true scalar params are uniform, and unknown
 *  origins stay conservative. Straight-line code (producers precede
 *  every consumer) never triggers a rejection, and all scans are
 *  independent of the then/else visit order.
 *
 *  All partial-safety rejections are gated on threads > 1: with a
 *  single vid there is no cross-vid merge, so every pattern is
 *  numerically correct and must not be rejected.
 *
 * Termination (phase 1): state changes are monotone (width_full only
 * goes false->true; dim_one is set once per buffer). Union strictly
 * decreases the class count. Each state change or union triggers a
 * bounded number of op re-enqueues. Total op executions <=
 * (2*|classes| + |buffers| + |classes|) x |ops|, which is finite.
 * No iteration cap is needed; a watchdog only guards implementation
 * bugs. Phase 2 is a single linear pass over the ops; no fixpoint.
 */

#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

#include <algorithm>
#include <deque>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "./common/collector.h"
#include "./common/vid_distribution.h"

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;

namespace {

bool IsUbBuffer(const Buffer &buffer) {
  if (buffer->data->type_annotation.defined()) {
    if (const auto *ptr_type =
            buffer->data->type_annotation.as<PointerTypeNode>()) {
      return ptr_type->storage_scope == "shared.ub";
    }
  }
  return false;
}

int ParseTemplateInt(const StringImm &tmpl, size_t param_index) {
  const std::string &value = tmpl->value;
  size_t start = value.find('<');
  size_t end = value.rfind('>');
  if (start == std::string::npos || end == std::string::npos || start >= end) {
    return -1;
  }
  std::string content = value.substr(start + 1, end - start - 1);
  std::stringstream ss(content);
  std::string part;
  for (size_t i = 0; i <= param_index; ++i) {
    if (!std::getline(ss, part, ',')) {
      return -1;
    }
  }
  try {
    return std::stoi(part);
  } catch (const std::exception &) {
    return -1;
  }
}

bool IsTileOpName(const std::string &name) {
  static const std::set<std::string> tile_ops = {"tl.ascend_add",
                                                 "tl.ascend_adds",
                                                 "tl.ascend_mul",
                                                 "tl.ascend_muls",
                                                 "tl.ascend_sub",
                                                 "tl.ascend_subs",
                                                 "tl.ascend_div",
                                                 "tl.ascend_divs",
                                                 "tl.ascend_max",
                                                 "tl.ascend_maxs",
                                                 "tl.ascend_min",
                                                 "tl.ascend_mins",
                                                 "tl.ascend_bitwise_and",
                                                 "tl.ascend_bitwise_or",
                                                 "tl.ascend_exp",
                                                 "tl.ascend_ln",
                                                 "tl.ascend_abs",
                                                 "tl.ascend_reciprocal",
                                                 "tl.ascend_sqrt",
                                                 "tl.ascend_rsqrt",
                                                 "tl.ascend_relu",
                                                 "tl.ascend_bitwise_not",
                                                 "tl.ascend_leaky_relu",
                                                 "tl.ascend_axpy",
                                                 "tl.ascend_bitwise_lshifts",
                                                 "tl.ascend_bitwise_rshift",
                                                 "tl.ascend_compare",
                                                 "tl.ascend_compare_scalar",
                                                 "tl.ascend_sin",
                                                 "tl.ascend_cos",
                                                 "tl.ascend_fill",
                                                 "tl.ascend_cast",
                                                 "tl.ascend_mul_add_dst",
                                                 "tl.ascend_silu"};
  return tile_ops.count(name) > 0;
}

// Partial-reduction op safety classification.
//
// A tile op preserves partial semantics when the per-vid outputs merge
// into the op applied to the logical total:
//   f(p0, ...) + f(p1, ...) == f(p0 + p1, ...)
// i.e., the operation distributes over the per-vid partial sums.
//
// kPartialSafe: any partial operand -> output is partial (safe).
//   - muls/divs with a TRUE scalar constant C:
//       (p0*C) + (p1*C) == (p0+p1)*C           [scalar distributes]
//     The BufferLoad form (a UB element as the scalar) is NOT safe by
//     default: it is routed through the mul/div operand rules because
//     a split buffer holds a different element per vid and a partial
//     element is a partial denominator for divs.
//
// kPartialNeedsOperandCheck: safety depends on the operand layout.
//   - add/sub (every UB operand partial, any classes):
//       (p0+q0) + (p1+q1) == (p0+p1) + (q0+q1) [per-vid grouping]
//     Mixed partial/non-partial double-counts the non-partial value:
//       (p0+C) + (p1+C) == T + 2*C != T + C
//   - axpy (dst = a*src + dst; dst is a read-modify-write accumulator,
//     so dst and src must be partial TOGETHER):
//       (a*p0+D0) + (a*p1+D1) == a*P + D       [linear in both]
//   - mul (exactly one partial operand, the other value-identical
//     across vids):
//       (p0*C) + (p1*C) == (p0+p1)*C
//     Two partial operands: (p0*q0) + (p1*q1) != (p0+p1)*(q0+q1).
//   - div (dst = src0/src1; linear in the NUMERATOR only):
//       (p0/C) + (p1/C) == (p0+p1)/C           [C value-identical]
//     A partial DENOMINATOR is never distributive:
//       (C/p0) + (C/p1) != C/(p0+p1)
//   - cast (exact conversions only: identity, float widening, integer
//     widening with the same signedness, and only CAST_NONE):
//       cast(p0) + cast(p1) == cast(p0+p1)     [exact conversion]
//     Rounding or narrowing breaks it: floor(0.6)+floor(0.6) == 0
//     but floor(0.6+0.6) == 1.
//
// kPartialUnsafe: any partial operand -> must reject (silent
// corruption). All of these either double-count a constant
// (adds/subs), are nonlinear (exp/sqrt/relu/sin/cos/ln/abs/reciprocal/
// silu), are order-dependent (max/min/compare), or mix input and
// accumulator roles without a provable distribution law (mul_add_dst,
// bitwise ops).
enum class PartialOpSafety {
  kPartialSafe,
  kPartialUnsafe,
  kPartialNeedsOperandCheck,
};

PartialOpSafety ClassifyPartialSafety(const std::string &op_name) {
  // Scalar ops: dst = src * C or dst = src / C (C is a scalar, not a
  // UB operand). These distribute over partial sums.
  if (op_name == "tl.ascend_muls" || op_name == "tl.ascend_divs") {
    return PartialOpSafety::kPartialSafe;
  }
  // Cast exactness depends on the dtype pair and rounding mode.
  if (op_name == "tl.ascend_cast") {
    return PartialOpSafety::kPartialNeedsOperandCheck;
  }
  // Linear ops: add/sub need every UB operand partial; axpy
  // additionally needs its accumulator dst partial; mul/div need the
  // operand layout checked (value-identical vs split, numerator vs
  // denominator).
  if (op_name == "tl.ascend_add" || op_name == "tl.ascend_sub" ||
      op_name == "tl.ascend_axpy" || op_name == "tl.ascend_mul" ||
      op_name == "tl.ascend_div") {
    return PartialOpSafety::kPartialNeedsOperandCheck;
  }
  // Scalar add/sub of a constant: partial + C -> C double-counted.
  if (op_name == "tl.ascend_adds" || op_name == "tl.ascend_subs") {
    return PartialOpSafety::kPartialUnsafe;
  }
  // All nonlinear and comparison ops: reject partial.
  // max/min, exp, sqrt, relu, sin, cos, ln, abs, reciprocal, silu,
  // compare, compare_scalar, leaky_relu, bitwise_*, mul_add_dst.
  return PartialOpSafety::kPartialUnsafe;
}

struct OpRecord {
  enum Kind {
    kTileOp,
    kBroadcast,
    kCopy,
    kReduce,
  } kind;
  const CallNode *call = nullptr;
  // Identity (Var pointer) of every enclosing ForNode loop, outermost
  // first. Used by the phase-2 path-dependent partial diagnostic: a
  // loop lets a later iteration re-execute a read after a marking.
  std::vector<const void *> loop_path;
  // (IfThenElseNode pointer, arm) of every enclosing conditional, arm
  // 0 = then and 1 = else. Two ops in opposite arms of a common
  // conditional never co-execute; an arm-conditional partial marking
  // must not become the definite state of a reader in the other arm or
  // after the join.
  std::vector<std::pair<const void *, int>> branch_path;
};

class StatementCollector : public StmtExprVisitor {
public:
  std::vector<OpRecord> ops;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> ub_buffers;
  // Control-flow facts used by the solver for cross-VID condition
  // uniformity and loop-execution proofs:
  //   - IfThenElse node -> its (non-constant) condition;
  //   - loop var -> extent and min;
  //   - let var -> binding expression;
  //   - launch-thread var -> thread tag (threadIdx.x is the vid).
  std::map<const void *, PrimExpr> if_conditions;
  std::map<const void *, PrimExpr> loop_extents;
  std::map<const void *, PrimExpr> loop_mins;
  std::map<const void *, PrimExpr> let_bindings;
  std::map<const void *, std::string> thread_tag_vars;

  explicit StatementCollector(std::function<bool(const Buffer &)> is_ub)
      : is_ub_(std::move(is_ub)) {}

private:
  void VisitStmt_(const BlockNode *op) final {
    for (const Buffer &buffer : op->alloc_buffers) {
      if (is_ub_(buffer)) {
        ub_buffers.insert(buffer);
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ForNode *op) final {
    // A provably-zero-extent loop never executes: skip its body so its
    // ops are neither marked as partial nor recorded as reads (a dead
    // marking would otherwise corrupt the plan and the merge).
    if (const IntImmNode *extent = op->extent.as<IntImmNode>()) {
      if (extent->value == 0) {
        return;
      }
    }
    loop_stack_.push_back(op->loop_var.get());
    loop_extents[op->loop_var.get()] = op->extent;
    // The loop variable's VALUES are (min, min+extent): the min is
    // needed to prove that both vids iterate identical values (the
    // same trip count with different starts does not).
    loop_mins[op->loop_var.get()] = op->min;
    StmtExprVisitor::VisitStmt_(op);
    loop_stack_.pop_back();
  }

  void VisitStmt_(const LetStmtNode *op) final {
    // TIR let-bound local variable: the uniformity of a condition
    // reading it is decided by the binding expression (a let bound to
    // split data is NOT a launch-level scalar).
    let_bindings[op->var.get()] = op->value;
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    // Launch-thread axes: threadIdx.x IS the vid (per-vid different);
    // every other axis (blockIdx.x, threadIdx.y/z) is shared by the
    // vids of one launch.
    if (op->attr_key == tvm::tir::attr::thread_extent) {
      if (const IterVarNode *iv = op->node.as<IterVarNode>()) {
        thread_tag_vars[iv->var.get()] = iv->thread_tag;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    // Constant conditions are folded: true -> the then arm is
    // unconditional (no branch identity), false -> the then arm is
    // dead and never recorded; the else arm applies symmetrically.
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
    if_conditions[static_cast<const void *>(op)] = op->condition;
    // Visit the arms manually so each records its arm identity; the
    // condition carries no ops (conditions are BufferLoad/arithmetic
    // expressions, not the tile/copy/broadcast/reduce intrinsics).
    branch_stack_.emplace_back(op, 0);
    this->VisitStmt(op->then_case);
    branch_stack_.pop_back();
    if (op->else_case.defined()) {
      branch_stack_.emplace_back(op, 1);
      this->VisitStmt(op->else_case.value());
      branch_stack_.pop_back();
    }
  }

  void VisitExpr_(const CallNode *op) final {
    const OpNode *call_op = op->op.as<OpNode>();
    if (call_op != nullptr) {
      OpRecord rec;
      rec.call = op;
      rec.loop_path = loop_stack_;
      rec.branch_path = branch_stack_;
      if (IsTileOpName(call_op->name)) {
        rec.kind = OpRecord::kTileOp;
        ops.push_back(rec);
      } else if (call_op->name == "tl.ascend_broadcast") {
        rec.kind = OpRecord::kBroadcast;
        ops.push_back(rec);
      } else if (call_op->name == "tl.ascend_copy") {
        rec.kind = OpRecord::kCopy;
        ops.push_back(rec);
      } else if (call_op->name == "tl.ascend_reduce") {
        rec.kind = OpRecord::kReduce;
        ops.push_back(rec);
      }
    }
    StmtExprVisitor::VisitExpr_(op);
  }

  std::function<bool(const Buffer &)> is_ub_;
  std::vector<const void *> loop_stack_;
  std::vector<std::pair<const void *, int>> branch_stack_;
};

// --------------------------------------------------------------------------

class DistributionSolver {
public:
  DistributionSolver(
      const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers,
      const std::vector<OpRecord> &ops, arith::Analyzer *analyzer,
      int threads_cnt, std::map<const void *, PrimExpr> if_conditions,
      std::map<const void *, PrimExpr> loop_extents,
      std::map<const void *, PrimExpr> loop_mins,
      std::map<const void *, PrimExpr> let_bindings,
      std::map<const void *, std::string> thread_tag_vars,
      std::unordered_set<const void *> param_vars)
      : buffers_(buffers), ops_(ops), analyzer_(analyzer),
        threads_cnt_(threads_cnt), if_conditions_(std::move(if_conditions)),
        loop_extents_(std::move(loop_extents)), loop_mins_(std::move(loop_mins)),
        let_bindings_(std::move(let_bindings)),
        thread_tag_vars_(std::move(thread_tag_vars)),
        param_vars_(std::move(param_vars)) {
    for (const Buffer &b : buffers) {
      int id = static_cast<int>(classes_.size());
      class_of_[b->name] = id;
      classes_.push_back({id, {b->name}});
      class_width_full_.push_back(false);
    }
    BuildBufferOpIndex();
  }

  VidDistributionPlan Solve() {
    // Phase 1: width-class solver (Union, width_full, dim_one).
    // Partial is NOT derived here: an operand's replicated/split state
    // may still change later in the fixpoint (e.g. a broadcast source
    // promotes the whole operand class), and partial decisions made on
    // stale widths would be unsound.
    for (size_t i = 0; i < ops_.size(); ++i) {
      ScheduleOp(i);
    }
    while (!op_worklist_.empty()) {
      size_t op_idx = op_worklist_.front();
      op_worklist_.pop_front();
      op_pending_.erase(op_idx);
      ApplyConstraint(ops_[op_idx]);
    }

    // Phase 2: partial propagation + safety validation in statement
    // (= data-flow) order with the FINAL phase-1 distributions.
    PropagatePartialSafety();

    // Compose the plan: class-level width semantics + per-buffer
    // dim_one and partial.
    VidDistributionPlan plan;
    for (const auto &kv : class_of_) {
      int id = kv.second;
      // Resolve the root class (path may not be compressed yet).
      while (classes_[id].parent != id) {
        id = classes_[id].parent;
      }
      VidDistribution d = Compose(kv.first, id);
      plan.Set(kv.first, d);
    }
    return plan;
  }

private:
  // Per-buffer dim_one and partial (shape / reduce properties, NOT
  // propagated through Union). Class-level: width_full (data-flow
  // property, propagates).
  struct ClassInfo {
    int parent;
    std::vector<std::string> members;
  };

  // ----------------------------------------------------------------
  // Union-find.
  // ----------------------------------------------------------------

  int Find(const std::string &buffer) {
    auto it = class_of_.find(buffer);
    if (it == class_of_.end()) {
      return -1;
    }
    int id = it->second;
    while (classes_[id].parent != id) {
      id = classes_[id].parent;
    }
    it->second = id;
    return id;
  }

  // Merge two classes and combine their data-flow semantics.
  // dim_one is per-buffer and is NOT merged.
  // Returns true when a merge actually occurred.
  bool Union(const std::string &a, const std::string &b) {
    int ia = Find(a);
    int ib = Find(b);
    if (ia < 0 || ib < 0 || ia == ib) {
      return false;
    }
    if (classes_[ia].members.size() < classes_[ib].members.size()) {
      std::swap(ia, ib);
    }
    classes_[ib].parent = ia;
    for (const std::string &m : classes_[ib].members) {
      classes_[ia].members.push_back(m);
    }
    classes_[ib].members.clear();
    // Merge class-level data-flow semantics (OR).
    class_width_full_[ia] = class_width_full_[ia] || class_width_full_[ib];
    return true;
  }

  bool PromoteFull(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0 || class_width_full_[id]) {
      return false;
    }
    class_width_full_[id] = true;
    return true;
  }

  // ----------------------------------------------------------------
  // Op-level worklist with pending set (phase 1).
  // ----------------------------------------------------------------

  void BuildBufferOpIndex() {
    for (size_t i = 0; i < ops_.size(); ++i) {
      auto names = ExtractOpBufferNames(ops_[i]);
      for (const std::string &n : names) {
        buffer_ops_[n].push_back(i);
      }
    }
  }

  void ScheduleOp(size_t op_idx) {
    if (op_pending_.count(op_idx) == 0) {
      op_pending_.insert(op_idx);
      op_worklist_.push_back(op_idx);
    }
  }

  // When a UB buffer's class state changes, re-schedule all ops that
  // reference ANY member of that class. This is the only re-schedule
  // trigger: it guarantees that every consumer of every affected buffer
  // re-runs its constraints, regardless of the original seed order.
  void RescheduleOpsForClass(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0) {
      return;
    }
    for (const std::string &m : classes_[id].members) {
      auto it = buffer_ops_.find(m);
      if (it != buffer_ops_.end()) {
        for (size_t op_idx : it->second) {
          ScheduleOp(op_idx);
        }
      }
    }
  }

  // ----------------------------------------------------------------
  // Buffer name / shape extraction.
  // ----------------------------------------------------------------

  std::vector<std::string> ExtractOpBufferNames(const OpRecord &rec) const {
    std::vector<std::string> names;
    switch (rec.kind) {
    case OpRecord::kTileOp: {
      names.push_back(UbNameFromAccessPtr(rec.call->args[0]));
      for (size_t i = 1; i + 1 < rec.call->args.size(); ++i) {
        names.push_back(UbNameFromAccessPtr(rec.call->args[i]));
      }
      break;
    }
    case OpRecord::kBroadcast: {
      names.push_back(UbNameFromAccessPtr(rec.call->args[1]));
      names.push_back(UbNameFromAccessPtr(rec.call->args[2]));
      break;
    }
    case OpRecord::kCopy: {
      names.push_back(UbNameFromRegionArg(rec.call->args[0]));
      names.push_back(UbNameFromRegionArg(rec.call->args[1]));
      for (const std::string &inner :
           InnerUbNamesFromRegionArg(rec.call->args[0])) {
        names.push_back(inner);
      }
      for (const std::string &inner :
           InnerUbNamesFromRegionArg(rec.call->args[1])) {
        names.push_back(inner);
      }
      break;
    }
    case OpRecord::kReduce: {
      names.push_back(UbNameFromAccessPtr(rec.call->args[1]));
      names.push_back(UbNameFromAccessPtr(rec.call->args[2]));
      break;
    }
    }
    names.erase(std::remove_if(names.begin(), names.end(),
                               [](const std::string &n) { return n.empty(); }),
                names.end());
    return names;
  }

  std::string UbNameFromAccessPtr(const PrimExpr &arg) const {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr()) &&
          call->args.size() >= 2) {
        if (const VarNode *var = call->args[1].as<VarNode>()) {
          for (const Buffer &b : buffers_) {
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
        if (const BufferLoadNode *load = region->args[0].as<BufferLoadNode>()) {
          return GetRef<BufferLoad>(load);
        }
      }
    }
    return BufferLoad();
  }

  std::string UbNameFromRegionArg(const PrimExpr &region_arg) const {
    BufferLoad load = ExtractLoadFromRegion(region_arg);
    if (load.defined() && buffers_.count(load->buffer) > 0) {
      return load->buffer->name;
    }
    return "";
  }

  std::vector<std::string>
  InnerUbNamesFromRegionArg(const PrimExpr &region_arg) const {
    std::vector<std::string> out;
    BufferLoad load = ExtractLoadFromRegion(region_arg);
    if (!load.defined()) {
      return out;
    }
    for (const PrimExpr &idx : load->indices) {
      if (const BufferLoadNode *inner = idx.as<BufferLoadNode>()) {
        if (buffers_.count(inner->buffer) > 0) {
          out.push_back(inner->buffer->name);
        }
      }
    }
    return out;
  }

  bool FirstDimIsOne(const std::string &name) const {
    for (const Buffer &b : buffers_) {
      if (b->name == name && !b->shape.empty()) {
        PrimExpr first = analyzer_->Simplify(b->shape[0]);
        if (const IntImmNode *imm = first.as<IntImmNode>()) {
          return imm->value == 1;
        }
      }
    }
    return false;
  }

  DataType BufferDType(const std::string &name) const {
    for (const Buffer &b : buffers_) {
      if (b->name == name) {
        return b->dtype;
      }
    }
    return DataType::Void();
  }

  // ----------------------------------------------------------------
  // Phase 1: width constraint application. Each op collects the UB
  // buffers whose class state changed, then reschedules all consumers
  // of those classes.
  // ----------------------------------------------------------------

  void ApplyConstraint(const OpRecord &rec) {
    switch (rec.kind) {
    case OpRecord::kTileOp:
      ApplyTileOp(rec.call);
      break;
    case OpRecord::kBroadcast:
      ApplyBroadcast(rec.call);
      break;
    case OpRecord::kCopy:
      ApplyCopy(rec.call);
      break;
    case OpRecord::kReduce:
      ApplyReduce(rec.call);
      break;
    }
  }

  void ApplyTileOp(const CallNode *op) {
    // tl.ascend_fill: args = [template, dst_ptr, value, size] — the
    // destination is at args[1]; every other tile op uses args[0].
    const OpNode *call_op = op->op.as<OpNode>();
    const bool is_fill = call_op && call_op->name == "tl.ascend_fill";
    std::string dst = UbNameFromAccessPtr(is_fill ? op->args[1] : op->args[0]);
    if (dst.empty()) {
      return;
    }
    std::vector<std::string> ub_operands;
    if (!is_fill) {
      for (size_t i = 1; i + 1 < op->args.size(); ++i) {
        std::string in = UbNameFromAccessPtr(op->args[i]);
        if (!in.empty()) {
          ub_operands.push_back(in);
        }
      }
    }
    // Union for width coupling (split/full data flow).
    std::vector<std::string> changed;
    for (const std::string &in : ub_operands) {
      if (Union(dst, in)) {
        changed.push_back(dst);
      }
    }
    // dim_one is per-buffer; set it for the dst buffer only.
    if (FirstDimIsOne(dst)) {
      if (dim_one_.insert(dst).second) {
        changed.push_back(dst);
      }
    }
    for (const std::string &b : changed) {
      RescheduleOpsForClass(b);
    }
  }

  void ApplyBroadcast(const CallNode *op) {
    const auto *tmpl = op->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return;
    }
    const size_t dim_index = op->args[3].as<CallNode>() != nullptr ? 4 : 3;
    const auto *dim_imm = op->args[dim_index].as<IntImmNode>();
    if (dim_imm == nullptr || dim_imm->value < 1) {
      return;
    }
    const int64_t dim = dim_imm->value;
    const size_t src_extent_index = dim_index + 1 + dim;
    if (op->args.size() <= src_extent_index) {
      return;
    }
    const auto *src_e0 = op->args[src_extent_index].as<IntImmNode>();
    const auto *dst_e0 = op->args[dim_index + 1].as<IntImmNode>();
    if (src_e0 == nullptr || dst_e0 == nullptr) {
      return;
    }
    const int axis = ParseTemplateInt(GetRef<StringImm>(tmpl), 2);
    const bool same_shape = src_e0->value == dst_e0->value;

    std::string src = UbNameFromAccessPtr(op->args[2]);
    std::string dst = UbNameFromAccessPtr(op->args[1]);
    std::vector<std::string> changed;

    if (same_shape) {
      if (!src.empty() && !dst.empty()) {
        if (Union(src, dst)) {
          changed.push_back(src);
          changed.push_back(dst);
        }
      }
    } else if (axis == 0 && src_e0->value == 1 && dst_e0->value > 1) {
      // The broadcast source must be full-width on every vid: each vid
      // broadcasts its own copy of the source rows.
      if (!src.empty()) {
        if (PromoteFull(src)) {
          changed.push_back(src);
        }
      }
    }
    // axis=1 keeps the source row-partitioned (each vid owns its rows);
    // only the partial propagation (phase 2) cares about it.

    // Per-buffer dim_one.
    for (const std::string *name : {&src, &dst}) {
      if (!name->empty() && FirstDimIsOne(*name)) {
        if (dim_one_.insert(*name).second) {
          changed.push_back(*name);
        }
      }
    }
    for (const std::string &b : changed) {
      RescheduleOpsForClass(b);
    }
  }

  void ApplyCopy(const CallNode *op) {
    const CallNode *src_region = op->args[0].as<CallNode>();
    const CallNode *dst_region = op->args[1].as<CallNode>();
    if (src_region == nullptr || dst_region == nullptr) {
      return;
    }
    BufferLoad src_load = ExtractLoadFromRegion(GetRef<Call>(src_region));
    BufferLoad dst_load = ExtractLoadFromRegion(GetRef<Call>(dst_region));
    if (!src_load.defined() || !dst_load.defined()) {
      return;
    }
    const bool src_is_ub = buffers_.count(src_load->buffer) > 0;
    const bool dst_is_ub = buffers_.count(dst_load->buffer) > 0;
    std::vector<std::string> changed;

    if (src_is_ub && dst_is_ub) {
      if (Union(src_load->buffer->name, dst_load->buffer->name)) {
        changed.push_back(src_load->buffer->name);
        changed.push_back(dst_load->buffer->name);
      }
    } else if (!src_is_ub && dst_is_ub) {
      // GM -> UB gather: promote dst and every inner index UB buffer.
      auto inner = InnerUbNamesFromRegionArg(GetRef<Call>(src_region));
      if (!inner.empty()) {
        if (PromoteFull(dst_load->buffer->name)) {
          changed.push_back(dst_load->buffer->name);
        }
        for (const std::string &n : inner) {
          if (PromoteFull(n)) {
            changed.push_back(n);
          }
        }
      }
    }
    // UB -> GM gather: promote src and every inner index UB buffer.
    if (src_is_ub) {
      auto inner = InnerUbNamesFromRegionArg(GetRef<Call>(dst_region));
      if (!inner.empty()) {
        if (PromoteFull(src_load->buffer->name)) {
          changed.push_back(src_load->buffer->name);
        }
        for (const std::string &n : inner) {
          if (PromoteFull(n)) {
            changed.push_back(n);
          }
        }
      }
    }

    // Per-buffer dim_one for UB operands.
    for (const Buffer &b : {src_load->buffer, dst_load->buffer}) {
      if (buffers_.count(b) > 0 && FirstDimIsOne(b->name)) {
        if (dim_one_.insert(b->name).second) {
          changed.push_back(b->name);
        }
      }
    }

    // Reschedule all consumers of every changed class. This correctly
    // handles the GM->UB gather case (src is GM, not a UB class) by
    // rescheduling the dst class's consumers, and the multi-buffer
    // gather case by rescheduling each promoted buffer's consumers.
    for (const std::string &b : changed) {
      RescheduleOpsForClass(b);
    }
  }

  void ApplyReduce(const CallNode *op) {
    const auto *tmpl = op->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return;
    }
    const int dim = ParseTemplateInt(GetRef<StringImm>(tmpl), 3);
    std::string out = UbNameFromAccessPtr(op->args[1]);
    if (out.empty()) {
      return;
    }
    std::vector<std::string> changed;
    if (dim == 0) {
      // A value-identical input (replicated / full-local): every vid
      // reduces the SAME rows, so every vid already computes the full
      // result. The output must be full-width idempotent: NOT partial
      // (the merge would add the full result once per vid) and NOT
      // split (the halved store would write the wrong columns).
      std::string in = UbNameFromAccessPtr(op->args[2]);
      bool in_value_identical = false;
      if (!in.empty()) {
        if (dim_one_.count(in) > 0) {
          in_value_identical = true;
        } else {
          int id = Find(in);
          in_value_identical = (id >= 0 && class_width_full_[id]);
        }
      }
      if (in_value_identical) {
        if (PromoteFull(out)) {
          changed.push_back(out);
        }
      }
      // Otherwise the output holds per-vid partial sums; the partial
      // marking happens in phase 2 (genuine-ness is decided there with
      // the input's final distribution).
    }
    if (FirstDimIsOne(out)) {
      if (dim_one_.insert(out).second) {
        changed.push_back(out);
      }
    }
    for (const std::string &b : changed) {
      RescheduleOpsForClass(b);
    }
  }

  // ----------------------------------------------------------------
  // Phase 2: partial propagation + safety validation (statement order).
  // ----------------------------------------------------------------

  void PropagatePartialSafety() {
    for (size_t i = 0; i < ops_.size(); ++i) {
      phase2_op_idx_ = i;
      const OpRecord &rec = ops_[i];
      switch (rec.kind) {
      case OpRecord::kTileOp:
        PartialTileOp(rec.call);
        break;
      case OpRecord::kBroadcast:
        PartialBroadcast(rec.call);
        break;
      case OpRecord::kCopy:
        PartialCopy(rec.call);
        break;
      case OpRecord::kReduce:
        PartialReduce(rec.call);
        break;
      }
    }
    ValidatePathDependentPartial();
  }

  // True when two ops share at least one enclosing ForNode: a later
  // iteration of the shared loop re-executes the earlier op AFTER the
  // later op has already run once.
  static bool SharesEnclosingLoop(const OpRecord &a, const OpRecord &b) {
    for (const void *la : a.loop_path) {
      for (const void *lb : b.loop_path) {
        if (la == lb) {
          return true;
        }
      }
    }
    return false;
  }

  // True when every conditional guarding `sub` also guards `super` with
  // the same arm: whenever `super` executes, the arm chain of `sub` was
  // taken.
  static bool
  BranchPathSubset(const std::vector<std::pair<const void *, int>> &sub,
                   const std::vector<std::pair<const void *, int>> &super) {
    for (const auto &s : sub) {
      bool found = false;
      for (const auto &p : super) {
        if (s.first == p.first && s.second == p.second) {
          found = true;
          break;
        }
      }
      if (!found) {
        return false;
      }
    }
    return true;
  }

  // True when the two ops sit in OPPOSITE arms of a common conditional:
  // they never co-execute.
  static bool MutuallyExclusiveBranches(const OpRecord &a,
                                        const OpRecord &b) {
    for (const auto &ba : a.branch_path) {
      for (const auto &bb : b.branch_path) {
        if (ba.first == bb.first && ba.second != bb.second) {
          return true;
        }
      }
    }
    return false;
  }

  // Whether the partial marking recorded at op `mark_idx` is applicable
  // to a read at op `read_idx`:
  //
  //   kNever: the marking cannot have executed before the read —
  //     textually after the read without a shared loop, or in the
  //     opposite arm of a common conditional that is provably uniform
  //     across vids (a non-uniform condition lets vid0 run then while
  //     vid1 runs else, which breaks the store+add merge pairing, so
  //     exclusivity can only be assumed for uniform conditions).
  //
  //   kDefinite: whenever the read executes, the marking has already
  //     executed — textually before AND every conditional guarding the
  //     marking also guards the read with the same arm AND every loop
  //     enclosing the marking but NOT the read provably executes at
  //     least once AND the read's own branch conditions are uniform
  //     (the cross-vid merge at a GM write in that arm must fire on
  //     both vids).
  //
  //   kMaybe: everything else. Set-level coverage (PartialStateAt) may
  //     still upgrade a maybe to definite when the markings of both
  //     arms of every separating conditional cover all paths.
  enum class MarkingVisibility { kNever, kDefinite, kMaybe };

  MarkingVisibility MarkingVisibilityOf(size_t mark_idx, size_t read_idx) {
    const OpRecord &m = ops_[mark_idx];
    const OpRecord &r = ops_[read_idx];
    if (mark_idx > read_idx) {
      // Textually after the read: visible only through loop
      // re-execution.
      return SharesEnclosingLoop(m, r) ? MarkingVisibility::kMaybe
                                       : MarkingVisibility::kNever;
    }
    if (MutuallyExclusiveBranches(m, r)) {
      if (!SharesEnclosingLoop(m, r) && SharedOppositeIfsUniform(m, r)) {
        return MarkingVisibility::kNever;
      }
      return MarkingVisibility::kMaybe;
    }
    if (BranchPathSubset(m.branch_path, r.branch_path) &&
        MarkingGuaranteedBeforeRead(m, r) && ReadPathUniform(r)) {
      return MarkingVisibility::kDefinite;
    }
    return MarkingVisibility::kMaybe;
  }

  // ---- Cross-VID branch-condition uniformity ----

  // A condition (or loop extent) is uniform when every value it reads
  // is identical on all vids: constants, true PrimFunc scalar params
  // (one launch passes the same scalars to every vid), loads of GM
  // tensors (same address), loads of full-local / replicated UB
  // buffers, let-bound variables whose binding is uniform, launch
  // axes other than threadIdx.x (shared by the vids), and loop
  // variables whose min AND extent are both uniform. Split or partial
  // UB data, let bindings of split data, non-uniform loop mins,
  // threadIdx.x (the vid itself) and vars of unknown origin are NOT
  // uniform.
  bool IsUniformExpr(const PrimExpr &expr) {
    bool uniform = true;
    PostOrderVisit(expr, [this, &uniform](const ObjectRef &obj) {
      if (!uniform) {
        return;
      }
      if (const BufferLoadNode *load = obj.as<BufferLoadNode>()) {
        const Buffer &buffer = load->buffer;
        if (buffers_.count(buffer) == 0) {
          return; // GM load: same address, same value on every vid.
        }
        const std::string &name = buffer->name;
        if (partial_buffers_.count(name) > 0) {
          uniform = false; // per-vid partial values differ
        } else if (dim_one_.count(name) > 0) {
          // full-local row vector: identical
        } else {
          int id = Find(name);
          uniform = (id >= 0 && class_width_full_[id]);
        }
      } else if (const VarNode *var = obj.as<VarNode>()) {
        const void *key = var;
        auto let_it = let_bindings_.find(key);
        if (let_it != let_bindings_.end()) {
          // Let-bound local: the binding expression decides. A let
          // bound to split data is NOT a launch-level scalar.
          uniform = IsUniformExpr(let_it->second);
        } else if (loop_mins_.count(key) > 0) {
          // Loop variable: the vids iterate identical values only when
          // BOTH the min and the extent are uniform — the same trip
          // count with different starts still yields different values.
          uniform = IsUniformExpr(loop_mins_[key]) &&
                    IsUniformExpr(loop_extents_[key]);
        } else if (thread_tag_vars_.count(key) > 0) {
          // threadIdx.x IS the vid (per-vid different); every other
          // launch axis is shared by the vids of one launch.
          uniform = thread_tag_vars_[key] != "threadIdx.x";
        } else if (param_vars_.count(key) > 0) {
          // True PrimFunc scalar parameter: one launch passes the same
          // value to every vid.
          uniform = true;
        } else {
          // Unknown origin: conservative non-uniform.
          uniform = false;
        }
      }
    });
    return uniform;
  }

  bool IsUniformIf(const void *if_node) {
    auto it = if_conditions_.find(if_node);
    if (it == if_conditions_.end()) {
      return true; // folded constant condition: uniform
    }
    return IsUniformExpr(it->second);
  }

  // Every conditional on the read's path must be uniform: a GM write
  // (merge site) in a non-uniform arm fires on only some vids.
  bool ReadPathUniform(const OpRecord &r) {
    for (const auto &b : r.branch_path) {
      if (!IsUniformIf(b.first)) {
        return false;
      }
    }
    return true;
  }

  // The conditionals where the two ops sit in opposite arms must be
  // uniform before the arms may be treated as cross-VID exclusive.
  bool SharedOppositeIfsUniform(const OpRecord &m, const OpRecord &r) {
    for (const auto &bm : m.branch_path) {
      for (const auto &br : r.branch_path) {
        if (bm.first == br.first && bm.second != br.second) {
          if (!IsUniformIf(bm.first)) {
            return false;
          }
        }
      }
    }
    return true;
  }

  // ---- Loop-execution guarantees ----

  // True when the loop provably executes at least once (constant
  // positive extent, or an extent the analyzer proves >= 1). Zero
  // extent loops are already skipped by the collector; symbolic or
  // data-dependent extents cannot be proven and stay conservative.
  bool LoopGuaranteedAtLeastOnce(const void *loop) {
    auto it = loop_extents_.find(loop);
    if (it == loop_extents_.end()) {
      return false;
    }
    const PrimExpr &extent = it->second;
    if (const IntImmNode *imm = extent.as<IntImmNode>()) {
      return imm->value >= 1;
    }
    return analyzer_->CanProve(extent >= 1);
  }

  // The marking provably executes before the read: every loop that
  // encloses the MARKING but not the READ must run at least once
  // (loops enclosing both need no constraint — iteration order covers
  // them, and zero iterations make both ops vacuous).
  bool MarkingGuaranteedBeforeRead(const OpRecord &m, const OpRecord &r) {
    for (const void *loop : m.loop_path) {
      bool encloses_read = false;
      for (const void *rl : r.loop_path) {
        if (rl == loop) {
          encloses_read = true;
          break;
        }
      }
      if (!encloses_read && !LoopGuaranteedAtLeastOnce(loop)) {
        return false;
      }
    }
    return true;
  }

  // ---- Set-level state: single source for EffectivePartial AND the
  //      post-pass validation (identical control-flow semantics). ----
  enum class ReadPartialState { kClean, kPartial, kAmbiguous };

  // The maybe-markings cover every execution path of the read when each
  // marking is conditioned on exactly ONE arm choice relative to the
  // read, BOTH arms of every such conditional carry a marking, all
  // involved loops provably execute, and the conditionals are uniform
  // across vids (both vids take the same arm, so the per-path marking
  // runs on BOTH vids and the merge sums consistent partials).
  bool CoverageDefinite(const std::string &name, size_t read_idx) {
    const OpRecord &r = ops_[read_idx];
    const auto &marks = partial_mark_ops_.find(name)->second;
    std::map<const void *, int> arm_choices; // if -> arms seen
    for (size_t mark_idx : marks) {
      if (mark_idx >= read_idx) {
        continue; // must execute before the read
      }
      const OpRecord &m = ops_[mark_idx];
      // The arm choices that condition this marking relative to the
      // read's own context.
      std::vector<std::pair<const void *, int>> diff;
      for (const auto &bm : m.branch_path) {
        bool in_read_path = false;
        for (const auto &br : r.branch_path) {
          if (bm.first == br.first && bm.second == br.second) {
            in_read_path = true;
            break;
          }
        }
        if (!in_read_path) {
          diff.push_back(bm);
        }
      }
      // Unsupported coverage shapes (nested/multiple separating
      // conditionals) stay conservative.
      if (diff.size() != 1) {
        return false;
      }
      if (!MarkingGuaranteedBeforeRead(m, r)) {
        return false;
      }
      if (!IsUniformIf(diff[0].first)) {
        return false;
      }
      auto it = arm_choices.find(diff[0].first);
      if (it == arm_choices.end()) {
        arm_choices.emplace(diff[0].first, 1 << diff[0].second);
      } else {
        it->second |= (1 << diff[0].second);
      }
    }
    if (arm_choices.empty()) {
      return false;
    }
    for (const auto &kv : arm_choices) {
      if (kv.second != 0b11) {
        return false; // only one arm marked: the other path stays clean
      }
    }
    return ReadPathUniform(r);
  }

  // The buffer's partial status AT a given read: one classification
  // shared by the in-pass checks and the post-pass validation.
  ReadPartialState PartialStateAt(const std::string &name, size_t read_idx) {
    auto it = partial_mark_ops_.find(name);
    if (it == partial_mark_ops_.end() || it->second.empty()) {
      return ReadPartialState::kClean;
    }
    bool any_maybe = false;
    for (size_t mark_idx : it->second) {
      switch (MarkingVisibilityOf(mark_idx, read_idx)) {
      case MarkingVisibility::kDefinite:
        return ReadPartialState::kPartial;
      case MarkingVisibility::kMaybe:
        any_maybe = true;
        break;
      case MarkingVisibility::kNever:
        break;
      }
    }
    if (any_maybe && CoverageDefinite(name, read_idx)) {
      return ReadPartialState::kPartial;
    }
    return any_maybe ? ReadPartialState::kAmbiguous : ReadPartialState::kClean;
  }

  // The buffer's partial status AT THE CURRENT phase-2 op. During the
  // pass only the markings recorded so far exist; markings recorded
  // later can only turn a clean decision into an ambiguous one, which
  // the post-pass rejects — the post-pass is the authority.
  bool EffectivePartial(const std::string &name) {
    return PartialStateAt(name, phase2_op_idx_) ==
           ReadPartialState::kPartial;
  }

  // Path-dependent partial diagnostic. Any read whose buffer state is
  // ambiguous combines states from paths the statement-order pass
  // cannot order or prove (loop-carried, branch-dependent, loops that
  // may execute zero times, or a branch condition that may diverge
  // across vids): reject instead of silently corrupting. Straight-line
  // code (producers precede every consumer, no conditionals) never
  // triggers this.
  void ValidatePathDependentPartial() {
    if (threads_cnt_ <= 1) {
      return; // No merge: every path is numerically correct.
    }
    for (const auto &read : reads_) {
      for (size_t read_idx : read.second) {
        if (PartialStateAt(read.first, read_idx) !=
            ReadPartialState::kAmbiguous) {
          continue;
        }
        LOG(FATAL)
            << "[vid_distribution] buffer '" << read.first
            << "' has a path-dependent partial-reduction state at this "
               "reader (loop-carried or branch-dependent control flow): "
               "the marking is neither provably executed before it on "
               "every path (a loop that may execute zero times or whose "
               "extent cannot be proven positive), nor provably excluded "
               "(opposite arms of a uniform conditional), nor covered on "
               "all paths (both arms marked with uniform conditions). A "
               "branch condition reading split data, a let bound to "
               "split data, or a non-uniform loop min may also make the "
               "vids take different arms, breaking the store+add merge "
               "pairing. Drain the partial to GM at the join, hoist the "
               "producer, or use threads=1.";
      }
    }
    // Merge sites: the plan-level merge fires at EVERY GM write of a
    // partial-marked buffer, so each write site's value must be
    // per-vid partial there. A clean or ambiguous value at a write
    // site (e.g. the opposite arm of the marking's conditional) would
    // be added once per vid.
    for (const auto &site : merge_write_sites_) {
      for (size_t op_idx : site.second) {
        if (PartialStateAt(site.first, op_idx) != ReadPartialState::kPartial) {
          LOG(FATAL)
              << "[vid_distribution] the partial-reduction buffer '"
              << site.first
              << "' is written to GM at a statement where its value is "
                 "not per-vid partial (the marking is excluded or "
                 "ambiguous at this site, e.g. the opposite arm of the "
                 "marking's conditional): the plan-level cross-vid merge "
                 "(store + atomic_add) would add the fresh value once "
                 "per vid. Write the partial to GM in the arm that "
                 "produces it, or drain to GM at the join.";
        }
      }
    }
  }

  // Record a buffer read at the current phase-2 op (every read, not
  // only reads of clean buffers: the post-pass visibility scan must be
  // independent of the then/else visit order).
  void RecordRead(const std::string &name) {
    if (name.empty()) {
      return;
    }
    reads_[name].push_back(phase2_op_idx_);
  }

  // Report an unsafe pattern. With a single vid there is no cross-vid
  // merge, so the pattern is numerically correct and must NOT be
  // rejected; the propagation is simply skipped.
  bool FatalPartial(const std::string &message) {
    if (threads_cnt_ > 1) {
      LOG(FATAL) << message;
    }
    return false;
  }

  // A buffer holds the same value on every vid: dim_one row vectors
  // ([1,·], the whole row is local to each vid) and class-promoted
  // replicated buffers. Partial buffers are NOT value-identical (each
  // vid holds its own partial sum).
  bool IsValueIdenticalAcrossVids(const std::string &name) {
    if (EffectivePartial(name)) {
      return false;
    }
    if (dim_one_.count(name) > 0) {
      return true;
    }
    int id = Find(name);
    return id >= 0 && class_width_full_[id];
  }

  DataType CastSrcDType(const CallNode *call) const {
    return BufferDType(UbNameFromAccessPtr(call->args[1]));
  }

  DataType CastDstDType(const CallNode *call) const {
    return BufferDType(UbNameFromAccessPtr(call->args[0]));
  }

  // Exact conversions commute with the partial merge:
  //   cast(p0) + cast(p1) == cast(p0 + p1).
  //  - identity (same dtype);
  //  - float widening: every IEEE src value is exactly representable in
  //    the wider format (fp16/bf16 -> fp32, fp32 -> fp64);
  //  - integer widening with the same signedness: sign/zero extension
  //    is injective.
  // Everything else (explicit rounding modes, narrowing, sign flips,
  // int<->float) can round and must be rejected: e.g.
  // floor(0.6) + floor(0.6) == 0 but floor(0.6 + 0.6) == 1.
  bool IsExactCast(const CallNode *call) {
    std::string mode = "CAST_NONE";
    if (call->args.size() > 2) {
      if (const auto *mode_imm = call->args[2].as<StringImmNode>()) {
        mode = mode_imm->value;
      }
    }
    if (mode != "CAST_NONE") {
      return false; // explicit rounding mode (RINT/FLOOR/CEIL/...)
    }
    DataType src = CastSrcDType(call);
    DataType dst = CastDstDType(call);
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
    return false; // sign flip, int<->float, or narrowing
  }

  // Check whether a tile op with partial inputs preserves partial
  // semantics. Called BEFORE the output is marked (so the dst status
  // reflects the pre-op accumulator, which matters for AXPY).
  // ub_operands includes the AXPY accumulator dst; for other ops it is
  // the operand list only. Returns true when safe.
  bool CheckPartialTileOpSafety(const std::string &op_name,
                                const std::string &dst,
                                const std::vector<std::string> &ub_operands,
                                const CallNode *call) {
    // tl.ascend_muls/divs come in two forms. With a true scalar constant
    // (dst = src * C) the constant distributes over the merge and the op
    // is unconditionally safe. With a BufferLoad element as the scalar
    // (dst = src * buf[k]) the frontend emits the same op name but
    // args[2] is a UB access_ptr, and the buffer must satisfy exactly
    // the mul/div operand rules: the element read per vid must be
    // value-identical, and a partial element is a partial DENOMINATOR
    // for divs. Route those calls through the mul/div analysis.
    std::string semantics = op_name;
    if (op_name == "tl.ascend_muls" || op_name == "tl.ascend_divs") {
      if (ub_operands.size() >= 2) {
        semantics = (op_name == "tl.ascend_muls") ? "tl.ascend_mul"
                                                  : "tl.ascend_div";
      } else {
        return true; // true scalar constant
      }
    }
    PartialOpSafety safety = ClassifyPartialSafety(semantics);
    if (safety == PartialOpSafety::kPartialSafe) {
      return true;
    }

    std::vector<bool> partial_flags;
    for (const std::string &in : ub_operands) {
      partial_flags.push_back(EffectivePartial(in));
    }
    size_t partial_count = 0;
    for (bool f : partial_flags) {
      if (f) {
        ++partial_count;
      }
    }
    if (partial_count == 0) {
      return true; // No partial inputs; safety irrelevant.
    }

    if (safety == PartialOpSafety::kPartialUnsafe) {
      return FatalPartial(
          "[vid_distribution] tile op '" + op_name +
          "' cannot preserve partial-reduction semantics: a dim=0 "
          "reduce output is consumed by a non-distributive "
          "operation. Drain the partial sums to GM and reload, or "
          "use a supported op (add/sub over partials, mul/div with a "
          "replicated operand, muls/divs, exact cast). Operand: '" +
          ub_operands[0] + "'.");
    }

    // kPartialNeedsOperandCheck: op-specific analysis.
    if (semantics == "tl.ascend_add" || semantics == "tl.ascend_sub" ||
        semantics == "tl.ascend_axpy") {
      // Linear ops: safe when EVERY UB operand is partial (for AXPY
      // this includes the read-modify-write dst accumulator). Each vid
      // computes f(p_v, q_v, ...); the merge sums the per-vid pieces:
      //   (p0+q0) + (p1+q1) == (p0+p1) + (q0+q1)
      // Any non-partial operand is double-counted:
      //   (p0+C) + (p1+C) == T + 2*C != T + C
      if (partial_count == partial_flags.size()) {
        return true;
      }
      return FatalPartial(
          "[vid_distribution] tile op '" + op_name +
          "' combines a partial-reduction buffer with a non-partial "
          "buffer ('" +
          (partial_flags[0] ? ub_operands.back() : ub_operands[0]) +
          "'): the non-partial value would be double-counted by the "
          "cross-vid merge. Drain the partial to GM first, or use "
          "threads=1.");
    }

    if (semantics == "tl.ascend_cast") {
      if (IsExactCast(call)) {
        return true;
      }
      return FatalPartial(
          "[vid_distribution] tile op '" + op_name +
          "' applies a lossy conversion (rounding mode or narrowing "
          "dtype pair) to the partial-reduction buffer '" +
          ub_operands[0] +
          "': cast(p0) + cast(p1) != cast(p0 + p1). Use an exact "
          "conversion (identity, float widening, same-signedness "
          "integer widening, CAST_NONE), or drain to GM first.");
    }

    if (semantics == "tl.ascend_mul") {
      if (partial_count >= 2) {
        return FatalPartial(
            "[vid_distribution] tile op '" + op_name +
            "' combines two partial-reduction buffers: "
            "multiplication does not distribute over addition: "
            "(p0*q0) + (p1*q1) != (p0+p1)*(q0+q1). Drain to GM first "
            "or use threads=1.");
      }
      // Exactly one partial operand: multiplication distributes over
      // the merge only when the other operand holds the SAME value on
      // every vid (replicated / full-local):
      //   (p0*C) + (p1*C) == (p0+p1)*C
      // A split operand holds different elements per vid (and the
      // full-width op would read past the per-vid half).
      if (ub_operands.size() == 2) {
        const std::string &other =
            partial_flags[0] ? ub_operands[1] : ub_operands[0];
        if (IsValueIdenticalAcrossVids(other)) {
          return true;
        }
        return FatalPartial(
            "[vid_distribution] tile op '" + op_name +
            "' combines a partial-reduction buffer with a split buffer "
            "('" +
            other +
            "'): the split operand holds different elements on each "
            "vid, so (p0*c0) + (p1*c1) != (p0+p1)*c. Make the operand "
            "replicated (e.g. broadcast-couple it) or drain the "
            "partial to GM first.");
      }
      return FatalPartial("[vid_distribution] tile op '" + op_name +
                          "' has an unsupported operand layout for "
                          "partial-reduction inputs.");
    }

    if (semantics == "tl.ascend_div") {
      // dst = src0 / src1: division is linear in the numerator only.
      //   (n0/C) + (n1/C) == (n0+n1)/C   when C is value-identical
      //   (C/p0) + (C/p1) != C/(p0+p1)   a partial denominator never
      //                                   distributes
      if (ub_operands.size() >= 2 && partial_flags[1]) {
        return FatalPartial(
            "[vid_distribution] tile op '" + op_name +
            "' divides by a partial-reduction buffer ('" +
            ub_operands[1] +
            "'): (C/p0) + (C/p1) != C/(p0+p1). Division is not "
            "distributive over the denominator; drain to GM first or "
            "use threads=1.");
      }
      if (!ub_operands.empty() && partial_flags[0]) {
        if (ub_operands.size() >= 2 &&
            IsValueIdenticalAcrossVids(ub_operands[1])) {
          return true;
        }
        return FatalPartial(
            "[vid_distribution] tile op '" + op_name +
            "' divides a partial-reduction numerator by a split buffer "
            "('" +
            (ub_operands.size() >= 2 ? ub_operands[1] : std::string("?")) +
            "'): the split denominator holds different elements on "
            "each vid, so (p0/c0) + (p1/c1) != (p0+p1)/c. Make the "
            "denominator replicated or drain to GM first.");
      }
      return true;
    }

    return true; // Unreachable.
  }

  void PartialTileOp(const CallNode *op) {
    const OpNode *call_op = op->op.as<OpNode>();
    std::string op_name = call_op ? call_op->name : "";
    // tl.ascend_fill: args = [template, dst_ptr, value, size] — the
    // destination is at args[1] and the value is a scalar (no UB
    // operand to collect). Every other tile op uses args[0].
    const bool is_fill = op_name == "tl.ascend_fill";
    std::string dst = UbNameFromAccessPtr(is_fill ? op->args[1] : op->args[0]);
    if (dst.empty()) {
      return;
    }
    std::vector<std::string> ub_operands;
    if (!is_fill) {
      for (size_t i = 1; i + 1 < op->args.size(); ++i) {
        std::string in = UbNameFromAccessPtr(op->args[i]);
        if (!in.empty()) {
          ub_operands.push_back(in);
        }
      }
    }

    // AXPY reads its dst as the accumulator input: dst = a*src + dst.
    // The dst's PRE-op value participates in the safety decision and
    // in the loop-carried read tracking.
    std::vector<std::string> check_operands = ub_operands;
    if (op_name == "tl.ascend_axpy") {
      check_operands.insert(check_operands.begin(), dst);
    }

    if (!check_operands.empty() &&
        !CheckPartialTileOpSafety(op_name, dst, check_operands, op)) {
      return; // Unsafe: rejected (fatal at threads>1); no propagation.
    }
    // fill (or an op with no resolvable UB inputs) has no operand check;
    // only the overwrite guard below applies to it.

    for (const std::string &in : ub_operands) {
      RecordRead(in);
    }
    if (op_name == "tl.ascend_axpy") {
      RecordRead(dst); // the accumulator is also a read
    }

    // The safety check passed: if any operand was partial, the output
    // distributes and is itself partial.
    bool any_partial = false;
    for (const std::string &in : ub_operands) {
      if (EffectivePartial(in)) {
        any_partial = true;
        break;
      }
    }
    if (any_partial) {
      PromotePartial(dst);
    } else if (EffectivePartial(dst)) {
      // The op overwrites a partial destination with a value computed
      // from non-partial operands (fill writes a constant): the stale
      // partial would make the GM write-back merge the fresh value once
      // per vid (double-counted), or sum half-computed split rows.
      FatalPartial(
          "[vid_distribution] tile op '" + op_name +
          "' overwrites the partial-reduction buffer '" + dst +
          "' with a non-partial value: the cross-vid merge would add "
          "the fresh value once per vid. Drain the partial to GM "
          "before overwriting.");
    }
  }

  void PartialBroadcast(const CallNode *op) {
    // args: [template, dst_ptr, src_ptr, (tmp), dims and extents].
    std::string src = UbNameFromAccessPtr(op->args[2]);
    std::string dst = UbNameFromAccessPtr(op->args[1]);
    if (src.empty() || dst.empty()) {
      return;
    }
    RecordRead(src);
    if (EffectivePartial(src)) {
      // The destination broadcasts the source's per-vid value:
      //   same-shape: dst_v = src_v (copy semantics);
      //   axis=0:     dst_v = broadcast(src_v), and the merge sums
      //               broadcast(src_0) + broadcast(src_1)
      //               = broadcast(src_0 + src_1);
      //   axis=1:     same per-vid grouping along the row split.
      // In every case the merge reconstructs the logical total, so the
      // destination is partial.
      PromotePartial(dst);
    } else if (EffectivePartial(dst)) {
      // Overwriting a partial destination with a non-partial value
      // corrupts the merge: vid0 stores the fresh value and vid1 adds
      // its own copy (double-counted).
      FatalPartial(
          "[vid_distribution] broadcast overwrites the "
          "partial-reduction buffer '" +
          dst + "' with a non-partial value from '" + src +
          "': the cross-vid merge would add the fresh value once per "
          "vid. Drain the partial to GM before overwriting.");
    }
  }

  void PartialCopy(const CallNode *op) {
    const CallNode *src_region = op->args[0].as<CallNode>();
    const CallNode *dst_region = op->args[1].as<CallNode>();
    if (src_region == nullptr || dst_region == nullptr) {
      return;
    }
    BufferLoad src_load = ExtractLoadFromRegion(GetRef<Call>(src_region));
    BufferLoad dst_load = ExtractLoadFromRegion(GetRef<Call>(dst_region));
    if (!src_load.defined() || !dst_load.defined()) {
      return;
    }
    const bool src_is_ub = buffers_.count(src_load->buffer) > 0;
    const bool dst_is_ub = buffers_.count(dst_load->buffer) > 0;
    if (src_is_ub) {
      // Record the source read even for GM destinations: the UB -> GM
      // copy is the merge site, and a maybe-visible marking here means
      // the merge decision itself is path-dependent.
      RecordRead(src_load->buffer->name);
      if (partial_buffers_.count(src_load->buffer->name) > 0) {
        // A partial-marked buffer's GM write is where the plan-level
        // merge (vid0 store + vid1 atomic_add) fires. The value at the
        // write site must be per-vid partial on every path, or the
        // merge would add a fresh non-partial value once per vid.
        merge_write_sites_[src_load->buffer->name].push_back(phase2_op_idx_);
      }
    }
    if (!dst_is_ub) {
      return; // GM destination: the merge is keyed on the UB source.
    }
    const std::string &dst_name = dst_load->buffer->name;
    if (src_is_ub) {
      const std::string &src_name = src_load->buffer->name;
      if (EffectivePartial(src_name)) {
        // UB -> UB copy: dst_v = src_v is the same per-vid
        // decomposition, so the destination is partial and its GM
        // write-back triggers the cross-vid merge.
        PromotePartial(dst_name);
      } else if (EffectivePartial(dst_name)) {
        FatalPartial(
            "[vid_distribution] copy overwrites the partial-reduction "
            "buffer '" +
            dst_name + "' with a non-partial value from '" + src_name +
            "': the cross-vid merge would add the fresh value once "
            "per vid. Drain the partial to GM before overwriting.");
      }
    } else if (EffectivePartial(dst_name)) {
      // GM -> UB into a partial destination: same corruption.
      FatalPartial(
          "[vid_distribution] copy overwrites the partial-reduction "
          "buffer '" +
          dst_name +
          "' with a value from GM: the cross-vid merge would add the "
          "fresh value once per vid. Drain the partial to GM before "
          "overwriting.");
    }
  }

  void PartialReduce(const CallNode *op) {
    const auto *tmpl = op->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return;
    }
    const int dim = ParseTemplateInt(GetRef<StringImm>(tmpl), 3);
    std::string out = UbNameFromAccessPtr(op->args[1]);
    if (out.empty()) {
      return;
    }
    std::string in = UbNameFromAccessPtr(op->args[2]);
    // Record the input read regardless of the reduce axis: a
    // maybe-visible marking makes even a row-local reduce's input state
    // path-dependent.
    RecordRead(in);
    if (dim != 0) {
      return; // Row-local reduction: no partial semantics.
    }

    // reduce(..., clear=False) accumulates onto the existing out value:
    // per-vid out_v' = out_v + p_v. When out is NOT itself partial, the
    // pre-existing value (e.g. a GM-loaded replicated constant G) is
    // value-identical across vids and the merge adds it once per vid:
    //   (G + p0) + (G + p1) == 2*G + T != G + T
    // The modeled-safe case is out already partial: the merge sums the
    // per-vid accumulations exactly (Q + P).
    // args = [template, out, in, (tmp workspace), clear(bool), ...]:
    // the clear flag sits right after the optional workspace.
    const size_t clear_index =
        (op->args.size() > 3 && op->args[3].as<CallNode>() != nullptr) ? 4
                                                                        : 3;
    bool clear_flag = true;
    if (op->args.size() > clear_index) {
      // tir.const(clear, "bool") lowers to a 1-bit IntImm.
      if (const IntImmNode *flag = op->args[clear_index].as<IntImmNode>()) {
        clear_flag = flag->value != 0;
      }
    }
    if (!clear_flag) {
      // The accumulator (out) is also a READ: its state must be
      // classified like any other consumer input.
      RecordRead(out);
    }
    if (!clear_flag && !EffectivePartial(out)) {
      FatalPartial(
          "[vid_distribution] reduce(dim=0, clear=False) accumulates onto "
          "'" +
          out +
          "' which holds a non-partial initial value: each vid computes "
          "(G + p_v) and the cross-vid merge double-counts G "
          "((G+p0)+(G+p1) = 2*G+T != G+T). Accumulate onto an existing "
          "partial-reduction result, or drain and reload at GM "
          "boundaries.");
      return;
    }

    // The output holds per-vid partial sums iff the input is a genuine
    // per-vid decomposition: split rows (each vid reduces a distinct
    // row set, so sum_v reduce_v == reduce(total)) or itself partial
    // (reduce distributes over the per-vid sum). A value-identical
    // input (replicated / full-local, promoted in phase 1) makes every
    // vid compute the full result: marking the output partial would
    // double-count it at the merge.
    bool value_identical = false;
    if (!in.empty() && !EffectivePartial(in)) {
      if (dim_one_.count(in) > 0) {
        value_identical = true;
      } else {
        int id = Find(in);
        value_identical = (id >= 0 && class_width_full_[id]);
      }
    }
    if (!value_identical) {
      PromotePartial(out);
    } else if (EffectivePartial(out)) {
      // A value-identical input makes every vid produce the SAME full
      // result F. Writing it onto a buffer already marked partial (with
      // clear=True it overwrites, with clear=False it accumulates)
      // makes the merge add F once per vid: 2*F (clear=False: Q + 2*F)
      // != the logical single F.
      FatalPartial(
          "[vid_distribution] reduce(dim=0) over the value-identical "
          "(replicated / full-local) input '" +
          in +
          "' writes the full result into the already-partial buffer '" +
          out +
          "': every vid produces the same value and the cross-vid merge "
          "would add it once per vid. Drain the partial to GM before "
          "reusing the buffer, or keep the output non-partial.");
    }
  }

  // partial_buffers_ (for the final plan) and partial_mark_ops_ (for
  // the control-flow visibility analysis) are DIFFERENT dedup domains:
  // a buffer marked in both arms of a conditional must record BOTH
  // sites, or the second arm's consumers would only see the first
  // arm's marking (kNever) and be falsely checked as clean. Dedup per
  // (buffer, op): phase 2 processes ops in order, so the last entry
  // suffices. Dead sites (zero-extent loops, constant-false arms) are
  // already skipped by the collector and never reach this.
  bool PromotePartial(const std::string &buffer) {
    bool newly_marked = partial_buffers_.count(buffer) == 0;
    if (newly_marked) {
      partial_buffers_.insert(buffer);
    }
    auto &sites = partial_mark_ops_[buffer];
    if (sites.empty() || sites.back() != phase2_op_idx_) {
      sites.push_back(phase2_op_idx_);
    }
    return newly_marked;
  }

  VidDistribution Compose(const std::string &buffer, int root_id) {
    // Priority: partial > dim_one (full_local) > width_full > split.
    if (partial_buffers_.count(buffer) > 0) {
      return VidDistribution::kPartialReduction;
    }
    if (dim_one_.count(buffer) > 0) {
      return VidDistribution::kFullLocal;
    }
    if (class_width_full_[root_id]) {
      return VidDistribution::kReplicated;
    }
    return VidDistribution::kSplit;
  }

  const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers_;
  const std::vector<OpRecord> &ops_;
  arith::Analyzer *analyzer_;
  int threads_cnt_;

  std::unordered_map<std::string, int> class_of_;
  std::vector<ClassInfo> classes_;
  std::vector<bool> class_width_full_;
  std::set<std::string> partial_buffers_;
  std::set<std::string> dim_one_; // per-buffer, NOT class-level

  std::unordered_map<std::string, std::vector<size_t>> buffer_ops_;
  std::deque<size_t> op_worklist_;
  std::set<size_t> op_pending_;

  // Phase-2 bookkeeping for the path-dependent partial diagnostic.
  size_t phase2_op_idx_ = 0;
  std::map<std::string, std::vector<size_t>> reads_;
  std::map<std::string, std::vector<size_t>> partial_mark_ops_;
  // GM write sites (UB -> GM copy sources) of partial-marked buffers:
  // the plan-level merge fires there and requires partial values.
  std::map<std::string, std::vector<size_t>> merge_write_sites_;

  // Control-flow facts from the collector, keyed by node/var identity:
  // IfThenElse conditions, loop extents and mins, let bindings, launch
  // thread tags, and the PrimFunc parameter vars (launch-level
  // scalars).
  std::map<const void *, PrimExpr> if_conditions_;
  std::map<const void *, PrimExpr> loop_extents_;
  std::map<const void *, PrimExpr> loop_mins_;
  std::map<const void *, PrimExpr> let_bindings_;
  std::map<const void *, std::string> thread_tag_vars_;
  std::unordered_set<const void *> param_vars_;
};

} // namespace

// Threads come from the kernel launch (T.Kernel(threads=N)): with a
// single vid there is no cross-vid merge, so every partial pattern is
// numerically correct and none of the partial-safety rejections may
// fire.
int ParseThreadsCount(const PrimFunc &f) {
  class ThreadsCollector : public StmtExprVisitor {
  public:
    void VisitStmt_(const AttrStmtNode *op) final {
      if (op->attr_key == tvm::tir::attr::thread_extent) {
        if (const IterVarNode *iv = op->node.as<IterVarNode>()) {
          if (iv->thread_tag == "threadIdx.x") {
            if (const IntImmNode *value = op->value.as<IntImmNode>()) {
              threads_cnt = value->value;
            }
          }
        }
      }
      StmtExprVisitor::VisitStmt_(op);
    }
    int threads_cnt = 1;
  };
  ThreadsCollector collector;
  collector(f->body);
  return collector.threads_cnt;
}

PrimFunc RunVidDistributionAnalysis(PrimFunc f) {
  arith::Analyzer analyzer;
  auto is_ub = [](const Buffer &b) { return IsUbBuffer(b); };

  StatementCollector collector(is_ub);
  collector(f->body);

  std::unordered_set<const void *> param_vars;
  for (const Var &v : f->params) {
    param_vars.insert(v.get());
  }
  DistributionSolver solver(collector.ub_buffers, collector.ops, &analyzer,
                            ParseThreadsCount(f), collector.if_conditions,
                            collector.loop_extents, collector.loop_mins,
                            collector.let_bindings, collector.thread_tag_vars,
                            std::move(param_vars));
  VidDistributionPlan plan = solver.Solve();

  PrimFuncNode *fptr = f.CopyOnWrite();
  Map<String, ObjectRef> attrs_map;
  if (fptr->attrs.defined()) {
    attrs_map = fptr->attrs->dict;
  }
  attrs_map.Set(tvm::runtime::String(kVidDistributionAttr), plan.ToAttr());
  fptr->attrs = DictAttrs(attrs_map);
  return f;
}

tvm::transform::Pass VidDistributionAnalysis() {
  auto pass_func = [=](PrimFunc f, IRModule m, PassContext ctx) {
    return RunVidDistributionAnalysis(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.VidDistributionAnalysis", {});
}

TVM_REGISTER_GLOBAL("tl.transform.VidDistributionAnalysis")
    .set_body_typed(VidDistributionAnalysis);

} // namespace tl
} // namespace tvm
