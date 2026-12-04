// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_distribution_analysis.cc
 * \brief Dependency-graph constraint solver producing the VidDistributionPlan.
 *
 * The analysis reads the original TIR (after scope inference, before tmp
 * injection) and assigns every UB buffer one of the VidDistribution
 * semantics. The solver:
 *
 *  1. Collects UB buffers and the ops that produce/consume them
 *     (tile elementwise, broadcast, copy, reduce).
 *  2. Builds equivalence classes over a union-find: a same-shape
 *     broadcast (copy semantics), a UB->UB copy and a tile op couple
 *     their buffers into one class (a halved destination fed by a
 *     full-width source corrupts the halved size, and vice versa).
 *  3. Uses an op-level worklist:
 *       - BuildBufferOpIndex maps each buffer to the ops that
 *         reference it (including gather indices that read from UB).
 *       - All ops start in the queue.
 *       - When a buffer's class state changes (promotion or merge),
 *         every op referencing ANY member of that class is re-enqueued.
 *       - A pending set prevents duplicate scheduling.
 *       - Only actual state changes trigger re-enqueue.
 *  4. Semantics:
 *       - width_full and partial are class-level properties (they
 *         describe data flow and must propagate through the class).
 *       - dim_one is a per-buffer property (it describes the buffer's
 *         shape and must NOT propagate through Union: a [1,K] buffer
 *         coupled with a [64,K] buffer through a tile op must not
 *         suppress the latter's row split).
 *
 * Termination: state changes are monotone (width_full and partial only
 * go false→true; dim_one is set once per buffer). Union strictly
 * decreases the class count. Each state change or union triggers a
 * bounded number of op re-enqueues. Total op executions ≤
 * (2·|classes| + |buffers| + |classes|) × |ops|, which is finite.
 * No iteration cap is needed; a watchdog only guards implementation
 * bugs.
 */

#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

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

struct OpRecord {
  enum Kind {
    kTileOp,
    kBroadcast,
    kCopy,
    kReduce,
  } kind;
  const CallNode *call = nullptr;
};

class StatementCollector : public StmtExprVisitor {
public:
  std::vector<OpRecord> ops;
  std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> ub_buffers;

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

  void VisitExpr_(const CallNode *op) final {
    const OpNode *call_op = op->op.as<OpNode>();
    if (call_op != nullptr) {
      OpRecord rec;
      rec.call = op;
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
};

// --------------------------------------------------------------------------

class DistributionSolver {
public:
  DistributionSolver(
      const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers,
      const std::vector<OpRecord> &ops, arith::Analyzer *analyzer)
      : buffers_(buffers), ops_(ops), analyzer_(analyzer) {
    for (const Buffer &b : buffers) {
      int id = static_cast<int>(classes_.size());
      class_of_[b->name] = id;
      classes_.push_back({id, {b->name}});
      class_width_full_.push_back(false);
      class_partial_.push_back(false);
    }
    BuildBufferOpIndex();
  }

  VidDistributionPlan Solve() {
    // Seed: all ops enter the worklist.
    for (size_t i = 0; i < ops_.size(); ++i) {
      ScheduleOp(i);
    }

    while (!op_worklist_.empty()) {
      size_t op_idx = op_worklist_.front();
      op_worklist_.pop_front();
      op_pending_.erase(op_idx);
      ApplyConstraint(ops_[op_idx]);
    }

    // Compose the plan: class-level semantics + per-buffer dim_one.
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
  // Per-buffer dim_one (shape property, NOT propagated through Union).
  // Class-level: width_full (data-flow property, propagates),
  // partial (reduce property, propagates).
  struct ClassInfo {
    int parent;
    std::vector<std::string> members;
  };

  // ------------------------------------------------------------------
  // Union-find.
  // ------------------------------------------------------------------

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
    class_partial_[ia] = class_partial_[ia] || class_partial_[ib];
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

  bool PromotePartial(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0 || class_partial_[id]) {
      return false;
    }
    class_partial_[id] = true;
    return true;
  }

  VidDistribution Compose(const std::string &buffer, int root_id) {
    // Priority: partial > dim_one (full_local) > width_full > split.
    if (class_partial_[root_id]) {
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

  // ------------------------------------------------------------------
  // Op-level worklist with pending set.
  // ------------------------------------------------------------------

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

  // ------------------------------------------------------------------
  // Buffer name extraction.
  // ------------------------------------------------------------------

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

  // ------------------------------------------------------------------
  // Constraint application. Each op collects the UB buffers whose class
  // state changed, then reschedules all consumers of those classes.
  // ------------------------------------------------------------------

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
    std::string dst = UbNameFromAccessPtr(op->args[0]);
    if (dst.empty()) {
      return;
    }
    std::vector<std::string> changed;
    for (size_t i = 1; i + 1 < op->args.size(); ++i) {
      std::string in = UbNameFromAccessPtr(op->args[i]);
      if (!in.empty()) {
        int before_a = Find(dst);
        int before_b = Find(in);
        if (Union(dst, in)) {
          // Both classes merged: consumers of either need re-scheduling.
          changed.push_back(dst);
        }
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
      if (!src.empty()) {
        if (PromoteFull(src)) {
          changed.push_back(src);
        }
      }
      // Partial propagation: if the source holds per-vid partial sums
      // (e.g. from a dim=0 reduce flowing through a tile-op chain),
      // the broadcast output also holds per-vid values — each vid
      // broadcasts its own partial to the full output, so the GM
      // write-back must trigger the cross-vid merge. Without this,
      // the broadcast destination stays kSplit and the merge never
      // fires, producing a half-sum instead of the total.
      if (!src.empty() && !dst.empty()) {
        int src_id = Find(src);
        if (src_id >= 0 && class_partial_[src_id]) {
          if (PromotePartial(dst)) {
            changed.push_back(dst);
          }
        }
      }
    }
    // axis=1: naturally row-partitioned, no constraint. Partial
    // propagation for axis=1 is not handled (a partial [M,1] source
    // broadcasting to [M,N] per vid is an unusual pattern; the
    // same-shape and axis=0 paths cover the common cases).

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
      if (PromotePartial(out)) {
        changed.push_back(out);
      }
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

  const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers_;
  const std::vector<OpRecord> &ops_;
  arith::Analyzer *analyzer_;

  std::unordered_map<std::string, int> class_of_;
  std::vector<ClassInfo> classes_;
  std::vector<bool> class_width_full_;
  std::vector<bool> class_partial_;
  std::set<std::string> dim_one_; // per-buffer, NOT class-level

  std::unordered_map<std::string, std::vector<size_t>> buffer_ops_;
  std::deque<size_t> op_worklist_;
  std::set<size_t> op_pending_;
};

} // namespace

// --------------------------------------------------------------------------

PrimFunc RunVidDistributionAnalysis(PrimFunc f) {
  arith::Analyzer analyzer;
  auto is_ub = [](const Buffer &b) { return IsUbBuffer(b); };

  StatementCollector collector(is_ub);
  collector(f->body);

  DistributionSolver solver(collector.ub_buffers, collector.ops, &analyzer);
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
