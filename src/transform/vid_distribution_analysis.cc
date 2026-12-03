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
 *  3. Applies per-op constraint rules that promote class semantics
 *     upward on a four-state lattice:
 *
 *       kSplitDefault  ->  kReplicated  ->  kPartial  (join for reduce)
 *            |                |
 *            v                v
 *       kFullLocal       kFullLocal
 *
 *     kFullLocal (first dimension one) is a terminal refinement that
 *     applies to both split and replicated states: it means the buffer
 *     has no parallelizable rows, so the transform keeps it at full
 *     width but distinguishes it from kReplicated (which guarantees
 *     both vids compute identical data).
 *
 *  4. Uses a real worklist: constraint applications that actually change
 *     state push the affected buffer back onto the queue; unchanged
 *     applications are free. Monotonicity (the lattice has no cycles
 *     and the union-find only shrinks) guarantees termination without
 *     any iteration cap.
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

// --------------------------------------------------------------------------
// Small utilities shared by the solver stages.
// --------------------------------------------------------------------------

bool IsUbBuffer(const Buffer &buffer) {
  if (buffer->data->type_annotation.defined()) {
    if (const auto *ptr_type = buffer->data->type_annotation.as<PointerTypeNode>()) {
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
  static const std::set<std::string> tile_ops = {
      "tl.ascend_add",     "tl.ascend_adds",        "tl.ascend_mul",
      "tl.ascend_muls",    "tl.ascend_sub",         "tl.ascend_subs",
      "tl.ascend_div",     "tl.ascend_divs",        "tl.ascend_max",
      "tl.ascend_maxs",    "tl.ascend_min",         "tl.ascend_mins",
      "tl.ascend_bitwise_and", "tl.ascend_bitwise_or",
      "tl.ascend_exp",     "tl.ascend_ln",          "tl.ascend_abs",
      "tl.ascend_reciprocal", "tl.ascend_sqrt",     "tl.ascend_rsqrt",
      "tl.ascend_relu",    "tl.ascend_bitwise_not",
      "tl.ascend_leaky_relu", "tl.ascend_axpy",
      "tl.ascend_bitwise_lshifts", "tl.ascend_bitwise_rshift",
      "tl.ascend_compare", "tl.ascend_compare_scalar",
      "tl.ascend_sin",     "tl.ascend_cos",         "tl.ascend_fill",
      "tl.ascend_cast",    "tl.ascend_mul_add_dst", "tl.ascend_silu"};
  return tile_ops.count(name) > 0;
}

// --------------------------------------------------------------------------
// Statement collector.
// --------------------------------------------------------------------------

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
// The constraint solver.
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
      semantics_.push_back(SemState());
    }
    // Map each buffer to the ops that reference it (for the worklist).
    BuildBufferOpIndex();
  }

  VidDistributionPlan Solve() {
    // Seed the worklist with every buffer: each will have its initial
    // constraints applied at least once. Constraint applications that
    // actually change state (promote semantics, merge classes, or set
    // first-dim-one) push all buffers of the affected classes back onto
    // the queue; unchanged applications are free.
    for (const auto &kv : class_of_) {
      worklist_.push_back(kv.first);
    }

    size_t iterations = 0;
    while (!worklist_.empty()) {
      std::string buffer = worklist_.front();
      worklist_.pop_front();
      ++iterations;
      // Termination: each buffer is re-enqueued only when the state of
      // its class actually changed. The lattice is monotone (no
      // demotion) and the union-find only shrinks (finite merges), so
      // the total number of re-enqueues is bounded. A soft cap guards
      // against implementation bugs; it is NOT part of the algorithm.
      if (iterations > ops_.size() * buffers_.size() * 4 + 64) {
        LOG(FATAL)
            << "[vid_distribution] solver re-enqueued buffer '" << buffer
            << "' beyond the theoretical bound; the constraint graph is "
               "inconsistent (implementation bug)";
      }
      ApplyConstraintsFor(buffer);
    }

    VidDistributionPlan plan;
    for (const auto &kv : class_of_) {
      plan.Set(kv.first, ToVidDistribution(semantics_[kv.second]));
    }
    return plan;
  }

 private:
  // Four-state lattice:
  //
  //   width:   split < full   (replicated)
  //   partial: none  < partial (dim=0 reduce output)
  //   dim_one: false < true   (first dimension provably 1)
  //
  // kFullLocal = width:full + !identical  (no rows to split; both vids
  // compute the same single row but it is not a replicated data copy).
  // kReplicated = width:full + identical  (both vids hold a full copy).
  // kIndexDriven is a GM workspace domain concept; UB buffers never get
  // it from this solver.
  struct SemState {
    bool width_full = false;   // false = split, true = full-width
    bool partial = false;      // dim=0 reduce output
    bool dim_one = false;      // first dimension is 1

    bool operator==(const SemState &o) const {
      return width_full == o.width_full && partial == o.partial &&
             dim_one == o.dim_one;
    }
  };

  struct ClassInfo {
    int parent;
    std::vector<std::string> members;
  };

  // ------------------------------------------------------------------
  // Union-find with state merge.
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

  // Merge two classes. Returns true when a merge actually occurred.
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
    // Merge semantics: full if either is full, partial if either is
    // partial, dim_one if either is dim_one.
    SemState &sa = semantics_[ia];
    const SemState &sb = semantics_[ib];
    sa.width_full = sa.width_full || sb.width_full;
    sa.partial = sa.partial || sb.partial;
    sa.dim_one = sa.dim_one || sb.dim_one;
    return true;
  }

  // Promote a buffer's class. Returns true when semantics changed.
  bool PromoteFull(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0 || semantics_[id].width_full) {
      return false;
    }
    semantics_[id].width_full = true;
    return true;
  }

  bool PromotePartial(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0 || semantics_[id].partial) {
      return false;
    }
    semantics_[id].partial = true;
    return true;
  }

  bool PromoteDimOne(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0 || semantics_[id].dim_one) {
      return false;
    }
    semantics_[id].dim_one = true;
    return true;
  }

  static VidDistribution ToVidDistribution(const SemState &s) {
    if (s.partial) {
      return VidDistribution::kPartialReduction;
    }
    if (s.dim_one) {
      return VidDistribution::kFullLocal;
    }
    if (s.width_full) {
      return VidDistribution::kReplicated;
    }
    return VidDistribution::kSplit;
  }

  // ------------------------------------------------------------------
  // Worklist infrastructure: map each buffer to the ops referencing it.
  // ------------------------------------------------------------------

  void BuildBufferOpIndex() {
    for (size_t i = 0; i < ops_.size(); ++i) {
      const OpRecord &rec = ops_[i];
      auto names = ExtractOpBufferNames(rec);
      for (const std::string &n : names) {
        buffer_ops_[n].push_back(i);
      }
    }
  }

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
      // Gather indices reference inner UB buffers too.
      for (const std::string &inner : InnerUbNamesFromRegionArg(rec.call->args[0])) {
        names.push_back(inner);
      }
      for (const std::string &inner : InnerUbNamesFromRegionArg(rec.call->args[1])) {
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
    // Remove empty names.
    names.erase(std::remove_if(names.begin(), names.end(),
                               [](const std::string &n) { return n.empty(); }),
                names.end());
    return names;
  }

  // Apply all constraints that reference the given buffer. Any state
  // change re-enqueues the affected class members.
  void ApplyConstraintsFor(const std::string &buffer) {
    auto it = buffer_ops_.find(buffer);
    if (it == buffer_ops_.end()) {
      return;
    }
    for (size_t op_idx : it->second) {
      ApplyConstraint(ops_[op_idx]);
    }
    // First-dim-one is a buffer property, not an op constraint.
    if (FirstDimIsOne(buffer)) {
      if (PromoteDimOne(buffer)) {
        ReenqueueClass(buffer);
      }
    }
  }

  void ReenqueueClass(const std::string &buffer) {
    int id = Find(buffer);
    if (id < 0) {
      return;
    }
    for (const std::string &m : classes_[id].members) {
      if (m != buffer) {
        worklist_.push_back(m);
      }
    }
  }

  // ------------------------------------------------------------------
  // Buffer name extraction helpers.
  // ------------------------------------------------------------------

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

  std::vector<std::string> InnerUbNamesFromRegionArg(
      const PrimExpr &region_arg) const {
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
  // Per-op constraint rules. Each returns true when state changed (the
  // caller re-enqueues through ReenqueueClass).
  // ------------------------------------------------------------------

  bool ApplyConstraint(const OpRecord &rec) {
    switch (rec.kind) {
    case OpRecord::kTileOp:
      return ApplyTileOp(rec.call);
    case OpRecord::kBroadcast:
      return ApplyBroadcast(rec.call);
    case OpRecord::kCopy:
      return ApplyCopy(rec.call);
    case OpRecord::kReduce:
      return ApplyReduce(rec.call);
    }
    return false;
  }

  bool ApplyTileOp(const CallNode *op) {
    std::string dst = UbNameFromAccessPtr(op->args[0]);
    if (dst.empty()) {
      return false;
    }
    bool changed = false;
    for (size_t i = 1; i + 1 < op->args.size(); ++i) {
      std::string in = UbNameFromAccessPtr(op->args[i]);
      if (!in.empty()) {
        if (Union(dst, in)) {
          changed = true;
        }
      }
    }
    if (FirstDimIsOne(dst)) {
      if (PromoteDimOne(dst)) {
        changed = true;
      }
    }
    if (changed) {
      ReenqueueClass(dst);
    }
    return changed;
  }

  bool ApplyBroadcast(const CallNode *op) {
    const auto *tmpl = op->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return false;
    }
    const size_t dim_index = op->args[3].as<CallNode>() != nullptr ? 4 : 3;
    const auto *dim_imm = op->args[dim_index].as<IntImmNode>();
    if (dim_imm == nullptr || dim_imm->value < 1) {
      return false;
    }
    const int64_t dim = dim_imm->value;
    const size_t src_extent_index = dim_index + 1 + dim;
    if (op->args.size() <= src_extent_index) {
      return false;
    }
    const auto *src_e0 = op->args[src_extent_index].as<IntImmNode>();
    const auto *dst_e0 = op->args[dim_index + 1].as<IntImmNode>();
    if (src_e0 == nullptr || dst_e0 == nullptr) {
      return false;
    }
    const int axis = ParseTemplateInt(GetRef<StringImm>(tmpl), 2);
    const bool same_shape = src_e0->value == dst_e0->value;

    std::string src = UbNameFromAccessPtr(op->args[2]);
    std::string dst = UbNameFromAccessPtr(op->args[1]);
    bool changed = false;

    if (same_shape) {
      if (!src.empty() && !dst.empty()) {
        if (Union(src, dst)) {
          changed = true;
        }
      }
    } else if (axis == 0 && src_e0->value == 1 && dst_e0->value > 1) {
      if (!src.empty()) {
        if (PromoteFull(src)) {
          changed = true;
        }
      }
    }
    // axis=1 broadcast: naturally row-partitioned, no constraint.

    for (const std::string *name : {&src, &dst}) {
      if (!name->empty() && FirstDimIsOne(*name)) {
        if (PromoteDimOne(*name)) {
          changed = true;
        }
      }
    }
    if (changed) {
      ReenqueueClass(src.empty() ? dst : src);
    }
    return changed;
  }

  bool ApplyCopy(const CallNode *op) {
    const CallNode *src_region = op->args[0].as<CallNode>();
    const CallNode *dst_region = op->args[1].as<CallNode>();
    if (src_region == nullptr || dst_region == nullptr) {
      return false;
    }
    BufferLoad src_load = ExtractLoadFromRegion(GetRef<Call>(src_region));
    BufferLoad dst_load = ExtractLoadFromRegion(GetRef<Call>(dst_region));
    if (!src_load.defined() || !dst_load.defined()) {
      return false;
    }
    const bool src_is_ub = buffers_.count(src_load->buffer) > 0;
    const bool dst_is_ub = buffers_.count(dst_load->buffer) > 0;
    bool changed = false;

    if (src_is_ub && dst_is_ub) {
      if (Union(src_load->buffer->name, dst_load->buffer->name)) {
        changed = true;
      }
    } else if (!src_is_ub && dst_is_ub) {
      // GM -> UB gather: the destination must be full-width if the GM
      // indices reference UB loads (both vids need identical indices).
      auto inner = InnerUbNamesFromRegionArg(GetRef<Call>(src_region));
      if (!inner.empty()) {
        if (PromoteFull(dst_load->buffer->name)) {
          changed = true;
        }
        for (const std::string &n : inner) {
          if (PromoteFull(n)) {
            changed = true;
          }
        }
      }
    }
    // UB -> GM gather: the source provides the index table.
    if (src_is_ub) {
      auto inner = InnerUbNamesFromRegionArg(GetRef<Call>(dst_region));
      if (!inner.empty()) {
        if (PromoteFull(src_load->buffer->name)) {
          changed = true;
        }
        for (const std::string &n : inner) {
          if (PromoteFull(n)) {
            changed = true;
          }
        }
      }
    }

    for (const Buffer &b : {src_load->buffer, dst_load->buffer}) {
      if (buffers_.count(b) > 0 && FirstDimIsOne(b->name)) {
        if (PromoteDimOne(b->name)) {
          changed = true;
        }
      }
    }
    if (changed) {
      ReenqueueClass(src_load->buffer->name);
    }
    return changed;
  }

  bool ApplyReduce(const CallNode *op) {
    const auto *tmpl = op->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return false;
    }
    const int dim = ParseTemplateInt(GetRef<StringImm>(tmpl), 3);
    std::string out = UbNameFromAccessPtr(op->args[1]);
    if (out.empty()) {
      return false;
    }
    bool changed = false;
    if (dim == 0) {
      if (PromotePartial(out)) {
        changed = true;
      }
    }
    if (FirstDimIsOne(out)) {
      if (PromoteDimOne(out)) {
        changed = true;
      }
    }
    if (changed) {
      ReenqueueClass(out);
    }
    return changed;
  }

  const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers_;
  const std::vector<OpRecord> &ops_;
  arith::Analyzer *analyzer_;

  std::unordered_map<std::string, int> class_of_;
  std::vector<ClassInfo> classes_;
  std::vector<SemState> semantics_;
  std::unordered_map<std::string, std::vector<size_t>> buffer_ops_;
  std::deque<std::string> worklist_;
};

}  // namespace

// --------------------------------------------------------------------------
// Pass registration.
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

}  // namespace tl
}  // namespace tvm
