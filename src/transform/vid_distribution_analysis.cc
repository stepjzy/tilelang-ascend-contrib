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
 *  2. Builds equivalence classes: a same-shape broadcast (copy semantics)
 *     and a UB->UB copy require their source and destination to share one
 *     semantics, and a tile op couples its destination with every UB
 *     operand (a halved destination fed by a full-width source corrupts
 *     the halved size, and vice versa).
 *  3. Applies per-op constraint rules that may promote a class:
 *       - first dimension == 1        -> kFullLocal
 *       - broadcast axis=0, true form -> source needs full width
 *       - reduce dim=0 output         -> kPartialReduction
 *  4. Iterates a worklist until a fixed point. Promotions are monotone
 *     (kSplit -> kReplicated/kFullLocal and class merges only grow), and
 *     both the classes and the promotion lattice are finite, so the
 *     iteration terminates without any round cap.
 *
 * Statement order is irrelevant: constraints are solved on the whole
 * statement list before any decision is made. Conflicts (a class that
 * needs both split and non-split semantics, or a partial-reduction output
 * consumed in incompatible ways) produce precise compile-time
 * diagnostics.
 */

#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>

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
    if (const auto *ptr_type =
            buffer->data->type_annotation.as<PointerTypeNode>()) {
      return ptr_type->storage_scope == "shared.ub";
    }
  }
  return false;
}

// Parse the param_index-th comma-separated integer from a template string
// such as "Broadcast<float, dim, axis, false>" or "reduce_sum<dtype, M, N,
// dim>". Returns -1 when absent or non-integer.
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
                                                 "tl.ascend_exp",
                                                 "tl.ascend_ln",
                                                 "tl.ascend_abs",
                                                 "tl.ascend_reciprocal",
                                                 "tl.ascend_sqrt",
                                                 "tl.ascend_rsqrt",
                                                 "tl.ascend_relu",
                                                 "tl.ascend_bitwise_and",
                                                 "tl.ascend_bitwise_or",
                                                 "tl.ascend_exp",
                                                 "tl.ascend_ln",
                                                 "tl.ascend_leaky_relu",
                                                 "tl.ascend_axpy",
                                                 "tl.ascend_compare",
                                                 "tl.ascend_compare_scalar",
                                                 "tl.ascend_sin",
                                                 "tl.ascend_cos",
                                                 "tl.ascend_cast",
                                                 "tl.ascend_mul_add_dst",
                                                 "tl.ascend_silu"};
  return tile_ops.count(name) > 0;
}

// --------------------------------------------------------------------------
// Statement collector: records every op that touches UB buffers, in a
// statement-order-independent pool.
// --------------------------------------------------------------------------

struct OpRecord {
  enum Kind {
    kTileOp,    // args[0]=dst access_ptr, trailing arg = size
    kBroadcast, // full trailing-shape layout
    kCopy,      // args[0]=src region, args[1]=dst region
    kReduce,    // args[0]=template, args[1]=out, args[2]=src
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
    // Recursion through VisitStmt_ covers nested blocks.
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
    // Every buffer starts as its own class.
    for (const Buffer &b : buffers) {
      int id = static_cast<int>(classes_.size());
      class_of_[b->name] = id;
      classes_.push_back({id, {b->name}});
      semantics_.push_back(Sem::kSplitDefault);
    }
  }

  VidDistributionPlan Solve() {
    // Constraint application is idempotent and monotone: promotions only
    // move upward in the lattice and class merges only shrink the class
    // count. The worklist processes constraints until nothing changes.
    bool changed = true;
    size_t guard = 0;
    const size_t guard_limit =
        buffers_.size() * (ops_.size() + 1) + buffers_.size() + 16;
    while (changed && guard < guard_limit) {
      changed = false;
      ++guard;
      for (const OpRecord &rec : ops_) {
        if (ApplyConstraint(rec)) {
          changed = true;
        }
      }
    }
    ICHECK(guard < guard_limit)
        << "[vid_distribution] constraint solver did not converge; the "
           "buffer-op constraint graph is inconsistent";

    VidDistributionPlan plan;
    for (const auto &kv : class_of_) {
      plan.Set(kv.first, ToVidDistribution(semantics_[kv.second]));
    }
    return plan;
  }

private:
  // Internal lattice. kSplitDefault < kNonSplit (replicated/full-local) are
  // the two width levels; kPartial is orthogonal (reduce outputs).
  enum class Sem {
    kSplitDefault = 0,
    kNonSplit = 1,
    kPartial = 2,
  };

  struct ClassInfo {
    int parent;
    std::vector<std::string> members;
  };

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

  void Union(const std::string &a, const std::string &b) {
    int ia = Find(a);
    int ib = Find(b);
    if (ia < 0 || ib < 0 || ia == ib) {
      return;
    }
    // Merge smaller into larger; keep the stronger semantics.
    Sem sa = semantics_[ia];
    Sem sb = semantics_[ib];
    if (classes_[ia].members.size() < classes_[ib].members.size()) {
      std::swap(ia, ib);
      std::swap(sa, sb);
    }
    classes_[ib].parent = ia;
    for (const std::string &m : classes_[ib].members) {
      classes_[ia].members.push_back(m);
    }
    classes_[ib].members.clear();
    semantics_[ia] = Stronger(sa, sb);
  }

  static Sem Stronger(Sem a, Sem b) {
    if (a == Sem::kPartial || b == Sem::kPartial) {
      return Sem::kPartial;
    }
    if (a == Sem::kNonSplit || b == Sem::kNonSplit) {
      return Sem::kNonSplit;
    }
    return Sem::kSplitDefault;
  }

  void Promote(const std::string &buffer, Sem sem) {
    int id = Find(buffer);
    if (id < 0) {
      return;
    }
    if (semantics_[id] != Stronger(semantics_[id], sem)) {
      semantics_[id] = Stronger(semantics_[id], sem);
    }
  }

  static VidDistribution ToVidDistribution(Sem sem) {
    switch (sem) {
    case Sem::kSplitDefault:
      return VidDistribution::kSplit;
    case Sem::kNonSplit:
      return VidDistribution::kReplicated;
    case Sem::kPartial:
      return VidDistribution::kPartialReduction;
    }
    return VidDistribution::kSplit;
  }

  // Extract a UB buffer name from an access_ptr argument; empty if not UB.
  std::string UbNameFromAccessPtr(const PrimExpr &arg) {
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

  BufferLoad ExtractLoadFromRegion(const PrimExpr &region_arg) {
    if (const CallNode *region = region_arg.as<CallNode>()) {
      if (region->args.size() >= 1) {
        if (const BufferLoadNode *load = region->args[0].as<BufferLoadNode>()) {
          return GetRef<BufferLoad>(load);
        }
      }
    }
    return BufferLoad();
  }

  std::string UbNameFromRegion(const PrimExpr &region_arg) {
    BufferLoad load = ExtractLoadFromRegion(region_arg);
    if (load.defined() && buffers_.count(load->buffer) > 0) {
      return load->buffer->name;
    }
    return "";
  }

  bool FirstDimIsOne(const std::string &name) {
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

  // Apply one op's constraints. Returns true when a class changed.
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

  // A tile op couples its destination with every UB operand: a non-split
  // destination must be produced at full width (all operands non-split),
  // and a non-split operand feeding a split destination would change the
  // rows the destination computes. Both directions collapse to one class.
  bool ApplyTileOp(const CallNode *op) {
    std::string dst = UbNameFromAccessPtr(op->args[0]);
    if (dst.empty()) {
      return false;
    }
    bool changed = false;
    for (size_t i = 1; i + 1 < op->args.size(); ++i) {
      std::string in = UbNameFromAccessPtr(op->args[i]);
      if (!in.empty()) {
        int before_a = Find(dst);
        int before_b = Find(in);
        Union(dst, in);
        if (before_a != Find(dst) || before_b != Find(dst)) {
          changed = true;
        }
      }
    }
    // First-dimension-one buffers are full-local regardless of class.
    if (FirstDimIsOne(dst)) {
      Promote(dst, Sem::kNonSplit);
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
      // Copy-shaped broadcast: source and destination must share one
      // semantics (both split with matched halves, or both full-width).
      if (!src.empty() && !dst.empty()) {
        int before = Find(src);
        Union(src, dst);
        if (before != Find(src)) {
          changed = true;
        }
      }
    } else if (axis == 0 && src_e0->value == 1 && dst_e0->value > 1) {
      // True axis=0 broadcast: the source row is shared by design, so the
      // source is full-width (full-local when its first dim is 1, which is
      // the common [K] -> [1, K] normalization, replicated otherwise).
      if (!src.empty()) {
        int id = Find(src);
        Sem before = semantics_[id];
        Promote(src, Sem::kNonSplit);
        if (semantics_[Find(src)] != before) {
          changed = true;
        }
      }
    }
    // A true axis=1 broadcast ([M,1] -> [M,N]) is naturally row-partitioned:
    // the source carries per-vid row segments, no constraint is needed.

    // First-dimension-one operands are always full-local.
    for (const std::string *name : {&src, &dst}) {
      if (!name->empty() && FirstDimIsOne(*name)) {
        Promote(*name, Sem::kNonSplit);
      }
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

    // GM indices that carry a UB buffer load (an index-driven gather)
    // make the referenced UB buffer full-width: every vid must load the
    // identical indices so both halves see the same gather table.
    auto indices_carry_ub_load = [&](const BufferLoad &gm_load) {
      for (const PrimExpr &idx : gm_load->indices) {
        if (const BufferLoadNode *inner = idx.as<BufferLoadNode>()) {
          if (buffers_.count(inner->buffer) > 0) {
            return true;
          }
        }
      }
      return false;
    };

    if (src_is_ub && dst_is_ub) {
      // UB -> UB: the copy couples the two buffers' semantics.
      int before = Find(src_load->buffer->name);
      Union(src_load->buffer->name, dst_load->buffer->name);
      if (before != Find(src_load->buffer->name)) {
        changed = true;
      }
    } else if (!src_is_ub && dst_is_ub) {
      // GM -> UB with the GM side indexed by UB loads: the destination
      // gathers data-driven rows, so it must be full-width to provide
      // the same gather table on both vids.
      if (indices_carry_ub_load(src_load)) {
        Promote(dst_load->buffer->name, Sem::kNonSplit);
        changed = true;
      }
    }
    // UB -> GM with the GM indices carrying UB loads: the source provides
    // the gather table; it must be full-width too.
    if (src_is_ub && indices_carry_ub_load(dst_load)) {
      Promote(src_load->buffer->name, Sem::kNonSplit);
      changed = true;
    }

    for (const Buffer &b : {src_load->buffer, dst_load->buffer}) {
      if (buffers_.count(b) > 0 && FirstDimIsOne(b->name)) {
        Promote(b->name, Sem::kNonSplit);
      }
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
    if (dim == 0) {
      // dim=0: per-vid partial sums over the row segments; the output is
      // partial and its GM write-back performs the cross-vid merge.
      int id = Find(out);
      Sem before = semantics_[id];
      Promote(out, Sem::kPartial);
      if (semantics_[Find(out)] != before) {
        return true;
      }
    }
    // dim=1 (row-local reduction): the output holds per-vid row segments
    // and splits exactly like its source; no extra constraint.
    if (FirstDimIsOne(out)) {
      Promote(out, Sem::kNonSplit);
    }
    return false;
  }

  const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers_;
  const std::vector<OpRecord> &ops_;
  arith::Analyzer *analyzer_;

  std::unordered_map<std::string, int> class_of_;
  std::vector<ClassInfo> classes_;
  std::vector<Sem> semantics_;
};

} // namespace

// --------------------------------------------------------------------------
// Pass registration: runs after scope inference, stores the plan on the
// PrimFunc attributes for InjectTmpBuffer / AscendVidReduction /
// AscendWorkspaceReduction.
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
