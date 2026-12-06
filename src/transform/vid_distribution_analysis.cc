// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_distribution_analysis.cc
 * \brief Layer 1: VID storage layout analysis.
 *
 * A dependency-graph constraint solver producing the
 * VidStorageLayoutPlan: the STATIC PHYSICAL layout of every UB buffer
 * at threads=2 (row-split / full-width / full-local / index-driven).
 * It says nothing about the runtime data relationship between the vids
 * (replicated / partitioned / partial): that is solved by the layer-2
 * VidValueFlow analysis in vid_value_flow_analysis.cc.
 *
 * The solver:
 *
 *  1. Collects UB buffers and the ops that produce/consume them
 *     (tile elementwise, broadcast, copy, reduce). Constant branch
 *     conditions are folded (true -> unconditional, false -> dead arm
 *     dropped) and provably-zero-extent loops are skipped, so dead
 *     code never contributes layout constraints.
 *  2. Builds equivalence classes over a union-find: a same-shape
 *     broadcast (copy semantics), a UB->UB copy and a tile op couple
 *     their buffers into one class (a halved destination fed by a
 *     full-width source corrupts the halved size, and vice versa).
 *  3. Uses an op-level worklist: all ops are seeded; when a buffer's
 *     class state changes (promotion or merge), every op referencing
 *     ANY member of that class is re-enqueued; only actual state
 *     changes re-enqueue.
 *
 * Layout rules:
 *  - Default: kRowSplit (each vid owns half of the first dimension;
 *    GM accesses carry a vid offset).
 *  - First dimension provably 1: kFullLocal.
 *  - Broadcast axis=0 with a [1,·] source: the source is promoted
 *    kFullWidth (each vid broadcasts its own copy), and the
 *    destination is promoted kFullWidth as well: whether the source
 *    holds identical data (replicated) or per-vid contributions
 *    (partial) is a layer-2 fact, and the destination must be full
 *    width for the partial case's cross-vid merge; for the replicated
 *    case a full-width idempotent store is equally correct.
 *  - reduce(dim=0) output: kFullWidth. Each vid reduces its own row
 *    segment into a full-width slot; the allocation must NOT be
 *    halved (the layer-2 merge or the replicated-store decision
 *    depends on the full region).
 *  - GM->UB gather (inner UB index buffers): the destination and the
 *    index buffers are promoted kFullWidth.
 *
 * Termination: state changes are monotone (width_full only goes
 * false->true; dim_one is set once per buffer). Union strictly
 * decreases the class count. Each state change or union triggers a
 * bounded number of op re-enqueues. Total op executions <=
 * (2*|classes| + |buffers| + |classes|) x |ops|, which is finite.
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
  static const std::set<std::string> tile_ops = {
      "tl.ascend_add",        "tl.ascend_adds",   "tl.ascend_mul",
      "tl.ascend_muls",       "tl.ascend_sub",    "tl.ascend_subs",
      "tl.ascend_div",        "tl.ascend_divs",   "tl.ascend_max",
      "tl.ascend_maxs",       "tl.ascend_min",    "tl.ascend_mins",
      "tl.ascend_bitwise_and", "tl.ascend_bitwise_or",
      "tl.ascend_exp",        "tl.ascend_ln",     "tl.ascend_abs",
      "tl.ascend_reciprocal", "tl.ascend_sqrt",   "tl.ascend_rsqrt",
      "tl.ascend_relu",       "tl.ascend_bitwise_not",
      "tl.ascend_leaky_relu", "tl.ascend_axpy",
      "tl.ascend_bitwise_lshifts", "tl.ascend_bitwise_rshift",
      "tl.ascend_compare",    "tl.ascend_compare_scalar",
      "tl.ascend_sin",        "tl.ascend_cos",    "tl.ascend_fill",
      "tl.ascend_cast",       "tl.ascend_mul_add_dst",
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

  void VisitStmt_(const ForNode *op) final {
    // A provably-zero-extent loop never executes: its ops contribute
    // no layout constraints.
    if (const IntImmNode *extent = op->extent.as<IntImmNode>()) {
      if (extent->value == 0) {
        return;
      }
    }
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const IfThenElseNode *op) final {
    // Constant conditions are folded: true -> the then arm is
    // unconditional; false -> the then arm is dead.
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
    this->VisitStmt(op->then_case);
    if (op->else_case.defined()) {
      this->VisitStmt(op->else_case.value());
    }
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

class LayoutSolver {
public:
  LayoutSolver(
      const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual>
          &buffers,
      const std::vector<OpRecord> &ops, arith::Analyzer *analyzer)
      : buffers_(buffers), ops_(ops), analyzer_(analyzer) {
    for (const Buffer &b : buffers) {
      int id = static_cast<int>(classes_.size());
      class_of_[b->name] = id;
      classes_.push_back({id, {b->name}});
      class_width_full_.push_back(false);
    }
    BuildBufferOpIndex();
  }

  VidStorageLayoutPlan Solve() {
    for (size_t i = 0; i < ops_.size(); ++i) {
      ScheduleOp(i);
    }
    while (!op_worklist_.empty()) {
      size_t op_idx = op_worklist_.front();
      op_worklist_.pop_front();
      op_pending_.erase(op_idx);
      ApplyConstraint(ops_[op_idx]);
    }

    VidStorageLayoutPlan plan;
    for (const auto &kv : class_of_) {
      int id = kv.second;
      while (classes_[id].parent != id) {
        id = classes_[id].parent;
      }
      plan.Set(kv.first, Compose(kv.first, id));
    }
    return plan;
  }

private:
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

  // ------------------------------------------------------------------
  // Op-level worklist.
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
      // tl.ascend_fill passes the template string first: its
      // destination is args[1].
      const OpNode *call_op = rec.call->op.as<OpNode>();
      const bool is_fill = call_op && call_op->name == "tl.ascend_fill";
      names.push_back(
          UbNameFromAccessPtr(is_fill ? rec.call->args[1] : rec.call->args[0]));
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
  // Layout constraints.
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
    const OpNode *call_op = op->op.as<OpNode>();
    const bool is_fill = call_op && call_op->name == "tl.ascend_fill";
    std::string dst =
        UbNameFromAccessPtr(is_fill ? op->args[1] : op->args[0]);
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
    std::vector<std::string> changed;
    for (const std::string &in : ub_operands) {
      if (Union(dst, in)) {
        changed.push_back(dst);
      }
    }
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
      // Copy semantics: the sides share one layout class.
      if (!src.empty() && !dst.empty()) {
        if (Union(src, dst)) {
          changed.push_back(src);
          changed.push_back(dst);
        }
      }
    } else if (axis == 0 && src_e0->value == 1 && dst_e0->value > 1) {
      // The broadcast source must be full-width on every vid, and so
      // must the destination: whether the source is replicated data
      // (idempotent full-width store) or per-vid contributions
      // (cross-vid merge) is a layer-2 fact; both require a
      // full-width destination.
      if (!src.empty()) {
        if (PromoteFull(src)) {
          changed.push_back(src);
        }
      }
      if (!dst.empty()) {
        if (PromoteFull(dst)) {
          changed.push_back(dst);
        }
      }
    } else if (!src.empty() && !dst.empty()) {
      // axis=1 (row-aligned) with a full-width source: the
      // destination must also keep the full width (the source may
      // hold per-vid contributions whose broadcast merge requires it).
      int src_id = Find(src);
      if (src_id >= 0 && class_width_full_[src_id]) {
        if (PromoteFull(dst)) {
          changed.push_back(dst);
        }
      }
    }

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

    for (const Buffer &b : {src_load->buffer, dst_load->buffer}) {
      if (buffers_.count(b) > 0 && FirstDimIsOne(b->name)) {
        if (dim_one_.insert(b->name).second) {
          changed.push_back(b->name);
        }
      }
    }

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
      // A dim=0 reduction output is FULL WIDTH: each vid reduces its
      // own row segment into the full logical region (the layer-2
      // analysis decides whether the writeback is a cross-vid merge
      // or an idempotent replicated store — both require the full
      // region, and the allocation must never be halved).
      if (PromoteFull(out)) {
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

  VidStorageLayout Compose(const std::string &buffer, int root_id) {
    if (dim_one_.count(buffer) > 0) {
      return VidStorageLayout::kFullLocal;
    }
    if (class_width_full_[root_id]) {
      return VidStorageLayout::kFullWidth;
    }
    return VidStorageLayout::kRowSplit;
  }

  const std::unordered_set<Buffer, ObjectPtrHash, ObjectPtrEqual> &buffers_;
  const std::vector<OpRecord> &ops_;
  arith::Analyzer *analyzer_;

  std::unordered_map<std::string, int> class_of_;
  std::vector<ClassInfo> classes_;
  std::vector<bool> class_width_full_;
  std::set<std::string> dim_one_; // per-buffer, NOT class-level

  std::unordered_map<std::string, std::vector<size_t>> buffer_ops_;
  std::deque<size_t> op_worklist_;
  std::set<size_t> op_pending_;
};

} // namespace

// --------------------------------------------------------------------------

PrimFunc RunVidStorageLayoutAnalysis(PrimFunc f) {
  arith::Analyzer analyzer;
  auto is_ub = [](const Buffer &b) { return IsUbBuffer(b); };

  StatementCollector collector(is_ub);
  collector(f->body);

  LayoutSolver solver(collector.ub_buffers, collector.ops, &analyzer);
  VidStorageLayoutPlan plan = solver.Solve();

  PrimFuncNode *fptr = f.CopyOnWrite();
  Map<String, ObjectRef> attrs_map;
  if (fptr->attrs.defined()) {
    attrs_map = fptr->attrs->dict;
  }
  attrs_map.Set(tvm::runtime::String(kVidStorageLayoutAttr), plan.ToAttr());
  fptr->attrs = DictAttrs(attrs_map);
  return f;
}

tvm::transform::Pass VidStorageLayoutAnalysis() {
  auto pass_func = [=](PrimFunc f, IRModule m, PassContext ctx) {
    return RunVidStorageLayoutAnalysis(std::move(f));
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.VidStorageLayoutAnalysis", {});
}

TVM_REGISTER_GLOBAL("tl.transform.VidStorageLayoutAnalysis")
    .set_body_typed(VidStorageLayoutAnalysis);

} // namespace tl
} // namespace tvm
