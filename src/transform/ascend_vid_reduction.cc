// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file ascend_vid_reduction.cc
 * \brief host specialized for Ascend npu
 *
 * This pass realizes the VidStorageLayoutPlan produced by
 * VidDistributionAnalysis: every UB buffer is transformed according to its
 * assigned storage layouts (kRowSplit row-halving with GM vid offsets,
 * kFullWidth/kFullLocal full-width) plus the PER-WRITE-SITE writeback
 * decisions of the layer-2 value flow (split stores, replicated
 * stores, cross-vid sum merges with their flag handshake)
 * on the GM write-back). All decisions come from the single plan
 * attribute; the pass itself contains no per-op heuristic.
 */

#include "arith/ir_mutator_with_analyzer.h"
#include "tir/analysis/var_use_def_analysis.h"
#include "tir/transforms/ir_utils.h"

#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>
#include <tvm/tir/transform.h>
#include <tvm/tir/utils.h>

#include "../op/ascend.h"
#include "../op/builtin.h"
#include "./common/ascend_vid_reduction.h"
#include "./common/collector.h"
#include "./common/vid_distribution.h"
#include "./vid_value_flow_analysis.h"

#include <sstream>
#include <string>
#include <unordered_set>

namespace tvm {
namespace tl {

using namespace tir;
using namespace tir::transform;

namespace {

// Parse the param_index-th comma-separated integer from a template string.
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

} // namespace

class AscendVidReduction : public arith::IRMutatorWithAnalyzer {
public:
  // The legacy plan query used by InjectTmpBuffer: derived directly from
  // the vid_distribution attribute, so every pass shares one source of
  // truth. source_divisor: the reduce source halves (kSplit).
  // workspace_divisor: the injected tmp halves (its semantics follow the
  // op's destination, which is kSplit for row reductions and
  // kPartialReduction / broadcast-dependent otherwise).
  static AscendVidReductionPlan Analyze(const PrimFunc &f) {
    AscendVidReductionPlan plan;
    bool has_plan = false;
    if (f->attrs.defined()) {
      auto attrs = f->attrs->dict;
      auto it = attrs.find(String(kVidStorageLayoutAttr));
      if (it != attrs.end()) {
        VidStorageLayoutPlan dist = VidStorageLayoutPlan::FromAttr(
            Downcast<Map<String, ObjectRef>>((*it).second));
        class Visitor : public StmtExprVisitor {
        public:
          explicit Visitor(const VidStorageLayoutPlan &dist) : dist_(dist) {}
          AscendVidReductionPlan out;
          int threads_cnt = 1;
          void VisitStmt_(const AttrStmtNode *op) final {
            if (op->attr_key == tvm::tir::attr::thread_extent) {
              if (const IterVarNode *iv = op->node.as<IterVarNode>()) {
                if (iv->thread_tag == "threadIdx.x") {
                  threads_cnt = Downcast<IntImm>(op->value)->value;
                }
              }
            }
            StmtExprVisitor::VisitStmt_(op);
          }
          void VisitExpr_(const CallNode *op) final {
            if (threads_cnt != 2) {
              StmtExprVisitor::VisitExpr_(op);
              return;
            }
            if (op->op.same_as(tl::ascend_reduce())) {
              AscendVidReductionInfo info;
              const std::string src_name =
                  UbNameFromAccessPtr(op->args[2], dist_);
              if (dist_.Get(src_name) == VidStorageLayout::kRowSplit) {
                info.source_divisor = 2;
              }
              const auto *workspace = op->args[3].as<CallNode>();
              const bool has_explicit =
                  workspace && workspace->op.same_as(builtin::tvm_access_ptr());
              const std::string ws_name =
                  has_explicit ? UbNameFromAccessPtr(op->args[3], dist_) : "";
              const VidStorageLayout ws_sem =
                  dist_.Get(ws_name, /*default*/ VidStorageLayout::kRowSplit);
              if (ws_sem == VidStorageLayout::kRowSplit) {
                info.workspace_divisor = 2;
              }
              out.emplace(op, info);
            } else if (op->op.same_as(tl::ascend_broadcast())) {
              AscendVidReductionInfo info;
              const std::string dst_name =
                  UbNameFromAccessPtr(op->args[1], dist_);
              if (dst_name.empty() ||
                  dist_.Get(dst_name) == VidStorageLayout::kRowSplit) {
                // Split or GM destination: the injected tmp follows the
                // destination's halving.
                info.workspace_divisor = 2;
              }
              out.emplace(op, info);
            }
            StmtExprVisitor::VisitExpr_(op);
          }

        private:
          static std::string
          UbNameFromAccessPtr(const PrimExpr &arg,
                              const VidStorageLayoutPlan &dist) {
            if (const CallNode *call = arg.as<CallNode>()) {
              if (call->op.same_as(builtin::tvm_access_ptr()) &&
                  call->args.size() >= 2) {
                if (const VarNode *var = call->args[1].as<VarNode>()) {
                  for (const auto &kv : dist.entries()) {
                    if (kv.first == var->name_hint) {
                      return kv.first;
                    }
                  }
                }
              }
            }
            return "";
          }
          const VidStorageLayoutPlan &dist_;
        };
        Visitor visitor(dist);
        visitor(f->body);
        plan = std::move(visitor.out);
        has_plan = true;
      }
    }
    if (!has_plan) {
      // Fallback for callers that run the tmp injection without the
      // distribution analysis pass (IR-level unit tests): replicate the
      // legacy derivation so workspace sizing and arena validation keep
      // working. The full pipeline always provides the plan.
      class LegacyVisitor : public StmtExprVisitor {
      public:
        AscendVidReductionPlan out;
        int threads_cnt = 1;
        void VisitStmt_(const AttrStmtNode *op) final {
          if (op->attr_key == tvm::tir::attr::thread_extent) {
            if (const IterVarNode *iv = op->node.as<IterVarNode>()) {
              if (iv->thread_tag == "threadIdx.x") {
                threads_cnt = Downcast<IntImm>(op->value)->value;
              }
            }
          }
          StmtExprVisitor::VisitStmt_(op);
        }
        void VisitExpr_(const CallNode *op) final {
          if (threads_cnt == 2) {
            if (op->op.same_as(tl::ascend_reduce())) {
              AscendVidReductionInfo info;
              // The legacy assumption: reduce sources and injected/implicit
              // scratch follow the vid halving of the original pass.
              info.source_divisor = 2;
              info.workspace_divisor = 2;
              out.emplace(op, info);
            } else if (op->op.same_as(tl::ascend_broadcast())) {
              AscendVidReductionInfo info;
              info.workspace_divisor = 2;
              out.emplace(op, info);
            }
          }
          StmtExprVisitor::VisitExpr_(op);
        }
      };
      LegacyVisitor legacy;
      legacy(f->body);
      plan = std::move(legacy.out);
    }
    return plan;
  }

  static int ThreadsCount(const PrimFunc &f) {
    class Counter : public StmtExprVisitor {
    public:
      void VisitStmt_(const AttrStmtNode *op) final {
        if (op->attr_key == tvm::tir::attr::thread_extent) {
          if (const IterVarNode *iv = op->node.as<IterVarNode>()) {
            if (iv->thread_tag == "threadIdx.x") {
              if (const IntImmNode *v = op->value.as<IntImmNode>()) {
                threads_cnt = v->value;
              }
            }
          }
        }
        StmtExprVisitor::VisitStmt_(op);
      }
      int threads_cnt = 1;
    };
    Counter counter;
    counter(f->body);
    return counter.threads_cnt;
  }

  static PrimFunc Substitute(PrimFunc f, PassContext ctx) {
    arith::Analyzer analyzer;
    AscendVidReduction substituter(&analyzer);

    VidStorageLayoutPlan layout;
    if (f->attrs.defined()) {
      auto attrs = f->attrs->dict;
      auto it = attrs.find(String(kVidStorageLayoutAttr));
      if (it != attrs.end()) {
        layout = VidStorageLayoutPlan::FromAttr(
            Downcast<Map<String, ObjectRef>>((*it).second));
      }
    }
    substituter.layout_ = layout;

    // Layer 2: value flow + per-write-site writeback decisions on the
    // UNMUTATED IR (the copy CallNodes matched during the mutation
    // below are the same objects solved here).
    int threads_cnt = ThreadsCount(f);
    VidValueFlowResult flow = SolveVidValueFlow(f, layout, threads_cnt);
    substituter.writebacks_ = flow.writebacks;
    if (threads_cnt > 1 && flow.needs_merge_flag) {
      substituter.merge_flag_id_ = AllocateMergeFlagIdStatic(f->body);
    }

    PrimFuncNode *fptr = f.CopyOnWrite();
    fptr->body = substituter.VisitStmt(f->body);
    return f;
  }

private:
  using arith::IRMutatorWithAnalyzer::IRMutatorWithAnalyzer;

  Var vid_;
  int threads_cnt_ = 1;
  PrimExpr block_extents_[3] = {PrimExpr(), PrimExpr(), PrimExpr()};

  VidStorageLayoutPlan layout_;

  // Layer-2 per-write-site writeback decisions, keyed by the
  // un-mutated tl.ascend_copy CallNodes.
  VidWritebackPlan writebacks_;

  // The map of buffers that are actually halved (kRowSplit semantics). Built
  // from the plan as blocks are visited.
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      origin_to_new_buffer_;

  // GM buffers that gained a vid offset from a split UB store.
  std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
      gm_buffer_offset_info_;

  std::vector<std::pair<Var, PrimExpr>> current_loops_;

  // Cross-vid merge flag id for partial-reduction write-backs.
  int merge_flag_id_ = -1;
  int merge_injected_cnt_ = 0;

  // ------------------------------------------------------------------
  // Plan queries.
  // ------------------------------------------------------------------

  VidStorageLayout Semantics(const Buffer &buffer) const {
    return layout_.Get(buffer->name);
  }

  bool IsSplit(const Buffer &buffer) const {
    return Semantics(buffer) == VidStorageLayout::kRowSplit;
  }

  // Full-width layouts: the allocation keeps its original size and GM
  // accesses stay at offset 0. NOTE: this is a PHYSICAL fact only —
  // whether the two vids hold identical data is a layer-2 value state.
  bool IsFullWidth(const Buffer &buffer) const {
    VidStorageLayout sem = Semantics(buffer);
    return sem == VidStorageLayout::kFullWidth ||
           sem == VidStorageLayout::kFullLocal ||
           sem == VidStorageLayout::kIndexDriven;
  }

  // Idempotent stores: full-width layouts whose contents are decided
  // per-write-site by the layer-2 writeback plan (kReplicatedStore).
  // Merge sites (kMergeAdd) expand into the cross-vid handshake.
  bool IsIdempotentStore(const Buffer &buffer) const {
    return IsFullWidth(buffer);
  }

  // Scan the body for explicit set/wait cross flag calls and return a
  // free id in the 8-10 band (0-7 overlap the AscendSyncInsert event
  // rotation). Combines CV's auto cross flags (allocated from 0 upward)
  // cannot conflict: the injection happens after this pass, reads the
  // same IR, and this function's explicit ids guide the reservation.
  static int AllocateMergeFlagIdStatic(const Stmt &body) {
    class ExplicitFlagCollector : public StmtExprVisitor {
    public:
      std::set<int> used;
      void VisitExpr_(const CallNode *op) final {
        const OpNode *call_op = op->op.as<OpNode>();
        if (call_op != nullptr) {
          int flag_index = -1;
          if (call_op->name == "tl.ascend_set_cross_flag") {
            flag_index = 1;
          } else if (call_op->name == "tl.ascend_wait_cross_flag") {
            flag_index = 0;
          }
          if (flag_index >= 0 &&
              static_cast<int>(op->args.size()) > flag_index) {
            if (const IntImmNode *flag =
                    op->args[flag_index].as<IntImmNode>()) {
              used.insert(static_cast<int>(flag->value));
            }
          }
        }
        StmtExprVisitor::VisitExpr_(op);
      }
    };

    ExplicitFlagCollector collector;
    collector(body);
    for (int id = 10; id >= 8; --id) {
      if (collector.used.count(id) == 0) {
        return id;
      }
    }
    // All three ids occupied: fail with a precise diagnostic rather than
    // risking a silent conflict.
    LOG(FATAL) << "[ascend_vid_reduction] no free cross-core flag id in "
                  "the 8-10 band for the partial-reduction merge; explicit "
                  "flags occupy all three. Reduce explicit flag usage or "
                  "use threads=1.";
    return -1;
  }

  bool IsUbBuffer(const Buffer &buffer) const {
    if (buffer->data->type_annotation.defined()) {
      if (const auto *ptr_type =
              buffer->data->type_annotation.as<PointerTypeNode>()) {
        return ptr_type->storage_scope == "shared.ub";
      }
    }
    return false;
  }

  // ------------------------------------------------------------------
  // Halving helpers.
  // ------------------------------------------------------------------

  Buffer ModifyBufferShape(const Buffer &buffer) {
    if (buffer->shape.empty()) {
      return buffer;
    }
    ObjectPtr<BufferNode> new_buffer = make_object<BufferNode>(*buffer.get());
    new_buffer->shape = ModifyExtents(buffer->shape);
    return Buffer(new_buffer);
  }

  Array<PrimExpr> ModifyExtents(const Array<PrimExpr> &extents) {
    if (extents.empty()) {
      return extents;
    }
    Array<PrimExpr> new_extents;
    for (size_t i = 0; i < extents.size(); i++) {
      if (i == 0) {
        PrimExpr first_extent = analyzer_->Simplify(extents[i]);
        if (const IntImmNode *int_imm = first_extent.as<IntImmNode>()) {
          int64_t new_value = int_imm->value / 2;
          if (new_value < 1) {
            new_value = 1;
          }
          new_extents.push_back(IntImm(first_extent.dtype(), new_value));
        } else {
          new_extents.push_back(indexdiv(first_extent, 2));
        }
      } else {
        new_extents.push_back(VisitExpr(extents[i]));
      }
    }
    return new_extents;
  }

  // ------------------------------------------------------------------
  // Statement transformations.
  // ------------------------------------------------------------------

  Stmt VisitStmt_(const BlockNode *op) override {
    if (op->name_hint == "root") {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }
    if (threads_cnt_ != 2) {
      return IRMutatorWithAnalyzer::VisitStmt_(op);
    }

    if (op->alloc_buffers.defined()) {
      for (const Buffer &buffer : op->alloc_buffers) {
        if (IsUbBuffer(buffer) && IsSplit(buffer)) {
          Buffer new_buffer = ModifyBufferShape(buffer);
          origin_to_new_buffer_[buffer] = new_buffer;
        }
      }
    }

    Stmt new_body = this->VisitStmt(op->body);
    Array<Buffer> new_alloc_buffers;
    if (op->alloc_buffers.defined()) {
      for (const Buffer &buffer : op->alloc_buffers) {
        auto it = origin_to_new_buffer_.find(buffer);
        if (it != origin_to_new_buffer_.end()) {
          new_alloc_buffers.push_back(it->second);
        } else {
          new_alloc_buffers.push_back(buffer);
        }
      }
    }

    ObjectPtr<BlockNode> new_block = make_object<BlockNode>(*op);
    new_block->body = new_body;
    new_block->alloc_buffers = new_alloc_buffers;

    Array<BufferRegion> new_reads = ModifyBufferRegions(op->reads);
    Array<BufferRegion> new_writes = ModifyBufferRegions(op->writes);
    if (!new_reads.same_as(op->reads)) {
      new_block->reads = new_reads;
    }
    if (!new_writes.same_as(op->writes)) {
      new_block->writes = new_writes;
    }

    return Stmt(new_block);
  }

  Array<BufferRegion> ModifyBufferRegions(const Array<BufferRegion> &regions) {
    Array<BufferRegion> new_regions = regions;
    bool modified = false;
    for (size_t i = 0; i < regions.size(); ++i) {
      const BufferRegion &region = regions[i];
      auto it = gm_buffer_offset_info_.find(region->buffer);
      if (it != gm_buffer_offset_info_.end()) {
        Buffer ub_buf = it->second;
        int ub_dims = ub_buf->shape.size();
        auto ub_it = origin_to_new_buffer_.find(ub_buf);
        if (ub_it == origin_to_new_buffer_.end()) {
          continue;
        }
        Buffer modified_ub_buf = ub_it->second;
        int gm_dims = region->region.size();
        int target_dim = gm_dims - ub_dims;
        Array<Range> new_ranges = region->region;
        const Range &old_range = new_ranges[target_dim];
        PrimExpr new_min = old_range->min + vid_ * modified_ub_buf->shape[0];
        new_ranges.Set(target_dim,
                       Range::FromMinExtent(new_min, old_range->extent));
        new_regions.Set(i, BufferRegion(region->buffer, new_ranges));
        modified = true;
      }
    }
    return modified ? new_regions : regions;
  }

  BufferLoad ModifyBufferLoadIndices(const BufferLoad &load, size_t ub_dims,
                                     const Buffer &ub_buf) {
    Buffer buf = load->buffer;
    if (buf.scope() != "global") {
      return load;
    }
    auto ub_it = origin_to_new_buffer_.find(ub_buf);
    if (ub_it == origin_to_new_buffer_.end()) {
      return load;
    }
    Buffer modified_ub_buf = ub_it->second;

    Array<PrimExpr> new_indices;
    for (const PrimExpr &idx : load->indices) {
      new_indices.push_back(VisitExpr(idx));
    }
    ICHECK(new_indices.size() >= ub_dims)
        << "[Error]<ascend_vid_reduction.cc>: ub dims may not be more than gm "
           "dims!";
    int target_dim = new_indices.size() - ub_dims;
    new_indices.Set(target_dim,
                    new_indices[target_dim] + vid_ * modified_ub_buf->shape[0]);
    return BufferLoad(load->buffer, new_indices);
  }

  bool ExtentIsEqualOne(const PrimExpr &extent) {
    PrimExpr simplified_extent = analyzer_->Simplify(extent);
    const IntImmNode *imm = simplified_extent.as<IntImmNode>();
    ICHECK(imm != nullptr) << "[Error]<ascend_vid_reduction.cc>: Extent is not "
                              "IntImm after simplify."
                           << "Extent: " << extent;
    return imm->value == 1;
  }

  Buffer ExtractBufferFromArg(const PrimExpr &arg) const {
    if (const CallNode *call = arg.as<CallNode>()) {
      if (call->op.same_as(builtin::tvm_access_ptr())) {
        if (call->args.size() >= 2) {
          if (const VarNode *var = call->args[1].as<VarNode>()) {
            for (const auto &pair : origin_to_new_buffer_) {
              if (pair.first->data.get() == var) {
                return pair.first;
              }
            }
          }
        }
      }
    }
    return Buffer();
  }

  BufferLoad ExtractBufferLoadFromRegion(const Call &region_call) const {
    ICHECK(region_call->args.size() >= 1)
        << "[Error]<ascend_vid_reduction.cc>: tl.region must have at least 1 "
           "arg";
    const BufferLoadNode *load_node = region_call->args[0].as<BufferLoadNode>();
    ICHECK(load_node != nullptr)
        << "[Error]<ascend_vid_reduction.cc>: BufferLoadNode is nullptr";
    return GetRef<BufferLoad>(load_node);
  }

  // ------------------------------------------------------------------
  // Expression transformations.
  // ------------------------------------------------------------------

  PrimExpr VisitExpr_(const CallNode *op) final {
    if (threads_cnt_ != 2) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    if (op->op.same_as(builtin::tvm_access_ptr())) {
      ICHECK_EQ(op->args.size(), 5U);
      const VarNode *buffer_var = op->args[1].as<VarNode>();
      Buffer matched_buffer;
      for (const auto &pair : origin_to_new_buffer_) {
        if (pair.first->data.get() == buffer_var) {
          matched_buffer = pair.first;
          break;
        }
      }
      if (matched_buffer.defined()) {
        PrimExpr offset = op->args[2];
        PrimExpr simplified_offset = analyzer_->Simplify(offset);
        bool offset_is_zero = false;
        if (const IntImmNode *offset_imm = simplified_offset.as<IntImmNode>()) {
          offset_is_zero = (offset_imm->value == 0);
        }
        if (!offset_is_zero) {
          return IRMutatorWithAnalyzer::VisitExpr_(op);
        }
        PrimExpr extent = op->args[3];
        PrimExpr simplified = analyzer_->Simplify(extent);
        PrimExpr new_extent;
        if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
          int64_t new_value = int_imm->value / threads_cnt_;
          if (new_value < 1)
            new_value = 1;
          new_extent = IntImm(extent.dtype(), new_value);
        } else {
          new_extent = VisitExpr(indexdiv(extent, threads_cnt_));
        }
        Array<PrimExpr> new_args = op->args;
        new_args.Set(3, new_extent);
        return Call(op->dtype, op->op, new_args, op->span);
      }
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    const OpNode *call_op = op->op.as<OpNode>();
    if (!call_op) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    std::string op_name = call_op->name;

    if (IsTileOpName(op_name)) {
      return ModifyTileOpSize(op);
    }
    if (op_name == "tl.ascend_reduce") {
      return ModifyAscendReduce(op);
    }
    if (op_name == "tl.ascend_broadcast") {
      return ModifyBroadcastShape(op);
    }
    if (op_name != "tl.ascend_copy") {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    return ModifyCopy(op);
  }

  // Tile op: halve the trailing size exactly when the destination is a
  // split buffer (equivalent-class inputs follow the same semantics).
  PrimExpr ModifyTileOpSize(const CallNode *op) {
    Call tile_call = GetRef<Call>(op);
    Array<PrimExpr> new_args = tile_call->args;

    Buffer dst_buf = ExtractBufferFromArg(new_args[0]);
    bool dst_is_split = dst_buf.defined() && IsSplit(dst_buf);
    if (!dst_is_split) {
      // Full-width or GM destination: run at full width on both vids
      // (idempotent when the destination is full-width UB).
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    // A non-zero access offset means the call targets a sub-region (e.g.
    // one row of a 2D buffer addressed by a vid-halved loop); the loop
    // already provides the per-vid segment, so the element count must not
    // halve again.
    if (new_args.size() > 2) {
      if (const CallNode *ap = new_args[0].as<CallNode>()) {
        if (ap->op.same_as(builtin::tvm_access_ptr()) && ap->args.size() >= 3) {
          PrimExpr offset = ap->args[2];
          PrimExpr simplified = analyzer_->Simplify(offset);
          if (const IntImmNode *imm = simplified.as<IntImmNode>()) {
            if (imm->value != 0) {
              return IRMutatorWithAnalyzer::VisitExpr_(op);
            }
          }
        }
      }
    }

    size_t last_idx = new_args.size() - 1;
    PrimExpr last_arg = new_args[last_idx];
    PrimExpr simplified = analyzer_->Simplify(last_arg);
    if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
      int64_t new_value = int_imm->value / threads_cnt_;
      if (new_value < 1)
        new_value = 1;
      new_args.Set(last_idx, IntImm(last_arg.dtype(), new_value));
    } else {
      new_args.Set(last_idx, VisitExpr(indexdiv(last_arg, threads_cnt_)));
    }
    for (size_t i = 0; i < last_idx; ++i) {
      new_args.Set(i, VisitExpr(new_args[i]));
    }
    return Call(tile_call->dtype, tile_call->op, new_args, tile_call->span);
  }

  // Reduce: the M dimension halves for split sources; dim=0 partial
  // outputs keep full width (their GM write-back merges).
  PrimExpr ModifyAscendReduce(const CallNode *op) {
    Call ascend_reduce = GetRef<Call>(op);
    Buffer buffer = ExtractBufferFromArg(ascend_reduce->args[2]);
    if (!buffer.defined() || !IsSplit(buffer)) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    const auto *tmpl = op->args[0].as<StringImmNode>();
    if (tmpl == nullptr) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    std::string param = tmpl->value;
    size_t start = param.find('<');
    size_t end = param.find('>');
    if (start == std::string::npos || end == std::string::npos) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    std::string content = param.substr(start + 1, end - start - 1);
    std::vector<std::string> parts;
    std::stringstream ss(content);
    std::string part;
    while (std::getline(ss, part, ',')) {
      parts.push_back(part);
    }
    if (parts.size() < 4) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    auto trim = [](std::string s) -> std::string {
      size_t b = s.find_first_not_of(" \t");
      if (b == std::string::npos)
        return std::string("");
      size_t e = s.find_last_not_of(" \t");
      return s.substr(b, e - b + 1);
    };
    std::string dtype = trim(parts[0]);
    std::string M_str = trim(parts[1]);
    std::string N = trim(parts[2]);
    std::string dim = trim(parts[3]);
    long long M;
    try {
      M = std::stoll(M_str);
    } catch (const std::exception &) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }
    long long new_M = M / threads_cnt_;
    if (new_M < 1)
      new_M = 1;
    std::string new_param = param.substr(0, start + 1) + dtype + ", " +
                            std::to_string(new_M) + ", " + N + ", " + dim + ">";
    Array<PrimExpr> new_args = ascend_reduce->args;
    new_args.Set(0, StringImm(new_param));
    for (size_t i = 1; i < new_args.size(); ++i) {
      new_args.Set(i, VisitExpr(new_args[i]));
    }
    return Call(ascend_reduce->dtype, ascend_reduce->op, new_args,
                ascend_reduce->span);
  }

  // Broadcast: rebuild the trailing shape parameters from the halved
  // buffers. Each side is rebuilt independently from its own semantics:
  // a split destination contributes halved dst rows, a split source
  // (axis=1 row-aligned) contributes halved src rows, full-width sides
  // keep their original extents.
  PrimExpr ModifyBroadcastShape(const CallNode *op) {
    Call broadcast_call = GetRef<Call>(op);
    Array<PrimExpr> new_args = broadcast_call->args;

    const size_t dim_index = new_args[3].as<CallNode>() != nullptr ? 4 : 3;
    const auto *dim_imm = new_args[dim_index].as<IntImmNode>();
    ICHECK(dim_imm != nullptr)
        << "[Error]<ascend_vid_reduction.cc>: broadcast dim must be IntImm";
    const int64_t dim = dim_imm->value;
    if (dim < 1 || static_cast<int64_t>(new_args.size()) <
                       static_cast<int64_t>(dim_index + 1 + 2 * dim)) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    for (size_t i = 0; i < new_args.size(); ++i) {
      new_args.Set(i, VisitExpr(new_args[i]));
    }

    Buffer dst_buf = ExtractBufferFromArg(new_args[1]);
    if (dst_buf.defined() && origin_to_new_buffer_.count(dst_buf) > 0) {
      Buffer new_dst_buf = origin_to_new_buffer_[dst_buf];
      new_args.Set(dim_index + 1, new_dst_buf->shape[0]);
    }
    Buffer src_buf = ExtractBufferFromArg(new_args[2]);
    if (src_buf.defined() && origin_to_new_buffer_.count(src_buf) > 0) {
      Buffer new_src_buf = origin_to_new_buffer_[src_buf];
      new_args.Set(dim_index + 1 + dim, new_src_buf->shape[0]);
    }

    return Call(broadcast_call->dtype, broadcast_call->op, new_args,
                broadcast_call->span);
  }

  // Copy: direction-aware handling driven by the plan.
  //   GM -> UB: split dst gets a vid row offset; full-width dst loads
  //             without offsets (both vids load identical data).
  //   UB -> GM: split src stores its half at a vid offset; full-width src
  //             stores idempotently; partial-reduction src expands into
  //             the cross-vid merge (handled at statement level).
  //   UB -> UB: both sides share one semantics by construction (the
  //             analysis unioned them); split pairs halve their regions,
  //             full-width pairs pass through untouched.
  PrimExpr ModifyCopy(const CallNode *op) {
    Call ascend_copy = GetRef<Call>(op);
    Call src_region = Downcast<Call>(ascend_copy->args[0]);
    Call dst_region = Downcast<Call>(ascend_copy->args[1]);

    BufferLoad src_load = ExtractBufferLoadFromRegion(src_region);
    BufferLoad dst_load = ExtractBufferLoadFromRegion(dst_region);
    Buffer src_buf = src_load->buffer;
    Buffer dst_buf = dst_load->buffer;

    bool src_is_ub = IsUbBuffer(src_buf);
    bool dst_is_ub = IsUbBuffer(dst_buf);

    // UB -> UB with both sides split: halve both regions.
    bool src_split = src_is_ub && IsSplit(src_buf);
    bool dst_split = dst_is_ub && IsSplit(dst_buf);
    if (src_is_ub && dst_is_ub && src_split && dst_split) {
      int src_dims = src_buf->shape.size();
      int dst_dims = dst_buf->shape.size();

      auto halve_region = [&](const Call &region, int dims) {
        Array<PrimExpr> region_args = region->args;
        size_t target_idx = region_args.size() - dims;
        for (size_t i = 0; i < region_args.size(); i++) {
          if (i == target_idx) {
            if (ExtentIsEqualOne(region_args[i])) {
              region_args.Set(i, VisitExpr(region_args[i]));
            } else {
              region_args.Set(
                  i, VisitExpr(indexdiv(region_args[i], threads_cnt_)));
            }
          } else {
            region_args.Set(i, VisitExpr(region_args[i]));
          }
        }
        return Call(region->dtype, region->op, region_args, region->span);
      };

      Call modified_src = halve_region(src_region, src_dims);
      Call modified_dst = halve_region(dst_region, dst_dims);

      Array<PrimExpr> new_copy_args = ascend_copy->args;
      new_copy_args.Set(0, modified_src);
      new_copy_args.Set(1, modified_dst);
      for (size_t i = 2; i < new_copy_args.size(); ++i) {
        new_copy_args.Set(i, VisitExpr(new_copy_args[i]));
      }
      return Call(ascend_copy->dtype, ascend_copy->op, new_copy_args,
                  ascend_copy->span);
    }

    // UB -> UB with full-width sides: pass through (idempotent copy of
    // identical data on both vids).
    if (src_is_ub && dst_is_ub) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    bool only_one_ub = (src_is_ub && !dst_is_ub) || (!src_is_ub && dst_is_ub);
    if (!only_one_ub) {
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    Buffer ub_buf = src_is_ub ? src_buf : dst_buf;
    BufferLoad gm_load = src_is_ub ? dst_load : src_load;

    if (IsFullWidth(ub_buf)) {
      // Full-width side: GM <-> UB with no fixed vid row offset (the
      // buffer carries identical data on both vids), but a GM side whose
      // indices reference a vid-halved loop variable still needs the
      // per-vid segment offset (the skip-set gather-store pattern).
      if (src_is_ub) {
        // UB -> GM store: check the GM indices for loop variables.
        Array<PrimExpr> new_gm_indices = gm_load->indices;
        bool indices_modified = false;
        for (const auto &loop_info : current_loops_) {
          Var loop_var = loop_info.first;
          PrimExpr loop_extent = loop_info.second;
          int dim = -1;
          for (size_t i = 0; i < new_gm_indices.size(); i++) {
            if (const VarNode *v = new_gm_indices[i].as<VarNode>()) {
              if (v == loop_var.get()) {
                dim = static_cast<int>(i);
                break;
              }
            }
          }
          if (dim >= 0 &&
              static_cast<int>(gm_load->buffer->shape.size()) > dim) {
            PrimExpr total_extent = loop_extent * threads_cnt_;
            if (analyzer_->CanProve(total_extent <=
                                    gm_load->buffer->shape[dim])) {
              PrimExpr offset = vid_ * loop_extent;
              new_gm_indices.Set(dim, new_gm_indices[dim] + offset);
              indices_modified = true;
            }
          }
        }
        if (indices_modified) {
          BufferLoad modified_gm_load =
              BufferLoad(gm_load->buffer, new_gm_indices);
          gm_buffer_offset_info_[gm_load->buffer] = ub_buf;

          Call gm_region_call = src_is_ub ? dst_region : src_region;
          Array<PrimExpr> gm_region_args = gm_region_call->args;
          gm_region_args.Set(0, VisitExpr(modified_gm_load));
          for (size_t i = 1; i < gm_region_args.size(); ++i) {
            gm_region_args.Set(i, VisitExpr(gm_region_args[i]));
          }
          Call modified_gm_region =
              Call(gm_region_call->dtype, gm_region_call->op, gm_region_args,
                   gm_region_call->span);
          Call ub_region_call = src_is_ub ? src_region : dst_region;
          Array<PrimExpr> ub_region_args = ub_region_call->args;
          for (size_t i = 0; i < ub_region_args.size(); i++) {
            ub_region_args.Set(i, VisitExpr(ub_region_args[i]));
          }
          Call modified_ub_region =
              Call(ub_region_call->dtype, ub_region_call->op, ub_region_args,
                   ub_region_call->span);
          Array<PrimExpr> new_copy_args = ascend_copy->args;
          new_copy_args.Set(0, modified_ub_region);
          new_copy_args.Set(1, modified_gm_region);
          for (size_t i = 2; i < new_copy_args.size(); ++i) {
            new_copy_args.Set(i, VisitExpr(new_copy_args[i]));
          }
          return Call(ascend_copy->dtype, ascend_copy->op, new_copy_args,
                      ascend_copy->span);
        }
        // No loop-variable indices: idempotent full-width store.
        return IRMutatorWithAnalyzer::VisitExpr_(op);
      }
      // GM -> UB load: no offset.
      return IRMutatorWithAnalyzer::VisitExpr_(op);
    }

    // Split side: regular vid-offset handling.
    int ub_dims = ub_buf->shape.size();
    BufferLoad modified_load =
        ModifyBufferLoadIndices(gm_load, ub_dims, ub_buf);

    gm_buffer_offset_info_[gm_load->buffer] = ub_buf;

    Call target_region = src_is_ub ? dst_region : src_region;
    size_t target_idx = target_region->args.size() - ub_dims;

    auto reduce_region_extents = [&](const Call &region, size_t t_idx,
                                     PrimExpr arg0_override) {
      Array<PrimExpr> args = region->args;
      for (size_t i = 0; i < args.size(); i++) {
        if (i == 0 && arg0_override.defined()) {
          args.Set(i, VisitExpr(arg0_override));
        } else if (i == t_idx && !ExtentIsEqualOne(args[i])) {
          args.Set(i, VisitExpr(indexdiv(args[i], threads_cnt_)));
        } else {
          args.Set(i, VisitExpr(args[i]));
        }
      }
      return Call(region->dtype, region->op, args, region->span);
    };

    Call modified_region =
        reduce_region_extents(target_region, target_idx, modified_load);

    Call ub_region = src_is_ub ? src_region : dst_region;
    size_t ub_target_idx = ub_region->args.size() - ub_dims;
    Call modified_ub_region =
        reduce_region_extents(ub_region, ub_target_idx, PrimExpr());

    Array<PrimExpr> new_copy_args = ascend_copy->args;
    if (src_is_ub) {
      new_copy_args.Set(0, VisitExpr(modified_ub_region));
      new_copy_args.Set(1, VisitExpr(modified_region));
    } else {
      new_copy_args.Set(0, VisitExpr(modified_region));
      new_copy_args.Set(1, VisitExpr(modified_ub_region));
    }
    for (size_t i = 2; i < new_copy_args.size(); ++i) {
      new_copy_args.Set(i, VisitExpr(new_copy_args[i]));
    }
    return Call(ascend_copy->dtype, ascend_copy->op, new_copy_args,
                ascend_copy->span);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    auto it = origin_to_new_buffer_.find(op->buffer);
    Array<PrimExpr> new_indices;
    for (const PrimExpr &idx : op->indices) {
      new_indices.push_back(VisitExpr(idx));
    }
    if (it != origin_to_new_buffer_.end()) {
      return BufferLoad(it->second, new_indices);
    }
    return BufferLoad(op->buffer, new_indices);
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    auto it = origin_to_new_buffer_.find(op->buffer);
    PrimExpr new_value = VisitExpr(op->value);
    Array<PrimExpr> new_indices;
    for (const PrimExpr &idx : op->indices) {
      new_indices.push_back(VisitExpr(idx));
    }
    if (it != origin_to_new_buffer_.end()) {
      return BufferStore(it->second, new_value, new_indices);
    }
    return BufferStore(op->buffer, new_value, new_indices);
  }

  // Evaluate statements: the layer-3 writeback sites. Every GM write
  // of UB data was classified by the layer-2 value flow; the decision
  // belongs to THIS copy call (not to the buffer name): merge sites
  // expand into the cross-vid handshake (vid0 full store + barrier +
  // vid1 atomic add), rejections stop the compilation with the
  // site-specific diagnostic.
  Stmt VisitStmt_(const EvaluateNode *op) final {
    if (threads_cnt_ == 2 && op->value.as<CallNode>() != nullptr) {
      const CallNode *call = op->value.as<CallNode>();
      const OpNode *call_op = call->op.as<OpNode>();
      if (call_op != nullptr && call_op->name == "tl.ascend_copy") {
        auto wb = writebacks_.find(call);
        if (wb != writebacks_.end()) {
          const VidWritebackInfo &info = wb->second;
          if (info.kind == VidWritebackKind::kMergeAdd) {
            if (merge_flag_id_ < 0) {
              merge_flag_id_ = AllocateMergeFlagIdStatic(GetRef<Stmt>(op));
            }
            return ExpandPartialReductionMerge(op, call);
          }
          if (info.kind == VidWritebackKind::kReject) {
            LOG(FATAL) << info.reason;
          }
          // kSplitStore / kReplicatedStore: fall through to the
          // layout-driven copy transform (ModifyCopy).
        }
      }
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  Stmt ExpandPartialReductionMerge(const EvaluateNode *op,
                                   const CallNode *copy_call) {
    BufferLoad src_load =
        ExtractBufferLoadFromRegion(Downcast<Call>(copy_call->args[0]));

    PrimExpr visited_copy = VisitExpr(GetRef<Call>(copy_call));
    Call new_copy = Downcast<Call>(visited_copy);

    IntImm flag_id(DataType::Int(32), merge_flag_id_);
    Call set_flag(DataType::Handle(), tl::ascend_set_cross_flag(),
                  {StringImm("MTE3"), flag_id, IntImm(DataType::Int(32), 1)});
    Call wait_flag(DataType::Handle(), tl::ascend_wait_cross_flag(),
                   {flag_id, StringImm("")});
    Call atomic_add(DataType::Handle(), tl::ascend_atomic_add(),
                    {new_copy->args[1], new_copy->args[0]});

    DataType vid_dtype = vid_->dtype;
    Stmt vid0_branch =
        IfThenElse(EQ(vid_, IntImm(vid_dtype, 0)), Evaluate(new_copy));
    Stmt barrier = SeqStmt({Evaluate(set_flag), Evaluate(wait_flag)});
    Stmt vid1_branch =
        IfThenElse(EQ(vid_, IntImm(vid_dtype, 1)), Evaluate(atomic_add));

    merge_injected_cnt_ += 1;
    Stmt merged = SeqStmt({vid0_branch, barrier, vid1_branch});
    return AttrStmt(make_zero(DataType::Int(32)), "resource_scope",
                    IntImm(DataType::Int(32), 1), merged);
  }

  // ------------------------------------------------------------------
  // Loop handling and thread observation (unchanged semantics).
  // ------------------------------------------------------------------

  bool LoopVarUsedInSplitUbFirstDim(const Var &loop_var, const Stmt &body) {
    class LoopVarAnalyzer : public StmtExprVisitor {
    public:
      Var target_var;
      const std::unordered_map<Buffer, Buffer, ObjectPtrHash, ObjectPtrEqual>
          *split_buffers;
      bool found = false;

      void VisitExpr_(const BufferLoadNode *op) final {
        if (split_buffers->count(op->buffer) > 0 && !op->indices.empty()) {
          if (const VarNode *v = op->indices[0].as<VarNode>()) {
            if (v == target_var.get()) {
              found = true;
              return;
            }
          }
        }
        StmtExprVisitor::VisitExpr_(op);
      }
      void VisitStmt_(const BufferStoreNode *op) final {
        if (split_buffers->count(op->buffer) > 0 && !op->indices.empty()) {
          if (const VarNode *v = op->indices[0].as<VarNode>()) {
            if (v == target_var.get()) {
              found = true;
              return;
            }
          }
        }
        StmtExprVisitor::VisitStmt_(op);
      }
      void VisitExpr_(const CallNode *op) final {
        if (!op->op.same_as(builtin::tvm_access_ptr()) || op->args.size() < 4) {
          StmtExprVisitor::VisitExpr_(op);
          return;
        }
        const VarNode *buffer_var = op->args[1].as<VarNode>();
        if (!buffer_var) {
          StmtExprVisitor::VisitExpr_(op);
          return;
        }
        for (const auto &pair : *split_buffers) {
          if (pair.first->data.get() == buffer_var) {
            PrimExpr offset = op->args[2];
            PrimExpr extent = op->args[3];
            PrimExpr simplified_extent = analyzer->Simplify(extent);
            const IntImmNode *extent_imm = simplified_extent.as<IntImmNode>();
            if (!extent_imm || extent_imm->value == 0) {
              StmtExprVisitor::VisitExpr_(op);
              return;
            }
            PrimExpr division = analyzer->Simplify(indexdiv(offset, extent));
            const VarNode *v = division.as<VarNode>();
            if (v && v == target_var.get()) {
              found = true;
              return;
            }
            StmtExprVisitor::VisitExpr_(op);
            return;
          }
        }
        StmtExprVisitor::VisitExpr_(op);
      }
      arith::Analyzer *analyzer = nullptr;
    };

    LoopVarAnalyzer analyzer;
    analyzer.target_var = loop_var;
    analyzer.split_buffers = &origin_to_new_buffer_;
    analyzer.analyzer = analyzer_;
    analyzer(body);
    return analyzer.found;
  }

  Stmt VisitStmt_(const ForNode *op) final {
    if (threads_cnt_ == 2) {
      bool need_reduce = LoopVarUsedInSplitUbFirstDim(op->loop_var, op->body);
      PrimExpr effective_extent = op->extent;
      if (need_reduce) {
        PrimExpr simplified = analyzer_->Simplify(op->extent);
        if (const IntImmNode *int_imm = simplified.as<IntImmNode>()) {
          int64_t new_value = int_imm->value / threads_cnt_;
          if (new_value < 1)
            new_value = 1;
          effective_extent = IntImm(op->extent.dtype(), new_value);
        } else {
          effective_extent = indexdiv(op->extent, threads_cnt_);
        }
        current_loops_.push_back({op->loop_var, effective_extent});
      }
      Stmt new_body = VisitStmt(op->body);
      if (need_reduce) {
        current_loops_.pop_back();
      }
      return For(op->loop_var, op->min, effective_extent, op->kind, new_body,
                 op->thread_binding, op->annotations);
    }
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }

  void ObserveThreadExtent(const AttrStmtNode *op) {
    if (op->attr_key == tvm::tir::attr::thread_extent) {
      if (const IterVarNode *iter_var_node = op->node.as<IterVarNode>()) {
        IterVar iter_var = GetRef<IterVar>(iter_var_node);
        if (iter_var->thread_tag == "threadIdx.x") {
          vid_ = iter_var->var;
          threads_cnt_ = Downcast<IntImm>(op->value)->value;
        } else if (iter_var->thread_tag == "blockIdx.x" ||
                   iter_var->thread_tag == "blockIdx.y" ||
                   iter_var->thread_tag == "blockIdx.z") {
          int axis = iter_var->thread_tag == "blockIdx.x"
                         ? 0
                         : (iter_var->thread_tag == "blockIdx.y" ? 1 : 2);
          block_extents_[axis] = op->value;
        }
      }
    }
  }

  Stmt VisitStmt_(const AttrStmtNode *op) final {
    ObserveThreadExtent(op);
    return IRMutatorWithAnalyzer::VisitStmt_(op);
  }
};

AscendVidReductionPlan AnalyzeAscendVidReduction(const PrimFunc &func) {
  return AscendVidReduction::Analyze(func);
}

tvm::transform::Pass AscendVidReduction() {
  auto pass_func = [=](PrimFunc f, IRModule m, PassContext ctx) {
    auto new_func = AscendVidReduction::Substitute(std::move(f), ctx);
    return new_func;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.AscendVidReduction", {});
}

// regist host path
TVM_REGISTER_GLOBAL("tl.transform.AscendVidReduction")
    .set_body_typed(AscendVidReduction);

} // namespace tl
} // namespace tvm
