// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_value_flow_analysis.h
 * \brief Layer 2 of the VID architecture: value-flow data states and
 * per-write-site writeback decisions.
 *
 * The solver (vid_value_flow_analysis.cc) walks the STRUCTURED control
 * flow of a scope-inferred, tmp-injected PrimFunc with a per-buffer
 * abstract data state, joining states at branch merges and iterating
 * loops to a fixed point. It answers, at every GM write site, what the
 * data at that point IS (replicated / partitioned / a partial
 * contribution of a reduction / unprovable), and which writeback
 * behavior is therefore required.
 *
 * Layer 1 (VidStorageLayoutPlan) supplies the physical facts: which
 * buffers are row-split, which keep full width. Layer 2 owns the data
 * semantics.
 */

#ifndef TVM_TL_TRANSFORM_VID_VALUE_FLOW_ANALYSIS_H_
#define TVM_TL_TRANSFORM_VID_VALUE_FLOW_ANALYSIS_H_

#include <tvm/tir/function.h>

#include <map>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common/vid_distribution.h"

namespace tvm {
namespace tl {

/*! \brief Runtime data relationship between the two vids. */
enum class VidValueKind {
  /*! \brief Not written yet on any analyzed path; reads are invalid. */
  kUninitialized,
  /*! \brief Both vids hold the same complete logical data. */
  kReplicated,
  /*!
   * \brief The vids hold different data slices that UNION to the
   * logical data (each vid owns its row-split half).
   */
  kPartitioned,
  /*!
   * \brief The vids hold different CONTRIBUTIONS to one logical
   * reduction result; the writeback must merge them with the
   * reduction's algebra. Mutually exclusive with kPartitioned.
   */
  kPartial,
  /*! \brief The relationship cannot be proven; merges are unsafe. */
  kUnknown,
};

/*! \brief Reduction algebra carried by a partial state. */
enum class VidReductionKind {
  kSum,
  kMax,
  kMin,
};

/*! \brief Three-valued cross-VID expression uniformity. */
enum class VidUniformity {
  kUniform,
  kDivergent,
  kUnknown,
};

/*! \brief Writeback behavior decided per GM write site. */
enum class VidWritebackKind {
  /*! \brief Each vid stores its own row-split slice with vid offsets. */
  kSplitStore,
  /*! \brief Full-width store; both vids write identical data. */
  kReplicatedStore,
  /*! \brief Cross-vid sum merge (vid0 store, barrier, vid1 atomic add). */
  kMergeAdd,
  /*! \brief Cross-vid max merge (not available in phase 1). */
  kMergeMax,
  /*! \brief Cross-vid min merge (not available in phase 1). */
  kMergeMin,
  /*! \brief The state cannot be proven safe; reject the kernel. */
  kReject,
};

/*! \brief Abstract per-buffer data state at a program point. */
struct VidValueState {
  VidValueKind kind = VidValueKind::kUninitialized;
  VidReductionKind reduction_kind = VidReductionKind::kSum;

  bool operator==(const VidValueState &o) const {
    return kind == o.kind &&
           (kind != VidValueKind::kPartial ||
            reduction_kind == o.reduction_kind);
  }
  bool operator!=(const VidValueState &o) const { return !(*this == o); }
};

/*! \brief Decision + diagnostic for one concrete GM write site. */
struct VidWritebackInfo {
  VidWritebackKind kind = VidWritebackKind::kReject;
  std::string reason;
};

/*! \brief Writeback plan keyed by the un-mutated TIR copy CallNode. */
using VidWritebackPlan =
    std::unordered_map<const tir::CallNode *, VidWritebackInfo>;

/*! \brief Full result of the value-flow solve. */
struct VidValueFlowResult {
  VidWritebackPlan writebacks;
  /*! \brief True when at least one cross-vid merge site exists. */
  bool needs_merge_flag = false;
  /*! \brief Fatal diagnostics (compile-stage rejections). */
  std::vector<std::string> rejections;
  /*! \brief Per-buffer final state (diagnostics / testing). */
  std::map<std::string, VidValueState> final_states;
};

/*!
 * \brief Solve the value flow over the structured control flow.
 *
 * The function must already be scope-inferred and tmp-injected: the
 * solver keys writeback decisions by the concrete `tl.ascend_copy`
 * CallNodes, which are stable across the subsequent mutation performed
 * by AscendVidReduction (the Substitute rewrites regions and expands
 * merge sites but the input CallNode pointers it matches are the ones
 * seen here).
 *
 * \param f The PrimFunc to analyze.
 * \param layout The layer-1 storage layout plan.
 * \param threads_cnt The launch thread count (analysis only rejects at
 *        threads > 1).
 */
VidValueFlowResult SolveVidValueFlow(const tir::PrimFunc &f,
                                     const VidStorageLayoutPlan &layout,
                                     int threads_cnt);

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_TRANSFORM_VID_VALUE_FLOW_ANALYSIS_H_
