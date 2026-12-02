// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_distribution.h
 * \brief Vid distribution plan shared by InjectTmpBuffer, AscendVidReduction
 * and AscendWorkspaceReduction.
 *
 * The plan assigns every UB buffer of a threads=2 kernel a distribution
 * semantics that describes how its data is laid out across the two vids.
 * It is produced once by VidDistributionAnalysis (a dependency-graph
 * constraint solver) and serialized into the PrimFunc attributes so every
 * downstream pass consumes the same single source of truth.
 */

#ifndef TVM_TL_TRANSFORM_COMMON_VID_DISTRIBUTION_H_
#define TVM_TL_TRANSFORM_COMMON_VID_DISTRIBUTION_H_

#include <tvm/tir/function.h>

#include <string>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

/*!
 * \brief Distribution semantics of a UB buffer at threads=2.
 *
 * kSplit: the first dimension is row-partitioned; each vid owns half of
 *         the rows. GM accesses on the buffer carry a vid * (rows/2)
 *         offset. This is the default for GM-loaded row-major tiles.
 *
 * kReplicated: every vid owns a full copy of the buffer. GM->UB loads are
 *         performed at full width without vid offsets, and both vids
 *         compute identical contents (idempotent). GM write-backs are
 *         same-value stores, so the output is exact.
 *
 * kFullLocal: the buffer's first dimension is provably 1, so there are no
 *         parallelizable rows: splitting it is meaningless and the folded
 *         view would shrink below the buffer. Both vids compute the same
 *         single row; GM accesses stay at offset 0.
 *
 * kIndexDriven: the buffer lives in GM as a workspace with per-vid slots;
 *         accesses are driven by explicit indices (cid/vid arithmetic)
 *         rather than by the row-halving rule. Used by
 *         AscendWorkspaceReduction for C/V channel workspaces.
 *
 * kPartialReduction: the buffer holds the per-vid partial result of a
 *         dim=0 reduction. Each vid reduces its own row segment into a
 *         full-width partial; the GM write-back performs an explicit
 *         cross-vid merge (vid0 stores, barrier, vid1 atomically adds),
 *         so the final GM value is the complete reduction.
 */
enum class VidDistribution {
  kSplit = 0,
  kReplicated = 1,
  kFullLocal = 2,
  kIndexDriven = 3,
  kPartialReduction = 4,
};

/*! \brief Attribute key under which the plan is stored on the PrimFunc. */
constexpr const char *kVidDistributionAttr = "vid_distribution";

/*! \brief Semantic names used for the attribute serialization. */
inline const char *VidDistributionName(VidDistribution d) {
  switch (d) {
    case VidDistribution::kSplit:
      return "split";
    case VidDistribution::kReplicated:
      return "replicated";
    case VidDistribution::kFullLocal:
      return "full_local";
    case VidDistribution::kIndexDriven:
      return "index_driven";
    case VidDistribution::kPartialReduction:
      return "partial_reduction";
  }
  return "unknown";
}

/*!
 * \brief In-memory plan: buffer name -> semantics.
 *
 * Buffer names are unique within a kernel's blocks for the allocations the
 * analysis covers (the frontend generates distinct names); the serialized
 * attribute therefore keys by name, which also survives IR node identity
 * changes between passes.
 */
class VidDistributionPlan {
 public:
  void Set(const std::string &buffer, VidDistribution d) {
    entries_[buffer] = d;
  }
  VidDistribution Get(const std::string &buffer,
                      VidDistribution default_d = VidDistribution::kSplit) const {
    auto it = entries_.find(buffer);
    return it == entries_.end() ? default_d : it->second;
  }
  bool Has(const std::string &buffer) const {
    return entries_.count(buffer) > 0;
  }
  const std::unordered_map<std::string, VidDistribution> &entries() const {
    return entries_;
  }

  /*! \brief Serialize to the PrimFunc attribute value (Map<String,String>). */
  Map<String, ObjectRef> ToAttr() const {
    Map<String, ObjectRef> out;
    for (const auto &kv : entries_) {
      out.Set(tvm::runtime::String(kv.first),
              tvm::runtime::String(VidDistributionName(kv.second)));
    }
    return out;
  }

  /*! \brief Deserialize from the PrimFunc attribute value. */
  static VidDistributionPlan FromAttr(const Map<String, ObjectRef> &attr) {
    VidDistributionPlan plan;
    for (const auto &kv : attr) {
      std::string name = kv.first;
      std::string sem = Downcast<String>(kv.second);
      if (sem == "split") {
        plan.Set(name, VidDistribution::kSplit);
      } else if (sem == "replicated") {
        plan.Set(name, VidDistribution::kReplicated);
      } else if (sem == "full_local") {
        plan.Set(name, VidDistribution::kFullLocal);
      } else if (sem == "index_driven") {
        plan.Set(name, VidDistribution::kIndexDriven);
      } else if (sem == "partial_reduction") {
        plan.Set(name, VidDistribution::kPartialReduction);
      }
    }
    return plan;
  }

 private:
  std::unordered_map<std::string, VidDistribution> entries_;
};

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_TRANSFORM_COMMON_VID_DISTRIBUTION_H_
