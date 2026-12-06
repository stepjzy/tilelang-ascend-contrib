// Copyright (c) Tile-AI Corporation.
// Licensed under the MIT License.

/*!
 * \file vid_distribution.h
 * \brief VID storage layout plan shared by InjectTmpBuffer,
 * AscendVidReduction and AscendWorkspaceReduction.
 *
 * Layer 1 of the VID architecture: STATIC PHYSICAL LAYOUT ONLY. The
 * plan assigns every UB buffer of a threads=2 kernel a storage layout
 * that describes how its allocation and GM accesses are shaped across
 * the two vids. It says NOTHING about the runtime data relationship
 * between the vids: Replicated / Partitioned / Partial are VALUE
 * semantics solved by the layer-2 VidValueFlow analysis.
 *
 * Layout rules (VidStorageLayoutAnalysis):
 *  - kRowSplit is the default: the first dimension is row-partitioned,
 *    each vid owns half of the rows, and GM accesses carry a
 *    vid * (rows/2) offset.
 *  - kFullWidth: the allocation keeps its full width and GM accesses
 *    stay at offset 0. Every vid addresses the whole logical region.
 *    This does NOT mean the two vids hold equal data (a dim=0 reduce
 *    output is kFullWidth while each vid holds its own contribution).
 *  - kFullLocal: the first dimension is provably 1; splitting is
 *    meaningless and both vids compute the same single row.
 *  - kIndexDriven: the buffer lives in GM as a workspace with per-vid
 *    slots addressed by explicit indices (cid/vid arithmetic) rather
 *    than the row-halving rule (C/V channel workspaces).
 */

#ifndef TVM_TL_TRANSFORM_COMMON_VID_DISTRIBUTION_H_
#define TVM_TL_TRANSFORM_COMMON_VID_DISTRIBUTION_H_

#include <tvm/tir/function.h>

#include <string>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

enum class VidStorageLayout {
  kRowSplit = 0,
  kFullWidth = 1,
  kFullLocal = 2,
  kIndexDriven = 3,
};

/*! \brief Attribute key under which the layout plan is stored. */
constexpr const char *kVidStorageLayoutAttr = "vid_storage_layout";

/*! \brief Semantic names used for the attribute serialization. */
inline const char *VidStorageLayoutName(VidStorageLayout d) {
  switch (d) {
    case VidStorageLayout::kRowSplit:
      return "row_split";
    case VidStorageLayout::kFullWidth:
      return "full_width";
    case VidStorageLayout::kFullLocal:
      return "full_local";
    case VidStorageLayout::kIndexDriven:
      return "index_driven";
  }
  return "unknown";
}

/*!
 * \brief In-memory layout plan: buffer name -> storage layout.
 *
 * Buffer names are unique within a kernel's blocks for the allocations
 * the analysis covers (the frontend generates distinct names); the
 * serialized attribute therefore keys by name, which also survives IR
 * node identity changes between passes.
 */
class VidStorageLayoutPlan {
 public:
  void Set(const std::string &buffer, VidStorageLayout d) {
    entries_[buffer] = d;
  }
  VidStorageLayout
  Get(const std::string &buffer,
      VidStorageLayout default_d = VidStorageLayout::kRowSplit) const {
    auto it = entries_.find(buffer);
    return it == entries_.end() ? default_d : it->second;
  }
  bool Has(const std::string &buffer) const {
    return entries_.count(buffer) > 0;
  }
  const std::unordered_map<std::string, VidStorageLayout> &entries() const {
    return entries_;
  }

  /*! \brief Serialize to the PrimFunc attribute value (Map<String,String>). */
  Map<String, ObjectRef> ToAttr() const {
    Map<String, ObjectRef> out;
    for (const auto &kv : entries_) {
      out.Set(tvm::runtime::String(kv.first),
              tvm::runtime::String(VidStorageLayoutName(kv.second)));
    }
    return out;
  }

  /*! \brief Deserialize from the PrimFunc attribute value. */
  static VidStorageLayoutPlan FromAttr(const Map<String, ObjectRef> &attr) {
    VidStorageLayoutPlan plan;
    for (const auto &kv : attr) {
      std::string name = kv.first;
      std::string sem = Downcast<String>(kv.second);
      if (sem == "row_split") {
        plan.Set(name, VidStorageLayout::kRowSplit);
      } else if (sem == "full_width") {
        plan.Set(name, VidStorageLayout::kFullWidth);
      } else if (sem == "full_local") {
        plan.Set(name, VidStorageLayout::kFullLocal);
      } else if (sem == "index_driven") {
        plan.Set(name, VidStorageLayout::kIndexDriven);
      }
    }
    return plan;
  }

 private:
  std::unordered_map<std::string, VidStorageLayout> entries_;
};

}  // namespace tl
}  // namespace tvm

#endif  // TVM_TL_TRANSFORM_COMMON_VID_DISTRIBUTION_H_
