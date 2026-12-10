#include "tl_templates/ascend/common.h"
#include "acl/acl.h"
#include <runtime/rt_ffts.h>
using namespace Catlass;
using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;

extern "C" __global__ __aicore__ void main_kernel( GM_ADDR A1_handle,  GM_ADDR A2_handle,  GM_ADDR X_handle,  GM_ADDR Y_handle,  GM_ADDR O1_handle,  GM_ADDR O2_handle,  GM_ADDR workspace_1_handle,  GM_ADDR workspace_2_handle,  GM_ADDR workspace_3_handle,  GM_ADDR workspace_4_handle, uint64_t fftsAddr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
  AscendC::TPipe pipe;

  AscendC::GlobalTensor<bfloat16_t> A1;
  A1.SetGlobalBuffer((__gm__ bfloat16_t*)A1_handle);
  AscendC::GlobalTensor<bfloat16_t> A2;
  A2.SetGlobalBuffer((__gm__ bfloat16_t*)A2_handle);
  AscendC::GlobalTensor<float> X;
  X.SetGlobalBuffer((__gm__ float*)X_handle);
  AscendC::GlobalTensor<float> Y;
  Y.SetGlobalBuffer((__gm__ float*)Y_handle);
  AscendC::GlobalTensor<bfloat16_t> O1;
  O1.SetGlobalBuffer((__gm__ bfloat16_t*)O1_handle);
  AscendC::GlobalTensor<bfloat16_t> O2;
  O2.SetGlobalBuffer((__gm__ bfloat16_t*)O2_handle);
  AscendC::GlobalTensor<float> workspace_1;
  workspace_1.SetGlobalBuffer((__gm__ float*)workspace_1_handle);
  AscendC::GlobalTensor<float> workspace_2;
  workspace_2.SetGlobalBuffer((__gm__ float*)workspace_2_handle);
  AscendC::GlobalTensor<float> workspace_3;
  workspace_3.SetGlobalBuffer((__gm__ float*)workspace_3_handle);
  AscendC::GlobalTensor<float> workspace_4;
  workspace_4.SetGlobalBuffer((__gm__ float*)workspace_4_handle);

  AscendC::TBuf<AscendC::TPosition::A2> ascend_l0a;
  pipe.InitBuffer(ascend_l0a, 65536);
  AscendC::TBuf<AscendC::TPosition::B2> ascend_l0b;
  pipe.InitBuffer(ascend_l0b, 65536);
  AscendC::TBuf<AscendC::TPosition::A1> ascend_l1; pipe.InitBuffer(ascend_l1, 524032);
  AscendC::TBuf<AscendC::TPosition::CO1> ascend_l0c; pipe.InitBuffer(ascend_l0c, 131072);
  AscendC::TBuf<AscendC::TPosition::VECCALC> ascend_ub; pipe.InitBuffer(ascend_ub, 196352);
  pipe.Destroy();
  auto cid = AscendC::GetBlockIdx();
  if ASCEND_IS_AIV {
    }
  auto x_l1 = ascend_l1.GetWithOffset<float>(4096, 0);
  auto A_l1 = ascend_l1.GetWithOffset<float>(4096, 16384);
  auto f1 = ascend_l0c.GetWithOffset<float>(4096, 0);
  auto y_l1 = ascend_l1.GetWithOffset<float>(4096, 32768);
  auto D_l1 = ascend_l1.GetWithOffset<float>(4096, 49152);
  auto f2 = ascend_l0c.GetWithOffset<float>(4096, 16384);
  auto a1_bf = ascend_ub.GetWithOffset<bfloat16_t>(4096, 0);
  auto src_ub1 = ascend_ub.GetWithOffset<float>(4096, 8192);
  auto a2_bf = ascend_ub.GetWithOffset<bfloat16_t>(4096, 24576);
  auto src_ub2 = ascend_ub.GetWithOffset<float>(4096, 32768);
  auto f1_ub = ascend_ub.GetWithOffset<float>(4096, 49152);
  auto f1_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 65536);
  auto f2_ub = ascend_ub.GetWithOffset<float>(4096, 73728);
  auto f2_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 90112);
  auto vid = AscendC::GetSubBlockIdx();
  if ASCEND_IS_AIC {
    for (int32_t i = 0; i < 2; ++i) {
      AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(3);
      AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(3);
      AscendC::PipeBarrier<PIPE_MTE2>();
      tl::ascend::copy_gm_to_l1<float, 64, 64>(x_l1[0], X[((cid * 4096) + (i * 64))], 64, 64, ((i == 0) ? 64 : 0), true);
      AscendC::CrossCoreWaitFlag(0);
      tl::ascend::copy_gm_to_l1<float, 64, 64>(A_l1[0], workspace_1[(cid * 4096)], 64, 0, 0, true);
      AscendC::SetFlag<AscendC::HardEvent::FIX_M>(4);
      AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(4);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(1);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(1);
      AscendC::PipeBarrier<PIPE_M>();
      tl::ascend::gemm_v0<float, float, 64, 64, 64, false, false, 128, false>(A_l1[0], x_l1[0], f1[0], ascend_l0a, ascend_l0b, (bool)1, 64);
      AscendC::SetFlag<AscendC::HardEvent::M_FIX>(2);
      AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(2);
      AscendC::PipeBarrier<PIPE_FIX>();
      tl::ascend::copy_l0c_to_gm<float, float, layout::RowMajor, 64, 64, 0>(workspace_2[(cid * 4096)], f1[0], 64, 0, 0);
      AscendC::CrossCoreSetFlag<2, PIPE_FIX>(1);
    }
    for (int32_t i_1 = 0; i_1 < 2; ++i_1) {
      AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(1);
      AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(1);
      AscendC::PipeBarrier<PIPE_MTE2>();
      tl::ascend::copy_gm_to_l1<float, 64, 64>(y_l1[0], Y[((cid * 4096) + (i_1 * 64))], 64, 64, ((i_1 == 0) ? 64 : 0), true);
      AscendC::CrossCoreWaitFlag(2);
      tl::ascend::copy_gm_to_l1<float, 64, 64>(D_l1[0], workspace_3[(cid * 4096)], 64, 0, 0, true);
      AscendC::SetFlag<AscendC::HardEvent::FIX_M>(2);
      AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(2);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(7);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(7);
      AscendC::PipeBarrier<PIPE_M>();
      tl::ascend::gemm_v0<float, float, 64, 64, 64, false, false, 128, false>(D_l1[0], y_l1[0], f2[0], ascend_l0a, ascend_l0b, (bool)1, 64);
      AscendC::SetFlag<AscendC::HardEvent::M_FIX>(0);
      AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(0);
      AscendC::PipeBarrier<PIPE_FIX>();
      tl::ascend::copy_l0c_to_gm<float, float, layout::RowMajor, 64, 64, 0>(workspace_4[(cid * 4096)], f2[0], 64, 0, 0);
      AscendC::CrossCoreSetFlag<2, PIPE_FIX>(3);
    }
  }
  if ASCEND_IS_AIV {
    tl::ascend::copy_gm_to_ub<bfloat16_t, 64, 64>(a1_bf[0], A1[(cid * 4096)], 64, 64, 64, bfloat16_t(0.000000e+00f));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(5);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(5);
    tl::ascend::copy_ub_to_ub<float, bfloat16_t, 4096>(src_ub1[0], a1_bf[0], 64, 64, 64, 64, 64, 64);
    tl::ascend::copy_gm_to_ub<bfloat16_t, 64, 64>(a2_bf[0], A2[(cid * 4096)], 64, 64, 64, bfloat16_t(0.000000e+00f));
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
    tl::ascend::copy_ub_to_ub<float, bfloat16_t, 4096>(src_ub2[0], a2_bf[0], 64, 64, 64, 64, 64, 64);
    for (int32_t i_2 = 0; i_2 < 2; ++i_2) {
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(7);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(7);
      AscendC::PipeBarrier<PIPE_MTE3>();
      tl::ascend::copy_ub_to_gm<float, 64, 64>(workspace_1[(cid * 4096)], src_ub1[0], 64, 64, 64);
      AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0);
      AscendC::CrossCoreWaitFlag(1);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
      AscendC::PipeBarrier<PIPE_MTE2>();
      tl::ascend::copy_gm_to_ub<float, 64, 64>(f1_ub[0], workspace_2[(cid * 4096)], 64, 64, 64, 0);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(0);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(f1_half[0], f1_ub[0], 64, 64, 64, 64, 64, 64);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
      tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(O1[((cid * 4096) + (i_2 * 64))], f1_half[0], 64, 64, ((i_2 == 0) ? 64 : 0));
    }
    for (int32_t i_3 = 0; i_3 < 2; ++i_3) {
      AscendC::PipeBarrier<PIPE_MTE3>();
      tl::ascend::copy_ub_to_gm<float, 64, 64>(workspace_3[(cid * 4096)], src_ub2[0], 64, 64, 64);
      AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(2);
      AscendC::CrossCoreWaitFlag(3);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(0);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(0);
      AscendC::PipeBarrier<PIPE_MTE2>();
      tl::ascend::copy_gm_to_ub<float, 64, 64>(f2_ub[0], workspace_4[(cid * 4096)], 64, 64, 64, 0);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(2);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(2);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(f2_half[0], f2_ub[0], 64, 64, 64, 64, 64, 64);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(7);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(7);
      tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(O2[((cid * 4096) + (i_3 * 64))], f2_half[0], 64, 64, ((i_3 == 0) ? 64 : 0));
    }
  }
}

void main_kernel_tiling() {
}

extern "C" void call(uint8_t* A1_handle, uint8_t* A2_handle, uint8_t* X_handle, uint8_t* Y_handle, uint8_t* O1_handle, uint8_t* O2_handle, uint8_t* workspace_1_handle, uint8_t* workspace_2_handle, uint8_t* workspace_3_handle, uint8_t* workspace_4_handle, aclrtStream stream) {
  uint32_t fftsLen{0};
  uint64_t fftsAddr{0};
  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
  main_kernel_tiling();
  main_kernel<<<2, nullptr, stream>>>(A1_handle, A2_handle, X_handle, Y_handle, O1_handle, O2_handle, workspace_1_handle, workspace_2_handle, workspace_3_handle, workspace_4_handle, fftsAddr);
}
