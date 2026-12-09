#include "tl_templates/ascend/common.h"
#include "acl/acl.h"
#include <runtime/rt_ffts.h>
using namespace Catlass;
using uint = unsigned int;
using uchar = unsigned char;
using ushort = unsigned short;

extern "C" __global__ __aicore__ void main_kernel( GM_ADDR K_handle,  GM_ADDR V_handle,  GM_ADDR BetaFlat_handle,  GM_ADDR G_handle,  GM_ADDR A_handle,  GM_ADDR W_handle,  GM_ADDR U_handle,  GM_ADDR KG_handle,  GM_ADDR workspace_1_handle,  GM_ADDR workspace_2_handle,  GM_ADDR workspace_3_handle,  GM_ADDR workspace_4_handle,  GM_ADDR workspace_5_handle,  GM_ADDR workspace_6_handle, uint64_t fftsAddr) {
  KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_1);
  AscendC::TPipe pipe;

  AscendC::GlobalTensor<bfloat16_t> K;
  K.SetGlobalBuffer((__gm__ bfloat16_t*)K_handle);
  AscendC::GlobalTensor<bfloat16_t> V;
  V.SetGlobalBuffer((__gm__ bfloat16_t*)V_handle);
  AscendC::GlobalTensor<bfloat16_t> BetaFlat;
  BetaFlat.SetGlobalBuffer((__gm__ bfloat16_t*)BetaFlat_handle);
  AscendC::GlobalTensor<float> G;
  G.SetGlobalBuffer((__gm__ float*)G_handle);
  AscendC::GlobalTensor<bfloat16_t> A;
  A.SetGlobalBuffer((__gm__ bfloat16_t*)A_handle);
  AscendC::GlobalTensor<bfloat16_t> W;
  W.SetGlobalBuffer((__gm__ bfloat16_t*)W_handle);
  AscendC::GlobalTensor<bfloat16_t> U;
  U.SetGlobalBuffer((__gm__ bfloat16_t*)U_handle);
  AscendC::GlobalTensor<bfloat16_t> KG;
  KG.SetGlobalBuffer((__gm__ bfloat16_t*)KG_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_1;
  workspace_1.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_1_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_2;
  workspace_2.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_2_handle);
  AscendC::GlobalTensor<float> workspace_3;
  workspace_3.SetGlobalBuffer((__gm__ float*)workspace_3_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_4;
  workspace_4.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_4_handle);
  AscendC::GlobalTensor<bfloat16_t> workspace_5;
  workspace_5.SetGlobalBuffer((__gm__ bfloat16_t*)workspace_5_handle);
  AscendC::GlobalTensor<float> workspace_6;
  workspace_6.SetGlobalBuffer((__gm__ float*)workspace_6_handle);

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
  auto A_l1 = ascend_l1.GetWithOffset<bfloat16_t>(4096, 0);
  auto vb_hi_l1 = ascend_l1.GetWithOffset<bfloat16_t>(4096, 8192);
  auto u_frag = ascend_l0c.GetWithOffset<float>(4096, 0);
  auto vb_lo_l1 = ascend_l1.GetWithOffset<bfloat16_t>(4096, 16384);
  auto kbg_hi_l1 = ascend_l1.GetWithOffset<bfloat16_t>(4096, 24576);
  auto w_frag = ascend_l0c.GetWithOffset<float>(4096, 16384);
  auto kbg_lo_l1 = ascend_l1.GetWithOffset<bfloat16_t>(4096, 32768);
  auto beta_tile = ascend_ub.GetWithOffset<bfloat16_t>(4096, 0);
  auto off_i32 = ascend_ub.GetWithOffset<int>(64, 8192);
  auto off_u32 = ascend_ub.GetWithOffset<uint32_t>(64, 8448);
  auto bt_bf = ascend_ub.GetWithOffset<bfloat16_t>(64, 8704);
  auto bt = ascend_ub.GetWithOffset<float>(64, 8832);
  auto tmp_ub = ascend_ub.GetWithOffset<uint8_t>(256, 50048);
  auto v_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 9088);
  auto v_ub = ascend_ub.GetWithOffset<float>(4096, 17280);
  auto bt2d_v = ascend_ub.GetWithOffset<float>(4096, 33664);
  auto vb_hi_ub = ascend_ub.GetWithOffset<bfloat16_t>(4096, 50304);
  auto vb_hi_f32 = ascend_ub.GetWithOffset<float>(4096, 58496);
  auto vb_lo_f32 = ascend_ub.GetWithOffset<float>(4096, 74880);
  auto vb_lo_ub = ascend_ub.GetWithOffset<bfloat16_t>(4096, 91264);
  auto u_ub = ascend_ub.GetWithOffset<float>(4096, 99456);
  auto u_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 115840);
  auto k_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 124032);
  auto k_ub = ascend_ub.GetWithOffset<float>(4096, 132224);
  auto g_ub = ascend_ub.GetWithOffset<float>(4096, 148608);
  auto gL_ub = ascend_ub.GetWithOffset<float>(4096, 164992);
  auto gexp_ub = ascend_ub.GetWithOffset<float>(4096, 9088);
  auto bt2d_k = ascend_ub.GetWithOffset<float>(4096, 25472);
  auto kbg_f32 = ascend_ub.GetWithOffset<float>(4096, 50304);
  auto kbg_hi_ub = ascend_ub.GetWithOffset<bfloat16_t>(4096, 181376);
  auto kbg_hi_f32 = ascend_ub.GetWithOffset<float>(4096, 9088);
  auto kbg_lo_f32 = ascend_ub.GetWithOffset<float>(4096, 25472);
  auto kbg_lo_ub = ascend_ub.GetWithOffset<bfloat16_t>(4096, 0);
  auto w_ub = ascend_ub.GetWithOffset<float>(4096, 9088);
  auto w_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 0);
  auto gn_ub = ascend_ub.GetWithOffset<float>(64, 189568);
  auto gn2d_ub = ascend_ub.GetWithOffset<float>(4096, 9088);
  auto kg_ub = ascend_ub.GetWithOffset<float>(4096, 25472);
  auto kg_half = ascend_ub.GetWithOffset<bfloat16_t>(4096, 0);
  auto vid = AscendC::GetSubBlockIdx();
  if ASCEND_IS_AIC {
    tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 64>(A_l1[0], A[(((cid % 128) * 262144) + ((cid / 128) * 64))], 4096, 64, 64, true);
    for (int32_t i_v_outer = 0; i_v_outer < 1; ++i_v_outer) {
      for (int32_t i = 0; i < 2; ++i) {
        AscendC::CrossCoreWaitFlag(0);
        AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(4);
        AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(4);
        AscendC::PipeBarrier<PIPE_MTE2>();
        tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 64>(vb_hi_l1[0], workspace_1[((i * 33554432) + (cid * 4096))], 64, 0, 0, true);
        AscendC::SetFlag<AscendC::HardEvent::FIX_M>(5);
        AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(5);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(1);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(1);
        AscendC::PipeBarrier<PIPE_M>();
        tl::ascend::gemm_v0<bfloat16_t, float, 64, 64, 64, false, false, 128, false>(A_l1[0], vb_hi_l1[0], u_frag[0], ascend_l0a, ascend_l0b, (bool)1, 64);
        AscendC::CrossCoreWaitFlag(1);
        tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 64>(vb_lo_l1[0], workspace_2[((i * 33554432) + (cid * 4096))], 64, 0, 0, true);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(2);
        AscendC::PipeBarrier<PIPE_M>();
        tl::ascend::gemm_v0<bfloat16_t, float, 64, 64, 64, false, false, 128, false>(A_l1[0], vb_lo_l1[0], u_frag[0], ascend_l0a, ascend_l0b, (bool)0, 64);
        AscendC::SetFlag<AscendC::HardEvent::M_FIX>(3);
        AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(3);
        AscendC::PipeBarrier<PIPE_FIX>();
        tl::ascend::copy_l0c_to_gm<float, float, layout::RowMajor, 64, 64, 0>(workspace_3[((i * 33554432) + (cid * 4096))], u_frag[0], 64, 0, 0);
        AscendC::CrossCoreSetFlag<2, PIPE_FIX>(2);
      }
    }
    for (int32_t i_k = 0; i_k < 2; ++i_k) {
      AscendC::CrossCoreWaitFlag(3);
      AscendC::SetFlag<AscendC::HardEvent::M_MTE2>(6);
      AscendC::WaitFlag<AscendC::HardEvent::M_MTE2>(6);
      AscendC::PipeBarrier<PIPE_MTE2>();
      tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 64>(kbg_hi_l1[0], workspace_4[(cid * 4096)], 64, 0, 0, true);
      AscendC::SetFlag<AscendC::HardEvent::FIX_M>(7);
      AscendC::WaitFlag<AscendC::HardEvent::FIX_M>(7);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(3);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(3);
      AscendC::PipeBarrier<PIPE_M>();
      tl::ascend::gemm_v0<bfloat16_t, float, 64, 64, 64, false, false, 128, false>(A_l1[0], kbg_hi_l1[0], w_frag[0], ascend_l0a, ascend_l0b, (bool)1, 64);
      AscendC::CrossCoreWaitFlag(4);
      tl::ascend::copy_gm_to_l1<bfloat16_t, 64, 64>(kbg_lo_l1[0], workspace_5[(cid * 4096)], 64, 0, 0, true);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_M>(4);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_M>(4);
      AscendC::PipeBarrier<PIPE_M>();
      tl::ascend::gemm_v0<bfloat16_t, float, 64, 64, 64, false, false, 128, false>(A_l1[0], kbg_lo_l1[0], w_frag[0], ascend_l0a, ascend_l0b, (bool)0, 64);
      AscendC::SetFlag<AscendC::HardEvent::M_FIX>(5);
      AscendC::WaitFlag<AscendC::HardEvent::M_FIX>(5);
      AscendC::PipeBarrier<PIPE_FIX>();
      tl::ascend::copy_l0c_to_gm<float, float, layout::RowMajor, 64, 64, 0>(workspace_6[(cid * 4096)], w_frag[0], 64, 0, 0);
      AscendC::CrossCoreSetFlag<2, PIPE_FIX>(5);
    }
  }
  if ASCEND_IS_AIV {
    tl::ascend::copy_gm_to_ub<bfloat16_t, 4096>(beta_tile[0], BetaFlat[((cid % 128) * 4096)], 524288, 1, 4096, bfloat16_t(0.000000e+00f));
    AscendC::SetMaskNorm();
    AscendC::SetVectorMask<uint8_t>((uint64_t)0, 0xffffffffffffffffULL);
    tl::ascend::ArithProgression<int>(off_i32[0], ((cid / 128) * 2), 128, 64);
    AscendC::LocalTensor<uint32_t> off_u32 = off_i32.ReinterpretCast<uint32_t>();
    AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
    AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
    AscendC::SetMaskNorm();
    AscendC::Gather(bt_bf[0], beta_tile[0], off_u32[0], 0, 64);
    AscendC::PipeBarrier<PIPE_V>();
    tl::ascend::copy_ub_to_ub<float, bfloat16_t, 64>(bt[0], bt_bf[0], 1, 64, 64, 1, 64, 64);
    for (int32_t i_v_outer_1 = 0; i_v_outer_1 < 1; ++i_v_outer_1) {
      for (int32_t i_1 = 0; i_1 < 2; ++i_1) {
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(6);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(6);
        AscendC::PipeBarrier<PIPE_MTE2>();
        tl::ascend::copy_gm_to_ub<bfloat16_t, 64, 64>(v_half[0], V[((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_1 * 64))], 8192, 64, 64, bfloat16_t(0.000000e+00f));
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(4);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(4);
        tl::ascend::copy_ub_to_ub<float, bfloat16_t, 4096>(v_ub[0], v_half[0], 64, 64, 64, 64, 64, 64);
        AscendC::PipeBarrier<PIPE_V>();
        tl::ascend::Broadcast<float, 2, 1, false>(bt2d_v[0],bt[0],tmp_ub[0],(uint32_t[]){64, 64}, (uint32_t[]){64, 1});
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::SetMaskNorm();
        AscendC::SetVectorMask<uint8_t>((uint64_t)0, 0xffffffffffffffffULL);
        AscendC::Mul<float, false>(v_ub[0], v_ub[0], bt2d_v[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
        AscendC::PipeBarrier<PIPE_V>();
        tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(vb_hi_ub[0], v_ub[0], 64, 64, 64, 64, 64, 64);
        AscendC::PipeBarrier<PIPE_V>();
        tl::ascend::copy_ub_to_ub<float, bfloat16_t, 4096>(vb_hi_f32[0], vb_hi_ub[0], 64, 64, 64, 64, 64, 64);
        AscendC::PipeBarrier<PIPE_V>();
        AscendC::Sub<float, false>(vb_lo_f32[0], v_ub[0], vb_hi_f32[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
        AscendC::PipeBarrier<PIPE_V>();
        tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(vb_lo_ub[0], vb_lo_f32[0], 64, 64, 64, 64, 64, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
        AscendC::PipeBarrier<PIPE_MTE3>();
        tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(workspace_1[((i_1 * 33554432) + (cid * 4096))], vb_hi_ub[0], 64, 64, 64);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(0);
        tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(workspace_2[((i_1 * 33554432) + (cid * 4096))], vb_lo_ub[0], 64, 64, 64);
        AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(1);
      }
      for (int32_t i_2 = 0; i_2 < 2; ++i_2) {
        AscendC::CrossCoreWaitFlag(2);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(4);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(4);
        AscendC::PipeBarrier<PIPE_MTE2>();
        tl::ascend::copy_gm_to_ub<float, 64, 64>(u_ub[0], workspace_3[((i_2 * 33554432) + (cid * 4096))], 64, 64, 64, 0);
        AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(2);
        AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(2);
        AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(6);
        AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(6);
        AscendC::PipeBarrier<PIPE_V>();
        tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(u_half[0], u_ub[0], 64, 64, 64, 64, 64, 64);
        AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(3);
        AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(3);
        AscendC::PipeBarrier<PIPE_MTE3>();
        tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(U[((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_2 * 64))], u_half[0], 8192, 64, 64);
      }
    }
    for (int32_t i_k_1 = 0; i_k_1 < 2; ++i_k_1) {
      tl::ascend::copy_gm_to_ub<bfloat16_t, 64, 64>(k_half[0], K[((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_k_1 * 64))], 8192, 64, 64, bfloat16_t(0.000000e+00f));
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
      tl::ascend::copy_ub_to_ub<float, bfloat16_t, 4096>(k_ub[0], k_half[0], 64, 64, 64, 64, 64, 64);
      tl::ascend::copy_gm_to_ub<float, 64, 64>(g_ub[0], G[((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_k_1 * 64))], 8192, 64, 64, 0.000000e+00f);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(7);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(7);
      {
      AscendC::Muls<float, false>(gL_ub[0], g_ub[0], 6.931472e-01f, AscendC::MASK_PLACEHOLDER, 64, AscendC::UnaryRepeatParams());
      }
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Exp<float, false>(gexp_ub[0], gL_ub[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::UnaryRepeatParams());
      tl::ascend::Broadcast<float, 2, 1, false>(bt2d_k[0],bt[0],tmp_ub[0],(uint32_t[]){64, 64}, (uint32_t[]){64, 1});
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(0);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(0);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::SetMaskNorm();
      AscendC::SetVectorMask<uint8_t>((uint64_t)0, 0xffffffffffffffffULL);
      AscendC::Mul<float, false>(kbg_f32[0], k_ub[0], bt2d_k[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul<float, false>(kbg_f32[0], kbg_f32[0], gexp_ub[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(kbg_hi_ub[0], kbg_f32[0], 64, 64, 64, 64, 64, 64);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<float, bfloat16_t, 4096>(kbg_hi_f32[0], kbg_hi_ub[0], 64, 64, 64, 64, 64, 64);
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Sub<float, false>(kbg_lo_f32[0], kbg_f32[0], kbg_hi_f32[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(3);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(3);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(kbg_lo_ub[0], kbg_lo_f32[0], 64, 64, 64, 64, 64, 64);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(1);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(1);
      AscendC::PipeBarrier<PIPE_MTE3>();
      tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(workspace_4[(cid * 4096)], kbg_hi_ub[0], 64, 64, 64);
      AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(3);
      tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(workspace_5[(cid * 4096)], kbg_lo_ub[0], 64, 64, 64);
      AscendC::CrossCoreSetFlag<2, PIPE_MTE3>(4);
      AscendC::CrossCoreWaitFlag(5);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE2>(2);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE2>(2);
      AscendC::PipeBarrier<PIPE_MTE2>();
      tl::ascend::copy_gm_to_ub<float, 64, 64>(w_ub[0], workspace_6[(cid * 4096)], 64, 64, 64, 0);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(3);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(3);
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(4);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(4);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(w_half[0], w_ub[0], 64, 64, 64, 64, 64, 64);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(5);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(5);
      tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(W[((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_k_1 * 64))], w_half[0], 8192, 64, 64);
      tl::ascend::copy_gm_to_ub<float, 64>(gn_ub[0], G[(((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_k_1 * 64)) + 516096)], 128, 1, 64, 0.000000e+00f);
      AscendC::SetFlag<AscendC::HardEvent::MTE2_V>(6);
      AscendC::WaitFlag<AscendC::HardEvent::MTE2_V>(6);
      {
      AscendC::Muls<float, false>(gn_ub[0], gn_ub[0], 6.931472e-01f, AscendC::MASK_PLACEHOLDER, 1, AscendC::UnaryRepeatParams());
      }
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::Broadcast<float, 2, 0, false>(gn2d_ub[0],gn_ub[0],tmp_ub[0],(uint32_t[]){64, 64}, (uint32_t[]){1, 64});
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::SetMaskNorm();
      AscendC::SetVectorMask<uint8_t>((uint64_t)0, 0xffffffffffffffffULL);
      AscendC::Sub<float, false>(gn2d_ub[0], gn2d_ub[0], gL_ub[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Exp<float, false>(gn2d_ub[0], gn2d_ub[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::UnaryRepeatParams());
      AscendC::PipeBarrier<PIPE_V>();
      AscendC::Mul<float, false>(kg_ub[0], k_ub[0], gn2d_ub[0], AscendC::MASK_PLACEHOLDER, 64, AscendC::BinaryRepeatParams());
      AscendC::SetFlag<AscendC::HardEvent::MTE3_V>(7);
      AscendC::WaitFlag<AscendC::HardEvent::MTE3_V>(7);
      AscendC::PipeBarrier<PIPE_V>();
      tl::ascend::copy_ub_to_ub<bfloat16_t, float, 4096>(kg_half[0], kg_ub[0], 64, 64, 64, 64, 64, 64);
      AscendC::SetFlag<AscendC::HardEvent::V_MTE3>(0);
      AscendC::WaitFlag<AscendC::HardEvent::V_MTE3>(0);
      tl::ascend::copy_ub_to_gm<bfloat16_t, 64, 64>(KG[((((cid % 128) * 524288) + ((cid / 128) * 128)) + (i_k_1 * 64))], kg_half[0], 8192, 64, 64);
    }
  }
}

void main_kernel_tiling() {
}

extern "C" void call(uint8_t* K_handle, uint8_t* V_handle, uint8_t* BetaFlat_handle, uint8_t* G_handle, uint8_t* A_handle, uint8_t* W_handle, uint8_t* U_handle, uint8_t* KG_handle, uint8_t* workspace_1_handle, uint8_t* workspace_2_handle, uint8_t* workspace_3_handle, uint8_t* workspace_4_handle, uint8_t* workspace_5_handle, uint8_t* workspace_6_handle, aclrtStream stream) {
  uint32_t fftsLen{0};
  uint64_t fftsAddr{0};
  rtGetC2cCtrlAddr(&fftsAddr, &fftsLen);
  main_kernel_tiling();
  main_kernel<<<8192, nullptr, stream>>>(K_handle, V_handle, BetaFlat_handle, G_handle, A_handle, W_handle, U_handle, KG_handle, workspace_1_handle, workspace_2_handle, workspace_3_handle, workspace_4_handle, workspace_5_handle, workspace_6_handle, fftsAddr);
}
