#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include "fg_ml_trained_weights.hpp"

// ============================================================================
// IntelMaskNet INT8 DP4a Neural Refiner (1/8-res) + Auto-Budget + Scene-Cut
// Header-only C++20 module shared by rendervulkan.cpp and host unit tests.
// ============================================================================

struct FgMlPackPush_t
{
    uint32_t u_width;
    uint32_t u_height;
    uint32_t u_fullW;
    uint32_t u_fullH;
};
static_assert( sizeof( FgMlPackPush_t ) == 16u, "FgMlPackPush_t must match cs_framegen_mask_pack.comp (16 B)" );

struct FgMlDp4aPush_t
{
    uint32_t u_width;
    uint32_t u_height;
    uint32_t u_inCh4;
    uint32_t u_outCh4;
    uint32_t u_wOff;
    uint32_t u_sOff;
    uint32_t u_bOff;
    uint32_t u_actMode; // 0 = sigmoid head -> dstMask, 1 = ReLU6 -> outAct, 2 = residual skip + ReLU6 -> outAct
    float    u_inScale;
    float    u_outInvScale;
    float    u_skipScale;
    uint32_t u_pad0;
};
static_assert( sizeof( FgMlDp4aPush_t ) == 48u, "FgMlDp4aPush_t must match cs_framegen_mask_dp4a.comp (48 B)" );

struct FgMlLayerDesc_t
{
    uint32_t inCh;
    uint32_t outCh;
    uint32_t inCh4;
    uint32_t outCh4;
    uint32_t wOff;    // int32 offset in WeightBuf
    uint32_t sOff;    // float offset in ParamBuf (scales)
    uint32_t bOff;    // float offset in ParamBuf (biases)
    uint32_t actMode; // 0 = sigmoid head, 1 = ReLU6, 2 = residual skip + ReLU6
    float    inScale;
    float    outInvScale;
    float    skipScale;
};

static constexpr float kFgMlInputScale    = 1.0f / 127.0f;
static constexpr float kFgMlRelu6Scale    = 6.0f / 127.0f;
static constexpr float kFgMlRelu6InvScale = 127.0f / 6.0f;
static constexpr uint32_t kFgMlMaxCh4     = 6u; // 24 / 4

// Exact IntelMaskNet 5-layer architecture (8 -> 24 -> 24 -> 24(+skip) -> 12 -> 4):
//   L0: 8  -> 24 (ReLU6),          wCount = 24*9*2 = 432,  sOff = 0,   bOff = 24
//   L1: 24 -> 24 (ReLU6),          wCount = 24*9*6 = 1296, sOff = 48,  bOff = 72
//   L2: 24 -> 24 (skip L0 + ReLU6),wCount = 24*9*6 = 1296, sOff = 96,  bOff = 120
//   L3: 24 -> 12 (ReLU6),          wCount = 12*9*6 = 648,  sOff = 144, bOff = 156
//   L4: 12 -> 4  (sigmoid -> mask),wCount = 4*9*3  = 108,  sOff = 168, bOff = 172
static constexpr uint32_t kFgMlNumLayers        = 5u;
static constexpr uint32_t kFgMlTotalWeightInt32 = 432u + 1296u + 1296u + 648u + 108u; // 3,780 int32s (15,120 B)
static constexpr uint32_t kFgMlTotalParamFloats = 176u;                               // 176 floats (704 B)

static constexpr std::array<FgMlLayerDesc_t, kFgMlNumLayers> kFgIntelMaskNetLayers = {{
    {  8u, 24u, 2u, 6u,    0u,   0u,  24u, 1u, kFgMlInputScale, kFgMlRelu6InvScale, 0.0f            },
    { 24u, 24u, 6u, 6u,  432u,  48u,  72u, 1u, kFgMlRelu6Scale, kFgMlRelu6InvScale, 0.0f            },
    { 24u, 24u, 6u, 6u, 1728u,  96u, 120u, 2u, kFgMlRelu6Scale, kFgMlRelu6InvScale, kFgMlRelu6Scale },
    { 24u, 12u, 6u, 3u, 3024u, 144u, 156u, 1u, kFgMlRelu6Scale, kFgMlRelu6InvScale, 0.0f            },
    { 12u,  4u, 3u, 1u, 3672u, 168u, 172u, 0u, kFgMlRelu6Scale, 1.0f,               0.0f            },
}};

struct FgMlRefinerWeights_t
{
    std::array<int32_t, kFgMlTotalWeightInt32> weights{};
    std::array<float, kFgMlTotalParamFloats>   params{};
    bool bLoadedFromDisk = false;
};

inline void FgMlSetWeightTap(
    FgMlRefinerWeights_t &w,
    uint32_t layerIdx,
    uint32_t oc,
    uint32_t ky,
    uint32_t kx,
    uint32_t ic,
    int8_t qVal )
{
    const FgMlLayerDesc_t &L = kFgIntelMaskNetLayers[ layerIdx ];
    const uint32_t ic4 = ic >> 2;
    const uint32_t lane = ic & 3u;
    const uint32_t idx = L.wOff + ( oc * 9u + ky * 3u + kx ) * L.inCh4 + ic4;
    const uint32_t shift = lane * 8u;
    uint32_t word = uint32_t( w.weights[ idx ] );
    word &= ~( 0xFFu << shift );
    word |= ( uint32_t( uint8_t( qVal ) ) << shift );
    w.weights[ idx ] = int32_t( word );
}

// Builds deterministic embedded INT8 weights implementing a spatially-denoised,
// photometric-mismatch-aware pass-through mask refiner out-of-the-box with zero external files.
inline FgMlRefinerWeights_t BuildDefaultIntelMaskNetWeights()
{
    FgMlRefinerWeights_t w{};
    w.weights.fill( 0 );
    w.params.fill( 0.0f );

    // Default safe non-zero scale for unused channels
    for ( uint32_t li = 0; li < kFgMlNumLayers; li++ )
    {
        const auto &L = kFgIntelMaskNetLayers[ li ];
        for ( uint32_t oc = 0; oc < L.outCh; oc++ )
            w.params[ L.sOff + oc ] = 1.0f / 127.0f;
    }

    // L0 (8 -> 24, ReLU6):
    //   oc=0: 4.0 * conf_in (ic=6)
    //   oc=1: 4.0 * occl_in (ic=7)
    //   oc=2: 4.0 * max(0, w0 - w1) (ic=2:+127, ic=3:-127)
    //   oc=3: 4.0 * max(0, w1 - w0) (ic=2:-127, ic=3:+127)
    FgMlSetWeightTap( w, 0, 0, 1, 1, 6, 127 );
    FgMlSetWeightTap( w, 0, 1, 1, 1, 7, 127 );
    FgMlSetWeightTap( w, 0, 2, 1, 1, 2, 127 );
    FgMlSetWeightTap( w, 0, 2, 1, 1, 3, -127 );
    FgMlSetWeightTap( w, 0, 3, 1, 1, 2, -127 );
    FgMlSetWeightTap( w, 0, 3, 1, 1, 3, 127 );
    for ( uint32_t oc = 0; oc < 4u; oc++ )
        w.params[ kFgIntelMaskNetLayers[ 0 ].sOff + oc ] = 4.0f / 127.0f;

    // L1 (24 -> 24, ReLU6): 3x3 cross spatial denoiser (center=64, 4-neighbors=16, sum=128)
    for ( uint32_t oc = 0; oc < 4u; oc++ )
    {
        FgMlSetWeightTap( w, 1, oc, 1, 1, oc, 64 );
        FgMlSetWeightTap( w, 1, oc, 0, 1, oc, 16 );
        FgMlSetWeightTap( w, 1, oc, 2, 1, oc, 16 );
        FgMlSetWeightTap( w, 1, oc, 1, 0, oc, 16 );
        FgMlSetWeightTap( w, 1, oc, 1, 2, oc, 16 );
        w.params[ kFgIntelMaskNetLayers[ 1 ].sOff + oc ] = 1.0f / 128.0f;
    }

    // L2 (24 -> 24, residual skip L0 + ReLU6): 0.25 * L1 + 1.0 * L0 => 1.25 * 4.0 * x = 5.0 * x (<= 5.0 < 6.0)
    for ( uint32_t oc = 0; oc < 4u; oc++ )
    {
        FgMlSetWeightTap( w, 2, oc, 1, 1, oc, 127 );
        w.params[ kFgIntelMaskNetLayers[ 2 ].sOff + oc ] = 0.25f / 127.0f;
    }

    // L3 (24 -> 12, ReLU6): identity pass-through for oc=0..3
    for ( uint32_t oc = 0; oc < 4u; oc++ )
    {
        FgMlSetWeightTap( w, 3, oc, 1, 1, oc, 127 );
        w.params[ kFgIntelMaskNetLayers[ 3 ].sOff + oc ] = 1.0f / 127.0f;
    }

    // L4 (12 -> 4, sigmoid head -> dstMask):
    //   oc=0 (conf_ml):  sigmoid(6.0*(conf - 0.5) - 3.0*|w0 - w1|)
    //   oc=1 (occl_ml):  sigmoid(6.0*(occl - 0.5) + 2.27*|w0 - w1|)
    //   oc=2 (blend_ml): sigmoid(0.0) = 0.5
    //   oc=3 (valid):    sigmoid(8.0) ~ 1.0 (shader also forces alpha=1.0)
    FgMlSetWeightTap( w, 4, 0, 1, 1, 0, 127 );
    FgMlSetWeightTap( w, 4, 0, 1, 1, 2, -64 );
    FgMlSetWeightTap( w, 4, 0, 1, 1, 3, -64 );
    w.params[ kFgIntelMaskNetLayers[ 4 ].sOff + 0 ] = 1.2f / 127.0f;
    w.params[ kFgIntelMaskNetLayers[ 4 ].bOff + 0 ] = -3.0f;

    FgMlSetWeightTap( w, 4, 1, 1, 1, 1, 127 );
    FgMlSetWeightTap( w, 4, 1, 1, 1, 2, 48 );
    FgMlSetWeightTap( w, 4, 1, 1, 1, 3, 48 );
    w.params[ kFgIntelMaskNetLayers[ 4 ].sOff + 1 ] = 1.2f / 127.0f;
    w.params[ kFgIntelMaskNetLayers[ 4 ].bOff + 1 ] = -3.0f;

    w.params[ kFgIntelMaskNetLayers[ 4 ].sOff + 2 ] = 1.0f / 127.0f;
    w.params[ kFgIntelMaskNetLayers[ 4 ].bOff + 2 ] = 0.0f;

    w.params[ kFgIntelMaskNetLayers[ 4 ].sOff + 3 ] = 1.0f / 127.0f;
    w.params[ kFgIntelMaskNetLayers[ 4 ].bOff + 3 ] = 8.0f;

    return w;
}

inline bool LoadIntelMaskNetWeightsFromDir(
    const char *pszDir,
    FgMlRefinerWeights_t &out,
    std::string *pErr = nullptr )
{
    if ( !pszDir || !pszDir[ 0 ] )
        return false;

    const std::string wPath = std::string( pszDir ) + "/weights_i32.bin";
    const std::string pPath = std::string( pszDir ) + "/params_f32.bin";

    FILE *fw = std::fopen( wPath.c_str(), "rb" );
    if ( !fw )
    {
        if ( pErr ) *pErr = "cannot open " + wPath;
        return false;
    }
    FILE *fp = std::fopen( pPath.c_str(), "rb" );
    if ( !fp )
    {
        std::fclose( fw );
        if ( pErr ) *pErr = "cannot open " + pPath;
        return false;
    }

    FgMlRefinerWeights_t tmp{};
    const size_t nW = std::fread( tmp.weights.data(), sizeof( int32_t ), tmp.weights.size(), fw );
    const size_t nP = std::fread( tmp.params.data(), sizeof( float ), tmp.params.size(), fp );
    const bool bWExtra = ( std::fgetc( fw ) != EOF );
    const bool bPExtra = ( std::fgetc( fp ) != EOF );
    std::fclose( fw );
    std::fclose( fp );

    if ( nW != tmp.weights.size() || bWExtra )
    {
        if ( pErr ) *pErr = "weights_i32.bin size mismatch (expected 15120 bytes)";
        return false;
    }
    if ( nP != tmp.params.size() || bPExtra )
    {
        if ( pErr ) *pErr = "params_f32.bin size mismatch (expected 704 bytes)";
        return false;
    }
    for ( float v : tmp.params )
    {
        if ( !std::isfinite( v ) )
        {
            if ( pErr ) *pErr = "params_f32.bin contains non-finite float";
            return false;
        }
    }

    tmp.bLoadedFromDisk = true;
    out = tmp;
    return true;
}

// ============================================================================
// Bit-accurate CPU reference simulator for IntelMaskNet DP4a shaders
// ============================================================================
inline int32_t FgMlDotPacked4x8( int32_t a, int32_t b )
{
    int32_t sum = 0;
    for ( uint32_t i = 0; i < 4u; i++ )
    {
        const int8_t sa = int8_t( ( uint32_t( a ) >> ( i * 8u ) ) & 0xFFu );
        const int8_t sb = int8_t( ( uint32_t( b ) >> ( i * 8u ) ) & 0xFFu );
        sum += int32_t( sa ) * int32_t( sb );
    }
    return sum;
}

inline int32_t FgMlPack4U7( float a, float b, float c, float d )
{
    auto q = []( float x ) -> uint32_t {
        const float clamped = std::clamp( x, 0.0f, 1.0f ) * 127.0f;
        const int v = std::clamp( int( std::nearbyint( clamped ) ), 0, 127 );
        return uint32_t( v ) & 0xFFu;
    };
    return int32_t( q( a ) | ( q( b ) << 8u ) | ( q( c ) << 16u ) | ( q( d ) << 24u ) );
}

// Runs all 5 IntelMaskNet INT8 DP4a layers on CPU given packed 8-channel input (2 int32s/px)
// and outputs RGBA32F dstMask (4 floats/px: conf_ml, occl_ml, blend_ml, 1.0).
inline void FgMlRefinerCpuForward(
    const FgMlRefinerWeights_t &w,
    uint32_t width,
    uint32_t height,
    const std::vector<int32_t> &inPacked8,
    std::vector<float> &outMaskRgba )
{
    const size_t nPx = size_t( width ) * size_t( height );
    outMaskRgba.assign( nPx * 4u, 0.0f );
    if ( nPx == 0 || inPacked8.size() < nPx * 2u )
        return;

    std::vector<int32_t> bufA( nPx * kFgMlMaxCh4, 0 );
    std::vector<int32_t> bufB( nPx * kFgMlMaxCh4, 0 );
    std::vector<int32_t> skip0( nPx * kFgMlMaxCh4, 0 );

    auto runLayer = [&]( uint32_t li, const int32_t *inBuf, int32_t *outBuf, const int32_t *skipBuf ) {
        const FgMlLayerDesc_t &L = kFgIntelMaskNetLayers[ li ];
        for ( uint32_t oy = 0; oy < height; oy++ )
        {
            for ( uint32_t ox = 0; ox < width; ox++ )
            {
                const size_t px = size_t( oy ) * width + ox;
                for ( uint32_t oc4 = 0; oc4 < L.outCh4; oc4++ )
                {
                    const int32_t skipPacked = ( L.actMode == 2u && skipBuf ) ? skipBuf[ px * L.outCh4 + oc4 ] : 0;
                    int32_t packedOut = 0;
                    float headOut[ 4 ] = {};

                    for ( uint32_t lane = 0; lane < 4u; lane++ )
                    {
                        const uint32_t oc = oc4 * 4u + lane;
                        int32_t acc = 0;
                        const uint32_t wBase = L.wOff + oc * 9u * L.inCh4;

                        for ( int ky = 0; ky < 3; ky++ )
                        {
                            const int gy = int( oy ) + ky - 1;
                            if ( gy < 0 || gy >= int( height ) )
                                continue;
                            for ( int kx = 0; kx < 3; kx++ )
                            {
                                const int gx = int( ox ) + kx - 1;
                                if ( gx < 0 || gx >= int( width ) )
                                    continue;
                                const size_t inOff = ( size_t( gy ) * width + size_t( gx ) ) * L.inCh4;
                                const uint32_t wTap = wBase + uint32_t( ky * 3 + kx ) * L.inCh4;
                                for ( uint32_t ic4 = 0; ic4 < L.inCh4; ic4++ )
                                    acc += FgMlDotPacked4x8( inBuf[ inOff + ic4 ], w.weights[ wTap + ic4 ] );
                            }
                        }

                        float val = float( acc ) * ( L.inScale * w.params[ L.sOff + oc ] ) + w.params[ L.bOff + oc ];
                        if ( L.actMode == 2u )
                        {
                            const int8_t skipByte = int8_t( ( uint32_t( skipPacked ) >> ( lane * 8u ) ) & 0xFFu );
                            val += float( skipByte ) * L.skipScale;
                        }

                        if ( L.actMode == 0u )
                        {
                            headOut[ lane ] = 1.0f / ( 1.0f + std::exp( -val ) );
                        }
                        else
                        {
                            val = std::clamp( val, 0.0f, 6.0f );
                            const int q = std::clamp( int( std::nearbyint( val * L.outInvScale ) ), 0, 127 );
                            packedOut |= ( ( q & 0xFF ) << ( lane * 8u ) );
                        }
                    }

                    if ( L.actMode == 0u )
                    {
                        outMaskRgba[ px * 4u + 0u ] = headOut[ 0 ];
                        outMaskRgba[ px * 4u + 1u ] = headOut[ 1 ];
                        outMaskRgba[ px * 4u + 2u ] = headOut[ 2 ];
                        outMaskRgba[ px * 4u + 3u ] = 1.0f;
                    }
                    else
                    {
                        outBuf[ px * L.outCh4 + oc4 ] = packedOut;
                    }
                }
            }
        }
    };

    runLayer( 0, inPacked8.data(), skip0.data(), nullptr );      // L0 -> skip0
    runLayer( 1, skip0.data(),     bufA.data(),  nullptr );      // L1 -> bufA
    runLayer( 2, bufA.data(),      bufB.data(),  skip0.data() ); // L2 (+skip0) -> bufB
    runLayer( 3, bufB.data(),      bufA.data(),  nullptr );      // L3 -> bufA
    runLayer( 4, bufA.data(),      nullptr,      nullptr );      // L4 -> outMaskRgba
}

// ============================================================================
// Scene-Cut & Loading-Screen Suppression Helper
// ============================================================================
static constexpr float kFgDefaultLowConfCutThresh = 0.65f;

inline bool FgShouldSuppressSceneCut(
    float flGlobalLumaDelta,
    float flSceneCutThresh,
    float flLowConfFrac,
    float flLowConfCutThresh = kFgDefaultLowConfCutThresh )
{
    return ( flGlobalLumaDelta > flSceneCutThresh ) || ( flLowConfFrac > flLowConfCutThresh );
}

// ============================================================================
// Closed-Loop Auto-Budget Controller (40% target frame budget with hysteresis)
// Tiers: ML_REFINER -> STANDARD_FP16 -> LIGHTWEIGHT_BLEND
// ============================================================================
enum class FgQualityTier : uint32_t
{
    LIGHTWEIGHT_BLEND = 0,
    STANDARD_FP16     = 1,
    ML_REFINER        = 2,
    ML_ULTRA          = 3,
    ML_TRANSFORMER    = 4,
};

inline const char *FgQualityTierName( FgQualityTier tier )
{
    switch ( tier )
    {
        case FgQualityTier::ML_TRANSFORMER:    return "ml_transformer";
        case FgQualityTier::ML_ULTRA:          return "ml_ultra";
        case FgQualityTier::ML_REFINER:        return "ml_refiner";
        case FgQualityTier::STANDARD_FP16:     return "standard_fp16";
        case FgQualityTier::LIGHTWEIGHT_BLEND:
        default:                               return "lightweight_blend";
    }
}

struct FgAutoBudgetController_t
{
    static constexpr float kOverBudgetRatio    = 0.40f; // step down if > 40% of target frame budget
    static constexpr float kHeadroomRatio      = 0.22f; // step up if < 22% of target frame budget
    static constexpr float kUltraHeadroomRatio       = 0.18f; // step up to ML_ULTRA only if < 18% of VBlank
    static constexpr float kTransformerHeadroomRatio = 0.14f; // step up to ML_TRANSFORMER only if < 14% of VBlank
    static constexpr int   kDownStreakReq   = 3;
    static constexpr int   kUpStreakReq     = 5;

    FgQualityTier eCurrentTier = FgQualityTier::STANDARD_FP16;
    int nOverBudgetStreak = 0;
    int nHeadroomStreak = 0;
    uint32_t uStepDownCount = 0;
    uint32_t uStepUpCount = 0;

    // Updates tier based on combined FrameGen + ML Refiner GPU time vs target frame budget.
    // Returns true if the tier changed.
    bool Update( float flCombinedGpuMs, float flTargetFrameMs, FgQualityTier eMaxAllowedTier )
    {
        if ( !std::isfinite( flCombinedGpuMs ) || flCombinedGpuMs < 0.0f )
            return false;
        const float flFrameMs = ( flTargetFrameMs > 1.0f && flTargetFrameMs < 100.0f ) ? flTargetFrameMs : 16.6667f;
        const float flBudgetMs = flFrameMs * kOverBudgetRatio;
        const float flHeadroomMs = flFrameMs * kHeadroomRatio;

        if ( uint32_t( eCurrentTier ) > uint32_t( eMaxAllowedTier ) )
            eCurrentTier = eMaxAllowedTier;

        if ( flCombinedGpuMs > flBudgetMs )
        {
            nHeadroomStreak = 0;
            if ( ++nOverBudgetStreak >= kDownStreakReq )
            {
                nOverBudgetStreak = 0;
                if ( eCurrentTier == FgQualityTier::ML_TRANSFORMER )
                {
                    eCurrentTier = FgQualityTier::ML_ULTRA;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::ML_ULTRA )
                {
                    eCurrentTier = FgQualityTier::ML_REFINER;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::ML_REFINER )
                {
                    eCurrentTier = FgQualityTier::STANDARD_FP16;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::STANDARD_FP16 )
                {
                    eCurrentTier = FgQualityTier::LIGHTWEIGHT_BLEND;
                    uStepDownCount++;
                    return true;
                }
            }
        }
        else if ( flCombinedGpuMs > 0.05f && flCombinedGpuMs < flHeadroomMs )
        {
            nOverBudgetStreak = 0;
            if ( ++nHeadroomStreak >= kUpStreakReq && uint32_t( eCurrentTier ) < uint32_t( eMaxAllowedTier ) )
            {
                nHeadroomStreak = 0;
                eCurrentTier = FgQualityTier( uint32_t( eCurrentTier ) + 1u );
                uStepUpCount++;
                return true;
            }
        }
        else
        {
            nOverBudgetStreak = 0;
            nHeadroomStreak = 0;
        }
        return false;
    }

    // Multi-Frame Generation (4x -> 3x -> 2x) + quality tier auto-budget controller.
    // Protects single-VBlank sub-frame budget (flTargetFrameMs = 1000 / OutputRefreshHz):
    // steps down multiplier (4x -> 3x -> 2x) before downgrading quality tiers,
    // and recovers quality tiers before stepping multiplier back up toward nMaxAllowedMult.
    bool UpdateWithMult(
        float flCombinedGpuMs,
        float flTargetFrameMs,
        FgQualityTier eMaxAllowedTier,
        int nMaxAllowedMult,
        int &ioCurrentMult )
    {
        if ( !std::isfinite( flCombinedGpuMs ) || flCombinedGpuMs < 0.0f )
            return false;
        const int nMaxMult = std::clamp( nMaxAllowedMult, 2, 4 );
        ioCurrentMult = std::clamp( ioCurrentMult, 2, nMaxMult );

        const float flFrameMs = ( flTargetFrameMs > 1.0f && flTargetFrameMs < 100.0f ) ? flTargetFrameMs : 16.6667f;
        const float flBudgetMs = flFrameMs * kOverBudgetRatio;
        const float flHeadroomMs = flFrameMs * kHeadroomRatio;

        if ( uint32_t( eCurrentTier ) > uint32_t( eMaxAllowedTier ) )
            eCurrentTier = eMaxAllowedTier;

        if ( flCombinedGpuMs > flBudgetMs )
        {
            nHeadroomStreak = 0;
            if ( ++nOverBudgetStreak >= kDownStreakReq )
            {
                nOverBudgetStreak = 0;
                if ( ioCurrentMult > 2 )
                {
                    ioCurrentMult--;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::ML_TRANSFORMER )
                {
                    eCurrentTier = FgQualityTier::ML_ULTRA;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::ML_ULTRA )
                {
                    eCurrentTier = FgQualityTier::ML_REFINER;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::ML_REFINER )
                {
                    eCurrentTier = FgQualityTier::STANDARD_FP16;
                    uStepDownCount++;
                    return true;
                }
                if ( eCurrentTier == FgQualityTier::STANDARD_FP16 )
                {
                    eCurrentTier = FgQualityTier::LIGHTWEIGHT_BLEND;
                    uStepDownCount++;
                    return true;
                }
            }
        }
        else if ( flCombinedGpuMs > 0.05f && flCombinedGpuMs < flHeadroomMs )
        {
            nOverBudgetStreak = 0;
            const uint32_t uNextTier = uint32_t( eCurrentTier ) + 1u;
            const bool bNeedTighterHeadroom = ( uNextTier <= uint32_t( eMaxAllowedTier ) ) && (
                ( uNextTier == uint32_t( FgQualityTier::ML_ULTRA ) && flCombinedGpuMs >= flFrameMs * kUltraHeadroomRatio ) ||
                ( uNextTier == uint32_t( FgQualityTier::ML_TRANSFORMER ) && flCombinedGpuMs >= flFrameMs * kTransformerHeadroomRatio ) );
            if ( bNeedTighterHeadroom && ioCurrentMult >= nMaxMult )
            {
                nHeadroomStreak = 0;
            }
            else if ( ++nHeadroomStreak >= kUpStreakReq )
            {
                nHeadroomStreak = 0;
                if ( uint32_t( eCurrentTier ) < uint32_t( eMaxAllowedTier ) )
                {
                    const FgQualityTier eNextTier = FgQualityTier( uNextTier );
                    const bool bAllowed =
                        ( eNextTier != FgQualityTier::ML_ULTRA || flCombinedGpuMs < flFrameMs * kUltraHeadroomRatio ) &&
                        ( eNextTier != FgQualityTier::ML_TRANSFORMER || flCombinedGpuMs < flFrameMs * kTransformerHeadroomRatio );
                    if ( bAllowed )
                    {
                        eCurrentTier = eNextTier;
                        uStepUpCount++;
                        return true;
                    }
                }
                if ( ioCurrentMult < nMaxMult )
                {
                    ioCurrentMult++;
                    uStepUpCount++;
                    return true;
                }
            }
        }
        else
        {
            nOverBudgetStreak = 0;
            nHeadroomStreak = 0;
        }
        return false;
    }
};

// ============================================================================
// Second-order Quadratic Motion-Trajectory Warp Reference (matches cs_framegen*.comp)
//   dispPrev = flowCurr * alpha + 0.5 * accel * alpha * (alpha - 1) * quadGate
//   dispCurr = flowCurr * (1 - alpha) - 0.5 * accel * alpha * (alpha - 1) * quadGate
// Automatically falls back to exact linear warp when prevConf <= 0.35 or currConf <= 0.35.
// ============================================================================
inline void FgQuadraticWarpDisp(
    float flowCurrX,
    float flowCurrY,
    float flowPrevX,
    float flowPrevY,
    float alpha,
    float confCurr,
    float confPrev,
    float &outDispPrevX,
    float &outDispPrevY,
    float &outDispCurrX,
    float &outDispCurrY )
{
    auto smoothstep = []( float edge0, float edge1, float x ) -> float {
        const float t = std::clamp( ( x - edge0 ) / ( edge1 - edge0 ), 0.0f, 1.0f );
        return t * t * ( 3.0f - 2.0f * t );
    };

    const float flowMag = std::hypot( flowCurrX, flowCurrY );
    const float maxAccel = std::max( 12.0f, flowMag * 0.75f );
    float accelX = flowCurrX - flowPrevX;
    float accelY = flowCurrY - flowPrevY;
    const float accelMag = std::hypot( accelX, accelY );
    if ( accelMag > maxAccel && accelMag > 1e-6f )
    {
        const float s = maxAccel / accelMag;
        accelX *= s;
        accelY *= s;
    }

    const float quadGate = smoothstep( 0.35f, 0.75f, confPrev ) * smoothstep( 0.35f, 0.75f, confCurr );
    const float k = 0.5f * alpha * ( alpha - 1.0f ) * quadGate;
    const float qx = accelX * k;
    const float qy = accelY * k;

    outDispPrevX = flowCurrX * alpha + qx;
    outDispPrevY = flowCurrY * alpha + qy;
    outDispCurrX = flowCurrX * ( 1.0f - alpha ) - qx;
    outDispCurrY = flowCurrY * ( 1.0f - alpha ) - qy;
}


// ============================================================================
// 1/4-Res IntelFlowRefineNet (cs_framegen_nn_dp4a.comp, ML_ULTRA tier)
// Architecture: 8 -> 16 (ReLU6) -> 16 (+skip, ReLU6) -> 4 (in-place flow refine)
// ============================================================================
struct FgNnDp4aPush_t
{
    uint32_t u_inW;
    uint32_t u_inH;
    uint32_t u_outW;
    uint32_t u_outH;
    uint32_t u_inCh4;
    uint32_t u_outCh;
    uint32_t u_stride;
    uint32_t u_actMode;     // 0=linear, 1=ReLU6, 2=skip+ReLU6, 3=in-place flow refine -> u_flowImg
    float    u_inScale;
    float    u_outInvScale;
    uint32_t u_weightOff;
    uint32_t u_scaleOff;
    uint32_t u_biasOff;
};
static_assert( sizeof( FgNnDp4aPush_t ) == 52u, "FgNnDp4aPush_t must match cs_framegen_nn_dp4a.comp (52 B)" );

static constexpr uint32_t kFgFlowRefineNumLayers        = 3u;
static constexpr uint32_t kFgFlowRefineMaxCh4           = 4u; // 16 / 4
static constexpr uint32_t kFgFlowRefineTotalWeightInt32 = 1008u; // 288 + 576 + 144
static constexpr uint32_t kFgFlowRefineTotalParamFloats = 72u;   // (16+16)*2 + (4+4)

struct FgFlowRefineLayerDesc_t
{
    uint32_t inCh;
    uint32_t outCh;
    uint32_t inCh4;
    uint32_t outCh4;
    uint32_t wOff;
    uint32_t sOff;
    uint32_t bOff;
    uint32_t actMode;
    float    inScale;
    float    outInvScale;
};

static constexpr std::array<FgFlowRefineLayerDesc_t, kFgFlowRefineNumLayers> kFgFlowRefineLayers = {{
    {  8u, 16u, 2u, 4u,   0u,  0u, 16u, 1u, kFgMlInputScale, kFgMlRelu6InvScale },
    { 16u, 16u, 4u, 4u, 288u, 32u, 48u, 2u, kFgMlRelu6Scale, kFgMlRelu6InvScale },
    { 16u,  4u, 4u, 1u, 864u, 64u, 68u, 3u, kFgMlRelu6Scale, 1.0f               },
}};

struct FgFlowRefineWeights_t
{
    std::array<int32_t, kFgFlowRefineTotalWeightInt32> weights{};
    std::array<float, kFgFlowRefineTotalParamFloats>   params{};
};

inline FgFlowRefineWeights_t BuildTrainedFlowRefineWeights()
{
    FgFlowRefineWeights_t w{};
    w.weights = kFgTrainedFlowRefineWeights;
    w.params  = kFgTrainedFlowRefineParams;
    return w;
}

// Bit-accurate CPU reference simulator for 1/4-res cs_framegen_nn_dp4a.comp (IntelFlowRefineNet).
// Takes packed 8-ch input (2 int32s/px) and refines inOutFlowRgba (4 floats/px: flowX, flowY, conf, occl).
inline void FgFlowRefineCpuForward(
    const FgFlowRefineWeights_t &w,
    uint32_t width,
    uint32_t height,
    const std::vector<int32_t> &inPacked8,
    std::vector<float> &inOutFlowRgba )
{
    const size_t nPx = size_t( width ) * size_t( height );
    if ( nPx == 0 || inPacked8.size() < nPx * 2u || inOutFlowRgba.size() < nPx * 4u )
        return;

    std::vector<int32_t> bufA( nPx * kFgFlowRefineMaxCh4, 0 );
    std::vector<int32_t> bufB( nPx * kFgFlowRefineMaxCh4, 0 );

    auto runLayer = [&]( uint32_t li, const int32_t *inBuf, int32_t *outBuf, const int32_t *skipBuf ) {
        const auto &L = kFgFlowRefineLayers[ li ];
        for ( uint32_t oy = 0; oy < height; oy++ )
        {
            for ( uint32_t ox = 0; ox < width; ox++ )
            {
                const size_t px = size_t( oy ) * width + ox;
                for ( uint32_t oc4 = 0; oc4 < L.outCh4; oc4++ )
                {
                    const int32_t skipPacked = ( L.actMode == 2u && skipBuf ) ? skipBuf[ px * L.outCh4 + oc4 ] : 0;
                    int32_t packedOut = 0;
                    float headOut[ 4 ] = {};

                    for ( uint32_t lane = 0; lane < 4u; lane++ )
                    {
                        const uint32_t oc = oc4 * 4u + lane;
                        int32_t acc = 0;
                        const uint32_t wBase = L.wOff + oc * 9u * L.inCh4;
                        for ( int ky = 0; ky < 3; ky++ )
                        {
                            const int iy = int( oy ) + ky - 1;
                            if ( iy < 0 || iy >= int( height ) )
                                continue;
                            for ( int kx = 0; kx < 3; kx++ )
                            {
                                const int ix = int( ox ) + kx - 1;
                                if ( ix < 0 || ix >= int( width ) )
                                    continue;
                                const size_t inOff = ( size_t( iy ) * width + size_t( ix ) ) * L.inCh4;
                                const uint32_t wTap = wBase + uint32_t( ky * 3 + kx ) * L.inCh4;
                                for ( uint32_t ic4 = 0; ic4 < L.inCh4; ic4++ )
                                    acc += FgMlDotPacked4x8( inBuf[ inOff + ic4 ], w.weights[ wTap + ic4 ] );
                            }
                        }
                        float val = float( acc ) * ( L.inScale * w.params[ L.sOff + oc ] ) + w.params[ L.bOff + oc ];
                        if ( L.actMode == 2u )
                        {
                            const int8_t skipByte = int8_t( ( uint32_t( skipPacked ) >> ( lane * 8u ) ) & 0xFFu );
                            val += float( skipByte ) * L.inScale;
                        }
                        if ( L.actMode == 3u )
                        {
                            headOut[ lane ] = val;
                        }
                        else
                        {
                            val = std::clamp( val, 0.0f, 6.0f );
                            const int q = std::clamp( int( std::nearbyint( val * L.outInvScale ) ), 0, 127 );
                            packedOut |= ( ( q & 0xFF ) << ( lane * 8u ) );
                        }
                    }

                    if ( L.actMode == 3u && oc4 == 0u )
                    {
                        inOutFlowRgba[ px * 4u + 0u ] += std::clamp( headOut[ 0 ], -2.0f, 2.0f );
                        inOutFlowRgba[ px * 4u + 1u ] += std::clamp( headOut[ 1 ], -2.0f, 2.0f );
                        inOutFlowRgba[ px * 4u + 2u ]  = std::clamp( inOutFlowRgba[ px * 4u + 2u ] + headOut[ 2 ] * 0.25f, 0.0f, 1.0f );
                        inOutFlowRgba[ px * 4u + 3u ]  = std::clamp( inOutFlowRgba[ px * 4u + 3u ] + headOut[ 3 ] * 0.35f, 0.0f, 1.0f );
                    }
                    else if ( outBuf )
                    {
                        outBuf[ px * L.outCh4 + oc4 ] = packedOut;
                    }
                }
            }
        }
    };

    runLayer( 0, inPacked8.data(), bufA.data(), nullptr );     // L0 -> bufA
    runLayer( 1, bufA.data(),      bufB.data(), bufA.data() ); // L1 (+skip bufA) -> bufB
    runLayer( 2, bufB.data(),      nullptr,     nullptr );     // L2 -> in-place flow refine
}

// ============================================================================
// Reflex-Style Just-In-Time (JIT) Input Pacer for 2x / 3x / 4x MFG
// Delays client frame-callback wakeup based on rolling real-frame render time
// (emaClientFrameMs) so input is sampled as close as safely possible to the
// N-th VBlank real-frame deadline without ever dropping real frames.
// ============================================================================
struct FgJitInputPacer_t
{
    static constexpr float kEmaAlpha        = 0.20f;
    static constexpr float kSafetyMarginMs  = 2.50f;

    float flEmaClientFrameMs = 8.0f;
    bool  bHasSample = false;

    void RecordClientRenderMs( float flRenderMs )
    {
        if ( !std::isfinite( flRenderMs ) || flRenderMs < 0.25f || flRenderMs > 100.0f )
            return;
        if ( !bHasSample )
        {
            flEmaClientFrameMs = flRenderMs;
            bHasSample = true;
        }
        else
        {
            flEmaClientFrameMs = ( 1.0f - kEmaAlpha ) * flEmaClientFrameMs + kEmaAlpha * flRenderMs;
        }
    }

    // Returns safe JIT wakeup delay in milliseconds (0 if render time approaches real-frame cycle).
    float ComputeJitDelayMs( float flDisplayPeriodMs, int nMult, float flSafetyMarginMs = kSafetyMarginMs ) const
    {
        const float flDisp = std::clamp( flDisplayPeriodMs, 2.0f, 50.0f );
        const int mult = std::clamp( nMult, 2, 4 );
        const float flCycleMs = flDisp * float( mult );
        const float flMaxSafeDelay = std::max( 0.0f, flCycleMs - flDisp * 0.5f );
        const float flRawDelay = flCycleMs - flEmaClientFrameMs - std::max( 0.5f, flSafetyMarginMs );
        return std::clamp( flRawDelay, 0.0f, flMaxSafeDelay );
    }

    uint64_t ComputeJitDelayNs( float flDisplayPeriodMs, int nMult, float flSafetyMarginMs = kSafetyMarginMs ) const
    {
        return uint64_t( ComputeJitDelayMs( flDisplayPeriodMs, nMult, flSafetyMarginMs ) * 1'000'000.0f );
    }
};


// ============================================================================
// 3-Frame Temporal Consistency & Specular Anti-Flicker Reference
// Matches cs_framegen.comp / cs_framegen_fp16.comp (s_samplers[5] = t-2)
// ============================================================================
inline void FgApplyThreeFrameAntiFlicker(
    const float prev2Rgb[ 3 ],
    const float prevRgb[ 3 ],
    const float currRgb[ 3 ],
    float hudProtect,
    float outRgb[ 3 ] )
{
    auto luma = []( const float c[ 3 ] ) { return 0.2126f * c[ 0 ] + 0.7152f * c[ 1 ] + 0.0722f * c[ 2 ]; };
    auto smoothstep = []( float e0, float e1, float x ) {
        const float t = std::clamp( ( x - e0 ) / ( e1 - e0 ), 0.0f, 1.0f );
        return t * t * ( 3.0f - 2.0f * t );
    };
    const float envAgree = 1.0f - smoothstep( 0.08f, 0.25f, std::fabs( luma( prev2Rgb ) - luma( currRgb ) ) );
    const float w = envAgree * ( 1.0f - std::clamp( hudProtect, 0.0f, 1.0f ) );
    for ( int c = 0; c < 3; c++ )
    {
        const float lo = std::min( prev2Rgb[ c ], currRgb[ c ] ) - 0.04f;
        const float hi = std::max( prev2Rgb[ c ], currRgb[ c ] ) + 0.04f;
        const float clamped = std::clamp( prevRgb[ c ], lo, hi );
        outRgb[ c ] = prevRgb[ c ] * ( 1.0f - w ) + clamped * w;
    }
}

// ============================================================================
// 7x7 Non-Local Windowed Self-Attention CPU Reference (cs_framegen_nn_dp4a.comp mode 4)
// Propagates coherent high-confidence background motion vectors across wide disocclusion holes.
// ============================================================================
inline void FgNonLocalAttention7x7Cpu(
    uint32_t width,
    uint32_t height,
    uint32_t inCh4,
    float inScale,
    const std::vector<int32_t> &inAct,
    std::vector<float> &inOutFlowRgba )
{
    const size_t nPx = size_t( width ) * size_t( height );
    if ( nPx == 0 || inAct.size() < nPx * inCh4 || inOutFlowRgba.size() < nPx * 4u )
        return;

    const std::vector<float> srcFlow = inOutFlowRgba;
    for ( uint32_t oy = 0; oy < height; oy++ )
    {
        for ( uint32_t ox = 0; ox < width; ox++ )
        {
            const size_t px = size_t( oy ) * width + ox;
            const float curFx = srcFlow[ px * 4u + 0u ];
            const float curFy = srcFlow[ px * 4u + 1u ];
            const float curConf = srcFlow[ px * 4u + 2u ];
            const float curOccl = srcFlow[ px * 4u + 3u ];
            if ( curConf >= 0.55f && curOccl <= 0.35f )
                continue;

            const size_t qOff = px * inCh4;
            float sumFx = 0.0f, sumFy = 0.0f, sumW = 0.0f;
            for ( int dy = -3; dy <= 3; dy++ )
            {
                const int ny = int( oy ) + dy;
                if ( ny < 0 || ny >= int( height ) )
                    continue;
                for ( int dx = -3; dx <= 3; dx++ )
                {
                    if ( dx == 0 && dy == 0 )
                        continue;
                    const int nx = int( ox ) + dx;
                    if ( nx < 0 || nx >= int( width ) )
                        continue;
                    const size_t npx = size_t( ny ) * width + size_t( nx );
                    const float nConf = srcFlow[ npx * 4u + 2u ];
                    const float nOccl = srcFlow[ npx * 4u + 3u ];
                    if ( nConf <= 0.55f || nOccl >= 0.35f )
                        continue;

                    const size_t kOff = npx * inCh4;
                    int32_t dotAcc = 0;
                    for ( uint32_t ic4 = 0; ic4 < inCh4; ic4++ )
                        dotAcc += FgMlDotPacked4x8( inAct[ qOff + ic4 ], inAct[ kOff + ic4 ] );

                    const float sim = float( dotAcc ) * ( inScale * inScale );
                    const float dist2 = float( dx * dx + dy * dy );
                    const float spatialW = std::exp( -dist2 * 0.12f );
                    const float attnW = std::exp( std::clamp( sim * 0.25f, -4.0f, 4.0f ) ) * spatialW * nConf * ( 1.0f - nOccl );
                    sumFx += srcFlow[ npx * 4u + 0u ] * attnW;
                    sumFy += srcFlow[ npx * 4u + 1u ] * attnW;
                    sumW += attnW;
                }
            }
            if ( sumW > 1e-4f )
            {
                const float propFx = sumFx / sumW;
                const float propFy = sumFy / sumW;
                const float blend = std::clamp( std::max( 1.0f - curConf, curOccl ), 0.0f, 0.85f );
                inOutFlowRgba[ px * 4u + 0u ] = curFx * ( 1.0f - blend ) + propFx * blend;
                inOutFlowRgba[ px * 4u + 1u ] = curFy * ( 1.0f - blend ) + propFy * blend;
                inOutFlowRgba[ px * 4u + 2u ] = std::clamp( std::max( curConf, 0.50f * blend ), 0.0f, 1.0f );
            }
        }
    }
}

// ============================================================================
// Dynamic Refresh-Target Multi-Frame Multiplier Selector (--frame-gen-target-fps)
// Selects real-time 1x / 2x / 3x / 4x multiplier from rolling real-frame interval.
// Example @ 120 Hz: 60 FPS -> 2x, 40 FPS -> 3x, 30 FPS -> 4x, 120 FPS -> 1x.
// ============================================================================
inline int FgComputeDynamicMult( double flRealFrameIntervalMs, float flTargetHz )
{
    if ( !std::isfinite( flRealFrameIntervalMs ) || flRealFrameIntervalMs <= 0.5 || !std::isfinite( flTargetHz ) || flTargetHz < 30.0f )
        return 2;
    const double flTargetPeriodMs = 1000.0 / double( flTargetHz );
    const double flRatio = flRealFrameIntervalMs / flTargetPeriodMs;
    if ( flRatio < 1.35 )
        return 1;
    if ( flRatio < 2.45 )
        return 2;
    if ( flRatio < 3.45 )
        return 3;
    return 4;
}
