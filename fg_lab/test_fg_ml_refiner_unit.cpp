// Host unit tests for IntelMaskNet INT8 DP4a ML Refiner, 40% Auto-Budget Hysteresis,
// >65% Low-Confidence Scene-Cut Suppression, 3-Frame Anti-Flicker, 7x7 Non-Local Attention,
// and Dynamic Refresh-Target Multi-Frame Pacing.
// Build: g++ -std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -Isrc -I. fg_lab/test_fg_ml_refiner_unit.cpp -o /tmp/test_fg_ml_refiner_unit

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "fg_ml_refiner.hpp"
#include "fg_telemetry.hpp"

#define CHECK( cond )                                                                 \
    do                                                                                \
    {                                                                                 \
        if ( !( cond ) )                                                              \
        {                                                                             \
            std::fprintf( stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond ); \
            std::exit( 1 );                                                           \
        }                                                                             \
    } while ( 0 )

static uint16_t FloatToHalf( float f )
{
    uint32_t bits = 0;
    std::memcpy( &bits, &f, sizeof( bits ) );
    const uint32_t sign = ( bits >> 16 ) & 0x8000u;
    const int32_t exp = int32_t( ( bits >> 23 ) & 0xFFu ) - 127 + 15;
    const uint32_t mant = ( bits >> 13 ) & 0x03FFu;
    if ( exp <= 0 ) return uint16_t( sign );
    if ( exp >= 31 ) return uint16_t( sign | 0x7C00u );
    return uint16_t( sign | ( uint32_t( exp ) << 10 ) | mant );
}

static void TestDefaultWeightsAndForward()
{
    const FgMlRefinerWeights_t w = BuildDefaultIntelMaskNetWeights();
    CHECK( !w.bLoadedFromDisk );
    CHECK( w.weights.size() == 3780u );
    CHECK( w.params.size() == 176u );

    const uint32_t W = 16, H = 12;
    std::vector<int32_t> inPacked( size_t( W ) * H * 2u, 0 );

    // Case 1: Clean high-confidence interior (w0 == w1, conf=0.95, occl=0.05)
    for ( uint32_t i = 0; i < W * H; i++ )
    {
        inPacked[ i * 2u + 0u ] = FgMlPack4U7( 0.5f, 0.5f, 0.5f, 0.5f );
        inPacked[ i * 2u + 1u ] = FgMlPack4U7( 0.05f, 0.02f, 0.95f, 0.05f );
    }
    std::vector<float> outMask;
    FgMlRefinerCpuForward( w, W, H, inPacked, outMask );
    const size_t center = ( size_t( H / 2 ) * W + ( W / 2 ) ) * 4u;
    CHECK( std::isfinite( outMask[ center + 0 ] ) );
    CHECK( std::isfinite( outMask[ center + 1 ] ) );
    CHECK( outMask[ center + 0 ] > 0.85f );
    CHECK( outMask[ center + 1 ] < 0.15f );
    CHECK( outMask[ center + 3 ] == 1.0f );

    // Case 2: Confident-wrong warped mismatch (conf_in=0.90, but |w0 - w1| = 0.80)
    for ( uint32_t i = 0; i < W * H; i++ )
    {
        inPacked[ i * 2u + 0u ] = FgMlPack4U7( 0.1f, 0.9f, 0.1f, 0.9f );
        inPacked[ i * 2u + 1u ] = FgMlPack4U7( 0.10f, 0.10f, 0.90f, 0.10f );
    }
    std::vector<float> outMismatch;
    FgMlRefinerCpuForward( w, W, H, inPacked, outMismatch );
    CHECK( outMismatch[ center + 0 ] < outMask[ center + 0 ] - 0.25f );
    CHECK( outMismatch[ center + 1 ] > outMask[ center + 1 ] + 0.15f );
    CHECK( outMismatch[ center + 3 ] == 1.0f );

    // Case 3: Occluded low-confidence region (conf=0.05, occl=0.95)
    for ( uint32_t i = 0; i < W * H; i++ )
    {
        inPacked[ i * 2u + 0u ] = FgMlPack4U7( 0.4f, 0.4f, 0.4f, 0.4f );
        inPacked[ i * 2u + 1u ] = FgMlPack4U7( 0.0f, 0.0f, 0.05f, 0.95f );
    }
    std::vector<float> outOccl;
    FgMlRefinerCpuForward( w, W, H, inPacked, outOccl );
    CHECK( outOccl[ center + 0 ] < 0.15f );
    CHECK( outOccl[ center + 1 ] > 0.85f );
}

static void TestDiskWeightLoader()
{
    const std::filesystem::path tmpDir = std::filesystem::temp_directory_path() / "fg_ml_weights_unit_test";
    std::filesystem::create_directories( tmpDir );

    const FgMlRefinerWeights_t src = BuildDefaultIntelMaskNetWeights();
    {
        std::ofstream fw( tmpDir / "weights_i32.bin", std::ios::binary );
        fw.write( reinterpret_cast<const char *>( src.weights.data() ), std::streamsize( src.weights.size() * sizeof( int32_t ) ) );
        std::ofstream fp( tmpDir / "params_f32.bin", std::ios::binary );
        fp.write( reinterpret_cast<const char *>( src.params.data() ), std::streamsize( src.params.size() * sizeof( float ) ) );
    }

    FgMlRefinerWeights_t loaded{};
    std::string err;
    CHECK( LoadIntelMaskNetWeightsFromDir( tmpDir.string().c_str(), loaded, &err ) );
    CHECK( loaded.bLoadedFromDisk );
    CHECK( loaded.weights == src.weights );
    CHECK( loaded.params == src.params );

    // Truncated file must fail cleanly
    {
        std::ofstream fw( tmpDir / "weights_i32.bin", std::ios::binary );
        fw.write( reinterpret_cast<const char *>( src.weights.data() ), 16 );
    }
    CHECK( !LoadIntelMaskNetWeightsFromDir( tmpDir.string().c_str(), loaded, &err ) );
    std::filesystem::remove_all( tmpDir );
}

static void TestAutoBudgetHysteresis()
{
    FgAutoBudgetController_t ctrl{};
    ctrl.eCurrentTier = FgQualityTier::ML_REFINER;
    const float targetMs = 16.6667f; // 60 Hz -> 40% budget = 6.667 ms, 22% headroom = 3.667 ms

    // 2 over-budget frames should NOT step down yet (hysteresis requires 3)
    CHECK( !ctrl.Update( 7.2f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( !ctrl.Update( 7.2f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_REFINER );

    // 3rd over-budget frame steps ML_REFINER -> STANDARD_FP16
    CHECK( ctrl.Update( 7.2f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::STANDARD_FP16 );

    // 3 more over-budget frames step STANDARD_FP16 -> LIGHTWEIGHT_BLEND
    CHECK( !ctrl.Update( 7.0f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( !ctrl.Update( 7.0f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( ctrl.Update( 7.0f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::LIGHTWEIGHT_BLEND );

    // 5 headroom frames (< 22% = 3.66 ms) step back up LIGHTWEIGHT_BLEND -> STANDARD_FP16
    for ( int i = 0; i < 4; i++ )
        CHECK( !ctrl.Update( 2.0f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( ctrl.Update( 2.0f, targetMs, FgQualityTier::ML_REFINER ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::STANDARD_FP16 );
    CHECK( ctrl.uStepDownCount == 2u );
    CHECK( ctrl.uStepUpCount == 1u );
}

static void TestLowConfSceneCutAndTelemetry()
{
    const uint32_t W = 64, H = 32;
    const size_t nPx = size_t( W ) * H;
    std::vector<uint16_t> flow( nPx * 4u, 0 );
    uint16_t metaNoCut[ 4 ] = { FloatToHalf( 0.0f ), FloatToHalf( 0.05f ), FloatToHalf( 0.18f ), FloatToHalf( 0.0f ) };

    // 70% low-confidence pixels (< 0.25) MUST trigger scene_cut_low_conf_triggered even if meta luma delta is small
    const size_t lowCount = ( nPx * 70u ) / 100u;
    for ( size_t i = 0; i < nPx; i++ )
    {
        flow[ i * 4u + 0u ] = FloatToHalf( 2.0f );
        flow[ i * 4u + 1u ] = FloatToHalf( 0.0f );
        flow[ i * 4u + 2u ] = FloatToHalf( ( i < lowCount ) ? 0.10f : 0.90f );
        flow[ i * 4u + 3u ] = FloatToHalf( 0.10f );
    }
    const FgFlowFrameStats_t stCut = ComputeFgFlowStatsFromRgba16f( flow.data(), W, H, 0.25f, 0.45f, metaNoCut, true, 1u );
    CHECK( stCut.valid );
    CHECK( stCut.low_conf_frac > 0.65f );
    CHECK( stCut.scene_cut_low_conf_triggered );
    CHECK( stCut.scene_cut_triggered );

    // 40% low-confidence pixels must NOT trigger scene cut
    const size_t okLow = ( nPx * 40u ) / 100u;
    for ( size_t i = 0; i < nPx; i++ )
        flow[ i * 4u + 2u ] = FloatToHalf( ( i < okLow ) ? 0.10f : 0.90f );
    const FgFlowFrameStats_t stOk = ComputeFgFlowStatsFromRgba16f( flow.data(), W, H, 0.25f, 0.45f, metaNoCut, true, 2u );
    CHECK( stOk.valid );
    CHECK( stOk.low_conf_frac < 0.65f );
    CHECK( !stOk.scene_cut_low_conf_triggered );
    CHECK( !stOk.scene_cut_triggered );

    // Telemetry JSON includes ml_refiner GPU pass and low-conf scene-cut counters
    CFgTelemetryTracker tr;
    tr.RecordFlowStats( stCut );
    tr.RecordGpuPassMs( 0.20f, 0.10f, 0.80f, 0.60f, 0.45f );
    const std::string jsonPath = ( std::filesystem::temp_directory_path() / "fg_ml_telemetry_unit.json" ).string();
    CHECK( tr.FlushJson( jsonPath.c_str(), true, "wayland", false ) );

    std::ifstream ifs( jsonPath );
    std::string content( ( std::istreambuf_iterator<char>( ifs ) ), std::istreambuf_iterator<char>() );
    std::filesystem::remove( jsonPath );
    CHECK( content.find( "\"ml_refiner\"" ) != std::string::npos );
    CHECK( content.find( "\"scene_cut_low_conf_triggers\": 1" ) != std::string::npos );
    CHECK( content.find( "\"mean_low_conf_frac\"" ) != std::string::npos );
}

static void TestMfgAutoBudgetAndQuadraticWarp()
{
    // 1. Auto-budget 4x -> 3x -> 2x -> STANDARD_FP16 -> LIGHTWEIGHT_BLEND and recovery
    FgAutoBudgetController_t ctrl{};
    ctrl.eCurrentTier = FgQualityTier::ML_REFINER;
    int nMult = 4;
    const float targetMs = 1000.0f / 120.0f; // 120 Hz -> 8.33 ms, 40% budget = 3.33 ms

    // 3 over-budget ticks -> 4x drops to 3x (quality tier preserved)
    CHECK( !ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( !ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( nMult == 3 );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_REFINER );

    // 3 more over-budget ticks -> 3x drops to 2x
    CHECK( !ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( !ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( nMult == 2 );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_REFINER );

    // 3 more over-budget ticks at 2x -> ML_REFINER drops to STANDARD_FP16
    CHECK( !ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( !ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( ctrl.UpdateWithMult( 4.0f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( nMult == 2 );
    CHECK( ctrl.eCurrentTier == FgQualityTier::STANDARD_FP16 );

    // 5 headroom ticks (< 22% = 1.83 ms) -> restores ML_REFINER first, then 5 more restores 3x
    for ( int i = 0; i < 4; i++ )
        CHECK( !ctrl.UpdateWithMult( 1.2f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( ctrl.UpdateWithMult( 1.2f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_REFINER );
    CHECK( nMult == 2 );

    for ( int i = 0; i < 4; i++ )
        CHECK( !ctrl.UpdateWithMult( 1.2f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( ctrl.UpdateWithMult( 1.2f, targetMs, FgQualityTier::ML_REFINER, 4, nMult ) );
    CHECK( nMult == 3 );

    // 2. Quadratic trajectory exact math & linear fallback
    // Accelerating motion: prevFlow = (8, 0), currFlow = (16, 0) -> accel = (8, 0)
    // Exact quadratic dispPrev(alpha) = 16*a + 0.5*8*a*(a-1) => 3.25, 7.00, 11.25
    const float alphas[ 3 ] = { 0.25f, 0.50f, 0.75f };
    const float expected[ 3 ] = { 3.25f, 7.00f, 11.25f };
    for ( int i = 0; i < 3; i++ )
    {
        float dpx = 0.0f, dpy = 0.0f, dcx = 0.0f, dcy = 0.0f;
        FgQuadraticWarpDisp( 16.0f, 0.0f, 8.0f, 0.0f, alphas[ i ], 0.90f, 0.90f, dpx, dpy, dcx, dcy );
        CHECK( std::fabs( dpx - expected[ i ] ) < 1e-4f );
        CHECK( std::fabs( ( dpx + dcx ) - 16.0f ) < 1e-4f );
        CHECK( std::fabs( dpy ) < 1e-5f && std::fabs( dcy ) < 1e-5f );
    }

    // First-frame / scene-cut fallback (confPrev == 0.0) MUST revert to exact linear warp
    float lpx = 0.0f, lpy = 0.0f, lcx = 0.0f, lcy = 0.0f;
    FgQuadraticWarpDisp( 16.0f, 0.0f, 8.0f, 0.0f, 0.50f, 0.90f, 0.0f, lpx, lpy, lcx, lcy );
    CHECK( std::fabs( lpx - 8.0f ) < 1e-5f );
    CHECK( std::fabs( lcx - 8.0f ) < 1e-5f );
}

static void TestFlowRefineNetAndJitPacer()
{
    // 1. 1/4-res IntelFlowRefineNet (cs_framegen_nn_dp4a.comp) CPU reference forward check
    const FgFlowRefineWeights_t fw = BuildTrainedFlowRefineWeights();
    const uint32_t W = 8u, H = 6u;
    std::vector<int32_t> inPacked( W * H * 2u, 0 );
    std::vector<float> flowRgba( W * H * 4u, 0.0f );
    for ( uint32_t y = 0; y < H; y++ )
    {
        for ( uint32_t x = 0; x < W; x++ )
        {
            const size_t px = size_t( y ) * W + x;
            const bool bWake = ( x >= 3u && x <= 4u );
            inPacked[ px * 2u + 0u ] = FgMlPack4U7( 0.5f, 0.5f, bWake ? 0.90f : 0.50f, 0.50f );
            inPacked[ px * 2u + 1u ] = FgMlPack4U7( 0.5f, 0.0f, bWake ? 0.35f : 0.85f, bWake ? 0.70f : 0.10f );
            flowRgba[ px * 4u + 0u ] = 8.0f;
            flowRgba[ px * 4u + 1u ] = 0.0f;
            flowRgba[ px * 4u + 2u ] = bWake ? 0.35f : 0.85f;
            flowRgba[ px * 4u + 3u ] = bWake ? 0.70f : 0.10f;
        }
    }
    const std::vector<float> origFlow = flowRgba;
    FgFlowRefineCpuForward( fw, W, H, inPacked, flowRgba );

    bool bAnyDelta = false;
    for ( size_t px = 0; px < size_t( W ) * H; px++ )
    {
        const float dx = flowRgba[ px * 4u + 0u ] - origFlow[ px * 4u + 0u ];
        const float dy = flowRgba[ px * 4u + 1u ] - origFlow[ px * 4u + 1u ];
        const float c  = flowRgba[ px * 4u + 2u ];
        const float o  = flowRgba[ px * 4u + 3u ];
        CHECK( std::isfinite( dx ) && std::fabs( dx ) <= 2.001f );
        CHECK( std::isfinite( dy ) && std::fabs( dy ) <= 2.001f );
        CHECK( c >= 0.0f && c <= 1.0f );
        CHECK( o >= 0.0f && o <= 1.0f );
        if ( std::fabs( dx ) > 1e-4f || std::fabs( dy ) > 1e-4f )
            bAnyDelta = true;
    }
    CHECK( bAnyDelta );

    // 2. ML_ULTRA tier headroom (< 18% VBlank) & step-down check
    FgAutoBudgetController_t ctrl{};
    ctrl.eCurrentTier = FgQualityTier::ML_REFINER;
    int nMult = 2;
    const float vblankMs = 16.6667f; // 60 Hz; 18% = 3.0 ms, 22% = 3.67 ms
    // At 3.2 ms (< 22% but > 18%), must NOT promote to ML_ULTRA
    for ( int i = 0; i < 6; i++ )
        CHECK( !ctrl.UpdateWithMult( 3.2f, vblankMs, FgQualityTier::ML_ULTRA, 2, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_REFINER );
    // At 2.4 ms (< 18%), 5 ticks MUST promote to ML_ULTRA
    for ( int i = 0; i < 4; i++ )
        CHECK( !ctrl.UpdateWithMult( 2.4f, vblankMs, FgQualityTier::ML_ULTRA, 2, nMult ) );
    CHECK( ctrl.UpdateWithMult( 2.4f, vblankMs, FgQualityTier::ML_ULTRA, 2, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_ULTRA );
    // 3 over-budget ticks (> 40% = 6.67 ms) MUST step down ML_ULTRA -> ML_REFINER
    CHECK( !ctrl.UpdateWithMult( 7.5f, vblankMs, FgQualityTier::ML_ULTRA, 2, nMult ) );
    CHECK( !ctrl.UpdateWithMult( 7.5f, vblankMs, FgQualityTier::ML_ULTRA, 2, nMult ) );
    CHECK( ctrl.UpdateWithMult( 7.5f, vblankMs, FgQualityTier::ML_ULTRA, 2, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_REFINER );

    // 3. Reflex-style JIT input pacer safety clamp & telemetry JSON
    FgJitInputPacer_t pacer{};
    const float disp120Ms = 1000.0f / 120.0f; // 8.333 ms; 4x cycle = 33.333 ms
    pacer.RecordClientRenderMs( 10.0f );
    const float d4x = pacer.ComputeJitDelayMs( disp120Ms, 4 );
    // Must leave >= safety margin (2.5 ms) so real frames are never dropped
    CHECK( d4x > 18.0f && d4x + pacer.flEmaClientFrameMs + FgJitInputPacer_t::kSafetyMarginMs <= disp120Ms * 4.0f + 1e-3f );

    // When GPU-bound (render time exceeds cycle - margin), delay MUST clamp cleanly to 0.0
    FgJitInputPacer_t gpuBound{};
    gpuBound.RecordClientRenderMs( 32.0f );
    CHECK( gpuBound.ComputeJitDelayMs( disp120Ms, 4 ) == 0.0f );

    // Verify low_latency_jit JSON section
    CFgTelemetryTracker tr;
    tr.RecordSlotPacing( 0.45, 42.5, false, true );
    tr.RecordSlotPacing( -0.35, 43.0, false, true );
    tr.RecordJitLatency( d4x + disp120Ms, pacer.flEmaClientFrameMs, d4x );
    const std::string jsonPath = ( std::filesystem::temp_directory_path() / "fg_jit_telemetry_unit.json" ).string();
    CHECK( tr.FlushJson( jsonPath.c_str(), true, "wayland", false ) );
    std::ifstream ifs( jsonPath );
    std::string content( ( std::istreambuf_iterator<char>( ifs ) ), std::istreambuf_iterator<char>() );
    std::filesystem::remove( jsonPath );
    CHECK( content.find( "\"low_latency_jit\"" ) != std::string::npos );
    CHECK( content.find( "\"avg_saved_latency_ms\"" ) != std::string::npos );
    CHECK( content.find( "\"slot_pacing\"" ) != std::string::npos );
    CHECK( content.find( "\"pacing_mode\": \"slots\"" ) != std::string::npos );
}

static void TestThreeFrameTransformerAndDynamicMult()
{
    // 1. 3-Frame Temporal Anti-Flicker:
    // Specular spike at t-1 (0.95) when t-2 (0.20) and t (0.22) agree MUST clamp to [0.16, 0.26]
    const float prev2[ 3 ] = { 0.20f, 0.20f, 0.20f };
    const float spikePrev[ 3 ] = { 0.95f, 0.95f, 0.95f };
    const float curr[ 3 ] = { 0.22f, 0.22f, 0.22f };
    float outSuppressed[ 3 ] = {};
    FgApplyThreeFrameAntiFlicker( prev2, spikePrev, curr, 0.0f, outSuppressed );
    CHECK( outSuppressed[ 0 ] <= 0.27f && outSuppressed[ 1 ] <= 0.27f && outSuppressed[ 2 ] <= 0.27f );

    // Static HUD pixel (hudProtect == 1.0) MUST be preserved unmodified even if t-2/t differ
    float outHud[ 3 ] = {};
    FgApplyThreeFrameAntiFlicker( prev2, spikePrev, curr, 1.0f, outHud );
    CHECK( std::fabs( outHud[ 0 ] - 0.95f ) < 1e-5f );
    CHECK( std::fabs( outHud[ 1 ] - 0.95f ) < 1e-5f );
    CHECK( std::fabs( outHud[ 2 ] - 0.95f ) < 1e-5f );

    // Genuine scene brightening (t-2=0.10, t=0.80 -> envAgree == 0) must NOT suppress t-1
    const float darkPrev2[ 3 ] = { 0.10f, 0.10f, 0.10f };
    const float brightCurr[ 3 ] = { 0.80f, 0.80f, 0.80f };
    float outRealChange[ 3 ] = {};
    FgApplyThreeFrameAntiFlicker( darkPrev2, spikePrev, brightCurr, 0.0f, outRealChange );
    CHECK( std::fabs( outRealChange[ 0 ] - 0.95f ) < 1e-4f );

    // 2. 7x7 Non-Local Windowed Self-Attention across a 6-pixel-wide disocclusion hole
    // A 7x7 window (dx=-3..3) reaches at least one high-confidence background neighbor
    // from every pixel inside x=[5..10] in a single pass.
    const uint32_t W = 16u, H = 8u, inCh4 = 2u;
    std::vector<int32_t> act( W * H * inCh4, 0 );
    std::vector<float> flow( W * H * 4u, 0.0f );
    const int32_t bgFeat0 = FgMlPack4U7( 0.60f, 0.55f, 0.50f, 0.45f );
    const int32_t bgFeat1 = FgMlPack4U7( 0.40f, 0.35f, 0.70f, 0.20f );
    for ( uint32_t y = 0; y < H; y++ )
    {
        for ( uint32_t x = 0; x < W; x++ )
        {
            const size_t px = size_t( y ) * W + x;
            const bool bHole = ( x >= 5u && x <= 10u );
            act[ px * inCh4 + 0u ] = bgFeat0;
            act[ px * inCh4 + 1u ] = bgFeat1;
            flow[ px * 4u + 0u ] = bHole ? 0.0f : 6.0f;
            flow[ px * 4u + 1u ] = 0.0f;
            flow[ px * 4u + 2u ] = bHole ? 0.05f : 0.92f;
            flow[ px * 4u + 3u ] = bHole ? 0.90f : 0.05f;
        }
    }
    FgNonLocalAttention7x7Cpu( W, H, inCh4, 1.0f / 64.0f, act, flow );
    for ( uint32_t x = 5u; x <= 10u; x++ )
    {
        const size_t px = size_t( H / 2u ) * W + x;
        // blend = clamp(max(1 - 0.05, 0.90), 0, 0.85) = 0.85 -> 0.85 * 6.0 = 5.10 px
        CHECK( flow[ px * 4u + 0u ] > 4.5f );
        CHECK( std::fabs( flow[ px * 4u + 1u ] ) < 1e-4f );
        CHECK( flow[ px * 4u + 2u ] > 0.40f );
    }
    // Untouched high-confidence background pixel must remain exactly (6.0, 0.0)
    const size_t bgPx = size_t( H / 2u ) * W + 1u;
    CHECK( std::fabs( flow[ bgPx * 4u + 0u ] - 6.0f ) < 1e-5f );

    // 3. Dynamic Refresh-Target Multi-Frame Multiplier Selector (--frame-gen-target-fps)
    CHECK( FgComputeDynamicMult( 1000.0 / 120.0, 120.0f ) == 1 ); // 120 FPS -> 120 Hz = 1x
    CHECK( FgComputeDynamicMult( 1000.0 / 60.0,  120.0f ) == 2 ); //  60 FPS -> 120 Hz = 2x
    CHECK( FgComputeDynamicMult( 1000.0 / 40.0,  120.0f ) == 3 ); //  40 FPS -> 120 Hz = 3x
    CHECK( FgComputeDynamicMult( 1000.0 / 30.0,  120.0f ) == 4 ); //  30 FPS -> 120 Hz = 4x
    CHECK( FgComputeDynamicMult( 1000.0 / 24.0,  120.0f ) == 4 ); //  24 FPS -> capped at 4x
    CHECK( FgComputeDynamicMult( 0.0,            120.0f ) == 2 ); // invalid interval -> safe 2x

    // 4. ML_TRANSFORMER tier headroom (< 14% VBlank) & step-down hysteresis
    FgAutoBudgetController_t ctrl{};
    ctrl.eCurrentTier = FgQualityTier::ML_ULTRA;
    int nMult = 2;
    const float vblankMs = 16.6667f; // 60 Hz; 14% = 2.333 ms, 18% = 3.0 ms
    // At 2.6 ms (< 18% but > 14%), must NOT promote to ML_TRANSFORMER
    for ( int i = 0; i < 6; i++ )
        CHECK( !ctrl.UpdateWithMult( 2.6f, vblankMs, FgQualityTier::ML_TRANSFORMER, 2, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_ULTRA );
    // At 2.0 ms (< 14%), 5 ticks MUST promote to ML_TRANSFORMER
    for ( int i = 0; i < 4; i++ )
        CHECK( !ctrl.UpdateWithMult( 2.0f, vblankMs, FgQualityTier::ML_TRANSFORMER, 2, nMult ) );
    CHECK( ctrl.UpdateWithMult( 2.0f, vblankMs, FgQualityTier::ML_TRANSFORMER, 2, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_TRANSFORMER );
    // 3 over-budget ticks (> 40% = 6.67 ms) MUST step down ML_TRANSFORMER -> ML_ULTRA
    CHECK( !ctrl.UpdateWithMult( 7.5f, vblankMs, FgQualityTier::ML_TRANSFORMER, 2, nMult ) );
    CHECK( !ctrl.UpdateWithMult( 7.5f, vblankMs, FgQualityTier::ML_TRANSFORMER, 2, nMult ) );
    CHECK( ctrl.UpdateWithMult( 7.5f, vblankMs, FgQualityTier::ML_TRANSFORMER, 2, nMult ) );
    CHECK( ctrl.eCurrentTier == FgQualityTier::ML_ULTRA );
}

int main()
{
    TestDefaultWeightsAndForward();
    TestDiskWeightLoader();
    TestAutoBudgetHysteresis();
    TestLowConfSceneCutAndTelemetry();
    TestMfgAutoBudgetAndQuadraticWarp();
    TestFlowRefineNetAndJitPacer();
    TestThreeFrameTransformerAndDynamicMult();
    std::printf( "[test_fg_ml_refiner_unit] PASS: all ML refiner, FlowRefineNet, 3-frame anti-flicker, 7x7 attention, dynamic MFG, JIT pacer, and scene-cut unit tests passed.\n" );
    return 0;
}
