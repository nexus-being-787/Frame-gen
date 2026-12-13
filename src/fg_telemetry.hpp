#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <vector>

// Shared per-frame optical-flow diagnostic stats (computed from RGBA16F flow_conf_occl texture
// in BOTH production Gamescope async readback and fg_headless_runner).
struct FgFlowFrameStats_t
{
    bool  valid = false;
    bool  scene_cut_triggered = false;
    bool  scene_cut_low_conf_triggered = false;
    bool  scene_cut_from_shader = false;
    bool  readback_host_cached = false;
    float scene_cut_diff = 0.0f;
    float scene_cut_thresh = 0.18f;
    float low_conf_frac = 0.0f;
    float fallback_frac = 0.0f;
    float mean_conf = 0.0f;
    float flow_mag_p50 = 0.0f;
    float flow_mag_p95 = 0.0f;
    float flow_mag_p99 = 0.0f;
    uint32_t flow_sampled_pixels = 0u; // number of 2D jittered samples evaluated (<= 8192/frame when downsampled)
    uint32_t flow_mag_saturated = 0u;  // count of SAMPLED pixels with flow magnitude > 512 px
    uint32_t flow_nonfinite = 0u;      // count of SAMPLED pixels with NaN/Inf flow_x or flow_y
    float cpu_us = 0.0f;
};

inline float FgHalfToFloat( uint16_t h )
{
    const uint32_t sign = uint32_t( h & 0x8000u ) << 16;
    const uint32_t exp  = ( h >> 10 ) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if ( exp == 0u )
    {
        if ( mant == 0u )
            bits = sign;
        else
        {
            uint32_t m = mant;
            int e = -14;
            while ( ( m & 0x0400u ) == 0u ) { m <<= 1; e--; }
            m &= 0x03FFu;
            bits = sign | ( uint32_t( e + 127 ) << 23 ) | ( m << 13 );
        }
    }
    else if ( exp == 31u )
    {
        bits = sign | 0x7F800000u | ( mant << 13 );
    }
    else
    {
        bits = sign | ( ( exp + 112u ) << 23 ) | ( mant << 13 );
    }
    float f = 0.0f;
    std::memcpy( &f, &bits, sizeof( f ) );
    return f;
}

// Deterministic integer hash for 2D stratified jittered sampling (zero allocations).
inline uint32_t FgHash2D( uint32_t x, uint32_t y, uint32_t seed )
{
    uint32_t h = x * 374761393u + y * 668265263u + seed * 1442695041u;
    h = ( h ^ ( h >> 13 ) ) * 1274126177u;
    return h ^ ( h >> 16 );
}

// O(N) zero-allocation 256-bin log-spaced histogram flow-stat computation (0..512+ px)
// using 2D stratified jittered sampling to avoid 1D linear-stride aliasing on periodic columns/rows,
// with exact shader-exported scene-cut flag & frame difference from 1x1 RGBA16F meta texture.
inline FgFlowFrameStats_t ComputeFgFlowStatsFromRgba16f(
    const uint16_t *pRgba16f,
    uint32_t width,
    uint32_t height,
    float flConfFallbackThresh = 0.25f,
    float flOcclFallbackThresh = 0.45f,
    const uint16_t *pMetaRgba16f = nullptr,
    bool bHostCached = false,
    uint32_t uFrameSeed = 0u )
{
    const auto t0 = std::chrono::steady_clock::now();
    FgFlowFrameStats_t out{};
    out.readback_host_cached = bHostCached;
    const size_t nPixels = size_t( width ) * size_t( height );
    if ( !pRgba16f || nPixels == 0 )
        return out;

    // Log-spaced 256-bin histogram covering 0..512 px (bin 0 = 0, bins 1..254 = log2[0.125, 512], bin 255 = >512 saturated)
    constexpr uint32_t kBins = 256u;
    constexpr uint32_t kLogBins = 254u;
    constexpr float kMinPx = 0.125f;   // 2^-3
    constexpr float kMaxPx = 512.0f;   // 2^9
    constexpr float kLogMin = -3.0f;
    constexpr float kLogSpan = 12.0f;  // log2(512) - log2(0.125) = 12 octaves (~3.3% relative bin width)
    constexpr size_t kTargetSamples = 8192u;
    uint32_t hist[kBins] = {};

    double confSum = 0.0;
    size_t lowConfCount = 0;
    size_t fallbackCount = 0;
    uint32_t saturatedCount = 0;
    uint32_t nonFiniteCount = 0;
    size_t sampled = 0;

    auto accumulateSample = [&]( const uint16_t *px ) {
        const float fx      = FgHalfToFloat( px[0] );
        const float fy      = FgHalfToFloat( px[1] );
        const float rawConf = FgHalfToFloat( px[2] );
        const float rawOccl = FgHalfToFloat( px[3] );
        const float conf = std::isfinite( rawConf ) ? std::clamp( rawConf, 0.0f, 1.0f ) : 0.0f;
        const float occl = std::isfinite( rawOccl ) ? std::clamp( rawOccl, 0.0f, 1.0f ) : 1.0f;
        float mag = 0.0f;
        if ( std::isfinite( fx ) && std::isfinite( fy ) )
            mag = std::sqrt( fx * fx + fy * fy );
        else
            nonFiniteCount++;

        uint32_t bin = 0u;
        if ( mag > kMaxPx )
        {
            bin = kBins - 1u;
            saturatedCount++;
        }
        else if ( mag > 0.0f )
        {
            if ( mag <= kMinPx )
                bin = 1u;
            else
            {
                const float t = ( std::log2( mag ) - kLogMin ) / kLogSpan;
                bin = 1u + std::min<uint32_t>( kLogBins - 1u, uint32_t( t * float( kLogBins ) ) );
            }
        }
        hist[bin]++;
        confSum += double( conf );
        if ( conf < flConfFallbackThresh )
            lowConfCount++;
        if ( conf < flConfFallbackThresh || occl > flOcclFallbackThresh )
            fallbackCount++;
        sampled++;
    };

    if ( nPixels <= kTargetSamples )
    {
        for ( size_t i = 0; i < nPixels; i++ )
            accumulateSample( pRgba16f + i * 4u );
    }
    else
    {
        // 2D stratified jittered grid: one deterministically jittered pixel per step x step cell.
        const uint32_t step = std::max<uint32_t>( 1u, uint32_t( std::ceil( std::sqrt( double( nPixels ) / double( kTargetSamples ) ) ) ) );
        for ( uint32_t y0 = 0, cy = 0; y0 < height; y0 += step, cy++ )
        {
            const uint32_t cellH = std::min<uint32_t>( step, height - y0 );
            for ( uint32_t x0 = 0, cx = 0; x0 < width; x0 += step, cx++ )
            {
                const uint32_t cellW = std::min<uint32_t>( step, width - x0 );
                const uint32_t h = FgHash2D( cx, cy, uFrameSeed );
                const uint32_t jx = ( ( h & 0xFFFFu ) * cellW ) >> 16;
                const uint32_t jy = ( ( h >> 16 ) * cellH ) >> 16;
                const size_t idx = size_t( y0 + jy ) * size_t( width ) + size_t( x0 + jx );
                accumulateSample( pRgba16f + idx * 4u );
            }
        }
    }

    if ( sampled == 0 )
        return out;

    auto binToPx = [&]( uint32_t b ) -> float {
        if ( b == 0u ) return 0.0f;
        if ( b >= kBins - 1u ) return kMaxPx;
        return std::exp2( kLogMin + ( ( float( b - 1u ) + 0.5f ) / float( kLogBins ) ) * kLogSpan );
    };

    auto histPct = [&]( double q ) -> float {
        const size_t target = size_t( q * double( sampled - 1u ) );
        size_t acc = 0;
        for ( uint32_t b = 0; b < kBins; b++ )
        {
            acc += hist[b];
            if ( acc > target )
                return binToPx( b );
        }
        return kMaxPx;
    };
    out.flow_sampled_pixels = uint32_t( sampled );
    out.flow_mag_saturated  = saturatedCount;
    out.flow_nonfinite      = nonFiniteCount;

    out.valid = true;
    out.mean_conf = float( confSum / double( sampled ) );
    out.low_conf_frac = float( double( lowConfCount ) / double( sampled ) );
    out.fallback_frac = float( double( fallbackCount ) / double( sampled ) );
    out.flow_mag_p50 = histPct( 0.50 );
    out.flow_mag_p95 = histPct( 0.95 );
    out.flow_mag_p99 = histPct( 0.99 );

    out.scene_cut_low_conf_triggered = ( out.low_conf_frac > 0.65f );
    if ( pMetaRgba16f )
    {
        out.scene_cut_from_shader = true;
        out.scene_cut_triggered   = ( FgHalfToFloat( pMetaRgba16f[0] ) > 0.5f ) || out.scene_cut_low_conf_triggered;
        out.scene_cut_diff        = FgHalfToFloat( pMetaRgba16f[1] );
        out.scene_cut_thresh      = FgHalfToFloat( pMetaRgba16f[2] );
    }
    else
    {
        out.scene_cut_from_shader = false;
        out.scene_cut_triggered   = out.scene_cut_low_conf_triggered || ( out.fallback_frac > 0.85f ) || ( out.mean_conf < 0.08f );
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.cpu_us = float( std::chrono::duration<double, std::micro>( t1 - t0 ).count() );
    return out;
}

// Live flip-timing, hardware-reality present feedback, camera-turn flow diagnostics, and per-pass GPU ms telemetry
// for --frame-gen-stats-json (Track A.2 + Camera-Turn Phase 1).
class CFgTelemetryTracker
{
public:
    struct DistStats_t
    {
        size_t samples = 0;
        double mean = 0.0;
        double stdev = 0.0;
        double p50 = 0.0;
        double p95 = 0.0;
        double p99 = 0.0;
        double low1PctFps = 0.0;
        double low01PctFps = 0.0;
        double pctOffTargetGt2Ms = 0.0;
    };

    void SetTargetRefreshHz( double flRefreshHz )
    {
        std::scoped_lock lock( m_mutex );
        if ( flRefreshHz > 1.0 && flRefreshHz < 1000.0 )
            m_flTargetFrameMs = 1000.0 / flRefreshHz;
    }

    void RecordFlip(
        uint64_t ulNowNs,
        bool bSynthetic,
        bool bVblank,
        bool bAsyncRequested,
        bool bAsyncSubmitted,
        bool bVblankSyncMode,
        const char *pszStatsJsonPath,
        bool bForceVsync,
        const char *pszBackendName,
        bool bSessionBased )
    {
        bool bShouldFlush = false;
        {
            std::scoped_lock lock( m_mutex );
            if ( m_ulStartNs == 0 )
                m_ulStartNs = ulNowNs;
            m_ulLastNs = ulNowNs;

            m_uTotalFlips++;
            if ( bSynthetic )
                m_uSyntheticFlips++;
            else
                m_uRealFlips++;

            if ( bAsyncRequested )
                m_uFlipsAsyncRequested++;
            if ( bAsyncSubmitted )
                m_uFlipsAsyncSubmitted++;

            const bool bOffVblank = ( !bVblank ) || bAsyncSubmitted || ( !bVblankSyncMode );
            if ( bOffVblank )
                m_uFlipsOffVblank++;

            if ( m_ulPrevCpuFlipNs > 0 && ulNowNs > m_ulPrevCpuFlipNs )
            {
                const double flFtMs = double( ulNowNs - m_ulPrevCpuFlipNs ) / 1e6;
                if ( m_vCpuSubmitMs.size() < k_nMaxSamples )
                    m_vCpuSubmitMs.push_back( flFtMs );
                if ( flFtMs > m_flTargetFrameMs * 1.5 )
                    m_uVblankMisses++;
                if ( std::fabs( flFtMs - m_flTargetFrameMs ) > 2.0 )
                    m_uCpuOffTargetGt2Ms++;
            }
            m_ulPrevCpuFlipNs = ulNowNs;

            if ( pszStatsJsonPath && pszStatsJsonPath[0] && ( ulNowNs - m_ulLastFlushNs >= 2'000'000'000ull ) )
            {
                m_ulLastFlushNs = ulNowNs;
                bShouldFlush = true;
            }
        }
        if ( bShouldFlush )
            FlushJson( pszStatsJsonPath, bForceVsync, pszBackendName, bSessionBased );
    }

    void RecordSyntheticOutcome( uint64_t uSkippedDelta, uint64_t uDuplicatedDelta )
    {
        std::scoped_lock lock( m_mutex );
        m_uSyntheticSkipped += uSkippedDelta;
        m_uSyntheticDuplicated += uDuplicatedDelta;
    }

    void RecordFlowStats( const FgFlowFrameStats_t &st )
    {
        if ( !st.valid )
            return;
        std::scoped_lock lock( m_mutex );
        m_lastFlowStats = st;
        m_uFlowDiagSamples++;
        if ( st.scene_cut_triggered )
            m_uSceneCutTriggers++;
        if ( st.scene_cut_low_conf_triggered )
            m_uSceneCutLowConfTriggers++;
        m_flLowConfFracSum  += double( st.low_conf_frac );
        m_flFallbackFracSum += double( st.fallback_frac );
        m_flMeanConfSum     += double( st.mean_conf );
        m_flFlowMagP50Sum   += double( st.flow_mag_p50 );
        m_flFlowMagP95Sum   += double( st.flow_mag_p95 );
        m_flFlowMagP99Sum   += double( st.flow_mag_p99 );
        m_flSceneCutDiffSum += double( st.scene_cut_diff );
        m_uFlowMagSaturatedTotal += uint64_t( st.flow_mag_saturated );
        m_uFlowNonFiniteTotal    += uint64_t( st.flow_nonfinite );
        m_uFlowSampledTotal      += uint64_t( st.flow_sampled_pixels );
        m_bLastReadbackCached = st.readback_host_cached;
        if ( m_vFlowCpuUs.size() < k_nMaxSamples )
            m_vFlowCpuUs.push_back( double( st.cpu_us ) );
    }

    FgFlowFrameStats_t LastFlowStats() const
    {
        std::scoped_lock lock( m_mutex );
        return m_lastFlowStats;
    }

    void RecordDrmPageFlip( uint32_t uSequence, uint64_t ulPresentTimeNs )
    {
        std::scoped_lock lock( m_mutex );
        m_uDrmPageFlipEvents++;
        if ( m_bHasPrevDrmSeq )
        {
            const uint32_t uDelta = uSequence - m_uPrevDrmSeq;
            if ( uDelta != 1u )
            {
                m_uDrmSeqDeltaNe1++;
                if ( uDelta == 0u )
                    m_uDrmSeqDelta0++;
                else
                    m_uDrmSeqDeltaGt1++;
            }
        }
        m_uPrevDrmSeq = uSequence;
        m_bHasPrevDrmSeq = true;
        RecordActualPresentTimeLocked( ulPresentTimeNs );
    }

    void RecordWaylandPresented( uint64_t ulPresentTimeNs, uint32_t uFlags )
    {
        std::scoped_lock lock( m_mutex );
        m_uWlPresentationEvents++;
        constexpr uint32_t k_uWpFeedbackKindVsync = 0x1u;
        if ( ( uFlags & k_uWpFeedbackKindVsync ) == 0u )
            m_uWlFeedbackNoVsync++;
        RecordActualPresentTimeLocked( ulPresentTimeNs );
    }

    void RecordGpuPassMs( float flLumaMs, float flPyramidMs, float flFlowMs, float flWarpMs, float flMlRefinerMs = -1.0f )
    {
        std::scoped_lock lock( m_mutex );
        auto push = []( std::vector<double> &v, float ms ) {
            if ( ms >= 0.0f && std::isfinite( ms ) && v.size() < k_nMaxSamples )
                v.push_back( double( ms ) );
        };
        push( m_vGpuLumaMs, flLumaMs );
        push( m_vGpuPyramidMs, flPyramidMs );
        push( m_vGpuFlowMs, flFlowMs );
        push( m_vGpuMlRefinerMs, flMlRefinerMs );
        push( m_vGpuWarpMs, flWarpMs );

        if ( flLumaMs >= 0.0f )      m_flLastLumaMs = double( flLumaMs );
        if ( flPyramidMs >= 0.0f )   m_flLastPyramidMs = double( flPyramidMs );
        if ( flFlowMs >= 0.0f )      m_flLastFlowMs = double( flFlowMs );
        if ( flMlRefinerMs >= 0.0f ) m_flLastMlRefinerMs = double( flMlRefinerMs );
        if ( flWarpMs >= 0.0f )
        {
            const double flTotal = m_flLastLumaMs + m_flLastPyramidMs + m_flLastFlowMs + m_flLastMlRefinerMs + double( flWarpMs );
            if ( m_vGpuTotalMs.size() < k_nMaxSamples )
                m_vGpuTotalMs.push_back( flTotal );
        }
    }

    void RecordSlotPacing( double flStepErrMs, double flDelayDMs, bool bRepeat, bool bSlotsMode )
    {
        std::scoped_lock lock( m_mutex );
        m_bSlotPacingActive = bSlotsMode;
        m_uSlotPacingSamples++;
        if ( bRepeat )
            m_uSlotPacingRepeats++;
        if ( std::isfinite( flDelayDMs ) )
            m_flSlotDelayDSum += flDelayDMs;
        if ( std::isfinite( flStepErrMs ) )
        {
            const double flDelta = flStepErrMs - m_flSlotStepErrMean;
            m_flSlotStepErrMean += flDelta / double( m_uSlotPacingSamples );
            const double flDelta2 = flStepErrMs - m_flSlotStepErrMean;
            m_flSlotStepErrM2 += flDelta * flDelta2;
        }
    }

    void RecordJitLatency( float flSavedMs, float flEmaClientMs, float flJitDelayMs )
    {
        std::scoped_lock lock( m_mutex );
        m_bJitLowLatencySeen = true;
        if ( flSavedMs >= 0.0f && std::isfinite( flSavedMs ) && m_vJitSavedMs.size() < k_nMaxSamples )
            m_vJitSavedMs.push_back( double( flSavedMs ) );
        if ( flJitDelayMs >= 0.0f && std::isfinite( flJitDelayMs ) && m_vJitDelayMs.size() < k_nMaxSamples )
            m_vJitDelayMs.push_back( double( flJitDelayMs ) );
        if ( flEmaClientMs >= 0.0f && std::isfinite( flEmaClientMs ) )
            m_flLastEmaClientMs = double( flEmaClientMs );
    }

    uint64_t FlipsOffVblank() const
    {
        std::scoped_lock lock( m_mutex );
        return m_uFlipsOffVblank;
    }

    uint64_t TotalFlips() const
    {
        std::scoped_lock lock( m_mutex );
        return m_uTotalFlips;
    }

    bool FlushJson(
        const char *pszPath,
        bool bForceVsync,
        const char *pszBackendName,
        bool bSessionBased ) const
    {
        if ( !pszPath || !pszPath[0] )
            return false;

        std::scoped_lock lock( m_mutex );
        std::string tmpPath = std::string( pszPath ) + ".tmp";
        FILE *f = std::fopen( tmpPath.c_str(), "w" );
        if ( !f )
            return false;

        const DistStats_t presentStats = ComputeDist( m_vPresentFtMs, m_uPresentOffTargetGt2Ms );
        const DistStats_t cpuStats     = ComputeDist( m_vCpuSubmitMs, m_uCpuOffTargetGt2Ms );
        const DistStats_t gpuLuma      = ComputeDist( m_vGpuLumaMs, 0 );
        const DistStats_t gpuPyramid   = ComputeDist( m_vGpuPyramidMs, 0 );
        const DistStats_t gpuFlow      = ComputeDist( m_vGpuFlowMs, 0 );
        const DistStats_t gpuMlRefiner = ComputeDist( m_vGpuMlRefinerMs, 0 );
        const DistStats_t gpuWarp      = ComputeDist( m_vGpuWarpMs, 0 );
        const DistStats_t gpuTotal     = ComputeDist( m_vGpuTotalMs, 0 );
        const DistStats_t flowCpuStats = ComputeDist( m_vFlowCpuUs, 0 );
        const DistStats_t jitSavedStats = ComputeDist( m_vJitSavedMs, 0 );
        const DistStats_t jitDelayStats = ComputeDist( m_vJitDelayMs, 0 );

        const DistStats_t &primaryFt = ( presentStats.samples > 0 ) ? presentStats : cpuStats;
        const char *pszFtSource = ( presentStats.samples > 0 ) ? "actual_present_timestamp" : "cpu_submit_fallback";

        const uint64_t uSkippedVblanks = ( m_uDrmPageFlipEvents > 0 ) ? m_uDrmSeqDeltaGt1 : m_uPresentSkippedVblanks;
        const uint64_t uSkippedDenom   = ( m_uDrmPageFlipEvents > 0 ) ? m_uDrmPageFlipEvents : std::max<uint64_t>( 1u, presentStats.samples );
        const double flSkippedPct      = 100.0 * double( uSkippedVblanks ) / double( uSkippedDenom );

        const double flElapsedSec = ( m_ulLastNs > m_ulStartNs ) ? double( m_ulLastNs - m_ulStartNs ) / 1e9 : 0.0;
        const char *pszBe = ( pszBackendName && pszBackendName[0] ) ? pszBackendName : "unknown";
        const double invFlowN = m_uFlowDiagSamples ? ( 1.0 / double( m_uFlowDiagSamples ) ) : 0.0;

        auto writePass = [&]( const char *name, const DistStats_t &d, bool comma ) {
            std::fprintf( f,
                "    \"%s\": {\"samples\": %zu, \"avg\": %.4f, \"p50\": %.4f, \"p95\": %.4f, \"p99\": %.4f}%s\n",
                name, d.samples, d.mean, d.p50, d.p95, d.p99, comma ? "," : "" );
        };

        auto writeFt = [&]( const char *name, const DistStats_t &d, bool comma ) {
            std::fprintf( f,
                "  \"%s\": {\n"
                "    \"samples\": %zu,\n"
                "    \"mean\": %.4f,\n"
                "    \"stdev\": %.4f,\n"
                "    \"p50\": %.4f,\n"
                "    \"p95\": %.4f,\n"
                "    \"p99\": %.4f,\n"
                "    \"low_1pct_fps\": %.2f,\n"
                "    \"low_0_1pct_fps\": %.2f,\n"
                "    \"pct_off_target_gt_2ms\": %.3f\n"
                "  }%s\n",
                name, d.samples, d.mean, d.stdev, d.p50, d.p95, d.p99,
                d.low1PctFps, d.low01PctFps, d.pctOffTargetGt2Ms, comma ? "," : "" );
        };

        std::fprintf( f,
            "{\n"
            "  \"force_vsync\": %s,\n"
            "  \"backend\": \"%s\",\n"
            "  \"session_based\": %s,\n"
            "  \"elapsed_sec\": %.3f,\n"
            "  \"target_frame_ms\": %.3f,\n"
            "  \"frametime_source\": \"%s\",\n"
            "  \"total_flips\": %llu,\n"
            "  \"real_flips\": %llu,\n"
            "  \"synthetic_flips\": %llu,\n"
            "  \"synthetic_skipped\": %llu,\n"
            "  \"synthetic_duplicated\": %llu,\n"
            "  \"flips_off_vblank\": %llu,\n"
            "  \"flips_async_requested\": %llu,\n"
            "  \"flips_async_submitted\": %llu,\n"
            "  \"vblank_misses\": %llu,\n"
            "  \"hardware_reality\": {\n"
            "    \"drm_page_flip_events\": %llu,\n"
            "    \"drm_seq_delta_ne_1\": %llu,\n"
            "    \"drm_seq_delta_0\": %llu,\n"
            "    \"drm_seq_delta_gt_1\": %llu,\n"
            "    \"wl_presentation_events\": %llu,\n"
            "    \"wl_feedback_no_vsync\": %llu,\n"
            "    \"present_skipped_vblanks\": %llu,\n"
            "    \"skipped_vblanks\": %llu,\n"
            "    \"skipped_vblank_pct\": %.4f\n"
            "  },\n"
            "  \"flow_diagnostics\": {\n"
            "    \"samples\": %llu,\n"
            "    \"scene_cut_from_shader\": %s,\n"
            "    \"scene_cut_triggers\": %llu,\n"
            "    \"scene_cut_low_conf_triggers\": %llu,\n"
            "    \"mean_scene_cut_diff\": %.5f,\n"
            "    \"mean_low_conf_frac\": %.4f,\n"
            "    \"mean_fallback_frac\": %.4f,\n"
            "    \"mean_conf\": %.4f,\n"
            "    \"flow_mag_p50\": %.3f,\n"
            "    \"flow_mag_p95\": %.3f,\n"
            "    \"flow_mag_p99\": %.3f,\n"
            "    \"flow_sampled_pixels_total\": %llu,\n"
            "    \"flow_mag_saturated\": %llu,\n"
            "    \"flow_mag_saturated_note\": \"counts sampled pixels (>512 px), not full-frame pixels\",\n"
            "    \"flow_nonfinite\": %llu,\n"
            "    \"readback_host_cached\": %s,\n"
            "    \"stats_cpu_us_avg\": %.2f,\n"
            "    \"stats_cpu_us_p99\": %.2f\n"
            "  },\n"
            "  \"slot_pacing\": {\n"
            "    \"pacing_mode\": \"%s\",\n"
            "    \"samples\": %llu,\n"
            "    \"step_err_std_ms\": %.3f,\n"
            "    \"repeat_count\": %llu,\n"
            "    \"repeat_rate\": %.4f,\n"
            "    \"mean_delay_d_ms\": %.3f\n"
            "  },\n"
            "  \"low_latency_jit\": {\n"
            "    \"enabled\": %s,\n"
            "    \"samples\": %zu,\n"
            "    \"avg_saved_latency_ms\": %.3f,\n"
            "    \"p95_saved_latency_ms\": %.3f,\n"
            "    \"avg_jit_delay_ms\": %.3f,\n"
            "    \"ema_client_frame_ms\": %.3f\n"
            "  },\n",
            bForceVsync ? "true" : "false",
            pszBe,
            bSessionBased ? "true" : "false",
            flElapsedSec,
            m_flTargetFrameMs,
            pszFtSource,
            (unsigned long long)m_uTotalFlips,
            (unsigned long long)m_uRealFlips,
            (unsigned long long)m_uSyntheticFlips,
            (unsigned long long)m_uSyntheticSkipped,
            (unsigned long long)m_uSyntheticDuplicated,
            (unsigned long long)m_uFlipsOffVblank,
            (unsigned long long)m_uFlipsAsyncRequested,
            (unsigned long long)m_uFlipsAsyncSubmitted,
            (unsigned long long)m_uVblankMisses,
            (unsigned long long)m_uDrmPageFlipEvents,
            (unsigned long long)m_uDrmSeqDeltaNe1,
            (unsigned long long)m_uDrmSeqDelta0,
            (unsigned long long)m_uDrmSeqDeltaGt1,
            (unsigned long long)m_uWlPresentationEvents,
            (unsigned long long)m_uWlFeedbackNoVsync,
            (unsigned long long)m_uPresentSkippedVblanks,
            (unsigned long long)uSkippedVblanks,
            flSkippedPct,
            (unsigned long long)m_uFlowDiagSamples,
            m_lastFlowStats.scene_cut_from_shader ? "true" : "false",
            (unsigned long long)m_uSceneCutTriggers,
            (unsigned long long)m_uSceneCutLowConfTriggers,
            m_flSceneCutDiffSum * invFlowN,
            m_flLowConfFracSum * invFlowN,
            m_flFallbackFracSum * invFlowN,
            m_flMeanConfSum * invFlowN,
            m_flFlowMagP50Sum * invFlowN,
            m_flFlowMagP95Sum * invFlowN,
            m_flFlowMagP99Sum * invFlowN,
            (unsigned long long)m_uFlowSampledTotal,
            (unsigned long long)m_uFlowMagSaturatedTotal,
            (unsigned long long)m_uFlowNonFiniteTotal,
            m_bLastReadbackCached ? "true" : "false",
            flowCpuStats.mean,
            flowCpuStats.p99,
            m_bSlotPacingActive ? "slots" : "legacy",
            (unsigned long long)m_uSlotPacingSamples,
            ( m_uSlotPacingSamples > 1 ) ? std::sqrt( m_flSlotStepErrM2 / double( m_uSlotPacingSamples ) ) : 0.0,
            (unsigned long long)m_uSlotPacingRepeats,
            ( m_uSlotPacingSamples > 0 ) ? ( double( m_uSlotPacingRepeats ) / double( m_uSlotPacingSamples ) ) : 0.0,
            ( m_uSlotPacingSamples > 0 ) ? ( m_flSlotDelayDSum / double( m_uSlotPacingSamples ) ) : 0.0,
            m_bJitLowLatencySeen ? "true" : "false",
            jitSavedStats.samples,
            jitSavedStats.mean,
            jitSavedStats.p95,
            jitDelayStats.mean,
            m_flLastEmaClientMs );

        writeFt( "frametime_ms", primaryFt, true );
        writeFt( "present_frametime_ms", presentStats, true );
        writeFt( "cpu_submit_frametime_ms", cpuStats, true );

        std::fprintf( f, "  \"gpu_pass_ms\": {\n" );
        writePass( "luma", gpuLuma, true );
        writePass( "pyramid", gpuPyramid, true );
        writePass( "flow", gpuFlow, true );
        writePass( "ml_refiner", gpuMlRefiner, true );
        writePass( "warp", gpuWarp, true );
        writePass( "total", gpuTotal, false );
        std::fprintf( f, "  }\n}\n" );

        std::fclose( f );
        std::rename( tmpPath.c_str(), pszPath );
        return true;
    }

private:
    static constexpr size_t k_nMaxSamples = 100'000u;

    void RecordActualPresentTimeLocked( uint64_t ulPresentTimeNs )
    {
        if ( ulPresentTimeNs == 0 )
            return;
        if ( m_ulPrevPresentNs > 0 && ulPresentTimeNs > m_ulPrevPresentNs )
        {
            const double flFtMs = double( ulPresentTimeNs - m_ulPrevPresentNs ) / 1e6;
            if ( flFtMs > 0.1 && flFtMs < 2000.0 )
            {
                if ( m_vPresentFtMs.size() < k_nMaxSamples )
                    m_vPresentFtMs.push_back( flFtMs );
                if ( flFtMs > m_flTargetFrameMs * 1.5 )
                    m_uPresentSkippedVblanks++;
                if ( std::fabs( flFtMs - m_flTargetFrameMs ) > 2.0 )
                    m_uPresentOffTargetGt2Ms++;
            }
        }
        m_ulPrevPresentNs = ulPresentTimeNs;
    }

    static DistStats_t ComputeDist( const std::vector<double> &src, uint64_t uOffTargetCount )
    {
        DistStats_t out{};
        if ( src.empty() )
            return out;

        std::vector<double> sorted = src;
        std::sort( sorted.begin(), sorted.end() );
        const size_t n = sorted.size();
        out.samples = n;

        double sum = 0.0;
        for ( double v : sorted )
            sum += v;
        out.mean = sum / double( n );

        double var = 0.0;
        for ( double v : sorted )
        {
            const double d = v - out.mean;
            var += d * d;
        }
        out.stdev = std::sqrt( var / double( n ) );

        auto pct = [&]( double q ) -> double {
            const size_t idx = std::min( n - 1, size_t( q * double( n - 1 ) ) );
            return sorted[idx];
        };
        out.p50 = pct( 0.50 );
        out.p95 = pct( 0.95 );
        out.p99 = pct( 0.99 );
        const double flP999 = pct( 0.999 );

        out.low1PctFps = ( out.p99 > 1e-4 ) ? ( 1000.0 / out.p99 ) : 0.0;
        out.low01PctFps = ( flP999 > 1e-4 ) ? ( 1000.0 / flP999 ) : 0.0;
        out.pctOffTargetGt2Ms = 100.0 * double( uOffTargetCount ) / double( n );
        return out;
    }

    mutable std::mutex m_mutex;
    double m_flTargetFrameMs = 16.6667;
    uint64_t m_ulStartNs = 0;
    uint64_t m_ulLastNs = 0;
    uint64_t m_ulPrevCpuFlipNs = 0;
    uint64_t m_ulPrevPresentNs = 0;
    uint64_t m_ulLastFlushNs = 0;

    uint64_t m_uTotalFlips = 0;
    uint64_t m_uRealFlips = 0;
    uint64_t m_uSyntheticFlips = 0;
    uint64_t m_uSyntheticSkipped = 0;
    uint64_t m_uSyntheticDuplicated = 0;
    uint64_t m_uFlipsOffVblank = 0;
    uint64_t m_uFlipsAsyncRequested = 0;
    uint64_t m_uFlipsAsyncSubmitted = 0;
    uint64_t m_uVblankMisses = 0;
    uint64_t m_uCpuOffTargetGt2Ms = 0;
    uint64_t m_uPresentOffTargetGt2Ms = 0;

    uint64_t m_uDrmPageFlipEvents = 0;
    uint64_t m_uDrmSeqDeltaNe1 = 0;
    uint64_t m_uDrmSeqDelta0 = 0;
    uint64_t m_uDrmSeqDeltaGt1 = 0;
    uint32_t m_uPrevDrmSeq = 0;
    bool m_bHasPrevDrmSeq = false;

    uint64_t m_uWlPresentationEvents = 0;
    uint64_t m_uWlFeedbackNoVsync = 0;
    uint64_t m_uPresentSkippedVblanks = 0;

    // Camera-turn flow diagnostics
    FgFlowFrameStats_t m_lastFlowStats{};
    uint64_t m_uFlowDiagSamples = 0;
    uint64_t m_uSceneCutTriggers = 0;
    uint64_t m_uSceneCutLowConfTriggers = 0;
    double m_flLowConfFracSum = 0.0;
    double m_flFallbackFracSum = 0.0;
    double m_flMeanConfSum = 0.0;
    double m_flFlowMagP50Sum = 0.0;
    double m_flFlowMagP95Sum = 0.0;
    double m_flFlowMagP99Sum = 0.0;
    double m_flSceneCutDiffSum = 0.0;
    uint64_t m_uFlowMagSaturatedTotal = 0;
    uint64_t m_uFlowNonFiniteTotal = 0;
    uint64_t m_uFlowSampledTotal = 0;
    bool m_bLastReadbackCached = false;
    std::vector<double> m_vFlowCpuUs;
    bool     m_bSlotPacingActive  = false;
    uint64_t m_uSlotPacingSamples = 0;
    uint64_t m_uSlotPacingRepeats = 0;
    double   m_flSlotDelayDSum    = 0.0;
    double   m_flSlotStepErrMean  = 0.0;
    double   m_flSlotStepErrM2    = 0.0;
    bool m_bJitLowLatencySeen = false;
    double m_flLastEmaClientMs = 0.0;
    std::vector<double> m_vJitSavedMs;
    std::vector<double> m_vJitDelayMs;

    double m_flLastLumaMs = 0.0;
    double m_flLastPyramidMs = 0.0;
    double m_flLastFlowMs = 0.0;
    double m_flLastMlRefinerMs = 0.0;

    std::vector<double> m_vCpuSubmitMs;
    std::vector<double> m_vPresentFtMs;
    std::vector<double> m_vGpuLumaMs;
    std::vector<double> m_vGpuPyramidMs;
    std::vector<double> m_vGpuFlowMs;
    std::vector<double> m_vGpuMlRefinerMs;
    std::vector<double> m_vGpuWarpMs;
    std::vector<double> m_vGpuTotalMs;
};
