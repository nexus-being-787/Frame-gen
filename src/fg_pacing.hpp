// Header-only Time-Based VBlank Slot Scheduler for Gamescope Frame Generation
// Activated via --frame-gen-pacing slots (default: legacy).
//
// Design:
//   - Ring of real frames with arrival timestamps + smoothed PLL content timestamps
//   - Regularity detector modulating PLL phase gain & delay headroom
//   - Per-VBlank content time c = max(v - D, c_last) and exact alpha in [0, 1] (or limited extrap)
//   - Adaptive, rate-limited playout delay D from interval EMA, jitter, and late-frame stats
//   - Explicit policies for late frames (HOLD / EXTRAPOLATE_LIMITED), true scene cuts
//     (hard-cut visual output while preserving cadence), and hitches (keep generating)
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace gamescope
{

enum class FgPacingMode : uint32_t
{
    LEGACY = 0,
    SLOTS  = 1,
};

enum class FgLateFramePolicy : uint32_t
{
    HOLD                = 0, // Strictly clamp alpha <= 1.0 (zero extrapolation artifacts)
    EXTRAPOLATE_LIMITED = 1, // Allow bounded forward extrapolation up to flMaxExtrapAlpha
};

struct FgPacingConfig_t
{
    double flRefreshHz          = 60.0;
    double flMinDelayMs         = 18.0;   // Lower clamp on D (>= ~1 VBlank)
    double flMaxDelayMs         = 95.0;   // Upper clamp on D (caps worst-case latency)
    double flJitterGain         = 2.6;    // Headroom multiplier on arrival jitter EMA
    double flSteadyMarginRatio  = 0.25;   // Steady-state margin as fraction of VBlank period
    double flLateBoostStepMs    = 3.0;    // Reactive D boost on late VBlank
    double flLateBoostDecayMs   = 0.35;   // Per-VBlank decay of reactive late boost
    double flLateBoostMaxMs     = 24.0;   // Cap on reactive late boost
    double flMaxSlewUpMs        = 0.85;   // Max +delta D per VBlank (bounds step distortion <= ~5%)
    double flMaxSlewDownMs      = 0.35;   // Max -delta D per VBlank (smooth latency recovery without speed surges)
    double flDelayDeadbandMs    = 2.50;   // Hysteresis deadband: hold D flat when |targetD - D| <= deadband
    double flVBlankAlignedDiscount = 0.0; // Fraction of Tv subtracted from ema_dt when regular & VBlank-aligned
    double flMaxExtrapAlpha     = 1.25;   // Used only under EXTRAPOLATE_LIMITED
    double flMaxCatchupStepRatio = 1.45;  // Cap post-hitch catch-up step to <= 1.45*Tv (prevents big jumps)
    FgLateFramePolicy eLatePolicy = FgLateFramePolicy::HOLD;

    static FgPacingConfig_t LowLatency( double flHz = 60.0 )
    {
        FgPacingConfig_t c{};
        c.flRefreshHz         = flHz;
        c.flMinDelayMs        = 16.0;
        c.flMaxDelayMs        = 55.0;
        c.flJitterGain        = 1.6;
        c.flSteadyMarginRatio = 0.10;
        c.flLateBoostStepMs   = 2.5;
        c.flLateBoostDecayMs  = 0.35;
        c.flLateBoostMaxMs    = 14.0;
        c.flMaxSlewUpMs       = 0.75;
        c.flMaxSlewDownMs     = 0.35;
        c.flDelayDeadbandMs   = 2.50;
        c.flVBlankAlignedDiscount = 0.75;
        c.eLatePolicy         = FgLateFramePolicy::HOLD;
        return c;
    }
};

struct FgPacedFrame_t
{
    uint64_t ulFrameId    = 0;
    double   flArrivalMs  = 0.0;
    double   flContentMs  = 0.0;
    uint32_t uHistorySlot = 0;
    bool     bSceneCut    = false;
    bool     bValid       = false;
};

struct FgSlotDecision_t
{
    double   flVBlankMs          = 0.0;
    double   flContentMs         = 0.0; // Displayed content timestamp
    double   flTargetContentMs   = 0.0; // Ideal v - D before clamping
    double   flContentStepErrorMs = 0.0; // (c[m] - c[m-1]) - Tv
    double   flDelayDMs          = 0.0; // Active playout delay D
    float    flAlpha             = 1.0f;
    uint64_t ulPrevFrameId       = 0;
    uint64_t ulCurrFrameId       = 0;
    uint32_t uPrevHistorySlot    = 0;
    uint32_t uCurrHistorySlot    = 0;
    bool     bSynthetic          = false;
    bool     bRepeat             = false;
    bool     bLate               = false;
    bool     bHardCut            = false; // True scene cut: bypass warp to curr, keep cadence
    bool     bSamePairAsPrev     = false; // Flow for (prev, curr) can be reused with zero Pass 1
    bool     bValid              = false;
};

class CFgSlotScheduler
{
public:
    static constexpr size_t kRingCapacity = 8u;

    explicit CFgSlotScheduler( const FgPacingConfig_t &cfg = FgPacingConfig_t{} )
        : m_cfg( cfg )
    {
        Reset( cfg );
    }

    void Reset( const FgPacingConfig_t &cfg )
    {
        m_cfg = cfg;
        m_flVBlankMs = ( m_cfg.flRefreshHz > 1.0 ) ? ( 1000.0 / m_cfg.flRefreshHz ) : ( 1000.0 / 60.0 );
        for ( auto &f : m_ring )
            f = FgPacedFrame_t{};
        m_uHead = 0u;
        m_uCount = 0u;

        m_bHasArrivals = false;
        m_flLastArrivalMs = 0.0;
        m_flEmaDtMs = 2.0 * m_flVBlankMs;
        m_flJitterMs = 0.0;
        m_flRegularity = 1.0;

        const double flInitBaseD = std::max( m_flEmaDtMs - m_cfg.flVBlankAlignedDiscount * m_flVBlankMs, m_flVBlankMs );
        m_flDelayDMs = std::clamp( flInitBaseD + m_cfg.flSteadyMarginRatio * m_flVBlankMs, m_cfg.flMinDelayMs, m_cfg.flMaxDelayMs );
        m_flLateBoostMs = 0.0;

        m_bHasLastOutput = false;
        m_flLastContentMs = 0.0;
        m_ulLastPairPrevId = 0;
        m_ulLastPairCurrId = 0;
        m_ulLastAnchorFrameId = UINT64_MAX;

        m_uTotalVBlanks = 0;
        m_uLateVBlanks = 0;
        m_uRepeatVBlanks = 0;
        m_uHitchCount = 0;
    }

    void SetRefreshHz( double flRefreshHz )
    {
        if ( std::isfinite( flRefreshHz ) && flRefreshHz >= 24.0 && flRefreshHz <= 480.0 )
        {
            m_cfg.flRefreshHz = flRefreshHz;
            m_flVBlankMs = 1000.0 / flRefreshHz;
        }
    }

    // Switch between balanced and low-latency delay/slew bounds without clearing the ring or PLL.
    void SetLowLatency( bool bLowLatency )
    {
        const FgPacingConfig_t preset = bLowLatency ? FgPacingConfig_t::LowLatency( m_cfg.flRefreshHz ) : FgPacingConfig_t{};
        m_cfg.flMinDelayMs        = preset.flMinDelayMs;
        m_cfg.flMaxDelayMs        = preset.flMaxDelayMs;
        m_cfg.flJitterGain        = preset.flJitterGain;
        m_cfg.flSteadyMarginRatio = preset.flSteadyMarginRatio;
        m_cfg.flLateBoostStepMs   = preset.flLateBoostStepMs;
        m_cfg.flLateBoostDecayMs  = preset.flLateBoostDecayMs;
        m_cfg.flLateBoostMaxMs    = preset.flLateBoostMaxMs;
        m_cfg.flMaxSlewUpMs       = preset.flMaxSlewUpMs;
        m_cfg.flMaxSlewDownMs     = preset.flMaxSlewDownMs;
        m_cfg.flDelayDeadbandMs       = preset.flDelayDeadbandMs;
        m_cfg.flVBlankAlignedDiscount = preset.flVBlankAlignedDiscount;
        m_flDelayDMs              = std::clamp( m_flDelayDMs, m_cfg.flMinDelayMs, m_cfg.flMaxDelayMs );
        m_flLateBoostMs           = std::min( m_flLateBoostMs, m_cfg.flLateBoostMaxMs );
    }

    // Record arrival of a genuinely new real game frame.
    // Updates the smoothed content timeline (PLL), regularity detector, and ring buffer.
    void OnRealFrameArrival( uint64_t ulFrameId, double flArrivalMs, uint32_t uHistorySlot, bool bSceneCut = false )
    {
        double flContentMs = flArrivalMs;

        if ( !m_bHasArrivals )
        {
            m_bHasArrivals = true;
            m_flLastArrivalMs = flArrivalMs;
            flContentMs = flArrivalMs;
        }
        else
        {
            const double flDt = std::max( 0.5, flArrivalMs - m_flLastArrivalMs );
            m_flLastArrivalMs = flArrivalMs;

            const bool bIsHitch = ( flDt > std::max( 65.0, 1.80 * m_flEmaDtMs ) );
            if ( bIsHitch )
            {
                m_uHitchCount++;
                // Hitch policy: keep generating; do not let a single huge spike blow up ema_dt,
                // but advance content_ms cleanly with arrival_ms so we stay wall-clock locked.
                const double flCappedDt = std::min( flDt, 1.35 * m_flEmaDtMs );
                m_flEmaDtMs = std::clamp( 0.88 * m_flEmaDtMs + 0.12 * flCappedDt, 8.0, 80.0 );
                m_flJitterMs = std::clamp( 0.85 * m_flJitterMs + 0.15 * std::min( std::fabs( flDt - m_flEmaDtMs ), 25.0 ), 0.0, 30.0 );
                const FgPacedFrame_t &prev = Newest();
                flContentMs = std::max( prev.flContentMs + 1.0, flArrivalMs );
            }
            else
            {
                const double flErrDt = std::fabs( flDt - m_flEmaDtMs );
                m_flEmaDtMs = std::clamp( 0.88 * m_flEmaDtMs + 0.12 * std::clamp( flDt, 8.0, 80.0 ), 8.0, 80.0 );
                m_flJitterMs = std::clamp( 0.85 * m_flJitterMs + 0.15 * flErrDt, 0.0, 30.0 );

                // Regularity detector: CV = jitter / ema_dt -> 1.0 when steady (<4%), 0.0 when jittery (>12%)
                const double flCv = m_flJitterMs / std::max( m_flEmaDtMs, 1.0 );
                const double flT = std::clamp( ( flCv - 0.04 ) / 0.08, 0.0, 1.0 );
                m_flRegularity = 1.0 - ( flT * flT * ( 3.0 - 2.0 * flT ) );

                // PLL smoothed content timestamp: tight lock when regular, agile tracking when jittery
                const FgPacedFrame_t &prev = Newest();
                const double flPredicted = prev.flContentMs + m_flEmaDtMs;
                const double flPhaseErr = flArrivalMs - flPredicted;
                const double flPhaseGain = 0.08 + 0.32 * ( 1.0 - m_flRegularity );
                flContentMs = flPredicted + flPhaseGain * flPhaseErr;

                // Keep smoothed content time strictly monotonic and bounded near arrival_ms
                const double flMaxDrift = std::max( 4.0, 0.60 * m_flJitterMs );
                flContentMs = std::clamp( flContentMs, flArrivalMs - flMaxDrift, flArrivalMs + flMaxDrift );
                flContentMs = std::max( prev.flContentMs + 1.0, flContentMs );
            }
        }

        const size_t uSlot = ( m_uCount == 0u ) ? 0u : ( ( m_uHead + 1u ) % kRingCapacity );
        m_ring[ uSlot ] = FgPacedFrame_t{
            .ulFrameId    = ulFrameId,
            .flArrivalMs  = flArrivalMs,
            .flContentMs  = flContentMs,
            .uHistorySlot = uHistorySlot,
            .bSceneCut    = bSceneCut,
            .bValid       = true,
        };
        m_uHead = uSlot;
        if ( m_uCount < kRingCapacity )
            m_uCount++;
    }

    // Evaluate what content timestamp and (prev, curr, alpha) pair to display at vblank_ms.
    FgSlotDecision_t StepVBlank( double flVBlankMs )
    {
        FgSlotDecision_t out{};
        out.flVBlankMs = flVBlankMs;
        if ( m_uCount == 0u )
            return out;

        m_uTotalVBlanks++;

        // 1. Adaptive, rate-limited playout delay D (VBlank-aligned discount slashes ~16ms latency when steady)
        const double flSteadyMargin = m_cfg.flSteadyMarginRatio * m_flVBlankMs;
        const double flAlignedDiscount = m_cfg.flVBlankAlignedDiscount * m_flRegularity * m_flVBlankMs;
        const double flBaseD = std::max( m_flEmaDtMs - flAlignedDiscount, m_flVBlankMs );
        double flTargetD = flBaseD + flSteadyMargin + m_cfg.flJitterGain * m_flJitterMs + m_flLateBoostMs;

        // Gentle phase lock on steady streams (>= 1.45*Tv): pull c = v - D onto {0.5, 1.0}*dt grid
        // so alternating VBlanks land on clean unmodified anchors & ~0.5 midpoints instead of 0.24/0.74 double-warps.
        if ( m_uCount >= 2u && m_flRegularity > 0.70 && m_flEmaDtMs > 1.45 * m_flVBlankMs && m_flLateBoostMs < 0.5 )
        {
            const FgPacedFrame_t &newestRef = Newest();
            const double flHalfDt = 0.5 * std::max( m_flEmaDtMs, 1.0 );
            const double flPhaseErr = std::remainder( ( flVBlankMs - flTargetD ) - newestRef.flContentMs, flHalfDt );
            const double flSafeMinD = std::max( m_cfg.flMinDelayMs, flBaseD - 0.10 * m_flVBlankMs );
            flTargetD = std::max( flTargetD + std::clamp( flPhaseErr * 0.5, -0.35 * flHalfDt, 0.35 * flHalfDt ), flSafeMinD );
        }
        flTargetD = std::clamp( flTargetD, m_cfg.flMinDelayMs, m_cfg.flMaxDelayMs );

        const double flDeltaD = flTargetD - m_flDelayDMs;
        // Deadband hysteresis: prevent tiny jitter oscillations from slewing D up & down
        // (which causes visible slow->fast speed waves in-game).
        if ( std::fabs( flDeltaD ) > m_cfg.flDelayDeadbandMs || m_flLateBoostMs > 0.5 )
        {
            if ( flDeltaD > 0.0 )
                m_flDelayDMs += std::min( flDeltaD, m_cfg.flMaxSlewUpMs );
            else
                m_flDelayDMs += std::max( flDeltaD, -m_cfg.flMaxSlewDownMs );
        }
        m_flDelayDMs = std::clamp( m_flDelayDMs, m_cfg.flMinDelayMs, m_cfg.flMaxDelayMs );

        // 2. Target content time c = v - D (strictly monotonic + bounded post-hitch catch-up)
        const double flTargetC = flVBlankMs - m_flDelayDMs;
        double flC = flTargetC;
        if ( m_bHasLastOutput )
        {
            const double flMaxStep = std::max( 1.05, m_cfg.flMaxCatchupStepRatio ) * m_flVBlankMs;
            flC = std::clamp( flTargetC, m_flLastContentMs, m_flLastContentMs + flMaxStep );
        }
        out.flTargetContentMs = flTargetC;
        out.flDelayDMs = m_flDelayDMs;

        const FgPacedFrame_t &oldest = Oldest();
        const FgPacedFrame_t &newest = Newest();
        uint64_t ulAnchorFrameId = m_ulLastAnchorFrameId;

        if ( m_uCount == 1u || flC <= oldest.flContentMs )
        {
            flC = m_bHasLastOutput ? std::max( oldest.flContentMs, m_flLastContentMs ) : oldest.flContentMs;
            out.ulPrevFrameId    = oldest.ulFrameId;
            out.ulCurrFrameId    = oldest.ulFrameId;
            out.uPrevHistorySlot = oldest.uHistorySlot;
            out.uCurrHistorySlot = oldest.uHistorySlot;
            out.flAlpha          = 1.0f;
            out.bSynthetic       = false;
            out.flContentMs      = flC;
            ulAnchorFrameId      = oldest.ulFrameId;
            m_flLateBoostMs      = std::max( 0.0, m_flLateBoostMs - m_cfg.flLateBoostDecayMs );
        }
        else if ( flC <= newest.flContentMs )
        {
            // Normal bracketed interpolation: find (prev, curr) such that prev.content <= c <= curr.content
            const FgPacedFrame_t *pPrev = &oldest;
            const FgPacedFrame_t *pCurr = &newest;
            for ( size_t i = 0; i + 1u < m_uCount; i++ )
            {
                const FgPacedFrame_t &a = AtFromOldest( i );
                const FgPacedFrame_t &b = AtFromOldest( i + 1u );
                if ( flC >= a.flContentMs && flC <= b.flContentMs )
                {
                    pPrev = &a;
                    pCurr = &b;
                    break;
                }
            }

            const double flSpan = std::max( pCurr->flContentMs - pPrev->flContentMs, 1e-3 );
            float flAlpha = float( std::clamp( ( flC - pPrev->flContentMs ) / flSpan, 0.0, 1.0 ) );

            out.ulPrevFrameId    = pPrev->ulFrameId;
            out.ulCurrFrameId    = pCurr->ulFrameId;
            out.uPrevHistorySlot = pPrev->uHistorySlot;
            out.uCurrHistorySlot = pCurr->uHistorySlot;

            constexpr float kAnchorSnapMargin = 0.18f;
            if ( pCurr->bSceneCut )
            {
                // True scene cut policy: hard-cut visually to curr (alpha=1.0, zero ghosting)
                // while keeping the smooth content timeline c & delay D cadence intact!
                out.bHardCut    = true;
                out.flAlpha     = 1.0f;
                out.bSynthetic  = false;
                out.flContentMs = flC;
                ulAnchorFrameId = pCurr->ulFrameId;
            }
            else if ( flAlpha >= ( 1.0f - kAnchorSnapMargin ) )
            {
                // Near curr real frame: emit unmodified real anchor (0 ms warp cost)
                out.flAlpha     = 1.0f;
                out.bSynthetic  = false;
                out.flContentMs = flC;
                ulAnchorFrameId = pCurr->ulFrameId;
            }
            else if ( flAlpha <= kAnchorSnapMargin && m_ulLastAnchorFrameId != pPrev->ulFrameId )
            {
                // Near prev real frame (and not yet shown as anchor): emit unmodified prev anchor
                out.uPrevHistorySlot = pPrev->uHistorySlot;
                out.uCurrHistorySlot = pPrev->uHistorySlot;
                out.flAlpha          = 1.0f;
                out.bSynthetic       = false;
                out.flContentMs      = flC;
                ulAnchorFrameId      = pPrev->ulFrameId;
            }
            else
            {
                out.flAlpha     = flAlpha;
                out.bSynthetic  = ( flAlpha > 0.01f && flAlpha < 0.99f );
                out.flContentMs = flC;
            }
            m_flLateBoostMs = std::max( 0.0, m_flLateBoostMs - m_cfg.flLateBoostDecayMs );
        }
        else
        {
            // Late frame: target c > newest.content_ms
            out.bLate = true;
            m_uLateVBlanks++;
            m_flLateBoostMs = std::min( m_cfg.flLateBoostMaxMs, m_flLateBoostMs + m_cfg.flLateBoostStepMs );

            const FgPacedFrame_t &prev = AtFromOldest( m_uCount - 2u );
            out.ulPrevFrameId    = prev.ulFrameId;
            out.ulCurrFrameId    = newest.ulFrameId;
            out.uPrevHistorySlot = prev.uHistorySlot;
            out.uCurrHistorySlot = newest.uHistorySlot;

            if ( m_cfg.eLatePolicy == FgLateFramePolicy::EXTRAPOLATE_LIMITED && !newest.bSceneCut )
            {
                const double flSpan = std::max( newest.flContentMs - prev.flContentMs, 1.0 );
                const double flRawAlpha = ( flC - prev.flContentMs ) / flSpan;
                const double flClampedAlpha = std::clamp( flRawAlpha, 1.0, std::max( 1.0, m_cfg.flMaxExtrapAlpha ) );
                const double flExtrapC = prev.flContentMs + flClampedAlpha * flSpan;
                out.flAlpha     = float( flClampedAlpha );
                out.bSynthetic  = ( flClampedAlpha > 1.01 );
                out.flContentMs = m_bHasLastOutput ? std::max( flExtrapC, m_flLastContentMs ) : flExtrapC;
            }
            else
            {
                // HOLD policy: clamp strictly to newest frame (alpha = 1.0)
                out.flAlpha     = 1.0f;
                out.bSynthetic  = false;
                out.flContentMs = m_bHasLastOutput ? std::max( newest.flContentMs, m_flLastContentMs ) : newest.flContentMs;
                ulAnchorFrameId = newest.ulFrameId;
            }
        }

        if ( m_bHasLastOutput )
        {
            const double flStep = out.flContentMs - m_flLastContentMs;
            out.flContentStepErrorMs = flStep - m_flVBlankMs;
            out.bRepeat = ( std::fabs( flStep ) < 0.5 );
            if ( out.bRepeat )
                m_uRepeatVBlanks++;
            out.bSamePairAsPrev = ( out.ulPrevFrameId == m_ulLastPairPrevId && out.ulCurrFrameId == m_ulLastPairCurrId );
        }

        m_bHasLastOutput = true;
        m_flLastContentMs = out.flContentMs;
        m_ulLastPairPrevId = out.ulPrevFrameId;
        m_ulLastPairCurrId = out.ulCurrFrameId;
        m_ulLastAnchorFrameId = ulAnchorFrameId;
        out.bValid = true;
        return out;
    }

    double DelayDMs() const { return m_flDelayDMs; }
    double EmaDtMs() const { return m_flEmaDtMs; }
    double JitterMs() const { return m_flJitterMs; }
    double Regularity() const { return m_flRegularity; }
    size_t RingCount() const { return m_uCount; }
    uint64_t TotalVBlanks() const { return m_uTotalVBlanks; }
    uint64_t LateVBlanks() const { return m_uLateVBlanks; }
    uint64_t RepeatVBlanks() const { return m_uRepeatVBlanks; }
    uint64_t HitchCount() const { return m_uHitchCount; }

private:
    const FgPacedFrame_t &Newest() const
    {
        return m_ring[ m_uHead ];
    }

    const FgPacedFrame_t &Oldest() const
    {
        const size_t uOldest = ( m_uHead + kRingCapacity + 1u - m_uCount ) % kRingCapacity;
        return m_ring[ uOldest ];
    }

    const FgPacedFrame_t &AtFromOldest( size_t uOffset ) const
    {
        const size_t uOldest = ( m_uHead + kRingCapacity + 1u - m_uCount ) % kRingCapacity;
        return m_ring[ ( uOldest + uOffset ) % kRingCapacity ];
    }

    FgPacingConfig_t m_cfg{};
    double m_flVBlankMs = 1000.0 / 60.0;

    std::array<FgPacedFrame_t, kRingCapacity> m_ring{};
    size_t m_uHead = 0u;
    size_t m_uCount = 0u;

    bool m_bHasArrivals = false;
    double m_flLastArrivalMs = 0.0;
    double m_flEmaDtMs = 33.333333;
    double m_flJitterMs = 0.0;
    double m_flRegularity = 1.0;

    double m_flDelayDMs = 37.5;
    double m_flLateBoostMs = 0.0;

    bool m_bHasLastOutput = false;
    double m_flLastContentMs = 0.0;
    uint64_t m_ulLastPairPrevId = 0;
    uint64_t m_ulLastPairCurrId = 0;
    uint64_t m_ulLastAnchorFrameId = UINT64_MAX;

    uint64_t m_uTotalVBlanks = 0;
    uint64_t m_uLateVBlanks = 0;
    uint64_t m_uRepeatVBlanks = 0;
    uint64_t m_uHitchCount = 0;
};

} // namespace gamescope
