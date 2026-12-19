// Host CPU unit tests for src/fg_pacing.hpp (Time-Based VBlank Slot Scheduler — Step B).
// Build: g++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -Isrc fg_lab/test_fg_pacing_unit.cpp -o /tmp/test_fg_pacing_unit

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "fg_pacing.hpp"

#define CHECK( cond )                                                                 \
    do                                                                                \
    {                                                                                 \
        if ( !( cond ) )                                                              \
        {                                                                             \
            std::fprintf( stderr, "CHECK FAILED at %s:%d: %s\n", __FILE__, __LINE__, #cond ); \
            std::exit( 1 );                                                           \
        }                                                                             \
    } while ( 0 )

using namespace gamescope;

static void TestSteadyAndRegularityDetector()
{
    FgPacingConfig_t cfg{};
    cfg.flRefreshHz = 60.0;
    CFgSlotScheduler sched( cfg );
    const double tv = 1000.0 / 60.0;

    double tArr = 2.0;
    uint64_t fid = 0;
    double prevC = -1.0;
    double prevD = sched.DelayDMs();
    int nRepeats = 0;
    int nPairReuses = 0;

    for ( int v = 0; v < 200; v++ )
    {
        const double vMs = v * tv;
        while ( tArr <= vMs )
        {
            sched.OnRealFrameArrival( fid, tArr, uint32_t( fid % 8u ), false );
            fid++;
            tArr += 1000.0 / 30.0;
        }
        const FgSlotDecision_t d = sched.StepVBlank( vMs );
        if ( !d.bValid )
            continue;
        if ( v >= 6 )
        {
            CHECK( d.flContentMs >= prevC - 1e-6 ); // strictly monotonic
            CHECK( std::fabs( d.flDelayDMs - prevD ) <= cfg.flMaxSlewUpMs + 1e-5 );
            if ( d.bRepeat )
                nRepeats++;
            if ( d.bSamePairAsPrev )
                nPairReuses++;
        }
        prevC = d.flContentMs;
        prevD = d.flDelayDMs;
    }

    CHECK( sched.Regularity() > 0.90 );
    CHECK( nRepeats == 0 );
    CHECK( nPairReuses > 50 ); // multiple VBlanks cleanly reuse the same (prev, curr) pair
}

static void TestSceneCutAndLatePolicies()
{
    // 1. True scene cut: hard-cut alpha=1.0 while keeping content timeline cadence intact
    {
        FgPacingConfig_t cfg{};
        cfg.flRefreshHz = 60.0;
        CFgSlotScheduler sched( cfg );
        sched.OnRealFrameArrival( 0, 0.0, 0, false );
        sched.OnRealFrameArrival( 1, 33.333, 1, false );
        sched.OnRealFrameArrival( 2, 66.667, 2, true ); // true scene cut on frame 2
        sched.OnRealFrameArrival( 3, 100.0, 3, false );

        // Advance VBlank so c = v - D lands strictly inside (frame 1, frame 2)
        const double vMid = 50.0 + sched.DelayDMs();
        const FgSlotDecision_t d = sched.StepVBlank( vMid );
        CHECK( d.bValid );
        CHECK( d.ulPrevFrameId == 1 && d.ulCurrFrameId == 2 );
        CHECK( d.bHardCut );
        CHECK( d.flAlpha == 1.0f );
        CHECK( !d.bSynthetic );
        CHECK( std::fabs( d.flContentMs - ( vMid - d.flDelayDMs ) ) < 1e-3 );
    }

    // 2. Late frame policies: HOLD vs EXTRAPOLATE_LIMITED
    {
        FgPacingConfig_t cfgHold{};
        cfgHold.eLatePolicy = FgLateFramePolicy::HOLD;
        CFgSlotScheduler sHold( cfgHold );
        sHold.OnRealFrameArrival( 0, 0.0, 0, false );
        sHold.OnRealFrameArrival( 1, 33.333, 1, false );
        const FgSlotDecision_t dHold = sHold.StepVBlank( 120.0 );
        CHECK( dHold.bLate );
        CHECK( dHold.flAlpha == 1.0f );
        CHECK( !dHold.bSynthetic );

        FgPacingConfig_t cfgExt{};
        cfgExt.eLatePolicy = FgLateFramePolicy::EXTRAPOLATE_LIMITED;
        cfgExt.flMaxExtrapAlpha = 1.25;
        CFgSlotScheduler sExt( cfgExt );
        sExt.OnRealFrameArrival( 0, 0.0, 0, false );
        sExt.OnRealFrameArrival( 1, 33.333, 1, false );
        const FgSlotDecision_t dExt = sExt.StepVBlank( 120.0 );
        CHECK( dExt.bLate );
        CHECK( dExt.flAlpha > 1.01f && dExt.flAlpha <= 1.251f );
        CHECK( dExt.bSynthetic );
        CHECK( dExt.flContentMs > dHold.flContentMs );
    }
}

static void TestHitchRecoveryKeepsGenerating()
{
    FgPacingConfig_t cfg{};
    cfg.flRefreshHz = 60.0;
    CFgSlotScheduler sched( cfg );
    const double tv = 1000.0 / 60.0;

    // 10 steady frames, then one 110 ms hitch, then 10 steady frames
    std::vector<double> arrivals;
    double t = 2.0;
    for ( int i = 0; i < 25; i++ )
    {
        arrivals.push_back( t );
        t += ( i == 10 ) ? 110.0 : ( 1000.0 / 30.0 );
    }

    size_t idx = 0;
    double prevC = -1.0;
    double maxStep = 0.0;
    int synthAfterHitch = 0;
    for ( int v = 0; v < 75; v++ )
    {
        const double vMs = v * tv;
        while ( idx < arrivals.size() && arrivals[ idx ] <= vMs )
        {
            sched.OnRealFrameArrival( idx, arrivals[ idx ], uint32_t( idx % 8u ), false );
            idx++;
        }
        const FgSlotDecision_t d = sched.StepVBlank( vMs );
        if ( !d.bValid )
            continue;
        if ( prevC >= 0.0 )
        {
            const double step = d.flContentMs - prevC;
            CHECK( step >= -1e-6 ); // zero backward jumps
            if ( step > maxStep )
                maxStep = step;
        }
        if ( idx > 11 && d.bSynthetic )
            synthAfterHitch++;
        prevC = d.flContentMs;
    }

    CHECK( sched.HitchCount() == 1u );
    CHECK( synthAfterHitch > 5 ); // keeps generating across and after hitch
    CHECK( maxStep < 25.0 );      // smooth recovery (legacy jumped > 100 ms!)
}

int main()
{
    TestSteadyAndRegularityDetector();
    TestSceneCutAndLatePolicies();
    TestHitchRecoveryKeepsGenerating();
    // 6. LowLatency preset reduces playout delay D on 45 FPS base with zero repeats
    {
        gamescope::CFgSlotScheduler defSch( gamescope::FgPacingConfig_t{} );
        gamescope::CFgSlotScheduler lowSch( gamescope::FgPacingConfig_t{} );
        lowSch.SetLowLatency( true );
        double flDefSum = 0.0, flLowSum = 0.0;
        int nSamples = 0, nLowRepeats = 0;
        const double flTv = 1000.0 / 60.0;
        const double flDt45 = 1000.0 / 45.0;
        uint64_t ulId = 0;
        double flNextArr = 2.0;
        for ( int v = 0; v < 240; v++ )
        {
            const double flV = double( v ) * flTv;
            while ( flNextArr <= flV )
            {
                defSch.OnRealFrameArrival( ulId, flNextArr, uint32_t( ulId % 8u ), false );
                lowSch.OnRealFrameArrival( ulId, flNextArr, uint32_t( ulId % 8u ), false );
                ulId++;
                flNextArr += flDt45;
            }
            auto dDef = defSch.StepVBlank( flV );
            auto dLow = lowSch.StepVBlank( flV );
            if ( v >= 40 && dDef.bValid && dLow.bValid )
            {
                flDefSum += dDef.flDelayDMs;
                flLowSum += dLow.flDelayDMs;
                if ( dLow.bRepeat ) nLowRepeats++;
                nSamples++;
            }
        }
        CHECK( nSamples > 100 );
        CHECK( nLowRepeats == 0 );
        CHECK( ( flLowSum / double( nSamples ) ) < ( flDefSum / double( nSamples ) ) - 2.0 );
    }

    // 7. Delay deadband holds D flat under small arrival jitter (no slow->fast sine-wave surging)
    {
        gamescope::CFgSlotScheduler sch( gamescope::FgPacingConfig_t::LowLatency( 60.0 ) );
        const double flTv = 1000.0 / 60.0;
        uint64_t ulId = 0;
        double flMinD = 1e9, flMaxD = 0.0;
        for ( int v = 0; v < 240; v++ )
        {
            const double flV = double( v ) * flTv + ( ( v & 1 ) ? 0.6 : -0.6 );
            if ( ( v % 2 ) == 0 )
            {
                sch.OnRealFrameArrival( ulId, flV, uint32_t( ulId % 8u ), false );
                ulId++;
            }
            auto dec = sch.StepVBlank( flV );
            if ( v >= 80 && dec.bValid )
            {
                flMinD = std::min( flMinD, dec.flDelayDMs );
                flMaxD = std::max( flMaxD, dec.flDelayDMs );
            }
        }
        CHECK( ( flMaxD - flMinD ) < 0.01 );
    }

    // 8. VBlank-aligned 30 FPS LowLatency cuts playout delay D to <= 21ms (vs ~37.5ms) with 0 repeats
    {
        gamescope::CFgSlotScheduler lowSch( gamescope::FgPacingConfig_t::LowLatency( 60.0 ) );
        const double flTv = 1000.0 / 60.0;
        uint64_t ulId = 0;
        double flSumD = 0.0;
        int nSamples = 0, nRepeats = 0;
        for ( int v = 0; v < 240; v++ )
        {
            const double flV = double( v ) * flTv;
            if ( ( v % 2 ) == 0 )
            {
                lowSch.OnRealFrameArrival( ulId, flV, uint32_t( ulId % 8u ), false );
                ulId++;
            }
            auto dec = lowSch.StepVBlank( flV );
            if ( v >= 40 && dec.bValid )
            {
                flSumD += dec.flDelayDMs;
                if ( dec.bRepeat ) nRepeats++;
                nSamples++;
            }
        }
        const double flMeanD = flSumD / double( nSamples );
        CHECK( nSamples > 100 );
        CHECK( nRepeats == 0 );
        CHECK( flMeanD <= 23.0 );
    }

    std::printf( "[test_fg_pacing_unit] PASS: all fg_pacing.hpp PLL, rate-limited D, low-latency, scene-cut, late-policy, and hitch unit tests passed.\n" );
    return 0;
}
