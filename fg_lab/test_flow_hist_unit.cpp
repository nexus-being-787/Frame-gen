// Unit test for Phase 1.2 log-spaced 0..512+ px flow-magnitude histogram & saturation counter.
// Tests synthetic 100-300 px flows (which fail on any 64 px linear-capped histogram) plus >512 px saturation.
#include "src/fg_telemetry.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

static uint16_t floatToHalf( float f )
{
    uint32_t x = 0;
    std::memcpy( &x, &f, 4 );
    uint32_t s = ( x >> 16 ) & 0x8000u;
    int e = int( ( x >> 23 ) & 0xFFu ) - 127 + 15;
    uint32_t m = ( x >> 13 ) & 0x03FFu;
    if ( e <= 0 ) return uint16_t( s );
    if ( e >= 31 ) return uint16_t( s | 0x7C00u );
    return uint16_t( s | ( uint32_t( e ) << 10 ) | m );
}

int main()
{
    // 1000 pixels (stride == 1 so every sample is counted):
    //   0..499   (50.0%): 120 px (96, 72)
    //   500..949 (45.0%): 240 px (240, 0)
    //   950..989 ( 4.0%): 300 px (180, 240)
    //   990..999 ( 1.0%): 600 px (> 512 px saturation bin -> expected flow_mag_saturated == 10)
    constexpr size_t kN = 1000u;
    std::vector<uint16_t> buf( kN * 4u );
    for ( size_t i = 0; i < kN; i++ )
    {
        float fx = 96.0f, fy = 72.0f;
        if ( i >= 990 )      { fx = 600.0f; fy = 0.0f; }
        else if ( i >= 950 ) { fx = 180.0f; fy = 240.0f; }
        else if ( i >= 500 ) { fx = 240.0f; fy = 0.0f; }

        buf[ i * 4 + 0 ] = floatToHalf( fx );
        buf[ i * 4 + 1 ] = floatToHalf( fy );
        buf[ i * 4 + 2 ] = floatToHalf( 0.80f );
        buf[ i * 4 + 3 ] = floatToHalf( 0.10f );
    }

    uint16_t meta[ 4 ] = { floatToHalf( 0.0f ), floatToHalf( 0.05f ), floatToHalf( 0.18f ), 0 };
    FgFlowFrameStats_t st = ComputeFgFlowStatsFromRgba16f( buf.data(), kN, 0.25f, 0.45f, meta, true );

    assert( st.valid );
    assert( st.scene_cut_from_shader && !st.scene_cut_triggered );
    // Each percentile must be within 5% of true value (fails immediately on any 64 px capped histogram!)
    assert( std::fabs( st.flow_mag_p50 - 120.0f ) / 120.0f < 0.05f );
    assert( std::fabs( st.flow_mag_p95 - 240.0f ) / 240.0f < 0.05f );
    assert( std::fabs( st.flow_mag_p99 - 300.0f ) / 300.0f < 0.05f );
    assert( st.flow_mag_saturated == 10u );

    // Benchmark on realistic 320x200 RGBA16F buffer (500 calls)
    constexpr size_t kFull = 320u * 200u;
    std::vector<uint16_t> fullBuf( kFull * 4u );
    for ( size_t i = 0; i < kFull; i++ )
    {
        const float mag = float( ( i % 300 ) + 1 );
        fullBuf[ i * 4 + 0 ] = floatToHalf( mag );
        fullBuf[ i * 4 + 1 ] = 0;
        fullBuf[ i * 4 + 2 ] = floatToHalf( 0.75f );
        fullBuf[ i * 4 + 3 ] = floatToHalf( 0.12f );
    }
    std::vector<double> us;
    us.reserve( 500 );
    for ( int it = 0; it < 500; it++ )
        us.push_back( ComputeFgFlowStatsFromRgba16f( fullBuf.data(), kFull, 0.25f, 0.45f, meta, true ).cpu_us );
    std::sort( us.begin(), us.end() );
    double sum = 0.0;
    for ( double v : us ) sum += v;

    std::printf(
        "[PASS] Log-spaced 0..512+ px histogram: p50=%.1f (exp 120), p95=%.1f (exp 240), p99=%.1f (exp 300), saturated=%u (exp 10)\n"
        "[BENCH] 320x200 RGBA16F (500 calls): avg=%.2f us, p50=%.2f us, p99=%.2f us\n",
        st.flow_mag_p50, st.flow_mag_p95, st.flow_mag_p99, st.flow_mag_saturated,
        sum / 500.0, us[ 250 ], us[ 495 ] );
    return 0;
}
