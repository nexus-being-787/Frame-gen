// Unit test for log-spaced 0..512+ px flow-magnitude histogram, saturation counter,
// non-finite counter, and 2D stratified jittered sampling anti-aliasing.
#include "src/fg_telemetry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK( cond )                                                                        \
    do {                                                                                     \
        if ( !( cond ) ) {                                                                   \
            std::fprintf( stderr, "CHECK FAILED (%s:%d): %s\n", __FILE__, __LINE__, #cond ); \
            return 1;                                                                        \
        }                                                                                    \
    } while ( 0 )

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
    // 1. Exact log-spaced histogram test (50x20 = 1000 pixels <= 8192 -> every pixel sampled):
    //   0..494   (49.5%): 120 px (96, 72)
    //   495..499 ( 0.5%): NaN / +Inf (expected flow_nonfinite == 5)
    //   500..949 (45.0%): 240 px (240, 0)
    //   950..989 ( 4.0%): 300 px (180, 240)
    //   990..999 ( 1.0%): 600 px (> 512 px saturation bin -> expected flow_mag_saturated == 10)
    constexpr uint32_t kW1 = 50u, kH1 = 20u;
    constexpr size_t kN = size_t( kW1 ) * size_t( kH1 );
    std::vector<uint16_t> buf( kN * 4u );
    for ( size_t i = 0; i < kN; i++ )
    {
        if ( i >= 495 && i < 500 )
        {
            buf[ i * 4 + 0 ] = ( i % 2 == 0 ) ? 0x7E00u : 0x7C00u; // half NaN / +Inf
            buf[ i * 4 + 1 ] = floatToHalf( 1.0f );
            buf[ i * 4 + 2 ] = floatToHalf( 0.50f );
            buf[ i * 4 + 3 ] = floatToHalf( 0.10f );
            continue;
        }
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
    FgFlowFrameStats_t st = ComputeFgFlowStatsFromRgba16f( buf.data(), kW1, kH1, 0.25f, 0.45f, meta, true, 0u );

    CHECK( st.valid );
    CHECK( st.scene_cut_from_shader && !st.scene_cut_triggered );
    CHECK( st.flow_sampled_pixels == 1000u );
    CHECK( std::fabs( st.flow_mag_p50 - 120.0f ) / 120.0f < 0.05f );
    CHECK( std::fabs( st.flow_mag_p95 - 240.0f ) / 240.0f < 0.05f );
    CHECK( std::fabs( st.flow_mag_p99 - 300.0f ) / 300.0f < 0.05f );
    CHECK( st.flow_mag_saturated == 10u );
    CHECK( st.flow_nonfinite == 5u );

    // 2. 2D stratified jittered anti-aliasing test on 256x256 (65536 px):
    //    Linear stride = 65536 / 8192 = 8 would ONLY ever land on columns x % 8 == 0
    //    and completely miss columns x % 8 == 3 (12.5% of the image at 200 px flow).
    //    2D jittered sampling must hit the 200 px stripes across all frame seeds -> p95 ~ 200 px.
    constexpr uint32_t kAliasW = 256u, kAliasH = 256u;
    std::vector<uint16_t> stripeBuf( size_t( kAliasW ) * size_t( kAliasH ) * 4u );
    for ( uint32_t y = 0; y < kAliasH; y++ )
    {
        for ( uint32_t x = 0; x < kAliasW; x++ )
        {
            const size_t idx = size_t( y ) * size_t( kAliasW ) + size_t( x );
            const float fx = ( ( x % 8u ) == 3u ) ? 200.0f : 4.0f;
            stripeBuf[ idx * 4 + 0 ] = floatToHalf( fx );
            stripeBuf[ idx * 4 + 1 ] = 0;
            stripeBuf[ idx * 4 + 2 ] = floatToHalf( 0.80f );
            stripeBuf[ idx * 4 + 3 ] = floatToHalf( 0.10f );
        }
    }
    float minStripeP95 = 1e9f;
    uint32_t stripeSamples = 0u;
    for ( uint32_t seed = 0; seed < 8u; seed++ )
    {
        FgFlowFrameStats_t ast = ComputeFgFlowStatsFromRgba16f(
            stripeBuf.data(), kAliasW, kAliasH, 0.25f, 0.45f, meta, true, seed );
        CHECK( ast.valid );
        CHECK( ast.flow_sampled_pixels > 0u && ast.flow_sampled_pixels <= 8192u );
        CHECK( std::fabs( ast.flow_mag_p50 - 4.0f ) / 4.0f < 0.10f );
        CHECK( std::fabs( ast.flow_mag_p95 - 200.0f ) / 200.0f < 0.08f );
        minStripeP95 = std::min( minStripeP95, ast.flow_mag_p95 );
        stripeSamples = ast.flow_sampled_pixels;
    }

    // 3. Benchmark on realistic 320x200 RGBA16F buffer (500 calls with varying frame seeds)
    constexpr uint32_t kFullW = 320u, kFullH = 200u;
    constexpr size_t kFull = size_t( kFullW ) * size_t( kFullH );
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
    uint32_t benchSamples = 0u;
    for ( int it = 0; it < 500; it++ )
    {
        FgFlowFrameStats_t bst = ComputeFgFlowStatsFromRgba16f(
            fullBuf.data(), kFullW, kFullH, 0.25f, 0.45f, meta, true, uint32_t( it ) );
        benchSamples = bst.flow_sampled_pixels;
        us.push_back( bst.cpu_us );
    }
    std::sort( us.begin(), us.end() );
    double sum = 0.0;
    for ( double v : us ) sum += v;

    std::printf(
        "[PASS] Log-spaced 0..512+ px histogram: p50=%.1f (exp 120), p95=%.1f (exp 240), p99=%.1f (exp 300), "
        "saturated_sampled=%u (exp 10), nonfinite_sampled=%u (exp 5)\n"
        "[PASS] 2D jittered anti-aliasing (256x256, x%%8==3 stripes @ 200 px, 8 seeds): min_p95=%.1f (exp 200), sampled=%u\n"
        "[BENCH] 320x200 RGBA16F 2D jittered (500 calls, sampled=%u): avg=%.2f us, p50=%.2f us, p99=%.2f us\n",
        st.flow_mag_p50, st.flow_mag_p95, st.flow_mag_p99, st.flow_mag_saturated, st.flow_nonfinite,
        minStripeP95, stripeSamples,
        benchSamples, sum / 500.0, us[ 250 ], us[ 495 ] );
    return 0;
}
